"""Integration tests for the orchestrator surface.

Uses a real HuggingFace config from `tests/fixtures/configs/`, so a job is
planned from the same bytes a real submission would carry. No weights are
downloaded and no GPU is needed: a few kilobytes of JSON is enough to decide
whether a job can run at all, which is the point of the profiler.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from pathlib import Path

import httpx
import pytest

from daemon.api import datasets, transfer

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"

# The model these tests plan.
#
# It has to be one that genuinely needs several machines. SmolLM2-135M is
# 0.32 GB at bfloat16 and now lands on a single 8 GB card, which is the right
# answer for a 135M model and no use at all for testing what happens *between*
# stages: links, listeners and diallers, per-stage assignment, adapter shards.
#
# Qwen3-8B at bfloat16 is 16.7 GB across 36 layers, so four 8 GB machines split
# it three ways. Before the pipeline floor was removed, every plan was four
# stages whatever the model, and the model's size did not matter here.
SPLIT_SLUG = "qwen3-8b"
SPLIT_NAME = "Qwen3-8B"
SPLIT_LAYERS = 36
# Stated rather than defaulted, now that the planner charges for the activations
# a micro-batch of this shape actually holds. The default is 2 x 2048 tokens,
# which on this model is 0.9 GB per layer per stage and correctly does not fit
# on an 8 GB card; these tests are about links and assignment, not about proving
# that. 256 is what the trainer runs.
SPLIT_SEQ = 256


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    yield
    reset_state()


@pytest.fixture
async def client():
    # httpx.ASGITransport does not run the lifespan, which is what the rest of
    # the integration suite relies on: startup builds a hivemind DHT and the
    # test image never installs the gpu extra.
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def config(slug: str) -> dict:
    return json.loads((CONFIGS / f"{slug}.json").read_text())


async def enrol(client, node_id: str, tier: int, vram: float = 8.0):
    return await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": tier, "vram_free_gb": vram,
        "vram_total_gb": vram, "tflops": 12.7, "gpu_name": "RTX 3060",
    })


async def assigned_stages(client, ids):
    """The machines that actually got a stage, in pipeline order.

    Not every machine in the pool does. The solver uses the fewest stages that
    fit and recovers scale through data-parallel groups (D6), so a pool of four
    running a three-stage plan leaves one spare. Asking every registered node
    for an assignment and expecting one is a question about the old floor, not
    about the surface.
    """
    out = []
    for n in ids:
        a = (await client.get(f"/api/v1/workers/{n}/assignment")).json()
        if a["assigned"]:
            out.append(a)
    return sorted(out, key=lambda a: a["stage_index"])


async def mesh(client, ids, mb_s: float = 25.0):
    for a in ids:
        for b in ids:
            if a != b:
                await client.post("/api/v1/workers/link", json={"src": a, "dst": b, "mb_s": mb_s})


# ───────────────────────── workers ─────────────────────────


async def test_a_worker_registers_and_then_appears(client):
    assert (await enrol(client, "lab0", 1)).status_code == 200
    body = (await client.get("/api/v1/workers")).json()
    assert body["count"] == 1
    assert body["dispatchable"] == 1
    assert body["workers"][0]["health"] == "healthy"


async def test_heartbeating_before_registering_says_to_register(client):
    """404 would suggest the endpoint is wrong. The fix is to register."""
    r = await client.post("/api/v1/workers/heartbeat", json={"node_id": "ghost"})
    assert r.status_code == 409
    assert "must register" in r.json()["detail"]


async def test_a_heartbeat_can_update_free_vram(client):
    await enrol(client, "lab0", 1, vram=8.0)
    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0", "vram_free_gb": 1.5})
    assert (await client.get("/api/v1/workers")).json()["workers"][0]["vram_free_gb"] == 1.5


async def test_yielding_is_reported_as_yielded_not_as_a_failure(client):
    await enrol(client, "lap0", 2)
    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lap0", "yielded": True})
    body = (await client.get("/api/v1/workers")).json()
    assert body["workers"][0]["health"] == "yielded"
    assert body["dispatchable"] == 0


async def test_a_yield_says_which_guard_fired_and_the_release_forgets_it(client):
    """#35. D18's guards are the producer; this is what an operator reads."""
    await enrol(client, "lap0", 2)
    r = await client.post("/api/v1/workers/heartbeat", json={
        "node_id": "lap0", "yielded": True, "yield_reason": "battery,fullscreen",
    })
    assert r.json()["yield_reason"] == "battery,fullscreen"
    worker = (await client.get("/api/v1/workers")).json()["workers"][0]
    assert worker["health"] == "yielded"
    assert worker["yield_reason"] == "battery,fullscreen"

    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lap0", "yielded": False})
    worker = (await client.get("/api/v1/workers")).json()["workers"][0]
    assert worker["health"] == "healthy"
    assert worker["yield_reason"] == ""


async def test_a_worker_from_before_the_guards_existed_still_yields(client):
    """The reason is additive. A worker that sends only `yielded` - every
    release before #35 - must still be recorded as yielded rather than 422."""
    await enrol(client, "old0", 2)
    await client.post("/api/v1/workers/heartbeat", json={"node_id": "old0", "yielded": True})
    worker = (await client.get("/api/v1/workers")).json()["workers"][0]
    assert worker["health"] == "yielded"
    assert worker["yield_reason"] == ""


async def test_a_guard_this_orchestrator_has_not_heard_of_is_still_recorded(client):
    """Free text, not an enum. A worker one release ahead naming a new guard
    must be displayed, not rejected - the field is shown, never branched on."""
    await enrol(client, "new0", 2)
    await client.post("/api/v1/workers/heartbeat", json={
        "node_id": "new0", "yielded": True, "yield_reason": "lid-closed",
    })
    worker = (await client.get("/api/v1/workers")).json()["workers"][0]
    assert worker["yield_reason"] == "lid-closed"


async def test_an_invalid_tier_is_refused(client):
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "x", "tier": 7, "vram_free_gb": 8.0,
    })
    assert r.status_code == 422


async def test_a_worker_can_be_dropped(client):
    await enrol(client, "lab0", 1)
    assert (await client.delete("/api/v1/workers/lab0")).status_code == 200
    assert (await client.get("/api/v1/workers")).json()["count"] == 0


async def test_unmeasured_links_are_counted(client):
    await enrol(client, "lab0", 1)
    await enrol(client, "lab1", 1)
    assert (await client.get("/api/v1/workers")).json()["unmeasured_links"] == 2
    await client.post("/api/v1/workers/link", json={"src": "lab0", "dst": "lab1", "mb_s": 26.6})
    assert (await client.get("/api/v1/workers")).json()["unmeasured_links"] == 1


async def test_a_non_positive_link_measurement_is_refused(client):
    r = await client.post("/api/v1/workers/link", json={"src": "a", "dst": "b", "mb_s": 0})
    assert r.status_code == 422


# ───────────────────────── jobs ─────────────────────────


async def test_a_job_is_planned_across_the_lab_machines(client):
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1, vram=8.0)
    await mesh(client, ids)

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["state"] == "planned"
    assert body["layers"] == SPLIT_LAYERS
    plan = body["plan"]
    covered = []
    for stage in plan["assignments"][0]["stages"]:
        covered.extend(range(*stage["layers"]))
    assert covered == list(range(SPLIT_LAYERS)), "every layer assigned exactly once"
    assert plan["slowest_boundary_seconds"] is not None


async def test_a_worker_that_says_goodbye_leaves_the_pool_at_once(client):
    """D23. Until this existed the only departure signal was D18's
    `yielded: true`, which means "pausing, expect me back", so a closing laptop,
    `systemctl stop`, a power cut and a crash were one event: silence, aged by
    the detector. An explicit goodbye is the difference between a job
    hibernating at five o'clock and hibernating at five past."""
    await enrol(client, "lab0", 1, vram=8.0)
    assert (await client.get("/api/v1/workers")).json()["count"] == 1

    r = await client.post(
        "/api/v1/workers/lab0/detach",
        json={"node_id": "lab0", "reason": "shutdown"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["detached"] is True
    assert (await client.get("/api/v1/workers")).json()["count"] == 0


async def test_saying_goodbye_twice_is_not_an_error(client):
    """A machine saying goodbye once too often is the good failure mode."""
    await enrol(client, "lab0", 1, vram=8.0)
    for _ in range(2):
        r = await client.post(
            "/api/v1/workers/lab0/detach", json={"node_id": "lab0", "reason": "shutdown"}
        )
        assert r.status_code == 200, r.text


async def test_a_detach_for_somebody_else_is_refused(client):
    await enrol(client, "lab0", 1, vram=8.0)
    r = await client.post(
        "/api/v1/workers/lab0/detach", json={"node_id": "lab1", "reason": "shutdown"}
    )
    assert r.status_code == 400


async def test_attendance_is_unknown_rather_than_zero_before_anyone_attends(
    client, tmp_path
):
    """A pool with no sessions has an unknown duty cycle, not a duty cycle of
    zero, and a caller that cannot tell those apart draws a chart of a pool that
    never turns up."""
    from daemon.api.orchestrator import reset_state

    # The rest of this suite runs storeless, and attendance is the one thing
    # that is only true if it is written down.
    reset_state(str(tmp_path / "s.db"))
    body = (await client.get("/api/v1/sessions")).json()
    assert body["attended"] is None
    assert body["sessions"] == []


async def test_a_session_is_recorded_from_attaching_to_leaving(client, tmp_path):
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "s.db"))
    await enrol(client, "lab0", 1, vram=8.0)
    await client.post(
        "/api/v1/workers/lab0/detach", json={"node_id": "lab0", "reason": "battery"}
    )

    body = (await client.get("/api/v1/sessions")).json()
    assert [s["node_id"] for s in body["sessions"]] == ["lab0"]
    assert body["sessions"][0]["end_reason"] == "battery"
    assert body["sessions"][0]["ended_at"] is not None
    # It attended for a moment, which is a real number and not None.
    assert body["attended"]["machines"] == 1
    assert body["attended"]["hours_per_day"] >= 0.0


async def test_attendance_is_a_share_of_the_time_watched_not_of_a_week(client, tmp_path):
    """Attended time was divided by the whole week's window whatever the
    pool's age, so a machine attached for every minute of a new pool's first
    hour read as 0.14 hours a day, and every run on the board as months long.
    The span says how long that is out of, so a caller can tell an hour's
    measurement from a week's."""
    import time

    from daemon.api import orchestrator
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "s.db"))
    assert orchestrator._store is not None
    orchestrator._store.open_session("lab0", time.time() - 3600.0, tier=1)

    body = (await client.get("/api/v1/sessions")).json()
    assert 23.9 < body["attended"]["hours_per_day"] <= 24.0
    assert 0.99 < body["observed_h"] < 1.01


async def test_a_job_says_how_long_it_is_meant_to_be(client):
    """`stages[].steps` carries the same number and only once a trainer has
    reported it, so a planned job could not say how far it had to go. Anything
    drawing progress then has no denominator, and a progress display with no
    denominator either shows nothing or shows itself full."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1, vram=8.0)
    await mesh(client, ids)

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "steps": 137,
    })
    assert r.status_code == 200, r.text
    assert r.json()["steps"] == 137
    # And on the way back out, where a board reads it.
    job_id = r.json()["job_id"]
    assert (await client.get(f"/api/v1/jobs/{job_id}")).json()["steps"] == 137
    assert [j["steps"] for j in (await client.get("/api/v1/jobs")).json()["jobs"]] == [137]


async def test_a_job_with_no_lab_machine_online_is_refused(client):
    """D16: volunteers cannot anchor a job."""
    for i in range(4):
        await enrol(client, f"lap{i}", 2, vram=8.0)
    await mesh(client, [f"lap{i}" for i in range(4)])

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
    })
    assert r.status_code == 409
    assert "Tier 1" in r.json()["detail"]["job"]["reason"]


async def test_a_model_too_large_for_the_pool_is_refused_with_a_reason(client):
    for i in range(2):
        await enrol(client, f"lab{i}", 1, vram=6.0)
    await mesh(client, ["lab0", "lab1"])
    r = await client.post("/api/v1/jobs", json={
        "model_name": "Mixtral-8x7B", "config": config("mixtral-8x7b"), "dtype": "nf4",
    })
    assert r.status_code == 409
    assert r.json()["detail"]["job"]["state"] == "rejected"


async def test_an_unsupported_architecture_is_refused_not_guessed(client):
    """A wrong profile produces a wrong split, which produces wrong gradients."""
    await enrol(client, "lab0", 1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": "mystery",
        "config": {"model_type": "some_unet_thing", "num_hidden_layers": 4,
                   "hidden_size": 64, "num_attention_heads": 4,
                   "vocab_size": 10, "intermediate_size": 64},
    })
    assert r.status_code == 422
    assert "not a known uniform-block" in r.json()["detail"]


async def test_a_plan_over_unmeasured_links_reports_no_boundary_time(client):
    """None, not a number. A figure would imply the cost is known."""
    for i in range(4):
        await enrol(client, f"lab{i}", 1, vram=8.0)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })
    body = r.json()
    assert body["plan"]["slowest_boundary_seconds"] is None
    assert any("never been measured" in w for w in body["warnings"])


async def test_a_submitted_job_can_be_fetched_and_listed(client):
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    job_id = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })).json()["job_id"]

    assert (await client.get(f"/api/v1/jobs/{job_id}")).json()["job_id"] == job_id
    assert (await client.get("/api/v1/jobs")).json()["count"] == 1
    assert (await client.get("/api/v1/jobs/nope")).status_code == 404


async def test_the_submitter_keeps_the_first_layers_when_asked(client):
    """D12: raw-adjacent activations stay on the machine that owns the data."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    body = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "submitter_id": "lab2", "pinned_first_k": 4,
    })).json()
    first = body["plan"]["assignments"][0]["stages"][0]
    assert first["node_id"] == "lab2"
    assert first["layers"] == [0, 4]


async def test_a_random_init_without_pretrain_is_refused_at_submission(client):
    """The trainer refuses this too, but it refuses after every stage has loaded
    a model. The answer is the same and it is decidable from the request."""
    await enrol(client, "lab0", 1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "init": "random",
    })
    assert r.status_code == 422
    assert "only makes sense with mode=pretrain" in r.json()["detail"]


async def test_a_quantised_base_is_refused_for_pretraining_at_submission(client):
    """A quantised weight has no gradient to take. nf4 is the *default* dtype, so
    the plausible mistake is asking for pretrain and forgetting to change it."""
    await enrol(client, "lab0", 1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "mode": "pretrain", "init": "random",
    })
    assert r.status_code == 422
    assert "no gradient to take" in r.json()["detail"]


async def test_a_micro_batch_the_wire_cannot_carry_is_refused_where_it_is_planned(client):
    """Above the wire's 256 MB a stage raised `FrameTooLarge` on its first step
    (I8). It is the planner's answer, because only a plan knows whether a
    boundary exists (D80): 2 x 16,384 at hidden 4096 is 269 MB, and Qwen3-8B
    at bfloat16 needs more than one of these cards."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    r = await client.post("/api/v1/jobs", json={
        "model_name": "qwen3-8b", "config": config("qwen3-8b"), "dtype": "bfloat16",
        "mode": "lora", "batch": 2, "seq_len": 16_384, "recompute": "block",
        "loss_chunk": 512})
    assert r.status_code == 409, r.text
    job = r.json()["detail"]["job"]
    assert job["problem"]["code"] == "job-frame-too-large", job["problem"]
    assert "batch 1 or less" in job["problem"]["remedy"], job["problem"]


async def test_a_long_prompt_is_not_refused_for_the_frame(client):
    """A prompt goes down the pipe 2,048 tokens at a time (I8b), so a context of
    32,768 at hidden 4096, 268 MB whole, was refused for a frame it never sends."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    r = await client.post("/api/v1/jobs", json={
        "model_name": "qwen3-8b", "config": config("qwen3-8b"), "dtype": "nf4",
        "mode": "generate", "serve": True, "seq_len": 32_768})
    assert r.status_code == 200, r.text
    assert r.json()["plan"]["stages_per_group"] > 1, r.json()["plan"]


async def test_the_workload_reaches_the_worker_that_has_to_run_it(client):
    """`mode` decides what a stage computes, what it writes and how much memory
    it needs. It lived on the job and on the trainer's command line and on
    nothing in between, so no submitted job could ever be a pre-training run."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    # A model small enough to pre-train on this pool. Not `SPLIT_NAME`: since
    # the planner learned to charge for gradients and optimiser state, an 8B
    # full-weight run does not fit four 8 GB cards - which is the term working,
    # not the test breaking.
    r = await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", "mode": "pretrain", "init": "random",
        "optimizer": "adamw8bit",
    })
    assert r.status_code == 200, r.json()
    a = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert a["assigned"] and a["mode"] == "pretrain"
    assert a["init"] == "random" and a["optimizer"] == "adamw8bit"


async def test_a_job_says_which_workload_it_is(client):
    """A submitter who asked to pre-train from scratch and sees `mode: lora` is
    looking at a bug - and that bug existed. `mode` reached the Job and the
    trainer's command line and nothing in between, so no submitted job could
    pre-train while every report about it looked ordinary. The dashboard reads
    this, and reading it is the cheapest way to notice."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    body = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", "mode": "pretrain",
        "init": "random", "optimizer": "adamw8bit",
    })).json()
    assert body["mode"] == "pretrain"
    assert body["init"] == "random"
    assert body["optimizer"] == "adamw8bit"
    assert body["dtype"] == "bfloat16"

    fetched = (await client.get(f"/api/v1/jobs/{body['job_id']}")).json()
    assert fetched["mode"] == "pretrain" and fetched["init"] == "random"


async def test_a_job_says_what_schedule_and_what_momentum_it_is_running(client):
    """The same argument as the workload, found the same way. O1 varies the outer
    momentum and holds everything else, and answering "which momentum is this
    run at" meant opening the database - `/jobs/{id}` reported the warmup, the
    schedule and the momentum nowhere, which is how a from-scratch run trained at
    peak learning rate from step 0 with every surface looking ordinary."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    body = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", "mode": "pretrain",
        "init": "random", "optimizer": "adamw8bit",
        "lr_schedule": "wsd", "warmup_steps": 50,
        "sync_every": 50, "outer_momentum": 0.9,
    })).json()
    assert body["lr_schedule"] == "wsd" and body["warmup_steps"] == 50

    fetched = (await client.get(f"/api/v1/jobs/{body['job_id']}")).json()
    assert fetched["warmup_steps"] == 50 and fetched["lr_schedule"] == "wsd"
    # Not in the `sync` block: that one needs a store to read an outer step from
    # and reports `enabled: false` without one, so asserting it there would pass
    # by being absent on the fixture and say nothing.
    assert fetched["outer_momentum"] == 0.9


async def test_the_outer_sync_interval_reaches_the_worker(client):
    """#31's barrier lived on the Assignment, on the worker's own struct and on
    the trainer's command line - and never in this reply. Every worker read the
    default of 0, never passed `--sync-every`, and no multi-group job ever
    synced, while the orchestrator went on reporting an outer schedule and a
    `waiting_for` set. A live three-group run finished all 150 steps on one
    machine before another had loaded its model."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    # A model that fits one card, so the solver gives each machine a group of
    # its own rather than a stage of one pipeline. That is the shape the outer
    # sync exists for, and the shape the live run took.
    body = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16",
    })).json()
    assert len(body["plan"]["assignments"]) > 1, body["plan"]
    a = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert a["assigned"] and a["groups"] > 1
    # Not compared against `/jobs/{id}`'s `sync` block: `sync_status` needs a
    # store to read the outer step from and reports `enabled: false` without
    # one, so on this fixture the two would agree by both being absent. Two
    # sources for one barrier is how this went unnoticed in the first place -
    # the orchestrator's report was right and nothing was following it.
    assert a["sync_every"] > 0


async def test_what_sizes_a_stage_s_checkpoints_reaches_the_worker(client):
    """T14b. On the Assignment and in the worker's struct, and missed here at
    first: a worker reads its serde default for what this reply, built by
    hand, does not carry (netns_pair, 2026-11-07)."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    body = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16",
    })).json()
    assert body["plan"]["assignments"], body
    a = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert a["assigned"]
    assert a["checkpoint_every"] == 20, "a first launch has measured nothing"


async def test_a_job_s_optimiser_and_adapter_reach_the_assignment_and_survive_a_restart(
    client, tmp_path,
):
    """No job could set lr, weight decay, LoRA rank, alpha or dropout: every run
    was lr 1e-3, rank 8 and alpha 16 (T9). The five boundaries, and sqlite."""
    from daemon.api.orchestrator import get_queue, reset_state

    db = str(tmp_path / "t9.db")
    reset_state(db)
    for n in ("lab0", "lab1"):
        await enrol(client, n, 1)
    await mesh(client, ["lab0", "lab1"])
    named = {"lr": 3e-4, "weight_decay": 0.1, "lora_rank": 32, "lora_alpha": 64,
             "lora_dropout": 0.05}
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", **named,
    })).json()
    assert {k: job[k] for k in named} == named
    a = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert a["assigned"]
    assert {k: a[k] for k in named} == named, "the worker would read its defaults"

    reset_state(db)
    back = get_queue().get(job["job_id"])
    assert back is not None
    assert {k: getattr(back, k) for k in named} == named

    # And a job that names none runs as every job did.
    reset_state()
    for n in ("lab0", "lab1"):
        await enrol(client, n, 1)
    plain = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16",
    })).json()
    assert {k: plain[k] for k in named} == {
        "lr": 1e-3, "weight_decay": 0.0, "lora_rank": 8, "lora_alpha": 16, "lora_dropout": 0.0}


async def test_the_learning_rate_schedule_reaches_the_assignment_reply(client):
    """Sprint E, and the five-boundary rule again.

    `SubmitBody -> Job -> sqlite -> Assignment -> the assignment JSON -> the
    Rust struct -> the trainer's command line`. Miss the JSON and the worker
    reads its serde default, passes `--lr-schedule wsd` to every job including
    the one that asked for cosine, and every surface reports what was submitted.
    """
    ids = ["lab0", "lab1"]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    first = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16",
    })).json()
    a = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert a["assigned"]
    # The default is the one that survives a run of unknown length.
    assert a["lr_schedule"] == "wsd"
    assert a["decay_steps"] == 0

    # A machine is in one job at a time (BACKLOG D25), so the second is
    # placed once the first lets go of the machines.
    await client.delete(f"/api/v1/jobs/{first['job_id']}")
    second = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16",
        "lr_schedule": "cosine", "decay_steps": 40,
    })).json()
    a = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert a["lr_schedule"] == "cosine", "the job asked for cosine and got the default"
    assert a["decay_steps"] == 40

    # And warmup, which existed as a trainer flag that no job could ever set.
    await client.delete(f"/api/v1/jobs/{second['job_id']}")
    await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", "warmup_steps": 50,
    })
    a = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert a["warmup_steps"] == 50, (
        "a from-scratch job asked for warmup and the trainer would run without it"
    )


async def test_the_leased_span_reaches_the_assignment_reply(client):
    """D25, and the five-boundary rule.

    `mode`, `init`, `optimizer` and `sync_every` each sat on the Job and on the
    trainer's command line and on nothing between, so no job could pre-train and
    DiLoCo had never once run while the orchestrator reported an outer schedule
    throughout. A span that does not cross the assignment JSON fails the same
    way and looks the same: the Rust struct's `#[serde(default)]` supplies -1,
    the trainer derives from `groups`, and everything reports success.

    Two groups get spans that do not overlap, which is the property the whole
    ledger exists for.
    """
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", "steps": 40,
    })).json()
    assert len(job["plan"]["assignments"]) > 1, job["plan"]

    # Nothing is leased until a worker says how big the corpus is: the count
    # depends on the tokeniser and only a worker has one.
    first = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert first["span_start"] == -1 and first["span_end"] == -1

    await client.post(f"/api/v1/jobs/{job['job_id']}/progress", json={
        "node_id": "lab0",
        "events": [{"event": "corpus", "windows": 5000, "seed": 7}],
    })

    spans = {}
    for stage in (s for g in job["plan"]["assignments"] for s in g["stages"]):
        a = (await client.get(f"/api/v1/workers/{stage['node_id']}/assignment")).json()
        if a.get("assigned"):
            spans[a["group_id"]] = (a["span_start"], a["span_end"], a["span_epoch"])

    assert len(spans) > 1, spans
    for lo, hi, _ in spans.values():
        assert 0 <= lo < hi <= 5000, spans
    ordered = sorted(spans.values())
    for (_, end, _), (start, _, _) in zip(ordered, ordered[1:], strict=False):
        assert end <= start, f"two groups were leased overlapping positions: {spans}"


async def test_a_submitted_sync_interval_is_used_instead_of_the_default(client):
    """The default is 20, and 20 is only right for a small model. An outer step
    moves one shard per group each way, so at 360M in bfloat16 across two groups
    it is 2.9 GB - a 2000-step run costs 290 GB over the wire against 43 minutes
    of compute. DiLoCo's claim is that the sync is rare; twenty steps is not
    rare. `JobQueue.submit` has always taken this and the API never passed it,
    so the barrier was fixed at a number nobody could change."""
    ids = [f"sy{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    body = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", "sync_every": 200,
    })).json()
    assert len(body["plan"]["assignments"]) > 1, body["plan"]
    a = (await client.get("/api/v1/workers/sy0/assignment")).json()
    assert a["sync_every"] == 200, "the planner overwrote what the job asked for"


async def test_a_boundary_codec_reaches_the_worker_and_the_job_says_it(client):
    """D32. Five boundaries to cross (API, job, store, assignment, the worker's
    struct), and #31 was a field that crossed four. An ordinary job says `none`,
    so a worker one release behind runs exactly as it did."""
    ids = [f"bc{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    body = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "boundary_codec": "int8",
    })).json()
    assert body["boundary_codec"] == "int8", body
    a = (await client.get("/api/v1/workers/bc0/assignment")).json()
    assert a["boundary_codec"] == "int8"
    refused = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "boundary_codec": "int4",
    })
    assert refused.status_code == 422


async def test_the_inner_moment_policy_reaches_the_worker_and_the_job_says_it(client):
    """O4's arm, across the same five boundaries as `boundary_codec`."""
    ids = [f"im{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    body = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "inner_moments": "reset", "sync_codec": "int8",
    })).json()
    assert body["inner_moments"] == "reset", body
    assert body["sync_codec"] == "int8", body
    a = (await client.get("/api/v1/workers/im0/assignment")).json()
    assert a["inner_moments"] == "reset"
    assert a["sync_codec"] == "int8"
    refused = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "inner_moments": "sometimes",
    })
    assert refused.status_code == 422


async def test_a_pretraining_job_serves_the_models_own_config_beside_its_weights(client):
    """Its artefact is the whole model. A PEFT adapter config does not describe
    it, and weights with no config load nowhere (found 2026-09-24)."""
    ids = [f"pc{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    submitted = config("smollm2-135m")
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": submitted, "seq_len": 512,
        "dtype": "bfloat16", "mode": "pretrain", "init": "random",
    })).json()
    assert "job_id" in job, job
    r = await client.get(f"/api/v1/jobs/{job['job_id']}/adapter/config")
    assert r.status_code == 200, r.text
    assert 'filename="config.json"' in r.headers["content-disposition"]
    cfg = r.json()
    assert cfg["model_type"] == submitted["model_type"]
    assert cfg["num_hidden_layers"] == submitted["num_hidden_layers"]
    assert cfg["torch_dtype"] == "bfloat16"
    assert "peft_type" not in cfg


async def test_an_ordinary_job_still_says_it_adapts_a_frozen_base(client):
    """The defaults are what every job did before D21, so a worker one release
    behind reads the behaviour it always had rather than nothing at all."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })
    a = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert a["mode"] == "lora" and a["init"] == "pretrained"
    assert a["optimizer"] == "adamw"
    # D32's one change of default, once O14 measured it on hardware. A worker
    # from before D32 cannot read it, and deploy.sh moves every piece together.
    assert a["boundary_codec"] == "int8"
    assert a["inner_moments"] == "keep"
    assert a["sync_codec"] == "int8"


# ───────────────────── assignments (what a worker polls) ─────────────────────


async def lab_pool(client, n: int = 4):
    """Four lab machines with addresses, fully linked. Four is the floor: D16
    admits against Tier 1 alone and D6 wants 4-6 stages."""
    ids = [f"lab{i}" for i in range(n)]
    for i, node in enumerate(ids):
        await client.post("/api/v1/workers/register", json={
            "node_id": node, "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
            "tflops": 12.7, "host": f"192.168.10.{10 + i}", "port": 47600,
            "compute_capability": "sm_86",
        })
    await mesh(client, ids)
    return ids


async def test_asking_for_work_before_registering_says_to_register(client):
    r = await client.get("/api/v1/workers/ghost/assignment")
    assert r.status_code == 409
    assert "must register" in r.json()["detail"]


async def test_a_registered_worker_with_no_job_is_simply_unassigned(client):
    """Not an error. Idle is the normal state of a volunteer machine."""
    await lab_pool(client)
    body = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert body["assigned"] is False


async def test_after_planning_each_worker_can_fetch_its_own_stage(client):
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })
    stages = await assigned_stages(client, ids)
    covered: list[int] = []
    for a in stages:
        covered.extend(range(a["layer_start"], a["layer_end"]))
    assert sorted(covered) == list(range(SPLIT_LAYERS)), "the stages must tile the model"
    # A shallower plan than the pool is deep leaves machines over, and they are
    # told so plainly rather than handed an empty assignment.
    spare = [n for n in ids if n not in {a["node_id"] for a in stages}]
    for n in spare:
        assert (await client.get(f"/api/v1/workers/{n}/assignment")).json()["assigned"] is False


async def test_each_link_has_one_listener_and_one_dialler(client):
    """Two listeners and nobody connects; none and both block on a read."""
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })
    stages = await assigned_stages(client, ids)
    assert stages[0]["upstream"] is None
    assert stages[-1]["downstream"] is None
    for j in range(len(stages) - 1):
        down, up = stages[j]["downstream"], stages[j + 1]["upstream"]
        assert down is not None and up is not None
        ends = [down, up]
        listeners = [e for e in ends if e["listen_port"] is not None]
        diallers = [e for e in ends if e["dial"] is not None]
        assert len(listeners) == 1 and len(diallers) == 1
        assert diallers[0]["dial"].endswith(f":{listeners[0]['listen_port']}")


async def test_a_dialler_is_given_the_registered_address(client):
    """Reported by the worker, not read off the HTTP connection: behind NAT
    those differ and the wrong one is unreachable."""
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })
    stages = await assigned_stages(client, ids)
    dials = [
        e["dial"] for a in stages for e in (a["upstream"], a["downstream"])
        if e is not None and e["dial"] is not None
    ]
    assert dials, "a multi-stage plan must have someone dialling"
    assert all(d.startswith("192.168.10.") for d in dials)


async def test_a_node_with_two_links_is_given_two_distinct_ports(client):
    """Otherwise its second bind fails with the port already in use."""
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })
    for a in await assigned_stages(client, ids):
        ports = [
            e["listen_port"] for e in (a["upstream"], a["downstream"])
            if e is not None and e["listen_port"] is not None
        ]
        assert len(ports) == len(set(ports))


async def test_the_dtype_a_job_was_planned_at_is_handed_to_the_worker(client):
    """Otherwise a stage loads a precision the planner never sized for."""
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })
    for a in await assigned_stages(client, ids):
        assert a["dtype"] == "bfloat16"


# ───────────────────────── progress ─────────────────────────


async def planned(client, dtype: str = "bfloat16"):
    """A job planned across four lab machines, and the nodes holding its stages."""
    await lab_pool(client)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": dtype,
    })).json()
    nodes = [s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]]
    return job["job_id"], nodes


async def test_a_planned_job_lists_its_stages_before_they_report(client):
    job_id, nodes = await planned(client)
    body = (await client.get(f"/api/v1/jobs/{job_id}")).json()
    reported = [s["node_id"] for s in body["progress"]["stages"]]
    assert sorted(reported) == sorted(nodes)
    assert all(s["state"] == "assigned" for s in body["progress"]["stages"])


async def test_forwarded_trainer_output_becomes_job_state(client):
    job_id, nodes = await planned(client)
    r = await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": nodes[0],
        "events": [
            {"event": "ready", "stage": 0},
            {"event": "connected", "stage": 0},
            {"event": "step", "step": 0, "ms": 91.4, "vram_mb": 550.4},
        ],
    })
    assert r.status_code == 200
    assert r.json() == {
        "job_id": job_id, "node_id": nodes[0],
        "received": 3, "applied": 3, "state": "running",
        # -1 unless this stage's group was rewound after a loss spike (D21).
        # The response is the only channel to a training stage, which is why a
        # cancel rides it too.
        "restart_at": -1,
        # Served requests whose client has gone (Q2); none on a training job.
        "dropped": [],
    }


async def test_a_stage_that_finished_is_not_handed_the_run_again(client):
    """The defect O1 was measured through, twice over.

    A supervisor polls for an assignment whenever its trainer exits, and a
    trainer that finished the last step exits exactly like one that died. The
    orchestrator allowed RUNNING so the second could rejoin, and so handed the
    first the same job back with `resume_step` of -1 - a second complete run
    from random init, appended to the same eval curve, under a job reporting
    `running` and `restarts: 0`.

    With more than one data-parallel group this is the normal case rather than
    an edge: the groups finish minutes apart by construction.
    """
    await lab_pool(client)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", "steps": 40,
    })).json()
    nodes = [s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]]
    assert len(nodes) > 1, job["plan"]
    first, second = nodes[0], nodes[1]

    # Through the endpoint the trainer reports on, at the step it stops at:
    # `steps` is a count and the reports are zero-based, so the last one is 39.
    await client.post(f"/api/v1/jobs/{job['job_id']}/progress", json={
        "node_id": first,
        "events": [{"event": "step", "step": 39, "loss": 2.1}],
    })

    assert (await client.get(f"/api/v1/workers/{first}/assignment")).json()["assigned"] is False
    # And the one still working is untouched - the check is per stage, not a
    # switch that turns the job off for everybody.
    assert (await client.get(f"/api/v1/workers/{second}/assignment")).json()["assigned"] is True


async def test_the_loss_curve_comes_back_on_the_job(client):
    job_id, nodes = await planned(client)
    last = nodes[-1]
    await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": last,
        "events": [
            {"event": "step", "step": i, "loss": 1.09 - i * 0.1} for i in range(4)
        ],
    })
    curve = (await client.get(f"/api/v1/jobs/{job_id}")).json()["progress"]["losses"]["0"]
    assert [p["step"] for p in curve["points"]] == [0, 1, 2, 3]
    assert curve["points"][0]["loss"] == pytest.approx(1.09)
    assert curve["stride"] == 1


async def test_a_worker_cannot_report_on_a_job_it_holds_no_stage_of(client):
    """The reporter is checked against the plan. A stage index in an event
    cannot identify anyone: several groups have a stage numbered 0."""
    job_id, _ = await planned(client)
    r = await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": "stranger", "events": [{"event": "step", "step": 0}],
    })
    assert r.status_code == 409
    assert "holds no stage" in r.json()["detail"]


async def test_a_keepalive_from_a_machine_that_holds_no_stage_is_told_so(client):
    """A trainer hung in the driver says nothing, so its supervisor sends only
    keepalives, and those were answered 200 whatever the plan said: the agent
    never heard the pool had gone on without it, and never stopped the trainer
    (the pilot, 2026-11-04; BACKLOG D28). A batch with events was told."""
    job_id, _ = await planned(client)
    r = await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": "stranger", "events": [],
    })
    assert r.status_code == 409
    assert "holds no stage" in r.json()["detail"]


async def test_progress_for_an_unknown_job_is_not_found(client):
    r = await client.post("/api/v1/jobs/nope/progress", json={
        "node_id": "lab0", "events": [],
    })
    assert r.status_code == 404


async def test_a_job_reaches_done_only_when_every_stage_has(client):
    job_id, nodes = await planned(client)
    for n in nodes[:-1]:
        r = await client.post(f"/api/v1/jobs/{job_id}/progress", json={
            "node_id": n, "events": [{"event": "done", "steps": 8, "wall_s": 3.2}],
        })
        assert r.json()["state"] == "running"
    r = await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": nodes[-1], "events": [{"event": "done", "steps": 8, "wall_s": 3.4}],
    })
    assert r.json()["state"] == "done"


async def test_a_finished_job_stops_being_handed_out(client):
    """Otherwise the next poll relaunches the same stage."""
    job_id, nodes = await planned(client)
    for n in nodes:
        await client.post(f"/api/v1/jobs/{job_id}/progress", json={
            "node_id": n, "events": [{"event": "done", "steps": 8}],
        })
    a = (await client.get(f"/api/v1/workers/{nodes[0]}/assignment")).json()
    assert a["assigned"] is False


async def test_a_stage_erroring_fails_the_job_and_says_why(client):
    job_id, nodes = await planned(client)
    await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": nodes[1],
        "events": [{"event": "error", "error": "RuntimeError: CUDA out of memory"}],
    })
    body = (await client.get(f"/api/v1/jobs/{job_id}")).json()
    assert body["state"] == "failed"
    assert "CUDA out of memory" in body["reason"]


async def test_every_way_a_job_ends_is_published_as_its_state(client, monkeypatch):
    """The portal reacts to `job_state`. Only the dispatcher's own transitions
    published it, so a job that started, failed, finished or was cancelled
    never said so."""
    from daemon.api import orchestrator

    seen: list[tuple[str, str]] = []

    class Hub:
        def publish(self, kind: str, data: dict) -> None:
            if kind == "job_state":
                seen.append((data["job_id"], data["state"]))

    monkeypatch.setattr(orchestrator.events, "hub", lambda: Hub())

    failed, nodes = await planned(client)
    await client.post(f"/api/v1/jobs/{failed}/progress", json={
        "node_id": nodes[0], "events": [{"event": "error", "error": "RuntimeError: boom"}],
    })
    # A keepalive changes nothing and publishes nothing.
    await client.post(f"/api/v1/jobs/{failed}/progress", json={"node_id": nodes[0], "events": []})
    # The submission says so too (U4); this test is about how a job ends.
    seen[:] = [s for s in seen if s[1] != "planned"]
    assert seen == [(failed, "failed")]

    await client.delete(f"/api/v1/jobs/{failed}")  # already over: nothing new
    done, nodes = await planned(client)
    for n in nodes:
        await client.post(f"/api/v1/jobs/{done}/progress", json={
            "node_id": n, "events": [{"event": "done", "steps": 8}],
        })
    cancelled, _ = await planned(client)
    await client.delete(f"/api/v1/jobs/{cancelled}")
    # Running too: it is reached only by what the workers report.
    seen[:] = [s for s in seen if s[1] != "planned"]
    assert seen[1:] == [(done, "running"), (done, "done"), (cancelled, "cancelled")]


async def test_what_changes_the_pool_or_a_job_is_published_when_it_changes(client, monkeypatch):
    """With the stream open a page asks only every 30 s, so whatever the stream
    leaves out waits that long: a desktop user's pause, a machine dropped, a
    machine gone quiet with no job to act on, a job just submitted (U4, D11)."""
    from daemon.api import orchestrator
    from daemon.scheduler.dispatch import DispatchReport

    seen: list[str] = []

    class Hub:
        def publish(self, kind: str, data: dict) -> None:
            seen.append(f"{kind} {data.get('state', '')}".strip())

    monkeypatch.setattr(orchestrator.events, "hub", lambda: Hub())
    for i in range(4):
        await enrol(client, f"lab{i}", 1)
    seen.clear()

    beat = {"node_id": "lab0", "vram_free_gb": 8.0}
    await client.post("/api/v1/workers/heartbeat", json=beat)
    assert seen == [], "a heartbeat that changes nothing publishes nothing"
    paused = {**beat, "yielded": True, "yield_reason": "paused by the owner"}
    await client.post("/api/v1/workers/heartbeat", json=paused)
    assert seen == ["cluster"]
    await client.post("/api/v1/workers/heartbeat", json=paused)
    assert seen == ["cluster"], "said when it changed, not on every beat"

    await client.delete("/api/v1/workers/lab3")
    assert seen == ["cluster"] * 2

    # Health that moved with no job to act on: a pass that did nothing else.
    orchestrator._after_tick(DispatchReport())
    seen.clear()
    orchestrator._registry.set_yielded("lab1", True, "on battery")
    orchestrator._after_tick(DispatchReport())
    assert seen == ["cluster"]
    orchestrator._after_tick(DispatchReport())
    assert seen == ["cluster"], "and once"

    seen.clear()
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16"})
    assert r.status_code in (200, 409), r.text
    assert any(s.startswith("job_state") for s in seen), seen


async def test_an_oversized_batch_of_events_is_refused(client):
    """One POST must not hand the orchestrator an unbounded list."""
    job_id, nodes = await planned(client)
    r = await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": nodes[0],
        "events": [{"event": "step", "step": i} for i in range(600)],
    })
    assert r.status_code == 422


async def test_the_fleet_view_says_what_a_machine_is_and_where_it_is(client):
    """Free VRAM alone cannot tell a busy lab GPU from a small laptop, and an
    unreachable dial address is the failure that looks most like a network
    fault and is not one."""
    await lab_pool(client, n=1)
    w = (await client.get("/api/v1/workers")).json()["workers"][0]
    assert w["vram_total_gb"] == 8.0
    assert w["compute_capability"] == "sm_86"
    assert w["host"] == "192.168.10.10"
    assert w["port"] == 47600
    assert w["dispatchable"] is True


# ───────────────────────── credits and the dispatcher ─────────────────────────


async def finished(client, submitter: str | None = "lab0", steps: int = 24):
    """A job every stage has reported done, so it has settled."""
    await lab_pool(client)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "submitter_id": submitter, "microbatches": 2,
    })).json()
    nodes = [s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]]
    for n in nodes:
        await client.post(f"/api/v1/jobs/{job['job_id']}/progress", json={
            "node_id": n,
            "events": [
                {"event": "ready", "microbatches": 2, "tokens_per_step": 1024},
                {"event": "done", "steps": steps},
            ],
        })
    return job["job_id"], nodes


async def test_a_finished_job_pays_the_pool_and_bills_the_submitter(client):
    job_id, nodes = await finished(client)
    body = (await client.get("/api/v1/credits")).json()
    balances = {r["node_id"]: r for r in body["balances"]}
    assert all(n in balances for n in nodes)
    # Every job debits its submitter exactly what it credited the pool.
    assert body["net"] == 0.0
    assert balances["lab0"]["microbatches"] == 24 * 2


async def test_one_node_s_entries_can_be_read_on_their_own(client):
    job_id, nodes = await finished(client)
    body = (await client.get(f"/api/v1/credits/{nodes[-1]}")).json()
    assert body["balance"] > 0
    assert body["entries"][0]["job_id"] == job_id
    assert body["entries"][0]["kind"] == "earned"


async def test_an_unknown_node_has_a_zero_balance_not_an_error(client):
    """Asking about a node that has never earned anything is a fair question."""
    body = (await client.get("/api/v1/credits/nobody")).json()
    assert body == {
        "node_id": "nobody", "balance": 0.0, "verified_credits": 0.0, "entries": [],
    }


async def test_a_job_reports_what_it_settled(client):
    job_id, nodes = await finished(client)
    body = (await client.get(f"/api/v1/jobs/{job_id}/credits")).json()
    assert body["settled"] is True
    assert len(body["entries"]) == len(nodes) + 1  # every stage, plus the bill


async def test_credits_for_an_unknown_job_are_not_found(client):
    assert (await client.get("/api/v1/jobs/nope/credits")).status_code == 404


async def test_the_dispatcher_reports_what_it_is_doing(client):
    body = (await client.get("/api/v1/dispatcher")).json()
    assert body["ticks"] == 0
    assert body["last"] == {
        "planned": [], "replanned": [], "recovered": [], "failed": [],
        # D23. Reported apart from the two above, because a room emptying at
        # five o'clock is neither a recovery nor a failure.
        "hibernated": [], "woke": [], "draining": [],
    }
    await client.post("/api/v1/dispatcher/tick")
    assert (await client.get("/api/v1/dispatcher")).json()["ticks"] == 1


async def test_a_malformed_event_does_not_lose_the_good_ones_beside_it(client):
    """The body is whatever a worker sent. A 500 loses the well formed events in
    the same batch and tells the worker to retry a batch that will fail again."""
    await lab_pool(client)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
    })).json()
    # The last stage: the one that computes a loss.
    node = job["plan"]["assignments"][0]["stages"][-1]["node_id"]
    r = await client.post(f"/api/v1/jobs/{job['job_id']}/progress", json={
        "node_id": node,
        "events": [
            # `loss: null` is not malformed - it is what the trainer emits for a
            # non-finite loss (D21 step 3), because `json.dumps(nan)` writes a
            # bare NaN token that a strict parser refuses. The step happened and
            # is applied; only its point is missing from the curve.
            {"event": "step", "step": 0, "loss": None},
            {"event": "step", "step": 1, "loss": "not a number"},
            {"event": "step", "step": 2, "loss": 0.5},
        ],
    })
    assert r.status_code == 200
    assert r.json()["applied"] == 2
    body = (await client.get(f"/api/v1/jobs/{job['job_id']}")).json()
    assert next(s for s in body["progress"]["stages"] if s["node_id"] == node)["step"] == 2
    curve = body["progress"]["losses"]["0"]["points"]
    assert [p["step"] for p in curve] == [2], "a null loss reached the curve"


async def test_a_job_nobody_submitted_is_unbilled_not_unbalanced(client):
    """An anonymous job pays the pool and bills no one, by design. Counted in the
    net, it read as an entry that lost its counterpart on every pool whose jobs
    were all anonymous, which on the pilot was all of them."""
    await finished(client, submitter=None)
    body = (await client.get("/api/v1/credits")).json()
    assert body["net"] == 0.0
    earned = sum(r["balance"] for r in body["balances"])
    assert earned > 0
    # Balances are rounded to six places for reading, `unbilled` is not.
    assert body["unbilled"] == pytest.approx(earned, abs=1e-6 * len(body["balances"]))


async def test_the_net_is_summed_from_entries_not_from_rounded_rows(client):
    """Per-node balances are rounded for reading. Summing those produced a net of
    1e-06 on a ledger that balanced exactly, which is the one number that must
    not be approximate: it is the check that no entry lost its counterpart."""
    await finished(client, steps=7)
    assert (await client.get("/api/v1/credits")).json()["net"] == 0.0


# ───────────────────────── the artefact ─────────────────────────


def lora_shard(layers, targets=("q_proj", "v_proj"), rank: int = 2) -> bytes:
    """One stage's adapter weights, in the convention the trainer writes."""
    from daemon.models.adapter import Tensor, write

    return write([
        Tensor(
            name=f"base_model.model.model.layers.{i}.self_attn.{t}.lora_{ab}.weight",
            dtype="F32", shape=(rank, 4), data=b"\x01" * (16 * rank),
        )
        for i in layers for t in targets for ab in ("A", "B")
    ])


async def planned_with_store(client, tmp_path):
    """A planned job on an orchestrator that has somewhere to keep things."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orch.db"))
    await lab_pool(client)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })).json()
    spans = {
        s["node_id"]: range(s["layers"][0], s["layers"][1])
        for g in job["plan"]["assignments"] for s in g["stages"]
    }
    return job["job_id"], spans


async def test_a_stage_asking_again_mid_run_resumes_at_its_group_checkpoint(client, tmp_path):
    """A trainer that dies without saying so must not restart the run.

    A `SystemExit` with a message - which is how the corpus loader gives up -
    forwards no `error` event, so `job.progress.failed` is never set and the
    dispatcher never recovers the group. The supervisor simply polls again, and
    the assignment fell through to `job.resume_step`, which is -1 for a job that
    never resumed. -1 means random init: the whole run, discarded, with a
    complete checkpoint sitting on the orchestrator's disk.
    """
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orch.db"))
    await lab_pool(client)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", "steps": 500,
    })).json()
    job_id = job["job_id"]
    node = job["plan"]["assignments"][0]["stages"][0]["node_id"]

    # It got somewhere, and it checkpointed there. Both through the endpoints
    # the trainer and its supervisor use, because a test that writes the state
    # it wants to observe proves nothing about the path that produces it.
    await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": node, "events": [{"event": "step", "step": 259, "loss": 6.7}],
    })
    r = await client.post(
        f"/api/v1/jobs/{job_id}/adapter",
        params={"node_id": node, "rank": 8, "alpha": 16, "step": 259},
        content=lora_shard(range(30)),
    )
    assert r.status_code == 200

    # Its trainer dies. The supervisor asks again, and says nothing else.
    again = (await client.get(f"/api/v1/workers/{node}/assignment")).json()
    assert again["assigned"] is True
    assert again["resume_step"] == 260, again
    # And the checkpoint it was promised is one it can fetch. It answered 409,
    # so the stage trained on from fresh weights while reporting step 259.
    r = await client.get(f"/api/v1/jobs/{job_id}/resume", params={"kind": "adapter", "step": 260})
    assert r.status_code == 200, r.text
    assert r.headers["x-dscp-step"] == "260"
    # With its digest, and by range: a checkpoint is the whole model, and the
    # stage fetching it is one that has already lost a machine today.
    import hashlib

    assert r.headers["x-dscp-sha256"] == hashlib.sha256(r.content).hexdigest()
    rest = await client.get(
        f"/api/v1/jobs/{job_id}/resume", params={"kind": "adapter", "step": 260},
        headers={"range": "bytes=10-"},
    )
    assert rest.status_code == 206 and rest.content == r.content[10:]
    assert rest.headers["x-dscp-sha256"] == r.headers["x-dscp-sha256"]


async def test_a_stage_resuming_is_served_its_own_checkpoint_not_the_job_s_last_freeze(
    client, tmp_path,
):
    """A job has one resume file, so a freeze for one group (a rollback, a
    rejoin) replaced the one another group's stages were about to fetch, and
    they resumed at 60 on the other's weights from 40 (review, 2026-11-08).
    A stage resuming at `s` within its plan is its own shard at `s - 1`."""
    from daemon.api import orchestrator
    from daemon.models.adapter import Tensor, write

    job_id, spans = await planned_with_store(client, tmp_path)
    node, layers = next(iter(spans.items()))
    own = write([
        Tensor(name=f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight",
               dtype="F32", shape=(2, 4), data=b"\x05" * 32)
        for i in layers for ab in ("A", "B")
    ])
    r = await client.post(f"/api/v1/jobs/{job_id}/adapter",
                          params={"node_id": node, "rank": 8, "alpha": 16, "step": 59}, content=own)
    assert r.status_code == 200
    orchestrator._jobs.store.put_resume(job_id, lora_shard(range(SPLIT_LAYERS)), 40, 0.0)

    r = await client.get(f"/api/v1/jobs/{job_id}/resume",
                         params={"kind": "adapter", "step": 60, "node_id": node})
    assert r.status_code == 200, r.text
    assert r.headers["x-dscp-step"] == "60"
    assert b"\x05" * 32 in r.content


async def test_the_stages_shards_become_one_downloadable_adapter(client, tmp_path):
    job_id, spans = await planned_with_store(client, tmp_path)
    for node, layers in spans.items():
        r = await client.post(
            f"/api/v1/jobs/{job_id}/adapter",
            params={"node_id": node, "rank": 8, "alpha": 16},
            content=lora_shard(layers),
        )
        assert r.status_code == 200

    r = await client.get(f"/api/v1/jobs/{job_id}/adapter")
    assert r.status_code == 200
    assert "adapter_model.safetensors" in r.headers["content-disposition"]

    from daemon.models.adapter import read
    tensors, _ = read(r.content)
    assert {t.layer for t in tensors} == set(range(SPLIT_LAYERS))


async def test_a_checkpoint_from_a_machine_with_no_stage_is_refused_and_not_kept(client, tmp_path):
    """2026-11-03: a group excused while its optimizer checkpoint crossed the
    relay had the 36 MB refused after it landed, and the file stayed, one for
    every excusal: the shard directory grew by the week's own rule."""

    job_id, spans = await planned_with_store(client, tmp_path)
    r = await client.post(
        f"/api/v1/jobs/{job_id}/adapter",
        params={"node_id": "stranger", "step": 9, "kind": "optimizer"},
        content=lora_shard(range(2)),
    )
    assert r.status_code == 409
    assert list(transfer._shard_dir(job_id).glob("optimizer-stranger-*")) == []


async def test_a_checkpoint_whose_group_left_mid_upload_is_not_kept(client, tmp_path, monkeypatch):
    """The group can be excused while the body is still arriving, so the check
    before it is read is not the only one."""
    from daemon.api import orchestrator as api

    job_id, spans = await planned_with_store(client, tmp_path)
    node, layers = next(iter(spans.items()))
    kept = await client.post(
        f"/api/v1/jobs/{job_id}/adapter", params={"node_id": node, "step": 19},
        content=lora_shard(layers),
    )
    assert kept.status_code == 200

    def excused(*a, **kw):
        raise KeyError(f"{node} holds no stage of this job")

    monkeypatch.setattr(api._jobs, "record_adapter", excused)
    gone = await client.post(
        f"/api/v1/jobs/{job_id}/adapter", params={"node_id": node, "step": 39},
        content=lora_shard(layers),
    )
    assert gone.status_code == 409
    names = sorted(p.name for p in transfer._shard_dir(job_id).glob(f"adapter-{node}@*"))
    assert names == [f"adapter-{node}@19.safetensors"], "the recorded one stays, the refused one goes"


async def test_a_partial_adapter_is_refused_rather_than_served(client, tmp_path):
    """The dangerous case. A gap loads as the untouched base for those layers,
    so the file works, produces different output, and says nothing."""
    job_id, spans = await planned_with_store(client, tmp_path)
    node, layers = next(iter(spans.items()))
    await client.post(
        f"/api/v1/jobs/{job_id}/adapter", params={"node_id": node},
        content=lora_shard(layers),
    )
    r = await client.get(f"/api/v1/jobs/{job_id}/adapter")
    assert r.status_code == 409
    assert "waiting on" in r.json()["detail"]


async def test_the_job_says_whether_there_is_anything_to_download(client, tmp_path):
    job_id, spans = await planned_with_store(client, tmp_path)
    body = (await client.get(f"/api/v1/jobs/{job_id}")).json()
    assert body["adapter"]["complete"] is False
    assert sorted(body["adapter"]["missing"]) == sorted(spans)

    for node, layers in spans.items():
        await client.post(
            f"/api/v1/jobs/{job_id}/adapter", params={"node_id": node},
            content=lora_shard(layers),
        )
    body = (await client.get(f"/api/v1/jobs/{job_id}")).json()
    assert body["adapter"]["complete"] is True
    assert body["adapter"]["missing"] == []


async def test_the_config_is_peft_s_so_the_pair_loads_anywhere(client, tmp_path):
    job_id, spans = await planned_with_store(client, tmp_path)
    from daemon.api import orchestrator

    # The rank is the file's and the alpha the job's (input review, 2026-11-09).
    orchestrator._jobs.get(job_id).lora_alpha = 32
    node, layers = next(iter(spans.items()))
    await client.post(
        f"/api/v1/jobs/{job_id}/adapter",
        params={"node_id": node, "rank": 16, "alpha": 32, "targets": "q_proj,v_proj"},
        content=lora_shard(layers, rank=16),
    )
    cfg = (await client.get(f"/api/v1/jobs/{job_id}/adapter/config")).json()
    assert cfg["peft_type"] == "LORA"
    assert (cfg["r"], cfg["lora_alpha"]) == (16, 32)
    assert cfg["base_model_name_or_path"] == SPLIT_NAME


async def test_a_node_that_holds_no_stage_cannot_upload(client, tmp_path):
    job_id, _ = await planned_with_store(client, tmp_path)
    r = await client.post(
        f"/api/v1/jobs/{job_id}/adapter", params={"node_id": "stranger"},
        content=lora_shard(range(0, 2)),
    )
    assert r.status_code == 409


async def test_an_oversized_upload_is_refused(client, tmp_path):
    """These arrive over HTTP from machines the orchestrator does not control."""
    from daemon.models.adapter import MAX_ADAPTER_BYTES

    job_id, spans = await planned_with_store(client, tmp_path)
    node = next(iter(spans))
    r = await client.post(
        f"/api/v1/jobs/{job_id}/adapter", params={"node_id": node},
        content=b"\x00" * (MAX_ADAPTER_BYTES + 1),
    )
    assert r.status_code == 413


async def test_an_orchestrator_with_no_store_refuses_the_upload(client):
    """Better than accepting bytes that vanish and leaving someone waiting for a
    download that will never work."""
    await lab_pool(client)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
    })).json()
    node = job["plan"]["assignments"][0]["stages"][0]["node_id"]
    r = await client.post(
        f"/api/v1/jobs/{job['job_id']}/adapter", params={"node_id": node},
        content=lora_shard(range(0, 2)),
    )
    assert r.status_code == 503


@pytest.mark.anyio
async def test_a_job_can_be_cancelled_over_the_api(client):
    """DELETE is idempotent, reports what it changed, and settles."""
    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]

    r = await client.delete(f"/api/v1/jobs/{job_id}", params={"reason": "wrong dataset"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["cancelled"] is True
    assert body["state"] == "cancelled"

    # The state is what a worker sees, and it is how the stop reaches a stage
    # that is training: nothing is pushed to it.
    r = await client.get(f"/api/v1/jobs/{job_id}")
    assert r.json()["state"] == "cancelled"
    assert "wrong dataset" in r.json()["reason"]

    # Again, because a dashboard cannot know whether the first press landed.
    r = await client.delete(f"/api/v1/jobs/{job_id}")
    assert r.status_code == 200
    assert r.json()["cancelled"] is False


@pytest.mark.anyio
async def test_cancelling_a_job_that_does_not_exist_is_a_404(client):
    r = await client.delete("/api/v1/jobs/nosuchjob")
    assert r.status_code == 404


@pytest.mark.anyio
async def test_a_cancelled_job_is_not_offered_to_a_worker(client):
    """Terminal states are what stop a job being relaunched on the next poll."""
    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })
    job_id = r.json()["job_id"]
    assigned = [s["node_id"] for s in r.json()["progress"]["stages"]]

    await client.delete(f"/api/v1/jobs/{job_id}")

    r = await client.get(f"/api/v1/workers/{assigned[0]}/assignment")
    assert r.json()["assigned"] is False


# ───────────────────────── health and metrics ─────────────────────────


@pytest.mark.anyio
async def test_health_is_ok_with_nothing_wrong(client):
    r = await client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    # Not started is not a fault: the suite and `POST /dispatcher/tick` both
    # drive the loop by hand, and calling that unhealthy would be a design
    # decision reported as an outage.
    assert body["checks"]["dispatcher"]["running"] is False
    assert body["checks"]["dispatcher"]["ok"] is True
    assert body["checks"]["store"]["ok"] is True


@pytest.mark.anyio
async def test_health_reports_503_when_the_dispatcher_is_wedged(client):
    """The failure worth alerting on, and the one that used to answer 200.

    Nothing gets planned, nothing gets recovered, and every job sits at
    `planned` looking like it is about to start.
    """
    import time

    from daemon.api.orchestrator import get_dispatcher

    d = get_dispatcher()
    d.interval_s = 3600.0     # so the thread parks instead of ticking
    d.start()
    try:
        assert (await client.get("/api/v1/health")).status_code == 200
        # Three intervals with no pass completed. Set rather than waited for:
        # the point is the verdict, not the clock.
        d.started_at = time.monotonic() - 4 * d.interval_s

        r = await client.get("/api/v1/health")
        assert r.status_code == 503
        body = r.json()
        assert body["status"] == "degraded"
        assert body["checks"]["dispatcher"]["ok"] is False
        assert "over three intervals" in body["checks"]["dispatcher"]["detail"]
    finally:
        d.stop()


@pytest.mark.anyio
async def test_health_reports_503_when_the_store_has_gone_away(tmp_path):
    """Holding a handle open is not evidence the file is still there."""
    from daemon.api.orchestrator import reset_state
    from daemon.coordinator import create_app

    reset_state(str(tmp_path / "orchestrator.db"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        assert (await c.get("/api/v1/health")).json()["status"] == "ok"

        from daemon.api.orchestrator import _store

        assert _store is not None
        _store.close()

        r = await c.get("/api/v1/health")
        assert r.status_code == 503
        assert r.json()["checks"]["store"]["ok"] is False


@pytest.mark.anyio
async def test_metrics_counts_jobs_workers_and_credits(client):
    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    await enrol(client, "laptop0", tier=2, vram=6.0)

    r = await client.get("/api/v1/metrics")
    m = r.json()
    assert m["workers"] == {
        "registered": 5, "dispatchable": 5, "tier1": 4, "tier2": 1,
        "by_health": {
            "healthy": 5, "suspect": 0, "draining": 0,
            "yielded": 0, "unknown": 0,
        },
    }
    assert m["queue_depth"] == 0
    assert m["credits"]["entries"] == 0

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })
    job_id = r.json()["job_id"]

    m = (await client.get("/api/v1/metrics")).json()
    assert m["jobs"]["planned"] == 1
    # A planned job is still waiting on the pool, not running on it.
    assert m["queue_depth"] == 1
    assert m["dispatcher"]["wedged"] is False

    await client.delete(f"/api/v1/jobs/{job_id}")
    m = (await client.get("/api/v1/metrics")).json()
    assert m["jobs"]["cancelled"] == 1 and m["queue_depth"] == 0


@pytest.mark.anyio
async def test_a_label_that_needs_escaping_does_not_break_the_scrape(client, monkeypatch):
    """Label values went out as they were, so one quote or newline in a node's
    name made the whole exposition unparseable to the scraper (D21)."""
    from daemon.api import orchestrator

    monkeypatch.setattr(orchestrator._jobs, "balances",
                        lambda: [{"node_id": 'lab"0\\x\nfake 1', "balance": 2.0}])
    text = (await client.get("/api/v1/metrics/prometheus")).text
    assert 'dscp_credits_node{node_id="lab\\"0\\\\x\\nfake 1"} 2.0' in text, text
    assert "\nfake 1" not in text


@pytest.mark.anyio
async def test_metrics_prometheus_exposes_the_same_numbers(client):
    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })

    r = await client.get("/api/v1/metrics/prometheus")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert 'dscp_jobs{state="planned"} 1' in text
    assert "dscp_queue_depth 1" in text
    assert "dscp_workers_dispatchable 4" in text
    assert 'dscp_workers_health{health="healthy"} 4' in text
    assert "dscp_dispatcher_wedged 0" in text
    # One HELP per metric name however many label sets it has, or a scrape
    # rejects the whole payload.
    assert text.count("# HELP dscp_jobs ") == 1


# ───────────────────── concurrency, and what it costs ─────────────────────


# The property is the same at any cap, and the real one (4 GB) made both tests
# below write 4 GB of temp file first: they failed with ENOSPC on a laptop
# whose root had 3.9 GB free, which is a test of the laptop.
SMALL_CAP = 8 << 20


async def test_an_oversized_upload_is_refused_without_being_buffered(client, tmp_path,
                                                                     monkeypatch):
    """`await request.body()` read the whole thing and *then* measured it, and
    uvicorn caps nothing, so a 4 GB POST was 4 GB of memory before the 413."""
    monkeypatch.setattr("daemon.api.artefact.MAX_ADAPTER_BYTES", SMALL_CAP)
    MAX_ADAPTER_BYTES = SMALL_CAP

    job_id, spans = await planned_with_store(client, tmp_path)
    node = next(iter(spans))
    sent = 0

    async def body():
        """Far more than the limit, counted as it goes."""
        nonlocal sent
        chunk = b"\x00" * (1 << 20)
        for _ in range(MAX_ADAPTER_BYTES // len(chunk) * 4):
            sent += len(chunk)
            yield chunk

    r = await client.post(
        f"/api/v1/jobs/{job_id}/adapter", params={"node_id": node},
        content=body(), headers={"transfer-encoding": "chunked"},
    )
    assert r.status_code == 413
    # The point: it stopped reading rather than accepting all of it first.
    assert sent <= MAX_ADAPTER_BYTES + (1 << 20), f"buffered {sent} bytes before refusing"


async def test_a_lying_content_length_does_not_get_past_the_cap(client, tmp_path,
                                                                 monkeypatch):
    """The header is the client's claim about the client's own body."""
    monkeypatch.setattr("daemon.api.artefact.MAX_ADAPTER_BYTES", SMALL_CAP)
    MAX_ADAPTER_BYTES = SMALL_CAP

    job_id, spans = await planned_with_store(client, tmp_path)
    node = next(iter(spans))

    async def body():
        chunk = b"\x00" * (1 << 20)
        for _ in range(MAX_ADAPTER_BYTES // len(chunk) + 2):
            yield chunk

    r = await client.post(
        f"/api/v1/jobs/{job_id}/adapter", params={"node_id": node},
        content=body(), headers={"transfer-encoding": "chunked", "content-length": "10"},
    )
    assert r.status_code == 413


@pytest.mark.anyio
async def test_the_dispatcher_and_the_api_do_not_race_on_the_same_job(client):
    """FastAPI runs every `def` route in a threadpool and the dispatcher has a
    thread of its own. Both mutate the same `JobProgress`.

    Before the lock, `_register_stages` replaced `job.progress` wholesale while
    a concurrent `record_progress` folded events into the object it had just
    replaced - and `_job_json` iterated the dict while it was being replaced,
    which raises inside a request handler, on a read.
    """
    import threading

    from daemon.api.orchestrator import get_dispatcher, get_queue

    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })
    job_id = r.json()["job_id"]
    node = r.json()["progress"]["stages"][0]["node_id"]

    queue, dispatcher = get_queue(), get_dispatcher()
    job = queue.get(job_id)
    failures: list[BaseException] = []
    stop = threading.Event()

    def replan():
        while not stop.is_set():
            try:
                queue._register_stages(job)     # noqa: SLF001 - the racing writer
                dispatcher.tick()
            except BaseException as exc:        # noqa: BLE001
                failures.append(exc)
                return

    def report_and_render():
        while not stop.is_set():
            try:
                # Re-placed and not yet handed its stage again, it is told it
                # holds none, as its old trainer should be (D102).
                with contextlib.suppress(KeyError):
                    queue.record_progress(job, node, [{"event": "step", "step": 1, "loss": 1.9}])
                queue.all()
                json.dumps([s.as_json() for s in job.progress.stages.values()])
            except BaseException as exc:        # noqa: BLE001
                failures.append(exc)
                return

    threads = [threading.Thread(target=replan), threading.Thread(target=report_and_render)]
    for t in threads:
        t.start()
    time.sleep(1.5)
    stop.set()
    for t in threads:
        t.join(timeout=5)

    assert not failures, f"{type(failures[0]).__name__}: {failures[0]}"


def test_every_public_method_of_the_shared_state_takes_the_lock():
    """The failure mode of the decorator is forgetting it on a new method, and
    nothing else would notice until a hundred devices did."""
    import inspect

    from daemon.node.workers import WorkerRegistry
    from daemon.scheduler.jobs import JobQueue

    unguarded: list[str] = []
    for cls in (WorkerRegistry, JobQueue):
        for name, fn in inspect.getmembers(cls, inspect.isfunction):
            if name.startswith("__") or isinstance(
                inspect.getattr_static(cls, name), staticmethod
            ):
                continue
            # `guarded` uses functools.wraps, so the wrapper carries the
            # original as `__wrapped__` and an unguarded method does not.
            if not hasattr(fn, "__wrapped__"):
                unguarded.append(f"{cls.__name__}.{name}")
    assert not unguarded, f"not holding the orchestrator lock: {unguarded}"


@pytest.mark.anyio
async def test_a_job_reaching_a_terminal_state_twice_is_paid_once(client):
    """`job.settled` was checked and set without atomicity, and a restart plus a
    late report is exactly how a job reaches a terminal state twice."""
    import threading

    from daemon.api.orchestrator import get_queue

    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })
    job_id = r.json()["job_id"]
    queue = get_queue()
    job = queue.get(job_id)
    for stage in r.json()["progress"]["stages"]:
        queue.record_progress(job, stage["node_id"], [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 12, "loss": 1.9},
        ])

    start = threading.Barrier(8)

    def settle():
        start.wait()
        queue.settle(job)

    threads = [threading.Thread(target=settle) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    entries = queue.credit_entries(job_id)
    assert len(entries) == len(job.progress.stages), [e.as_json() for e in entries]
    assert len({e.entry_id for e in entries}) == len(entries)


# ───────────────────── D12: who may hold a private job ─────────────────────


@pytest.mark.anyio
async def test_a_private_dataset_is_never_planned_onto_a_volunteer(client):
    """D12 as amended 2026-08-30. Labels travel forward with the activation, so
    every stage after the first sees the submitter's text - pinning the first k
    layers does not cover that, and `tier1_only` is what does."""
    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    for i in range(4):
        await enrol(client, f"laptop{i}", tier=2, vram=8.0)

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "dataset_privacy": "private",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dataset_privacy"] == "private"
    # Implied, not requested separately: a private dataset cannot be public-pool.
    assert body["tier1_only"] is True

    holders = [s["node_id"] for s in body["progress"]["stages"]]
    assert holders, "no stage was assigned"
    assert all(h.startswith("lab") for h in holders), holders


@pytest.mark.anyio
async def test_a_public_job_keeps_the_whole_pool(client):
    """The other half of D16's promise: excluding Tier 2 is the exception, so a
    public job must not quietly inherit the restriction."""
    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    for i in range(4):
        await enrol(client, f"laptop{i}", tier=2, vram=8.0)

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })
    body = r.json()
    assert body["dataset_privacy"] == "public" and body["tier1_only"] is False
    # No volunteer was excluded, which is the observable difference. Which
    # machines the solver then picks is D6's business and tested there.
    assert not [w for w in body["warnings"] if "excluded" in w], body["warnings"]


@pytest.mark.anyio
async def test_a_private_job_is_refused_rather_than_downgraded(client):
    """The failure this exists to prevent is a job that asked for privacy and
    got planned onto student laptops anyway. Refusing is the correct answer."""
    for i in range(6):
        await enrol(client, f"laptop{i}", tier=2, vram=8.0)
    await enrol(client, "lab0", tier=1, vram=8.0)

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "dataset_privacy": "private",
    })
    assert r.status_code == 409, r.text
    assert "Tier 1" in json.dumps(r.json())


@pytest.mark.anyio
async def test_an_operator_can_keep_a_public_job_on_the_lab_machines(client):
    """Available to a public job too: a reason to stay on the lab machines need
    not be about the data."""
    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    for i in range(4):
        await enrol(client, f"laptop{i}", tier=2, vram=8.0)

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "tier1_only": True,
    })
    body = r.json()
    assert body["dataset_privacy"] == "public" and body["tier1_only"] is True
    assert all(s["node_id"].startswith("lab") for s in body["progress"]["stages"])
    assert any("excluded, planned on" in w for w in body["warnings"]), body["warnings"]


@pytest.mark.anyio
async def test_an_unknown_privacy_level_is_refused_not_guessed(client):
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG),
        "dataset_privacy": "sort-of-private",
    })
    assert r.status_code == 422


@pytest.mark.anyio
async def test_privacy_survives_a_restart(client, tmp_path):
    """The store has to remember it: a job re-planned after a restart onto a
    pool that now has volunteers would otherwise quietly become public."""
    from daemon.api.orchestrator import get_queue, reset_state

    db = str(tmp_path / "orchestrator.db")
    reset_state(db)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=__import__(
            "daemon.api.server", fromlist=["create_app"]).create_app()),
        base_url="http://test",
    ) as c:
        for i in range(4):
            await enrol(c, f"lab{i}", tier=1)
        r = await c.post("/api/v1/jobs", json={
            "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
            "dtype": "bfloat16", "dataset_privacy": "private",
        })
        job_id = r.json()["job_id"]

    reset_state(db)
    restored = get_queue().get(job_id)
    assert restored is not None
    assert restored.dataset_privacy == "private" and restored.tier1_only is True


# ───────────────────────── datasets (#19) ─────────────────────────


@pytest.mark.anyio
async def test_a_corpus_is_uploaded_and_named_by_its_content(client, tmp_path):
    """The id is the content hash, so the same corpus twice is stored once and a
    job's `file:<id>` cannot come to mean different bytes."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orchestrator.db"))
    body = b'{"text": "one"}\n{"text": "two"}\n'

    r = await client.post("/api/v1/datasets", content=body)
    assert r.status_code == 200, r.text
    first = r.json()
    assert first["bytes"] == len(body)
    assert first["source"] == f"file:{first['dataset_id']}"

    again = (await client.post("/api/v1/datasets", content=body)).json()
    assert again["dataset_id"] == first["dataset_id"]

    listed = (await client.get("/api/v1/datasets")).json()
    assert listed["count"] == 1

    got = await client.get(f"/api/v1/datasets/{first['dataset_id']}")
    assert got.content == body
    # With its digest, and by range: a worker checks the whole and continues a
    # transfer that was cut, as it does for a built corpus.
    assert got.headers["x-dscp-sha256"] == hashlib.sha256(body).hexdigest()
    rest = await client.get(
        f"/api/v1/datasets/{first['dataset_id']}", headers={"range": "bytes=10-"}
    )
    assert rest.status_code == 206 and rest.content == body[10:]
    assert rest.headers["x-dscp-sha256"] == got.headers["x-dscp-sha256"]
    # The digest kept beside it is not a dataset.
    assert (await client.get("/api/v1/datasets")).json()["count"] == 1


@pytest.mark.anyio
async def test_an_oversized_corpus_stops_being_read_rather_than_filling_a_disk(
    client, tmp_path, monkeypatch
):
    from daemon.api.orchestrator import reset_state

    # The cap, not its size, is what is under test. At the real 2 GiB this
    # wrote 2 GiB to the test's disk on every run, and failed with ENOSPC on a
    # machine with less than that free (2026-10-08).
    MAX_DATASET_BYTES = 64 << 20
    monkeypatch.setattr(datasets, "MAX_DATASET_BYTES", MAX_DATASET_BYTES)
    reset_state(str(tmp_path / "orchestrator.db"))
    sent = 0

    async def body():
        nonlocal sent
        chunk = b"x" * (4 << 20)
        for _ in range(MAX_DATASET_BYTES // len(chunk) + 4):
            sent += len(chunk)
            yield chunk

    r = await client.post(
        "/api/v1/datasets", content=body(), headers={"transfer-encoding": "chunked"}
    )
    assert r.status_code == 413
    assert sent <= MAX_DATASET_BYTES + (4 << 20), f"buffered {sent} before refusing"


@pytest.mark.anyio
async def test_a_dataset_id_cannot_walk_out_of_the_directory(client):
    r = await client.get("/api/v1/datasets/..%2F..%2Fetc%2Fpasswd")
    assert r.status_code == 404


CORPUS = "0123456789abcdef0123456789abcdef.bin"


@pytest.mark.anyio
async def test_the_first_machine_to_ask_for_a_corpus_builds_it_and_the_rest_wait(
    client, tmp_path
):
    """One builder per corpus. Two machines told to build is every machine
    downloading and tokenising the same dataset, which is what this replaces."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orchestrator.db"))
    url = f"/api/v1/corpora/{CORPUS}"

    first = await client.get(url, params={"node_id": "lab0"})
    assert first.status_code == 202 and first.json()["state"] == "build"
    second = await client.get(url, params={"node_id": "laptop1"})
    assert second.status_code == 202
    assert second.json() == {"state": "wait", "builder": "lab0"}
    # A supervisor that restarted is not told to wait for itself.
    assert (await client.get(url, params={"node_id": "lab0"})).json()["state"] == "build"

    body = bytes(range(256)) * 64
    put = await client.put(url, params={"node_id": "lab0"}, content=body)
    assert put.status_code == 200 and put.json() == {"stored": True, "bytes": len(body)}

    got = await client.get(url, params={"node_id": "laptop1"})
    assert got.status_code == 200 and got.content == body
    assert got.headers["x-dscp-sha256"] == hashlib.sha256(body).hexdigest()

    # The first one stored stays: the name already fixed the bytes.
    again = await client.put(url, params={"node_id": "laptop1"}, content=b"other")
    assert again.json()["stored"] is False
    assert (await client.get(url, params={"node_id": "lab0"})).content == body
    # And the listing of uploaded datasets is not a listing of built corpora.
    assert (await client.get("/api/v1/datasets")).json()["count"] == 0


@pytest.mark.anyio
async def test_a_builder_that_fails_hands_the_build_to_the_next_machine(client, tmp_path):
    """A trainer that died building used to hold its claim for half an hour,
    and every other machine in the job waited that long for nothing."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orchestrator.db"))
    url = f"/api/v1/corpora/{CORPUS}"
    assert (await client.get(url, params={"node_id": "lab0"})).json()["state"] == "build"
    assert (await client.get(url, params={"node_id": "laptop1"})).json()["state"] == "wait"

    # Only the holder's own claim.
    other = await client.delete(url, params={"node_id": "laptop1"})
    assert other.status_code == 200 and other.json() == {"released": False}
    assert (await client.get(url, params={"node_id": "laptop1"})).json()["state"] == "wait"

    assert (await client.delete(url, params={"node_id": "lab0"})).json() == {"released": True}
    assert (await client.delete(url, params={"node_id": "lab0"})).json() == {"released": False}
    took = await client.get(url, params={"node_id": "laptop1"})
    assert took.json() == {"state": "build", "builder": "laptop1"}
    assert (await client.delete("/api/v1/corpora/not-a-corpus")).status_code == 404


@pytest.mark.anyio
async def test_the_coordinator_keeps_its_corpora_under_a_cap(client, tmp_path, monkeypatch):
    """Every job leaves a corpus here and nothing else removes one. The oldest
    goes; the machine that asks for it next is told to build, as it would have
    been before anyone had built it."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orchestrator.db"))
    monkeypatch.setenv("DSCP_MAX_DATASETS_GB", "0.000003")  # 3000 bytes
    names = [f"{i:032x}.bin" for i in range(3)]
    for i, name in enumerate(names[:2]):
        put = await client.put(
            f"/api/v1/corpora/{name}", params={"node_id": "lab0"}, content=bytes([i]) * 1400
        )
        assert put.json()["stored"] is True
    directory = tmp_path / "datasets" / "corpora"
    os.utime(directory / names[0], (1_000, 1_000))
    os.utime(directory / names[1], (2_000, 2_000))
    # Fetching the older one is using it, so the other is now the oldest.
    assert (await client.get(f"/api/v1/corpora/{names[0]}", params={"node_id": "lab0"})).status_code == 200

    await client.put(f"/api/v1/corpora/{names[2]}", params={"node_id": "lab0"}, content=b"\x02" * 1400)
    assert sorted(f.name for f in directory.glob("*.bin")) == [names[0], names[2]]
    assert not (directory / names[1]).with_suffix(".sha256").exists()
    gone = await client.get(f"/api/v1/corpora/{names[1]}", params={"node_id": "laptop1"})
    assert gone.status_code == 202 and gone.json()["state"] == "build"


@pytest.mark.anyio
async def test_the_rest_of_a_corpus_can_be_asked_for_by_range(client, tmp_path):
    """A transfer cut on Wi-Fi continues from where it stopped. The digest in
    the reply is still the whole file's: that is what the receiver checks."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orchestrator.db"))
    url = f"/api/v1/corpora/{CORPUS}"
    body = bytes(range(256)) * 64
    await client.put(url, params={"node_id": "lab0"}, content=body)

    rest = await client.get(url, params={"node_id": "laptop1"},
                            headers={"range": "bytes=10000-"})
    assert rest.status_code == 206 and rest.content == body[10000:]
    assert rest.headers["x-dscp-sha256"] == hashlib.sha256(body).hexdigest()
    # A part longer than the file came from something else.
    past = await client.get(url, params={"node_id": "laptop1"},
                            headers={"range": f"bytes={len(body) + 5}-"})
    assert past.status_code == 416


@pytest.mark.anyio
async def test_a_builder_that_went_away_is_replaced(client, tmp_path, monkeypatch):
    """The claim is all that says somebody is building. Held for ever, a
    builder whose trainer died would leave every other machine waiting."""
    import daemon.api.corpus as corpus
    import daemon.api.orchestrator as orch

    orch.reset_state(str(tmp_path / "orchestrator.db"))
    url = f"/api/v1/corpora/{CORPUS}"
    assert (await client.get(url, params={"node_id": "lab0"})).json()["state"] == "build"
    assert (await client.get(url, params={"node_id": "laptop1"})).json()["state"] == "wait"

    monkeypatch.setattr(corpus, "CORPUS_CLAIM_S", -1.0)
    taken = (await client.get(url, params={"node_id": "laptop1"})).json()
    assert taken == {"state": "build", "builder": "laptop1"}


@pytest.mark.anyio
async def test_asking_whether_a_corpus_is_here_claims_nothing(client, tmp_path):
    """A machine that already holds the corpus asks before sending it. That
    question must not make it the builder of something it is not building."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orchestrator.db"))
    url = f"/api/v1/corpora/{CORPUS}"
    probe = await client.get(url, params={"node_id": "lab0", "probe": "true"})
    assert probe.status_code == 202 and probe.json() == {"state": "absent"}
    assert (await client.get(url, params={"node_id": "laptop1"})).json()["state"] == "build"

    await client.put(url, params={"node_id": "laptop1"}, content=b"ids")
    probe = await client.get(url, params={"node_id": "lab0", "probe": "true"})
    assert probe.status_code == 200 and probe.json() == {"state": "ready"}


@pytest.mark.anyio
@pytest.mark.parametrize("name", [
    "..%2F..%2Forchestrator.db", "orchestrator.db", "0123.bin",
    "0123456789ABCDEF0123456789ABCDEF.bin", "0123456789abcdef0123456789abcdef.sha256",
])
async def test_a_corpus_name_is_a_cache_key_or_it_is_nothing(client, tmp_path, name):
    """The name is used as a file name, so only what `cache_key` produces is one."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orchestrator.db"))
    assert (await client.get(f"/api/v1/corpora/{name}")).status_code == 404
    assert (await client.put(f"/api/v1/corpora/{name}", content=b"x")).status_code == 404
    assert not (tmp_path / "datasets").exists()


@pytest.mark.anyio
async def test_a_job_carries_its_dataset_to_the_worker(client):
    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
        "dataset": {"source": "hf:tatsu-lab/alpaca", "format": "instruction",
                    "holdout": 0.1},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dataset"]["source"] == "hf:tatsu-lab/alpaca"
    assert body["dataset"]["format"] == "instruction"

    node = body["progress"]["stages"][0]["node_id"]
    a = (await client.get(f"/api/v1/workers/{node}/assignment")).json()
    assert a["dataset"]["source"] == "hf:tatsu-lab/alpaca"
    # The stage shards by group, so it has to know how many there are.
    assert a["groups"] >= 1


@pytest.mark.anyio
async def test_an_unreadable_dataset_spec_is_refused_at_submission(client):
    """Rather than discovered by three machines that have already loaded a
    model. A bare path would also name a file on the worker's own disk."""
    await lab_pool(client)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG),
        "dataset": {"source": "/etc/passwd"},
    })
    assert r.status_code == 422
    assert "hf:" in json.dumps(r.json())

    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG),
        "dataset": {"source": "file:x.jsonl", "format": "chat"},
    })
    assert r.status_code == 422


@pytest.mark.anyio
async def test_a_job_with_no_dataset_still_runs_the_smoke_corpus(client):
    """Which is what proves the pipeline before anything is uploaded."""
    for i in range(4):
        await enrol(client, f"lab{i}", tier=1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })
    assert r.json()["dataset"] is None
    node = r.json()["progress"]["stages"][0]["node_id"]
    a = (await client.get(f"/api/v1/workers/{node}/assignment")).json()
    assert a["dataset"] is None


async def test_a_submitter_past_the_overdraft_floor_gets_402_not_409(client):
    """D22. Two refusals with different remedies must not share a status code.

    409 says the pool could not run this job; 402 says it could and the
    submitter cannot pay for it. One is answered by waiting for machines, the
    other by earning or being granted credit, and a client that cannot tell them
    apart will retry the one that will never succeed.

    The prefix that decides it is a constant both sides import, because a status
    code keyed off a prose string only one of them owns is exactly the drift
    that put a 90 s connection pool against a 5 s keep-alive.
    """
    from daemon.api.orchestrator import reset_state

    # A floor of zero: any priced job is past it, and nothing else about the
    # pool changes.
    reset_state(max_overdraft=0.0)
    ids = [f"of{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)

    body = {
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "seq_len": 512, "dtype": "bfloat16", "submitter_id": "broke",
    }
    r = await client.post("/api/v1/jobs", json=body)
    assert r.status_code == 402, r.text
    job = r.json()["detail"]["job"]
    assert "insufficient credit" in job["reason"]

    # And the same pool takes the same job from a submitter it is not charging.
    anon = dict(body)
    anon.pop("submitter_id")
    assert (await client.post("/api/v1/jobs", json=anon)).status_code == 200


async def test_the_list_of_jobs_carries_a_sketch_and_a_job_carries_the_detail(client):
    """Every viewer reads the list whole, and every job's state change asks for
    it again: with each job's full curves and up to 256 answers of 32,000
    characters in it, one page cost megabytes a refresh (D12). The list says
    what a row draws; the curve and the answers are on the job."""
    from daemon.api import orchestrator

    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1, vram=8.0)
    await mesh(client, ids)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16", "steps": 400,
    })).json()
    job_id = job["job_id"]
    last = next(s for g in job["plan"]["assignments"] for s in g["stages"] if s["holds_head"])
    for first in range(0, 300, 100):
        r = await client.post(f"/api/v1/jobs/{job_id}/progress", json={
            "node_id": last["node_id"],
            "events": [{"event": "step", "step": i, "loss": 5.0 - i / 100}
                       for i in range(first, first + 100)],
        })
        assert r.status_code == 200, r.text
    r = await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": last["node_id"],
        "events": [{"event": "generated", "index": 0, "prompt": "p", "text": "x" * 30_000}],
    })
    assert r.status_code == 200, r.text

    whole = (await client.get(f"/api/v1/jobs/{job_id}")).json()
    [curve] = whole["progress"]["losses"].values()
    assert len(curve["points"]) == 300 and len(whole["progress"]["outputs"]) == 1

    listed = (await client.get("/api/v1/jobs")).json()["jobs"][0]
    assert listed["listed"] is True and "listed" not in whole
    assert "outputs" not in listed["progress"]
    [sketch] = listed["progress"]["losses"].values()
    assert 0 < len(sketch["points"]) <= orchestrator.LIST_CURVE_POINTS
    assert sketch["points"][0] == curve["points"][0]
    assert sketch["points"][-1] == curve["points"][-1], "a row shows the latest loss"
    assert len(json.dumps(listed)) < len(json.dumps(whole)) / 4


async def test_a_link_or_port_to_a_machine_that_is_not_here_is_refused(client):
    """Any enrolled worker could report a link or a port to any name, at its
    request rate, and nothing ever took one away: about 100 entries a second
    into the registry and the store (D15)."""
    from daemon.api import orchestrator

    await enrol(client, "lab0", 1)
    await enrol(client, "lab1", 1)
    r = await client.post("/api/v1/workers/link", json={
        "src": "lab0", "dst": "nobody-" + "x" * 50, "mb_s": 50.0})
    assert r.status_code == 404, r.text
    r = await client.post("/api/v1/workers/port", json={
        "src": "lab0", "dst": "nobody", "port": 47600, "ok": True})
    assert r.status_code == 404, r.text
    assert not any("nobody" in pair[1] for pair in orchestrator._registry.links())
    assert ("lab0", "nobody") not in orchestrator._registry.ports()
    ok = await client.post("/api/v1/workers/link", json={"src": "lab0", "dst": "lab1", "mb_s": 50.0})
    assert ok.status_code == 200, ok.text


async def test_a_job_waits_for_its_boundaries_to_be_measured_then_is_placed(client):
    """S11, through the routes a worker and an operator use. Machines that have
    just joined have probed nobody; a job submitted then waits while they
    measure the links it would cross, and the dispatcher places it once
    they have."""
    ids = [f"lab{i}" for i in range(4)]
    for i, node in enumerate(ids):
        await client.post("/api/v1/workers/register", json={
            "node_id": node, "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
            "tflops": 12.7, "host": f"192.168.10.{10 + i}", "port": 47600,
            "compute_capability": "sm_86",
        })
    # A worker's probe round starts by asking whom to probe.
    assert (await client.get("/api/v1/workers/lab0/probe-targets")).status_code == 200
    # The dry run says what the submission is about to do.
    preview = (await client.post("/api/v1/jobs/plan", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })).json()
    assert preview["waits"] is True and preview["problem"]["code"] == "job-measures-links", preview
    job = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME, "config": config(SPLIT_SLUG), "seq_len": SPLIT_SEQ,
        "dtype": "bfloat16",
    })).json()
    assert job["state"] == "admitted", job
    assert job["problem"]["code"] == "job-measures-links"
    assert (await client.get("/api/v1/workers/lab0/assignment")).json()["assigned"] is False
    await mesh(client, ids)
    await client.post("/api/v1/dispatcher/tick")
    after = (await client.get(f"/api/v1/jobs/{job['job_id']}")).json()
    assert after["state"] in ("planned", "running"), after
    assert after.get("problem") in ({}, None)


async def test_a_checkpoint_sent_to_a_cancelled_job_is_refused(client, tmp_path):
    """A cancelled job keeps nothing (D119); a stage's checkpoint on its way
    out landed anyway, 614 MB of it, for the sweep (linger repeat, 2026-12-08)."""
    job_id, spans = await planned_with_store(client, tmp_path)
    node = next(iter(spans))
    assert (await client.delete(f"/api/v1/jobs/{job_id}")).status_code == 200
    r = await client.post(
        f"/api/v1/jobs/{job_id}/adapter?node_id={node}&step=5&kind=optimizer", content=b"x" * 64)
    assert r.status_code == 409
    assert "cancelled" in r.json()["detail"]
    assert not (tmp_path / "shards" / job_id).exists()
