"""The outer-sync barrier, over the real HTTP surface (#31).

`tests/unit/test_diloco.py` covers the arithmetic. This covers the part that
only exists once several machines are involved: who has to arrive before a step
closes, what a stage is told while it waits, and what happens when a group never
comes.

The barrier is the whole risk here. Too strict and one wedged laptop stops a job
forever, which is the thing D13 exists to avoid doing on a quiet worker. Too
loose and a step closes over one group, which advances the counter and lets
every stage carry on with its own diverged weights believing it synced - the
failure that is indistinguishable from working.
"""

from __future__ import annotations

import json
from array import array
from pathlib import Path

import httpx
import pytest

from daemon.models.adapter import Tensor, write
from daemon.models.diloco import from_floats, to_floats

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"

# Big enough that the planner splits it, and real config bytes rather than a
# hand-written one - a missing `head_dim` silently understates the model.
SPLIT_SLUG = "qwen3-8b"
SPLIT_NAME = "Qwen3-8B"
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
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


async def enrol(client, node_id: str, tier: int, vram: float = 8.0):
    return await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": tier, "vram_free_gb": vram,
        "vram_total_gb": vram, "tflops": 12.7, "gpu_name": "RTX 3060",
    })


def key(layer: int, ab: str = "A") -> str:
    return f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_{ab}.weight"


def weights(layers, value: float) -> bytes:
    """One stage's adapter over `layers`, every parameter at `value`."""
    return write([
        Tensor(name=key(i, ab), dtype="F32", shape=(1, 2),
               data=from_floats(array("f", [value, value]), "F32"))
        for i in layers
        for ab in ("A", "B")
    ])


async def planned_job(client, tmp_path, nodes: int = 8, extra: dict | None = None):
    """A job the planner gives more than one data-parallel group.

    Enough Tier 1 machines that D16 can anchor a second group: `admit` limits
    groups to the number of lab machines, because a group anchored only by
    volunteers is a group that goes home at five.

    On an orchestrator with a store, because there is nowhere to keep global
    weights without one - and `sync_status` correctly reports `enabled: false`
    on an orchestrator that could not persist them.
    """
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orch.db"))
    for i in range(nodes):
        await enrol(client, f"lab{i}", tier=1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME,
        "config": json.loads((CONFIGS / f"{SPLIT_SLUG}.json").read_text()),
        "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
        # These shards are plain floats and are read back as floats; D34's
        # codec has its own tests.
        "sync_codec": "none",
        **(extra or {}),
    })
    return r.json()


def stages_by_group(job) -> dict[int, list[dict]]:
    """Node ids and layer spans, by group, from the plan.

    From the plan rather than from `progress.stages`, because the spans are the
    point: groups split the model in different places whenever their machines
    differ, and a test that assumed otherwise would pass here and mean nothing.
    """
    return {
        g["group"]: [(s["node_id"], range(s["layers"][0], s["layers"][1]))
                     for s in g["stages"]]
        for g in job["plan"]["assignments"]
    }


async def upload(client, job_id, node_id, step, value, layers):
    return await client.post(
        f"/api/v1/jobs/{job_id}/sync/{step}", params={"node_id": node_id},
        content=weights(layers, value),
    )


# ───────────────────────── when sync is on at all ─────────────────────────


async def test_a_multi_group_job_turns_sync_on_by_itself(client, tmp_path):
    """The submitter does not know how many groups they will get - that is the
    planner's answer - so asking them to set an interval would mean the common
    case is set wrong."""
    job = await planned_job(client, tmp_path)
    assert job["plan"]["groups"] >= 2, "this pool should plan two groups"
    assert job["sync"]["enabled"] is True
    assert job["sync"]["every"] > 0
    assert job["sync"]["outer_step"] == 0


async def test_a_single_group_pretrain_does_not_sync(client, tmp_path):
    """A barrier over one group costs an upload and a fetch to arrive at the
    weights it already has, and for a pre-train that is a whole model."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orch.db"))
    # One machine, so there is only one group to be had. Two would give two
    # groups of one stage, which is the case this test is not about.
    await enrol(client, "lab0", tier=1)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M",
        # Cut down, so the orchestrator's disk check (room for about six
        # copies of a pre-train) asks for megabytes, not the test machine's GB.
        "config": {**json.loads((CONFIGS / "smollm2-135m.json").read_text()),
                   "num_hidden_layers": 2, "vocab_size": 1024},
        "seq_len": 256, "dtype": "bfloat16", "mode": "pretrain", "init": "random",
    })).json()
    assert job.get("plan"), job
    assert job["plan"]["groups"] == 1
    assert job["sync"]["enabled"] is False

    node, layers = stages_by_group(job)[0][0]
    r = await upload(client, job["job_id"], node, 0, 1.0, layers)
    assert r.status_code == 409
    assert "one data-parallel group" in r.text


async def test_an_orchestrator_with_no_store_reports_sync_off(client):
    """There is nowhere to keep global weights without one, and reporting sync
    as on would promise an average that cannot happen."""
    for i in range(8):
        await enrol(client, f"lab{i}", tier=1)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME,
        "config": json.loads((CONFIGS / f"{SPLIT_SLUG}.json").read_text()),
        "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })).json()
    assert job["sync"] == {"enabled": False}


# ───────────────────────────── the barrier ─────────────────────────────


async def test_a_step_stays_open_until_every_group_has_arrived(client, tmp_path):
    """The failure this prevents is the quiet one: closing over one group
    advances the counter, and every stage then believes it synced."""
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    first, second = sorted(by_group)[:2]

    for node, layers in by_group[first]:
        r = await upload(client, job["job_id"], node, 0, 1.0, layers)
        assert r.status_code == 200
        assert r.json()["closed"] is False, "one group is not every group"

    # And the stage is told it is waiting rather than given an empty answer.
    node = by_group[first][0][0]
    r = await client.get(
        f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": node}
    )
    assert r.status_code == 202
    body = r.json()
    assert body["ready"] is False
    assert str(second) in body["waiting_for"]


async def test_an_upload_whose_file_is_not_here_has_not_arrived(client, tmp_path):
    """A coordinator that took the pool over started from a copy whose rows
    can name a file the copy did not bring (D37). Counting that stage as
    arrived closes the step over nothing; waiting for it has it sent again."""
    from daemon.api import orchestrator as orch

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    first = sorted(by_group)[0]
    for node, layers in by_group[first]:
        assert (await upload(client, job["job_id"], node, 0, 1.0, layers)).status_code == 200
    gone, layers = by_group[first][0]
    Path(orch._store.adapter_paths(job["job_id"], kind="sync")[gone]).unlink()

    # Every other group arrives: the step does not close over the missing file.
    last = None
    for g in sorted(by_group)[1:]:
        for node, theirs in by_group[g]:
            last = await upload(client, job["job_id"], node, 0, 1.0, theirs)
    assert last is not None and last.status_code == 200, last.text
    assert last.json()["closed"] is False, "a row is not a file"
    assert gone in last.json()["waiting_for"][str(first)]

    again = await upload(client, job["job_id"], gone, 0, 1.0, layers)
    assert again.status_code == 200 and again.json()["closed"] is True


async def test_a_step_closes_when_the_last_group_arrives(client, tmp_path):
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    groups = sorted(by_group)

    last = None
    for g in groups:
        for node, layers in by_group[g]:
            last = await upload(client, job["job_id"], node, 0, 1.0, layers)
    assert last is not None
    assert last.json()["closed"] is True
    assert last.json()["outer_step"] == 1
    assert sorted(last.json()["groups"]) == groups

    state = (await client.get(f"/api/v1/jobs/{job['job_id']}")).json()["sync"]
    assert state["outer_step"] == 1
    # `waiting_for` reads against the step now in progress, so once step 0
    # closes every stage is outstanding for step 1. That is what an operator
    # wants to see - who is holding up the *next* sync - rather than a record
    # of the one that finished.
    assert {int(g) for g in state["waiting_for"]} == set(groups)


async def test_a_group_missing_one_stage_contributes_nothing(client, tmp_path):
    """Averaging a group that is short a layer would scale that layer toward the
    others by (G-1)/G and look exactly like an average."""
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    if len(by_group[groups[0]]) < 2:
        pytest.skip("one stage per group; nothing to leave out")

    # Every stage of the second group, but only the first stage of the first.
    node, layers = by_group[groups[0]][0]
    await upload(client, job["job_id"], node, 0, 1.0, layers)
    last = None
    for node, layers in by_group[groups[1]]:
        last = await upload(client, job["job_id"], node, 0, 3.0, layers)
    assert last is not None and last.json()["closed"] is False
    assert groups[0] in {int(g) for g in last.json()["waiting_for"]}


async def test_the_averaged_weights_come_back_sliced_to_this_stage(client, tmp_path):
    """Handing every stage the whole adapter multiplies return traffic by P, and
    that is the direction that scales with G x P."""
    from daemon.models.adapter import read

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    for g in sorted(by_group):
        for node, layers in by_group[g]:
            await upload(client, job["job_id"], node, 0, 1.0 if g == 0 else 3.0, layers)

    node, layers = by_group[sorted(by_group)[0]][0]
    r = await client.get(
        f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": node}
    )
    assert r.status_code == 200
    assert r.headers["x-dscp-outer-step"] == "1"

    tensors, _ = read(r.content)
    assert {t.layer for t in tensors} == set(layers), "this stage's layers, and no others"


async def test_the_first_sync_averages_rather_than_picking_a_group(client, tmp_path):
    """Both groups have already trained an interval by the first sync, so taking
    group 0's copy would make an arbitrary choice load-bearing on every run."""
    from daemon.models.adapter import read

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    lo, hi = 1.0, 3.0
    for g in groups:
        for node, layers in by_group[g]:
            await upload(client, job["job_id"], node, 0, lo if g == groups[0] else hi, layers)

    node, _ = by_group[groups[0]][0]
    r = await client.get(
        f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": node}
    )
    tensors, _ = read(r.content)
    assert tensors
    for t in tensors:
        assert list(to_floats(t.data, t.dtype)) == pytest.approx([2.0, 2.0]), t.name


async def test_groups_that_split_the_model_differently_still_average(client, tmp_path):
    """The finding the whole module is shaped around, over the real surface.

    `_assign_layers` runs per group against each machine's own free VRAM, so
    unlike hardware splits the model in different places. Averaging what "stage
    1" sent would then pair unrelated layers. Here group 1's machines are
    smaller, so its boundaries move, and the average must still be by layer.
    """
    from daemon.api.orchestrator import reset_state
    from daemon.models.adapter import read

    reset_state(str(tmp_path / "orch.db"))
    # Two unequal anchors and four identical fillers. The planner anchors each
    # group with the largest machines it has and then fills round-robin by
    # capability, so a pool it *can* balance produces two identical splits -
    # which is the common case and proves nothing here. Unequal anchors are what
    # force the boundaries apart: 24 and 20 GB give [0,23) and [0,21).
    for vram in (24.0, 20.0):
        await enrol(client, f"anchor{int(vram)}", tier=1, vram=vram)
    for i in range(4):
        await enrol(client, f"filler{i}", tier=1, vram=8.0)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME,
        "config": json.loads((CONFIGS / f"{SPLIT_SLUG}.json").read_text()),
        "seq_len": SPLIT_SEQ, "dtype": "bfloat16", "sync_codec": "none",
    })).json()
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    if len(groups) < 2:
        pytest.skip("this pool planned one group")

    splits = {g: [list(layers)[0] for _, layers in by_group[g]] for g in groups}
    assert splits[groups[0]] != splits[groups[1]], (
        f"this pool was balanced into identical splits ({splits}), so it cannot "
        "show that averaging is by layer rather than by stage position"
    )

    for g in groups:
        for node, layers in by_group[g]:
            await upload(client, job["job_id"], node, 0, 1.0 if g == groups[0] else 3.0, layers)

    # Every stage of every group gets the mean for its own layers, whatever the
    # split - the average was over layers, not over stage positions.
    for g in groups:
        for node, layers in by_group[g]:
            r = await client.get(
                f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": node}
            )
            assert r.status_code == 200
            tensors, _ = read(r.content)
            assert {t.layer for t in tensors} == set(layers)
            for t in tensors:
                assert list(to_floats(t.data, t.dtype)) == pytest.approx([2.0, 2.0])


# ─────────────────────────── who may sync ───────────────────────────


async def test_a_stage_cannot_upload_as_another_stage(client, tmp_path):
    """Sharper than the adapter upload's version of this rule: these weights are
    averaged into what every other group then trains from, so uploading as
    another node steers the whole job rather than only its own artefact."""
    from daemon.api import auth
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orch.db"))
    auth.configure("enrol-me", "operator-only")
    try:
        for i in range(8):
            await client.post("/api/v1/workers/register", json={
                "node_id": f"lab{i}", "tier": 1, "vram_free_gb": 8.0,
                "vram_total_gb": 8.0, "tflops": 12.7,
            }, headers={"authorization": "Bearer enrol-me"})
        mine = (await client.post("/api/v1/workers/register", json={
            "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0,
            "vram_total_gb": 8.0, "tflops": 12.7,
        }, headers={"authorization": "Bearer enrol-me"})).json()["token"]

        job = (await client.post("/api/v1/jobs", json={
            "model_name": SPLIT_NAME,
            "config": json.loads((CONFIGS / f"{SPLIT_SLUG}.json").read_text()),
            "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
        }, headers={"authorization": "Bearer operator-only"})).json()

        victim = next(
            node for g in stages_by_group(job).values() for node, _ in g
            if node != "lab0"
        )
        r = await client.post(
            f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": victim},
            content=weights(range(2), 1.0),
            headers={"authorization": f"Bearer {mine}"},
        )
        assert r.status_code == 403

        # And an unauthenticated host cannot contribute at all.
        assert (await client.post(
            f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": "lab0"},
            content=weights(range(2), 1.0),
        )).status_code == 401
        # Nor read what the groups averaged to.
        assert (await client.get(
            f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": "lab0"},
        )).status_code == 401
    finally:
        auth.configure("", "")


# ───────────────────────────── odd inputs ─────────────────────────────


async def test_an_unknown_job_is_a_404_not_a_409(client, tmp_path):
    await planned_job(client, tmp_path)
    r = await client.post(
        "/api/v1/jobs/nosuchjob/sync/0", params={"node_id": "lab0"},
        content=weights(range(2), 1.0),
    )
    assert r.status_code == 404


async def test_an_empty_body_is_refused(client, tmp_path):
    job = await planned_job(client, tmp_path)
    node, _ = stages_by_group(job)[0][0]
    r = await client.post(
        f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": node}, content=b"",
    )
    assert r.status_code == 422


async def test_a_negative_outer_step_is_refused(client, tmp_path):
    job = await planned_job(client, tmp_path)
    node, layers = stages_by_group(job)[0][0]
    r = await upload(client, job["job_id"], node, -1, 1.0, layers)
    assert r.status_code == 422


async def test_a_node_that_holds_no_stage_is_refused(client, tmp_path):
    job = await planned_job(client, tmp_path)
    await enrol(client, "outsider", tier=2)
    r = await upload(client, job["job_id"], "outsider", 0, 1.0, range(2))
    assert r.status_code == 409
    assert "not a stage" in r.text


async def test_a_stage_that_sent_the_wrong_layers_is_refused(client, tmp_path):
    """A stage uploading layers it does not hold would collide with the stage
    that does, and `average` refuses that for the same reason `merge` does: one
    set of weights would silently win."""
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    if len(by_group[groups[0]]) < 2:
        pytest.skip("one stage per group; no other stage's layers to claim")

    stages = by_group[groups[0]]
    stolen = stages[1][1]
    # The first stage claims the second's layers. Every stage still uploads,
    # because a step that never closes would not reach the averaging at all and
    # the test would pass for the wrong reason.
    for i, (node, layers) in enumerate(stages):
        await upload(client, job["job_id"], node, 0, 1.0, stolen if i == 0 else layers)
    last = None
    for node, layers in by_group[groups[1]]:
        last = await upload(client, job["job_id"], node, 0, 1.0, layers)
    assert last is not None
    assert last.status_code == 409
    assert "two stages" in last.text


async def test_a_stage_rejoining_a_synced_job_resumes_from_the_global_weights(client, tmp_path):
    """A laptop that leaves a running job and comes back (2026-09-29).

    It was resumed at its group's own checkpoint, which `/resume` cannot serve,
    so it trained on from fresh weights, labelled its first upload as outer
    step 0, and held every other group at the barrier for an interval. The last
    outer boundary is a step `/resume` serves, and it puts the stage's syncs
    back in step with everyone else's.
    """
    job = await planned_job(client, tmp_path, extra={"steps": 200})
    jid = job["job_id"]
    every = (await client.get(f"/api/v1/jobs/{jid}")).json()["sync"]["every"]
    by_group = stages_by_group(job)
    for g in sorted(by_group):
        for node, layers in by_group[g]:
            await upload(client, jid, node, 0, 1.0, layers)

    node, _ = by_group[sorted(by_group)[-1]][0]
    await client.post(f"/api/v1/jobs/{jid}/progress", json={
        "node_id": node, "events": [{"event": "step", "step": every + 5, "loss": 3.0}],
    })
    again = (await client.get(f"/api/v1/workers/{node}/assignment")).json()
    assert again.get("resume_step") == every, again
    r = await client.get(f"/api/v1/jobs/{jid}/resume", params={"kind": "adapter", "step": every})
    assert r.status_code == 200, r.text
    assert r.headers["x-dscp-step"] == str(every)


@pytest.mark.parametrize("held_by", ["group", "job"])
async def test_a_stage_rejoining_past_its_resume_point_resumes_at_the_last_sync(client, tmp_path, held_by):
    """A resume point the stage has trained past is spent (2026-10-29).

    A group admitted at a boundary keeps that boundary as its resume point, and
    a job that woke keeps the step it woke at. A stage that died later and asked
    again was handed that point: on d864906461a3 a laptop admitted at step 20
    restarted twice at step 20 with the job past step 100, and its next hundred
    steps were dropped as resends. The pilot's own job holds step 1420 from a
    wake while its stages train past 3300.
    """
    from daemon.api import orchestrator

    job = await planned_job(client, tmp_path, extra={"steps": 400})
    jid = job["job_id"]
    every = (await client.get(f"/api/v1/jobs/{jid}")).json()["sync"]["every"]
    by_group = stages_by_group(job)
    for outer in (0, 1):
        for g in sorted(by_group):
            for node, layers in by_group[g]:
                await upload(client, jid, node, outer, 1.0, layers)
    assert (await client.get(f"/api/v1/jobs/{jid}")).json()["sync"]["outer_step"] == 2

    gid = sorted(by_group)[-1]
    node, _ = by_group[gid][0]
    live = orchestrator._jobs.get(jid)
    assert live is not None
    if held_by == "group":
        live.group_resume[gid] = every
    else:
        live.resume_step = every
    await client.post(f"/api/v1/jobs/{jid}/progress", json={
        "node_id": node, "events": [{"event": "step", "step": 2 * every + 5, "loss": 3.0}],
    })
    again = (await client.get(f"/api/v1/workers/{node}/assignment")).json()
    assert again.get("resume_step") == 2 * every, again


async def test_a_sync_upload_times_the_machine_s_link_to_the_coordinator(client, tmp_path, monkeypatch):
    """O16. The fleet says how fast each machine reaches the coordinator from
    the first sync it sends, and nothing for one that has sent none."""
    from daemon.node import workers

    monkeypatch.setattr(workers, "UPLINK_MIN_BYTES", 1)
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    node, layers = by_group[sorted(by_group)[0]][0]
    other, _ = by_group[sorted(by_group)[-1]][0]
    r = await upload(client, job["job_id"], node, 0, 1.0, layers)
    assert r.status_code == 200, r.text

    fleet = {w["node_id"]: w for w in (await client.get("/api/v1/workers")).json()["workers"]}
    assert fleet[node]["uplink_mb_s"] > 0
    assert fleet[other]["uplink_mb_s"] is None
    # A LoRA's share is an adapter, which no link here is too slow for: the
    # reply judges nothing (RELAYED_MACHINE 3.2).
    assert "uplink" not in r.json()


async def test_a_pretraining_sync_reply_says_whether_the_others_can_cover_it(
    client, tmp_path, monkeypatch,
):
    """RELAYED_MACHINE 3.2. The reply carries the coordinator's reading of the
    machine's link against what D35 can cover, which the worker raises as
    `uplink-slow` when it cannot."""
    from daemon.api.orchestrator import reset_state
    from daemon.node import workers

    monkeypatch.setattr(workers, "UPLINK_MIN_BYTES", 1)
    reset_state(str(tmp_path / "orch.db"))
    for i in range(2):
        await enrol(client, f"lab{i}", tier=1)
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M",
        "config": {**json.loads((CONFIGS / "smollm2-135m.json").read_text()),
                   "num_hidden_layers": 2, "vocab_size": 1024},
        "seq_len": 256, "dtype": "bfloat16", "mode": "pretrain", "init": "random",
        "sync_codec": "none",
    })).json()
    by_group = stages_by_group(job)
    assert len(by_group) == 2, job
    for g in by_group:
        for node, _ in by_group[g]:
            await client.post(f"/api/v1/jobs/{job['job_id']}/progress", json={
                "node_id": node,
                "events": [{"event": "step", "step": i, "ms": 3000.0} for i in range(1, 6)],
            })
    node, layers = by_group[sorted(by_group)[0]][0]
    r = await upload(client, job["job_id"], node, 0, 1.0, layers)
    assert r.status_code == 200, r.text
    # In process the link is fast; 20 steps of 3 s, and the other group can
    # take up to 8 updates a step: 20 x (8 x 3 - 3) s.
    assert r.json()["uplink"]["slow"] is False
    assert r.json()["uplink"]["covered_s"] == 420.0
    assert r.json()["uplink"]["mb_s"] > 0


async def test_a_faster_group_is_given_more_updates_a_step_at_the_close(client, tmp_path):
    """D35. Groups meet at every outer step, so without this a pool runs at its
    slowest group's pace and the rest wait. The rate each group is served is
    what brings it to the next barrier with the slowest."""
    from daemon.api import orchestrator

    job = await planned_job(client, tmp_path, extra={"steps": 200})
    jid = job["job_id"]
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    assert len(groups) >= 2
    slow = groups[0]
    # Per-update times, as step events report them: the slow group at 300 ms,
    # every other at 100. A few steps each, so the median has something to take.
    for g in groups:
        for node, _ in by_group[g]:
            await client.post(f"/api/v1/jobs/{jid}/progress", json={
                "node_id": node,
                "events": [{"event": "step", "step": i, "ms": 300.0 if g == slow else 100.0}
                           for i in range(5)],
            })
    for g in groups:
        for node, layers in by_group[g]:
            await upload(client, jid, node, 0, 1.0, layers)

    sync = (await client.get(f"/api/v1/jobs/{jid}")).json()["sync"]
    assert sync["rates"][str(slow)] == 1.0
    assert all(sync["rates"][str(g)] == 3.0 for g in groups if g != slow), sync["rates"]

    fast_node = by_group[groups[1]][0][0]
    r = await client.get(f"/api/v1/jobs/{jid}/sync/0", params={"node_id": fast_node})
    assert r.status_code == 200, r.text
    assert r.headers["x-dscp-rate"] == "3.0"
    a = (await client.get(f"/api/v1/workers/{fast_node}/assignment")).json()
    assert a["rate"] == 3.0

    # And its lease holds three intervals' worth of batches, not one.
    queue = orchestrator._jobs
    live = queue.get(jid)
    assert live is not None
    assert queue.interval_windows(live, groups[1]) == 3 * queue.interval_windows(live, slow)


async def test_a_slow_groups_dearer_sync_is_added_to_the_faster_groups_rate(
    client, tmp_path, monkeypatch,
):
    """D35, as accepted on hardware: levelled on compute, node-c still waited
    about a second a close for node-a's upload over Wi-Fi. The interval the
    orchestrator sees, one close to a group's next upload, holds that cost."""
    import time

    from daemon.api import orchestrator

    job = await planned_job(client, tmp_path, extra={"steps": 200})
    jid = job["job_id"]
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    slow, fast = groups[0], groups[1:]
    for g in groups:
        for node, _ in by_group[g]:
            await client.post(f"/api/v1/jobs/{jid}/progress", json={
                "node_id": node,
                "events": [{"event": "step", "step": i, "ms": 300.0 if g == slow else 100.0}
                           for i in range(5)],
            })
    for g in groups:
        for node, layers in by_group[g]:
            await upload(client, jid, node, 0, 1.0, layers)
    live = orchestrator._jobs.get(jid)
    assert live is not None and live.sync_released_at is not None
    assert live.group_rates[fast[0]] == 3.0, "no interval yet: per-update time alone"

    # The next interval: every group computes for the same `every * 0.3` s,
    # and the slow group spends 2 s besides that the fast ones do not.
    # The clock is held still for it: the slow group's extra is otherwise two
    # seconds plus however long these uploads take on a busy machine.
    every = live.sync_every
    frozen = time.time()
    monkeypatch.setattr(time, "time", lambda: frozen)
    live.sync_released_at = frozen - (every * 0.3 + 2.0)
    for g in fast:
        for node, layers in by_group[g]:
            await upload(client, jid, node, 1, 1.0, layers)
            live.sync_arrived[node] = live.sync_released_at + every * 0.3
    for node, layers in by_group[slow]:
        await upload(client, jid, node, 1, 1.0, layers)

    rates = (await client.get(f"/api/v1/jobs/{jid}")).json()["sync"]["rates"]
    assert rates[str(slow)] == 1.0
    for g in fast:
        assert abs(rates[str(g)] - (3.0 + 20 / every)) < 0.05, (rates, every)


async def test_a_stage_that_gave_up_on_a_sync_is_counted_not_dropped(client, tmp_path):
    """A stage whose outer sync timed out trains on alone on its own group's
    weights. The event said so, and the orchestrator discarded it as unknown."""
    job = await planned_job(client, tmp_path, extra={"steps": 200})
    jid = job["job_id"]
    node = job["plan"]["assignments"][0]["stages"][0]["node_id"]
    r = await client.post(f"/api/v1/jobs/{jid}/progress", json={"node_id": node, "events": [
        {"event": "sync", "outer_step": 0},
        {"event": "sync_failed", "outer_step": 0, "error": "no global weights within 600s"},
        {"event": "lease_renewed", "outer_step": 0, "span": [0, 40]},
        {"event": "corpus", "windows": 1000, "seed": 1},
    ]})
    assert r.json()["applied"] == 4, r.json()
    stage = next(s for s in (await client.get(f"/api/v1/jobs/{jid}")).json()["progress"]["stages"]
                 if s["node_id"] == node)
    assert stage["sync_failures"] == 1
    assert "600s" in stage["sync_error"]


async def test_with_rates_off_every_group_takes_one_update_a_step(client, tmp_path):
    """The control arm Sprint I is measured against."""
    job = await planned_job(client, tmp_path, extra={"steps": 200, "adapt_rates": False})
    jid = job["job_id"]
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    for g in groups:
        for node, _ in by_group[g]:
            await client.post(f"/api/v1/jobs/{jid}/progress", json={
                "node_id": node,
                "events": [{"event": "step", "step": i, "ms": 300.0 if g == groups[0] else 100.0}
                           for i in range(5)],
            })
    for g in groups:
        for node, layers in by_group[g]:
            await upload(client, jid, node, 0, 1.0, layers)
    assert (await client.get(f"/api/v1/jobs/{jid}")).json()["sync"]["rates"] == {}


async def test_a_late_stage_is_told_the_step_already_closed(client, tmp_path):
    """Not an error. The right answer for a slow stage is the newer weights, not
    a demand that it redo a step nobody is waiting for."""
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    for g in groups:
        for node, layers in by_group[g]:
            await upload(client, job["job_id"], node, 0, 1.0, layers)

    node, layers = by_group[groups[0]][0]
    r = await upload(client, job["job_id"], node, 0, 1.0, layers)
    assert r.status_code == 200
    body = r.json()
    assert body["accepted"] is False
    assert body["outer_step"] == 1
    assert body["reason"] == "already closed"


async def test_a_coordinator_whose_copy_is_behind_catches_up_with_the_stages(client, tmp_path):
    """The takeover rehearsal (U5, 2026-10-07): the stand-in's copy said outer
    step 2 and every stage was at 4, served steps 2 and 3 by the coordinator
    that was gone. Their uploads were kept as ahead and never counted, so no
    step closed again and every stage trained on alone."""
    from daemon.api import orchestrator

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    for step in range(2):
        for g in groups:
            for node, layers in by_group[g]:
                await upload(client, job["job_id"], node, step, 1.0, layers)
    # The copy is made while step 2 is open: it holds the first group's upload.
    for node, layers in by_group[groups[0]]:
        await upload(client, job["job_id"], node, 2, 1.0, layers)
    state = lambda: client.get(f"/api/v1/jobs/{job['job_id']}")  # noqa: E731
    assert (await state()).json()["sync"]["outer_step"] == 2
    # An upload ahead is kept for its step and moves nothing on a coordinator
    # whose state is its own.
    node, layers = by_group[groups[1]][0]
    await upload(client, job["job_id"], node, 4, 3.0, layers)
    assert (await state()).json()["sync"]["outer_step"] == 2

    # Another machine coordinates, on that copy.
    orchestrator.reset_state(str(tmp_path / "orch.db"))
    orchestrator._jobs.started_from_copy()
    for node, layers in by_group[groups[0]]:
        r = await upload(client, job["job_id"], node, 4, 3.0, layers)
        assert r.status_code == 200 and r.json()["closed"] is False, r.text
    assert (await state()).json()["sync"]["outer_step"] == 4
    last = None
    for g in groups[1:]:
        for node, layers in by_group[g]:
            last = await upload(client, job["job_id"], node, 4, 5.0, layers)
    assert last is not None and last.json()["closed"] is True and last.json()["outer_step"] == 5

    # A stage ahead while the step already has an upload is not a coordinator
    # behind: it is kept for its step, and nobody skips one.
    node, layers = by_group[groups[0]][0]
    await upload(client, job["job_id"], node, 5, 1.0, layers)
    node, layers = by_group[groups[1]][0]
    r = await upload(client, job["job_id"], node, 6, 1.0, layers)
    assert r.json()["closed"] is False
    assert (await state()).json()["sync"]["outer_step"] == 5


async def test_a_close_without_the_global_weights_here_is_the_groups_mean(client, tmp_path):
    """D39: a job over `DSCP_REPLICA_MAX_GB` is copied to no standby, so a
    coordinator that took the pool over has its row and not its weights. The
    close streamed from the file the row named and failed. Every group trained
    on from the same weights, so at outer momentum 0 the next close is the
    plain mean of what they send, as a job's first close is."""
    from daemon.api import orchestrator

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    for g in groups:
        for node, layers in by_group[g]:
            await upload(client, job["job_id"], node, 0, 1.0, layers)
    weights, _ = orchestrator._store.sync_paths(job["job_id"])
    weights.unlink()
    last = None
    for g in groups:
        for node, layers in by_group[g]:
            last = await upload(client, job["job_id"], node, 1, 3.0 if g == groups[0] else 5.0, layers)
    assert last is not None and last.json()["closed"] is True, last.text
    state = (await client.get(f"/api/v1/jobs/{job['job_id']}")).json()["sync"]
    assert state["outer_step"] == 2 and state["drift"] == 0.0
    assert orchestrator._store.sync_paths(job["job_id"])[0].is_file()
    node, layers = by_group[groups[0]][0]
    got = await client.get(f"/api/v1/jobs/{job['job_id']}/sync/1", params={"node_id": node})
    assert got.status_code == 200


# ──────────────────────── what the run survives ────────────────────────


async def test_two_outer_steps_run_back_to_back(client, tmp_path):
    """The second step is the one that uses the stored momentum, so a job that
    only ever does one sync would never exercise the state that has to survive
    a restart."""
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    groups = sorted(by_group)

    # The groups move between syncs, because that is what training is. Sending
    # the same numbers twice would be a job that did nothing in the interval,
    # and its pseudo-gradient would correctly be zero.
    for step, (lo, hi) in enumerate([(1.0, 3.0), (5.0, 7.0)]):
        last = None
        for g in groups:
            for node, layers in by_group[g]:
                last = await upload(
                    client, job["job_id"], node, step, lo if g == groups[0] else hi, layers
                )
        assert last is not None
        assert last.json()["closed"] is True, f"outer step {step} did not close"
        assert last.json()["outer_step"] == step + 1

    state = (await client.get(f"/api/v1/jobs/{job['job_id']}")).json()["sync"]
    assert state["outer_step"] == 2
    # The first step seeds from the mean and has nothing to compare against, so
    # its drift is zero by construction. The second has the groups four away
    # from where the global weights were left, and that is the pseudo-gradient.
    assert state["drift"] == pytest.approx(4.0)


async def test_the_interval_the_planner_chose_survives_a_restart(client, tmp_path):
    """The planner sets a job's interval after its row is first written, and
    the row's update left it out: restarted, or taken over from a copy, a job
    that had been syncing refused every upload as one that never syncs."""
    from daemon.api import orchestrator

    job = await planned_job(client, tmp_path)
    assert job["sync"]["every"] > 0
    orchestrator.reset_state(str(tmp_path / "orch.db"))
    again = (await client.get(f"/api/v1/jobs/{job['job_id']}")).json()
    assert again["sync"]["enabled"] is True and again["sync"]["every"] == job["sync"]["every"]


async def test_the_global_weights_survive_an_orchestrator_restart(tmp_path):
    """v0.2.0 made a job survive a restart. Losing the momentum buffer would
    silently downgrade the outer optimiser to plain SGD for the rest of the run
    - a job that still converges, slightly worse, with nothing saying why."""
    from daemon.store.sqlite import Store

    store = Store(tmp_path / "o.db")
    store.put_sync(
        "j1", outer_step=3, weights=weights(range(2), 1.0), momentum=b"DSCPMOM1x",
        drift=0.5, groups=[0, 1], at=1.0,
    )
    store.close()

    again = Store(tmp_path / "o.db")
    got = again.get_sync("j1")
    assert got is not None
    assert got["outer_step"] == 3
    assert got["groups"] == [0, 1]
    assert got["drift"] == 0.5
    assert got["momentum"] == b"DSCPMOM1x"
    again.close()


# ───────────── the shards a sync upload leaves behind ─────────────


async def test_a_sync_upload_lands_on_disk_not_in_the_database(client, tmp_path):
    """Through the endpoint, because that is where the gap was.

    `upload_adapter` was converted to stream to disk and `upload_sync` was not,
    and the unit test for the streamed outer step pre-wrote its shards through
    the store - so it passed while every real upload still put a whole model in
    SQLite. `_stream_outer_step` then found no paths and fell back to averaging
    in memory, silently, which is the 9.1x-the-model path the streaming exists
    to replace. A 135M run's sync shard is 269 MB and three arrive at once.
    """
    from daemon.api.orchestrator import get_queue

    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    if len(groups) < 2:
        pytest.skip("this pool planned one group; there is no sync to upload")
    node, layers = next(iter(groups.values()))[0]

    r = await upload(client, job["job_id"], node, 0, 1.0, layers)
    assert r.status_code == 200, r.text
    assert r.json()["bytes"] > 0

    store = get_queue().store
    assert store is not None
    row = next(iter(store._db.execute(
        "SELECT blob, path FROM adapters WHERE job_id = ? AND node_id = ? "
        "AND kind = 'sync'", (job["job_id"], node))))
    assert row["path"], "the sync shard was not written to disk"
    assert row["blob"] == b"", "the sync shard is still in the database"
    assert Path(row["path"]).stat().st_size == r.json()["bytes"]


async def test_a_frozen_checkpoint_lands_on_disk_not_in_the_database(client, tmp_path):
    """`freeze_checkpoint` merged one group's shards into a resume file in
    memory - about twice the model - and that fires on **every recovery**, when
    the pool is already strained. Asserted through the endpoints for the reason
    the sync-upload version is: a test that writes the state it wants to observe
    says nothing about the path that normally produces it."""
    from daemon.api.orchestrator import get_queue

    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    if len(groups) < 2:
        pytest.skip("this pool planned one group")

    q = get_queue()
    live = q.get(job["job_id"])
    assert live is not None
    for node, layers in [s for g in groups.values() for s in g]:
        q.record_progress(live, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 20, "loss": 1.5},
        ])
        r = await client.post(
            f"/api/v1/jobs/{job['job_id']}/adapter",
            params={"node_id": node, "step": 20},
            content=weights(layers, 1.0),
        )
        assert r.status_code == 200, r.text

    from daemon.scheduler.jobs import settle_freezes

    assert q.freeze_checkpoint(live, at=5.0) == 21
    store = q.store
    assert store is not None
    # Under the lock the freeze only links the shards; the merge is settled
    # after, with the lock not held.
    assert store.resume_path(job["job_id"]) is None
    settle_freezes(q)
    row = next(iter(store._db.execute(
        "SELECT blob, path FROM resume WHERE job_id = ? AND kind = 'adapter'",
        (job["job_id"],))))
    assert row["path"], "the resume point was not written to disk"
    assert row["blob"] == b"", "the resume point is still in the database"

    # And the worker gets it without the orchestrator holding it.
    got = await client.get(f"/api/v1/jobs/{job['job_id']}/resume")
    assert got.status_code == 200
    assert got.headers["x-dscp-step"] == "21"
    assert len(got.content) == Path(row["path"]).stat().st_size

    # Sprint E: and a manifest beside it, saying what the file cannot say about
    # itself. Asserted here rather than in a unit test for the same reason the
    # rest of this is: what matters is that the *real* freeze writes one.
    from daemon.models import manifest as mf
    from daemon.models.merger import read_header

    beside = Path(row["path"]).with_name("resume.manifest.json")
    assert beside.exists(), "the freeze wrote no manifest"
    said = mf.read(beside)
    assert said["step"] == 21
    assert said["job_id"] == job["job_id"]
    # It describes the file that was actually written, and is checked against it.
    entries, _ = read_header(Path(row["path"]))
    assert mf.disagreements(said, entries) == []
    # One group's stages, named by node - which the merged file cannot carry.
    assert said["plan"]["stages"], "the manifest records no plan"
    assert set(said["tensors"]), "the manifest records no tensors"
    assert {t["from"] for t in said["tensors"].values()} <= {
        n for g in groups.values() for n, _ in g
    }, "provenance is a file name, not the machine that trained it"


async def test_a_stage_resumes_from_its_own_part_of_the_checkpoint(client, tmp_path):
    """`/resume` sent every stage the whole model and its moments (T12): at
    1-2B and P=3, gigabytes a stage that were thrown away on arrival. A stage
    gets its own blocks, by the same bytes at every ask so a cut fetch goes on
    by range, and a machine the plan does not name still gets the whole."""
    import hashlib

    from daemon.api.orchestrator import get_queue
    from daemon.models.merger import read_header
    from daemon.scheduler.jobs import settle_freezes

    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    if len(groups) < 2:
        pytest.skip("this pool planned one group")
    q = get_queue()
    live = q.get(job["job_id"])
    assert live is not None
    for node, layers in [s for g in groups.values() for s in g]:
        q.record_progress(live, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 20, "loss": 1.5},
        ])
        r = await client.post(
            f"/api/v1/jobs/{job['job_id']}/adapter",
            params={"node_id": node, "step": 20}, content=weights(layers, 1.0),
        )
        assert r.status_code == 200, r.text
    assert q.freeze_checkpoint(live, at=5.0) == 21
    settle_freezes(q)
    url = f"/api/v1/jobs/{job['job_id']}/resume"
    whole = await client.get(url)
    assert whole.status_code == 200
    every = {k for k in json.loads(whole.content[8:8 + int.from_bytes(whole.content[:8], "little")])
             if k != "__metadata__"}

    stage = next(g for g in groups.values() if len(g) > 1)
    for node, layers in stage:
        got = await client.get(url, params={"node_id": node, "step": 21})
        assert got.status_code == 200, got.text
        assert got.headers["x-dscp-step"] == "21"
        assert got.headers["x-dscp-sha256"] == hashlib.sha256(got.content).hexdigest()
        n = int.from_bytes(got.content[:8], "little")
        names = {k for k in json.loads(got.content[8:8 + n]) if k != "__metadata__"}
        assert names == {key(i, ab) for i in layers for ab in ("A", "B")}, (node, sorted(names))
        assert names < every and len(got.content) < len(whole.content)
        rest = await client.get(url, params={"node_id": node, "step": 21},
                                headers={"range": "bytes=100-"})
        assert rest.status_code == 206 and rest.content == got.content[100:]
        assert rest.headers["x-dscp-sha256"] == got.headers["x-dscp-sha256"]
    # The served parts are removed once sent; the checkpoint is not.
    from daemon.api.orchestrator import _shard_dir

    assert not list(_shard_dir(job["job_id"]).glob("resume-*"))
    store = q.store
    assert store is not None
    row = next(iter(store._db.execute(
        "SELECT path FROM resume WHERE job_id = ? AND kind = 'adapter'", (job["job_id"],))))
    assert len(read_header(Path(row["path"]))[0]) == len(every)

    stranger = await client.get(url, params={"node_id": "not-in-the-plan"})
    assert stranger.content == whole.content


async def test_a_frozen_checkpoint_holds_the_weights_of_the_step_it_is_labelled(client, tmp_path):
    """Group 0 has a checkpoint at 39 only; the other groups at 39 and 59. The
    freeze labelled its file 59 (the best any group reached) and filled it from
    group 0's newest shards, at 39: weights from one step under another's name,
    resumed as if they were 59 (T5). It takes one group's shards all at the
    step on the label."""
    from daemon.api.orchestrator import get_queue
    from daemon.models.adapter import read
    from daemon.models.diloco import to_floats
    from daemon.scheduler.jobs import settle_freezes

    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    if len(groups) < 2:
        pytest.skip("this pool planned one group")
    q = get_queue()
    live = q.get(job["job_id"])
    assert live is not None
    first = min(groups)
    for gid, stages in groups.items():
        for node, layers in stages:
            q.record_progress(live, node, [
                {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
                {"event": "step", "step": 59, "loss": 1.5},
            ])
            for step in ((39,) if gid == first else (39, 59)):
                r = await client.post(
                    f"/api/v1/jobs/{job['job_id']}/adapter",
                    params={"node_id": node, "step": step},
                    content=weights(layers, float(step)),
                )
                assert r.status_code == 200, r.text

    assert q.freeze_checkpoint(live, at=5.0) == 60
    settle_freezes(q)
    held = q.store.resume_path(job["job_id"])
    assert held is not None and held[1] == 60
    tensors, _ = read(Path(held[0]).read_bytes())
    assert {v for t in tensors for v in to_floats(t.data, t.dtype)} == {59.0}


async def test_choosing_the_group_an_artefact_comes_from_reads_no_shard(client, tmp_path, monkeypatch):
    """`artefact_sources` read every group's shard bytes, under the lock, only to
    learn which nodes had one: two models' worth for every adapter download and
    every chat attach (D3)."""
    from daemon.api.orchestrator import get_queue

    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    if len(groups) < 2:
        pytest.skip("this pool planned one group")
    q = get_queue()
    live = q.get(job["job_id"])
    assert live is not None
    for node, layers in [s for g in groups.values() for s in g]:
        q.record_progress(live, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 20, "loss": 1.5},
        ])
        r = await client.post(f"/api/v1/jobs/{job['job_id']}/adapter",
                              params={"node_id": node, "step": 20}, content=weights(layers, 1.0))
        assert r.status_code == 200, r.text

    def read(*_a, **_k):
        raise AssertionError("read shard bytes to choose a group")

    monkeypatch.setattr(q.store, "adapter_shards", read)
    sources, chosen, _ = q.artefact_sources(live)
    assert chosen == min(groups)
    assert set(sources) == {n for n, _ in groups[chosen]}


async def test_a_freeze_merges_with_the_lock_free_and_survives_its_shards_going(
    client, tmp_path, monkeypatch
):
    """The dispatcher's pass holds the lock every heartbeat needs, and merging a
    1-2B checkpoint there held it for most of a minute (2026-10-07: 10.4 s per
    3 GB on an NVMe). The pass now links the shards; the merge waits for the
    lock to be let go. A re-plan clears the shards in the same pass, so the
    links are what the merge reads."""
    import threading

    from daemon.api.orchestrator import get_queue
    from daemon.scheduler import jobs as jobs_mod

    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    q = get_queue()
    live = q.get(job["job_id"])
    assert live is not None
    for node, layers in [s for g in groups.values() for s in g]:
        q.record_progress(live, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 20, "loss": 1.5},
        ])
        r = await client.post(
            f"/api/v1/jobs/{job['job_id']}/adapter",
            params={"node_id": node, "step": 20},
            content=weights(layers, 1.0),
        )
        assert r.status_code == 200, r.text

    with q.lock:                      # as the dispatcher's pass holds it
        assert q.freeze_checkpoint(live, at=5.0) == 21
        q.clear_shards(live)

    free: list[bool] = []
    real = jobs_mod.merge_to

    def a_heartbeat() -> None:
        took = q.lock.acquire(timeout=2)
        if took:
            q.lock.release()
        free.append(took)

    def watched(*args, **kwargs):
        t = threading.Thread(target=a_heartbeat)
        t.start()
        t.join()
        return real(*args, **kwargs)

    monkeypatch.setattr(jobs_mod, "merge_to", watched)
    # `/resume` settles what the pass left before it serves.
    got = await client.get(f"/api/v1/jobs/{job['job_id']}/resume")
    assert got.status_code == 200, got.text
    assert got.headers["x-dscp-step"] == "21"
    assert free and all(free), "the merge ran holding the shared lock"
    store = q.store
    assert store is not None
    held = store.freezing(job["job_id"])
    assert held is not None and not any(held.glob("*/pending.json")), "a merged freeze is left"


async def test_polling_an_open_barrier_never_reads_the_weights(client, tmp_path):
    """The number this exists for: 50 MB -> 1.8 GB.

    `get_sync` reads both blobs unconditionally, and once the bytes moved to disk
    that is `Path.read_bytes()` on the global weights *and* the float32 momentum -
    1.45 GB at 360M. Six of its nine callers wanted `outer_step` and nothing else,
    and one of them answers `GET /jobs/{id}`. `download_sync` then made it worse:
    `sync_fetch_to` returns None for "the step is still open", and the code fell
    through to `sync_fetch`, which read the weights to discover it had nothing to
    return - once per poll, and a waiting trainer polls throughout.

    On the live pool the orchestrator reached 1.8 GB with swap at 1,681 MB on a
    7.7 GB machine that was also running a trainer. It then stalled for seconds,
    every worker's poll timed out, phi-accrual called them dead, and four
    multi-group runs were rejected with every stage healthy and training.

    Asserted by making a blob read fail loudly rather than by measuring memory:
    a size assertion passes just as well when the read is merely *fast*.
    """
    from daemon.api.orchestrator import get_queue

    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    if len(groups) < 2:
        pytest.skip("this pool planned one group; there is no barrier to wait at")
    job_id = job["job_id"]

    # One whole group arrives, so the step is open on the others.
    order = sorted(groups)
    for node_a, layers_a in groups[order[0]]:
        assert (await upload(client, job_id, node_a, 0, 1.0, layers_a)).status_code == 200
    node, _ = groups[order[0]][0]

    store = get_queue().store
    assert store is not None
    reads: list[str] = []

    def _refuse(row, field, path_field=""):
        reads.append(field)
        raise AssertionError(f"read the {field} blob on a path that only needs facts")

    # Re-wrapped as a staticmethod on the way back: reading it off the class
    # resolves the descriptor, so restoring the bare function would rebind it as
    # an instance method and hand `self` to every later caller in the session.
    original = staticmethod(type(store)._read_blob)
    type(store)._read_blob = staticmethod(_refuse)
    try:
        # The dashboard's view of the job.
        r = await client.get(f"/api/v1/jobs/{job_id}")
        assert r.status_code == 200, r.text
        assert r.json()["sync"]["enabled"] is True

        # And the waiting stage's own poll, which is the hot one.
        r = await client.get(
            f"/api/v1/jobs/{job_id}/sync/0", params={"node_id": node}
        )
        assert r.status_code == 202, r.text
        body = r.json()
        assert body["ready"] is False
        assert body["waiting_for"], "202 has to say who it is waiting for"
    finally:
        type(store)._read_blob = original

    assert reads == [], f"blobs read while the barrier was open: {reads}"

    # Close the step, so there is a stored row to read, and check the hook has
    # teeth: `get_sync` must still reach the blobs. Otherwise the assertion
    # above would pass just as well if nothing ever read anything.
    last = None
    for g in order[1:]:
        for node_b, layers_b in groups[g]:
            last = await upload(client, job_id, node_b, 0, 3.0, layers_b)
    assert last is not None and last.json()["closed"] is True, "the step did not close"

    meta = store.sync_meta(job_id)
    assert meta is not None and int(meta["outer_step"]) == 1
    assert "weights" not in meta, "sync_meta must not carry the blobs"

    type(store)._read_blob = staticmethod(_refuse)
    try:
        with pytest.raises(AssertionError, match="only needs facts"):
            store.get_sync(job_id)
    finally:
        type(store)._read_blob = original


async def test_the_event_loop_answers_while_the_outer_step_is_averaging(client, tmp_path):
    """`accept_sync` is module-level so the averaging runs outside the shared
    lock. That keeps the *lock* free, and nothing kept the **event loop** free:
    `upload_sync` is `async def` and called it directly, so for the one to two
    minutes it takes to average two 724 MB shards and write a slice per stage,
    uvicorn served nothing at all.

    Every worker saw `error sending request`, the dashboard stopped answering,
    and the phi-accrual detector dropped machines that were perfectly healthy -
    on one run the re-plan came back `no peers offered`, having lost the entire
    pool including the orchestrator's own machine. Four separate timeouts were
    widened to tolerate a freeze that did not need to exist.

    Asserted by making the averaging *slow* and requiring an unrelated request to
    complete during it, which is the property that was missing. Timing alone
    would be a flaky way to say the same thing; this fails outright on the old
    code, because the second request cannot start until the first returns.
    """
    import asyncio
    import time

    from daemon.api import sync as api

    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    if len(groups) < 2:
        pytest.skip("this pool planned one group; there is no averaging to do")
    node, layers = next(iter(groups.values()))[0]

    BLOCK_S = 4.0
    started = asyncio.Event()
    release = asyncio.Event()
    loop = asyncio.get_running_loop()
    real = api.accept_sync

    def slow(*a, **kw):
        loop.call_soon_threadsafe(started.set)
        # Blocking, as the real averaging is. On the event loop this stops
        # everything; on a worker thread it stops only this request.
        deadline = time.monotonic() + BLOCK_S
        while not release.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        return real(*a, **kw)

    api.accept_sync = slow
    try:
        upload_task = asyncio.create_task(upload(client, job["job_id"], node, 0, 1.0, layers))
        began = time.monotonic()
        await asyncio.wait_for(started.wait(), timeout=BLOCK_S * 2)

        # The averaging is in flight and holding its thread. An unrelated request
        # must be served *now*, not once the averaging has finished.
        health = await asyncio.wait_for(client.get("/health"), timeout=BLOCK_S * 2)
        assert health.status_code == 200
        served_after = time.monotonic() - began

        # The margin is the assertion. On a worker thread this is milliseconds;
        # on the event loop nothing can run until the block ends, so it is
        # BLOCK_S. Half of BLOCK_S is far outside the noise either way, and the
        # old code fails here rather than merely being slow.
        assert served_after < BLOCK_S / 2, (
            f"/health waited {served_after:.2f}s for the averaging to finish; "
            f"the event loop is blocked"
        )

        release.set()
        assert (await asyncio.wait_for(upload_task, timeout=BLOCK_S * 4)).status_code == 200
    finally:
        api.accept_sync = real
        release.set()


async def test_a_job_carries_its_own_outer_momentum(client, tmp_path):
    """O1's control surface, through the endpoint that actually stores it.

    Three boundaries and not five: the outer step happens entirely on the
    orchestrator, so this stops at sqlite and never reaches an assignment, the
    Rust struct or a command line.
    """
    from daemon.api.orchestrator import get_queue, get_store

    job = await planned_job(client, tmp_path, extra={"outer_momentum": 0.9})
    q = get_queue()
    live = q.get(job["job_id"])
    assert live is not None
    assert live.outer_momentum == 0.9

    # And it survives the restart the momentum buffer exists for.
    store = get_store()
    assert store is not None
    restored = next(
        g["row"] for g in store.load_jobs() if g["row"]["job_id"] == job["job_id"]
    )
    assert restored["outer_momentum"] == 0.9


async def test_the_default_is_still_plain_averaging(client, tmp_path):
    """D6, unchanged. A knob that quietly moved the default would rewrite every
    existing run's algorithm on upgrade."""
    from daemon.api.orchestrator import get_queue

    job = await planned_job(client, tmp_path)
    live = get_queue().get(job["job_id"])
    assert live is not None and live.outer_momentum == 0.0


async def test_a_rolled_back_stage_is_served_the_weights_from_before_the_spike(client, tmp_path):
    """End to end through the endpoints a worker uses (2026-09-28).

    Two checkpoints uploaded as a stage uploads them, a spike between them, the
    rollback, and then `/resume?step=` as the rewound worker asks. Before, the
    step-20 upload was replaced by the step-40 one, the rollback froze nothing,
    and this fetch was answered with a 409 - so the worker trained on from fresh
    weights while reporting step 20.
    """
    import struct

    from daemon.api.orchestrator import get_queue

    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    gid, stages = next(iter(groups.items()))
    q = get_queue()
    live = q.get(job["job_id"])
    assert live is not None
    last = stages[-1][0]

    async def checkpoint(step: int, value: float) -> None:
        for node, layers in stages:
            r = await client.post(
                f"/api/v1/jobs/{job['job_id']}/adapter",
                params={"node_id": node, "step": step},
                content=weights(layers, value),
            )
            assert r.status_code == 200, r.text

    for node, _ in stages:
        q.record_progress(live, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 20, "loss": 1.5},
        ])
    await checkpoint(20, 1.0)
    # The spike is reported as it happens; the group trains on and checkpoints
    # again before the orchestrator acts on it, which is the order that made
    # the newest checkpoint land after the spike.
    q.record_progress(live, last, [{
        "event": "step", "step": 30, "loss": 99.0,
        "spike": {"step": 30, "loss": 99.0, "ema": 1.5, "reason": "above threshold"},
    }])
    await checkpoint(40, 2.0)
    [done] = q.rollback_spiked_groups(live)
    assert done["group"] == gid and done["rewound_to"] == 21

    got = await client.get(f"/api/v1/jobs/{job['job_id']}/resume", params={"step": 21})
    assert got.status_code == 200, got.text
    assert got.headers["x-dscp-step"] == "21"
    assert struct.pack("<ff", 1.0, 1.0) in got.content
    assert struct.pack("<ff", 2.0, 2.0) not in got.content, "served the weights that spiked"


async def test_reseeded_group_receives_reseed_header_on_sync_fetch(client, tmp_path):
    """Sprint H: A reseeded group receives x-dscp-reseed: 1 on GET /sync/{outer_step}."""
    from daemon.api.orchestrator import get_queue

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    groups = sorted(by_group)
    q = get_queue()
    live = q.get(job["job_id"])
    assert live is not None

    # Step 0 closes with all groups
    for g in groups:
        for node, layers in by_group[g]:
            await upload(client, job["job_id"], node, 0, 1.0, layers)

    # Mark group 1 for re-seed
    gid = groups[1]
    live.reseeded_groups.add(gid)

    node, layers = by_group[gid][0]
    resp = await client.get(
        f"/api/v1/jobs/{job['job_id']}/sync/0",
        params={"node_id": node},
    )
    assert resp.status_code == 200
    assert resp.headers.get("x-dscp-reseed") == "1"

    # And for a normal group without reseed, header is absent
    node0, layers0 = by_group[groups[0]][0]
    resp0 = await client.get(
        f"/api/v1/jobs/{job['job_id']}/sync/0",
        params={"node_id": node0},
    )
    assert resp0.status_code == 200
    assert "x-dscp-reseed" not in resp0.headers


# ───────────── checked both ways, and continued when cut (N3) ─────────────


def sha(blob: bytes) -> str:
    import hashlib

    return hashlib.sha256(blob).hexdigest()


async def test_the_averaged_weights_come_with_their_digest_and_by_range(client, tmp_path):
    """A stage whose fetch was cut asks for the rest and checks the whole.

    The digest is of the whole slice whatever range was asked for, and the slice
    is the same bytes when it is cut again for the second request - which is
    what lets a worker join a kept part to a later answer at all.
    """
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    for g in sorted(by_group):
        for node, layers in by_group[g]:
            await upload(client, job["job_id"], node, 0, 1.0 if g == 0 else 3.0, layers)

    node, _ = by_group[sorted(by_group)[0]][0]
    url = f"/api/v1/jobs/{job['job_id']}/sync/0"
    whole = await client.get(url, params={"node_id": node})
    assert whole.status_code == 200
    assert whole.headers["x-dscp-sha256"] == sha(whole.content)

    rest = await client.get(url, params={"node_id": node}, headers={"range": "bytes=100-"})
    assert rest.status_code == 206
    assert rest.content == whole.content[100:]
    assert rest.headers["x-dscp-sha256"] == sha(whole.content)


async def test_a_sync_upload_that_is_not_the_bytes_it_declared_is_refused(client, tmp_path):
    """Refused before the file has its name, so no outer step can read it.

    These weights are averaged into what every other group then trains from.
    """
    from daemon.api.orchestrator import _shard_dir

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    node, layers = by_group[sorted(by_group)[0]][0]
    blob = weights(layers, 1.0)
    url = f"/api/v1/jobs/{job['job_id']}/sync/0"

    r = await client.post(url, params={"node_id": node}, content=blob,
                          headers={"x-dscp-sha256": sha(b"other bytes")})
    assert r.status_code == 422 and "SHA-256" in r.text
    assert list(_shard_dir(job["job_id"]).iterdir()) == []

    # The digest becomes part of a file name: it is one, or it is refused.
    r = await client.post(url, params={"node_id": node}, content=blob,
                          headers={"x-dscp-sha256": "not-a-digest"})
    assert r.status_code == 422
    assert list(_shard_dir(job["job_id"]).iterdir()) == []

    r = await client.post(url, params={"node_id": node}, content=blob,
                          headers={"x-dscp-sha256": sha(blob)})
    assert r.status_code == 200 and r.json()["bytes"] == len(blob)


async def test_a_sync_upload_that_was_cut_is_finished_from_where_it_stopped(client, tmp_path):
    """What arrived is kept, the sender asks how much, and sends the rest.

    Over campus Wi-Fi a shard at 1.7B is minutes, and a lid closing in the last
    seconds used to cost the group the whole outer step: there was one try.
    """
    from fastapi import HTTPException
    from starlette.requests import ClientDisconnect

    from daemon.api import orchestrator as api

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    node, layers = by_group[sorted(by_group)[0]][0]
    blob = weights(layers, 1.0)
    half = len(blob) // 2
    dest = api._shard_dir(job["job_id"]) / f"sync-{node}.safetensors"
    named = {"x-dscp-sha256": sha(blob)}

    class Cut:
        """A request whose connection goes away after half the body."""

        headers = {**named, "content-length": str(len(blob))}

        async def stream(self):
            yield blob[:half]
            raise ClientDisconnect()

    # Said as a refusal nobody will read, not raised as a server error: a cut
    # is the ordinary way a transfer ends here.
    with pytest.raises(HTTPException):
        await api._stream_to_file(Cut(), dest, 1 << 30)  # type: ignore[arg-type]
    assert not dest.exists(), "half a shard has the shard's name"

    url = f"/api/v1/jobs/{job['job_id']}/sync/0"
    total = len(blob)
    asked = await client.post(
        url, params={"node_id": node},
        headers={**named, "content-range": f"bytes */{total}"},
    )
    assert asked.json() == {"held": half}

    # Continued from the wrong place: told what is held, and nothing is lost.
    wrong = await client.post(
        url, params={"node_id": node}, content=blob[half + 1:],
        headers={**named, "content-range": f"bytes {half + 1}-{total - 1}/{total}"},
    )
    assert wrong.status_code == 409 and wrong.json()["detail"] == {"held": half}

    rest = await client.post(
        url, params={"node_id": node}, content=blob[half:],
        headers={**named, "content-range": f"bytes {half}-{total - 1}/{total}"},
    )
    assert rest.status_code == 200, rest.text
    assert rest.json()["bytes"] == total
    assert dest.read_bytes() == blob
    assert [p.name for p in dest.parent.iterdir() if p.suffix == ".part"] == []


async def test_a_resumed_sync_times_only_the_bytes_it_carried(client, tmp_path, monkeypatch):
    """O16. A resumed upload's size is the whole file's, and the half sent before
    the cut took none of this request's time: counted, a cut link would read as
    twice as fast as it is."""
    from fastapi import HTTPException
    from starlette.requests import ClientDisconnect

    from daemon.api import orchestrator as api

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    node, layers = by_group[sorted(by_group)[0]][0]
    blob = weights(layers, 1.0)
    half = len(blob) // 2
    named = {"x-dscp-sha256": sha(blob)}

    class Cut:
        headers = {**named, "content-length": str(len(blob))}

        async def stream(self):
            yield blob[:half]
            raise ClientDisconnect()

    with pytest.raises(HTTPException):
        await api._stream_to_file(  # type: ignore[arg-type]
            Cut(), api._shard_dir(job["job_id"]) / f"sync-{node}.safetensors", 1 << 30,
        )
    timed: list[int] = []
    monkeypatch.setattr(api._registry, "record_upload", lambda n, size, s: timed.append(size))
    rest = await client.post(
        f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": node}, content=blob[half:],
        headers={**named, "content-range": f"bytes {half}-{len(blob) - 1}/{len(blob)}"},
    )
    assert rest.status_code == 200, rest.text
    assert timed == [len(blob) - half]


async def test_a_part_kept_for_other_bytes_is_not_what_a_new_upload_continues(client, tmp_path):
    """One part per destination, named by its digest."""
    from fastapi import HTTPException
    from starlette.requests import ClientDisconnect

    from daemon.api import orchestrator as api

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    node, layers = by_group[sorted(by_group)[0]][0]
    old, new = weights(layers, 1.0), weights(layers, 2.0)
    dest = api._shard_dir(job["job_id"]) / f"sync-{node}.safetensors"

    class Cut:
        headers = {"x-dscp-sha256": sha(old)}

        async def stream(self):
            yield old[:50]
            raise ClientDisconnect()

    with pytest.raises(HTTPException):
        await api._stream_to_file(Cut(), dest, 1 << 30)  # type: ignore[arg-type]

    url = f"/api/v1/jobs/{job['job_id']}/sync/0"
    asked = await client.post(
        url, params={"node_id": node},
        headers={"x-dscp-sha256": sha(new), "content-range": f"bytes */{len(new)}"},
    )
    assert asked.json() == {"held": 0}
    r = await client.post(url, params={"node_id": node}, content=new,
                          headers={"x-dscp-sha256": sha(new)})
    assert r.status_code == 200
    assert dest.read_bytes() == new
    assert [p.name for p in dest.parent.iterdir() if p.suffix == ".part"] == []


async def test_an_adapter_upload_is_checked_and_asked_about_the_same_way(client, tmp_path):
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    node, layers = by_group[sorted(by_group)[0]][0]
    blob = weights(layers, 1.0)
    url = f"/api/v1/jobs/{job['job_id']}/adapter"
    params = {"node_id": node, "step": 20}

    asked = await client.post(
        url, params=params,
        headers={"x-dscp-sha256": sha(blob), "content-range": f"bytes */{len(blob)}"},
    )
    assert asked.json() == {"held": 0}
    bad = await client.post(url, params=params, content=blob,
                            headers={"x-dscp-sha256": sha(b"other bytes")})
    assert bad.status_code == 422
    good = await client.post(url, params=params, content=blob,
                             headers={"x-dscp-sha256": sha(blob)})
    assert good.status_code == 200 and good.json()["bytes"] == len(blob)


async def test_a_refused_sync_upload_leaves_no_file(client, tmp_path):
    """The body was streamed to disk before anything asked whether the machine
    held a stage, and the refusal left it there with no row to rotate it away:
    a group let go in the evening uploads anyway (D14, the sibling of
    `464e9ad`)."""
    from daemon.api import orchestrator as api

    job = await planned_job(client, tmp_path)
    await enrol(client, "outsider", tier=2)
    r = await upload(client, job["job_id"], "outsider", 0, 1.0, range(2))
    assert r.status_code == 409 and "not a stage" in r.text
    assert not (api._shard_dir(job["job_id"]) / "sync-outsider.safetensors").exists()


async def test_an_abandoned_part_is_swept_and_nothing_is_owned_after(client, tmp_path):
    """A cut upload's part is kept for the sender to continue. Names carry the
    step, so when the sender gave up, the next step's upload never replaced
    it: up to 4 GB each, for good. And every probe and every failed upload
    added an owner entry that only a success took away (D14)."""
    import os
    import time

    from fastapi import HTTPException
    from starlette.requests import ClientDisconnect

    from daemon.api import orchestrator as api

    api._part_owner.clear()
    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    node, layers = by_group[sorted(by_group)[0]][0]
    blob = weights(layers, 1.0)
    shards = api._shard_dir(job["job_id"])
    shards.mkdir(parents=True, exist_ok=True)
    stale = shards / f"adapter-{node}-20.safetensors.{'a' * 32}.part"
    stale.write_bytes(b"x" * 1000)
    hours_ago = time.time() - 2 * 3600
    os.utime(stale, (hours_ago, hours_ago))
    fresh = shards / f"adapter-{node}-40.safetensors.{'b' * 32}.part"
    fresh.write_bytes(b"x" * 1000)

    dest = shards / f"sync-{node}.safetensors"
    named = {"x-dscp-sha256": sha(blob)}

    class Cut:
        headers = {**named, "content-length": str(len(blob))}

        async def stream(self):
            yield blob[:10]
            raise ClientDisconnect()

    with pytest.raises(HTTPException):
        await api._stream_to_file(Cut(), dest, 1 << 30)  # type: ignore[arg-type]
    assert not stale.exists(), "a part nobody has written to for hours"
    assert fresh.exists(), "a part its sender may still continue"
    assert api._part_owner == {}, "a cut upload owns nothing once it has ended"

    asked = await client.post(
        f"/api/v1/jobs/{job['job_id']}/sync/0", params={"node_id": node},
        headers={**named, "content-range": f"bytes */{len(blob)}"},
    )
    assert asked.json() == {"held": 10}
    assert api._part_owner == {}, "asking how much is held owns nothing"


async def test_two_fetches_of_one_slice_keep_their_own_files(client, tmp_path, monkeypatch):
    """Each fetch wrote `slice-<node>-<step>` and removed it when its response
    ended. A cut fetch resumes by range while uvicorn is still sending the
    first to a client that has gone, and when the first ended between the
    second writing the slice and opening it, the second lost its file (D17)."""
    import asyncio
    import threading

    from daemon.api import orchestrator as api
    from daemon.coordinator import create_app

    job = await planned_job(client, tmp_path)
    by_group = stages_by_group(job)
    for g in sorted(by_group):
        for node, layers in by_group[g]:
            await upload(client, job["job_id"], node, 0, 1.0 if g == 0 else 3.0, layers)
    node, _ = by_group[sorted(by_group)[0]][0]

    second_wrote, first_ended = threading.Event(), threading.Event()
    from daemon.api import sync as sync_api

    real = sync_api.sync_fetch_to
    calls: list[Path] = []

    def fetch(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(args[-1])
        if len(calls) == 2:
            second_wrote.set()
            first_ended.wait(10)
        return out

    monkeypatch.setattr(sync_api, "sync_fetch_to", fetch)
    app = create_app()
    path = f"/api/v1/jobs/{job['job_id']}/sync/0"
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
        "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
        "query_string": f"node_id={node}".encode(), "headers": [(b"host", b"test")],
        "client": ("127.0.0.1", 1), "server": ("test", 80),
    }

    def receiver():
        asked = []

        async def receive():
            if not asked:
                asked.append(1)
                return {"type": "http.request", "body": b"", "more_body": False}
            await asyncio.Event().wait()   # the client neither sends nor leaves

        return receive

    said: dict[int, list[dict]] = {0: [], 1: []}

    def sender(i):
        async def send(message):
            if i == 0 and message["type"] == "http.response.body":
                while not second_wrote.is_set():
                    await asyncio.sleep(0.01)
            said[i].append(message)
        return send

    first = asyncio.create_task(app(dict(scope), receiver(), sender(0)))
    while not calls:
        await asyncio.sleep(0.01)
    second = asyncio.create_task(app(dict(scope), receiver(), sender(1)))
    await first
    first_ended.set()
    try:
        await asyncio.wait_for(second, timeout=20)
    except RuntimeError as exc:
        pytest.fail(f"the second fetch lost its file: {exc}")
    starts = [m for i in (0, 1) for m in said[i] if m["type"] == "http.response.start"]
    assert [m["status"] for m in starts] == [200, 200]
    body = b"".join(m.get("body", b"") for m in said[1] if m["type"] == "http.response.body")
    assert sha(body) == dict(starts[1]["headers"])[b"x-dscp-sha256"].decode()
    assert not list(api._shard_dir(job["job_id"]).glob("slice-*")), "each fetch removes its own"


async def test_a_checkpoint_upload_times_the_machine_s_uplink(client, tmp_path, monkeypatch):
    """T14b. A job with no outer sync sends the coordinator only checkpoints, so
    a link timed only from syncs was never measured for it, and its next launch
    could not size its checkpoints by the link they cross."""
    from daemon.api import orchestrator as api

    job = await planned_job(client, tmp_path)
    node, layers = next(iter(stages_by_group(job).values()))[0]
    timed: list[tuple[str, int]] = []
    monkeypatch.setattr(api._registry, "record_upload", lambda n, size, s: timed.append((n, size)))
    blob = weights(layers, 1.0)
    r = await client.post(f"/api/v1/jobs/{job['job_id']}/adapter",
                          params={"node_id": node, "step": 20}, content=blob)
    assert r.status_code == 200, r.text
    assert timed == [(node, len(blob))]
