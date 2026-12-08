"""A machine whose pre-training sync the other groups cannot cover (RELAYED_MACHINE 3.2).

On the pilot node-a reached the coordinator through a relay at about 0.27
MB/s. A LoRA adapter's share of a sync is seconds there; a pre-training
share is minutes to an hour. D35 hides a slow sync by giving the other groups
more updates a step while they wait, up to `RATE_CAP`; past that they stand
idle at every barrier. These tests hold the planner to the measured link: such
a machine is left out of a pre-training job's new groups, its group is dropped
while a group without one remains, and a fine-tuning job still takes it.
"""

from __future__ import annotations

import sys
import time
from array import array

import pytest

from daemon.data.leases import Ledger
from daemon.models.adapter import Tensor, write
from daemon.models.diloco import from_floats
from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import JobQueue, JobState
from daemon.scheduler.outer import accept_sync
from daemon.scheduler.topology import ModelProfile
from daemon.store.sqlite import Store

GB = 1_000_000_000
LAYERS = 8
# Floats a tensor, so a layer's share of a sync is about a megabyte (two
# tensors of 128k floats), and a stage of eight layers about eight.
WIDTH = 131_072
# A step's time, so the interval is 20 x 3 s and D35 can cover up to
# 20 x (8 x 3 - 3) = 420 s of another group's sync.
STEP_MS = 3000.0
COVERED_S = 20 * (8 * STEP_MS - STEP_MS) / 1000
# 2 x 8.4 MB up and back: about 84 s at this rate, inside 420 s ...
FAST_MB_S = 0.2
# ... and about 1680 s at this one, the relay's order.
SLOW_MB_S = 0.01

CLOCK = time.monotonic()


@pytest.fixture(autouse=True)
def _fresh_clock(monkeypatch):
    """The registry runs on `time.monotonic()`; see test_elastic_admission."""
    monkeypatch.setattr(sys.modules[__name__], "CLOCK", time.monotonic() - 120.0)


def model() -> ModelProfile:
    n = int(0.3 * GB)
    return ModelProfile(
        name="test-model", hidden_size=2048,
        per_layer_bytes=tuple([n] * LAYERS), per_layer_kv_bytes=tuple([0] * LAYERS),
        embedding_bytes=0, lm_head_bytes=0,
    )


def beat(reg: WorkerRegistry, ids: list[str], upto: float, start: float) -> None:
    t = start
    while t < upto:
        t += 30.0
        for n in ids:
            reg.heartbeat(n, at=t)


def enrol(reg: WorkerRegistry, ids: list[str]) -> None:
    for i, node in enumerate(ids):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{10 + i}"),
            at=CLOCK - 300.0,
        )
    beat(reg, ids, CLOCK + 120.0, CLOCK - 300.0)


def weights(layers: range) -> bytes:
    return write([
        Tensor(
            name=f"model.layers.{i}.mlp.{ab}.weight", dtype="F32", shape=(1, WIDTH),
            data=from_floats(array("f", [1.0] * WIDTH), "F32"),
        )
        for i in layers for ab in ("up", "down")
    ])


def timed(reg: WorkerRegistry, node: str, mb_s: float) -> None:
    """The coordinator's timing of this machine's uploads, as an earlier sync left it."""
    reg.record_upload(node, 8_000_000, 8.0 / mb_s)


def running(tmp_path, mode: str = "pretrain", spares: tuple[str, ...] = ()):
    """Two one-stage groups, stepping at STEP_MS, with spares that joined after the plan."""
    reg = WorkerRegistry()
    enrol(reg, ["lab0", "lab1"])
    q = JobQueue(reg, Store(tmp_path / "t.db"))
    job = q.plan(q.submit("m", model(), dtype="bfloat16", mode=mode, init="scratch",
                          sync_codec="none"), now=CLOCK)
    assert job.state is JobState.PLANNED, job.reason
    assert [len(g.stages) for g in job.plan.groups] == [1, 1]
    job.corpus_windows = 10_000
    q._save_ledger(job, Ledger(total=10_000))
    for node in job.progress.stages:
        q.record_progress(job, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            *({"event": "step", "step": s, "ms": STEP_MS, "loss": 1.5} for s in range(1, 6)),
        ])
    for g in job.plan.groups:
        q.lease_for(job, g.group_id, g.stages[0].node_id, at=CLOCK + 120.0)
    enrol(reg, list(spares))
    return q, job, reg


def close_step(q: JobQueue, job, outer_step: int = 0) -> None:
    for g in list(job.plan.groups):
        for s in g.stages:
            accept_sync(q, job, s.node_id, weights(range(s.layer_start, s.layer_end)),
                        outer_step, at=CLOCK + 120.0)


def nodes(job) -> set[str]:
    return {s.node_id for g in job.plan.groups for s in g.stages}


def test_a_machine_whose_sync_the_others_cannot_cover_is_not_admitted(tmp_path):
    q, job, reg = running(tmp_path, spares=("laptop",))
    timed(reg, "laptop", SLOW_MB_S)
    close_step(q, job)

    assert q.sync_step(job) == 1
    assert "laptop" not in nodes(job)
    ok, why = q.try_admit_group(job, now=CLOCK + 120.0)
    assert not ok
    assert "laptop sends the coordinator 0.01 MB/s" in why
    assert f"for {COVERED_S:.0f} s while they wait" in why


def test_a_machine_d35_can_cover_is_admitted(tmp_path):
    """A slower link than its groups' is not a reason: the others train on."""
    q, job, reg = running(tmp_path, spares=("laptop",))
    timed(reg, "laptop", FAST_MB_S)
    close_step(q, job)

    assert "laptop" in nodes(job)


def test_a_machine_nobody_has_timed_is_admitted(tmp_path):
    q, job, _ = running(tmp_path, spares=("laptop",))
    close_step(q, job)

    assert "laptop" in nodes(job)


def test_a_machine_judged_slow_hours_ago_is_tried_again(tmp_path):
    """Its person may have opened a direct path since (RELAYED_MACHINE 3.1)."""
    q, job, reg = running(tmp_path, spares=("laptop",))
    reg.record_upload("laptop", 8_000_000, 8.0 / SLOW_MB_S, at=time.monotonic() - 7 * 3600)
    close_step(q, job)

    assert "laptop" in nodes(job)


def test_a_fine_tuning_job_takes_the_slow_machine(tmp_path):
    """Its share is an adapter, which a relay carries in seconds."""
    q, job, reg = running(tmp_path, mode="lora", spares=("laptop",))
    timed(reg, "laptop", SLOW_MB_S)
    close_step(q, job)

    assert "laptop" in nodes(job)


def test_another_spare_is_admitted_in_the_slow_machine_s_place(tmp_path):
    q, job, reg = running(tmp_path, spares=("laptop", "lab2"))
    timed(reg, "laptop", SLOW_MB_S)
    # The planner's own choice, with nothing timed, is the laptop.
    reg.register(WorkerReport(node_id="laptop", tier=1, vram_free_gb=12.0, tflops=40.0,
                              host="192.168.10.30"), at=CLOCK + 120.0)
    close_step(q, job)

    assert "lab2" in nodes(job) and "laptop" not in nodes(job)


def test_a_group_whose_sync_the_others_cannot_cover_is_dropped_at_the_close(tmp_path):
    q, job, reg = running(tmp_path)
    timed(reg, "lab1", SLOW_MB_S)
    stage = q.stage_held(job, "lab1")
    close_step(q, job)

    assert nodes(job) == {"lab0"}
    # The reply to its upload still says why, though its group is gone.
    said = q.sync_reading(job, stage)
    assert said is not None and said["slow"] is True
    assert said["mb_s"] == SLOW_MB_S and said["covered_s"] == COVERED_S
    # And it is not taken back at the same boundary.
    assert q.try_admit_group(job, now=CLOCK + 120.0)[0] is False


def test_a_slow_group_on_its_last_miss_is_dropped_for_its_link(tmp_path, caplog):
    """A relayed machine misses syncs because it is slow, so its second miss
    and its timing come together. The close dropped it for the misses first,
    and the job said "it missed consecutive outer syncs" where it could have
    named the link and its speed (netns_chaos scenario 12, 2026-11-08)."""
    import logging

    q, job, reg = running(tmp_path)
    timed(reg, "lab1", SLOW_MB_S)
    gid = q.group_of(job, "lab1")
    q.excuse_group(job, gid, why="lab1 sends slowly")
    job.group_missed_syncs[gid] = job.max_missed_syncs - 1
    lab0 = q.stage_held(job, "lab0")
    with caplog.at_level(logging.INFO, logger="dscp.audit"):
        accept_sync(q, job, "lab0", weights(range(lab0.layer_start, lab0.layer_end)), 0,
                    at=CLOCK + 120.0)

    assert nodes(job) == {"lab0"}
    why = [r.dscp_fields["why"] for r in caplog.records if r.getMessage() == "group dropped"]
    assert len(why) == 1, why
    assert why[0].startswith("lab1 sends the coordinator") and "MB/s" in why[0], why


def test_a_slow_group_is_kept_when_the_only_fast_one_leaves_at_the_same_close(tmp_path):
    """The slow-sync drop counted a group the missed-syncs drop removes in
    the next statement as the one that remains, so a slow group that
    arrived and a fast group at its last miss both went, and the job was
    left with none (review of 30a8eccb, 2026-11-08)."""
    q, job, reg = running(tmp_path)
    timed(reg, "lab0", SLOW_MB_S)
    gid = q.group_of(job, "lab1")
    job.group_missed_syncs[gid] = job.max_missed_syncs - 1
    lab0 = q.stage_held(job, "lab0")
    accept_sync(q, job, "lab0", weights(range(lab0.layer_start, lab0.layer_end)), 0,
                at=CLOCK + 120.0)
    # Past the step's deadline: the close goes over whoever arrived.
    from daemon.scheduler.outer import close_stalled_sync

    closed = close_stalled_sync(q, job, 0, at=CLOCK + 100_000.0)

    assert closed["closed"] and closed["dropped_groups"] == [gid]
    # The slow group is the job now; lab1, still here, may come back as a new one.
    assert "lab0" in nodes(job)


def test_groups_that_are_all_slow_keep_each_other(tmp_path):
    """Each sends over its own link at once: nobody waits on anybody."""
    q, job, reg = running(tmp_path)
    timed(reg, "lab0", SLOW_MB_S)
    timed(reg, "lab1", SLOW_MB_S)
    close_step(q, job)

    assert nodes(job) == {"lab0", "lab1"}


def test_a_new_plan_leaves_the_slow_machine_out_and_says_so(tmp_path):
    q, job, reg = running(tmp_path, spares=("lab2",))
    close_step(q, job)
    # Measured after the close, so the plan is the first to judge it.
    timed(reg, "lab1", SLOW_MB_S)
    q.plan(job, now=CLOCK + 120.0)

    assert "lab1" not in nodes(job)
    assert any(w.startswith("left out: lab1 sends the coordinator") for w in job.warnings)


def test_a_new_plan_keeps_slow_machines_when_nothing_fits_without_them(tmp_path):
    """A job that syncs slowly is better than one that does not run."""
    q, job, reg = running(tmp_path)
    close_step(q, job)
    timed(reg, "lab0", SLOW_MB_S)
    timed(reg, "lab1", SLOW_MB_S)
    q.plan(job, now=CLOCK + 120.0)

    assert job.state is JobState.PLANNED, job.reason
    assert nodes(job) == {"lab0", "lab1"}
    assert not any(w.startswith("left out") for w in job.warnings)
