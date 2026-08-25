"""Tests for the dispatcher loop.

The question that shapes this file is when a plan may be moved. Re-planning a
job nobody has picked up costs nothing. Re-planning one whose worker is already
loading weights strands that worker on layers no one will send activations to,
and it will not complain, because a stage loading a model reports nothing for a
cold minute either way.
"""

from __future__ import annotations

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.dispatch import Dispatcher
from daemon.scheduler.jobs import JobQueue, JobState
from daemon.scheduler.topology import ModelProfile

GB = 1_000_000_000


def model(layers: int = 16, layer_gb: float = 0.2) -> ModelProfile:
    n = int(layer_gb * GB)
    return ModelProfile(
        name="test-model", hidden_size=2048,
        per_layer_bytes=tuple([n] * layers), per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0, lm_head_bytes=0,
    )


def beat(reg: WorkerRegistry, ids: list[str], upto: float, start: float = 0.0) -> None:
    t = start
    while t < upto:
        t += 30.0
        for n in ids:
            reg.heartbeat(n, at=t)


def pool(n: int = 4, upto: float = 300.0) -> tuple[WorkerRegistry, list[str]]:
    reg = WorkerRegistry()
    ids = [f"lab{i}" for i in range(n)]
    for i, node in enumerate(ids):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{10 + i}"),
            at=0.0,
        )
    beat(reg, ids, upto)
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, 25.0)
    return reg, ids


def planned(now: float = 300.0):
    reg, ids = pool(upto=now)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=now)
    assert job.state is JobState.PLANNED
    return Dispatcher(reg, q), q, job, reg, ids


# ───────────────────────── planning what can be planned ─────────────────────


def test_an_idle_pass_reports_that_it_did_nothing():
    d, _, _, _, _ = planned()
    assert d.tick(now=300.0).acted is False


def test_a_job_admitted_but_never_planned_is_planned_when_it_can_be():
    """Admission proved it fits Tier 1. Planning it onto the wider pool later is
    acceleration, not the queuing in hope that D16 forbids."""
    reg, ids = pool(upto=300.0)
    q = JobQueue(reg)
    job = q.submit("m", model())
    q.admit(job, now=300.0)
    assert job.state is JobState.ADMITTED
    report = Dispatcher(reg, q).tick(now=300.0)
    assert report.planned == [job.job_id]
    assert job.state is JobState.PLANNED


def test_a_job_that_cannot_be_admitted_is_not_kept_around_hoping():
    """D16. A job only feasible when volunteers happen to be online is a gang
    scheduling problem under churn, and it fails at the worst moment."""
    reg = WorkerRegistry()
    q = JobQueue(reg)
    job = q.submit("m", model())
    Dispatcher(reg, q).tick(now=300.0)
    assert job.state is JobState.REJECTED


# ───────────────────────── when a plan may move ─────────────────────────


def test_a_plan_nobody_fetched_is_replanned_when_a_worker_goes_quiet():
    d, q, job, reg, ids = planned()
    before = {s.node_id for s in job.plan.groups[0].stages}
    # A replacement joins, so there is somewhere for the work to go.
    reg.register(WorkerReport(node_id="lab4", tier=1, vram_free_gb=8.0,
                              tflops=12.7, host="192.168.10.99"), at=300.0)
    # Everyone keeps beating except one, which drops out of the dispatchable set.
    beat(reg, [n for n in ids if n != ids[0]] + ["lab4"], upto=900.0, start=300.0)
    for a in [*ids, "lab4"]:
        for b in [*ids, "lab4"]:
            if a != b:
                reg.record_link(a, b, 25.0)
    report = d.tick(now=900.0)
    assert report.replanned == [job.job_id]
    assert {s.node_id for s in job.plan.groups[0].stages} != before


def test_a_plan_a_worker_has_already_fetched_is_left_alone():
    """That worker is loading weights, which is a cold minute of silence, and
    moving the plan would leave it computing layers nobody feeds."""
    d, q, job, reg, ids = planned()
    q.assignment_for(ids[0], reg, at=300.0)   # a worker picks the job up
    before = {s.node_id for s in job.plan.groups[0].stages}
    beat(reg, [n for n in ids if n != ids[1]], upto=600.0, start=300.0)
    d.tick(now=600.0)
    assert {s.node_id for s in job.plan.groups[0].stages} == before
    assert job.state is JobState.PLANNED


def test_a_worker_that_took_a_job_and_never_started_it_fails_the_job():
    d, q, job, reg, ids = planned()
    q.assignment_for(ids[0], reg, at=300.0)
    d.tick(now=300.0 + d.start_within_s + 1)
    assert job.state is JobState.FAILED
    assert "never" in job.reason or "no stage reported" in job.reason


# ───────────────────────── noticing a run that died ─────────────────────────


def test_a_running_job_that_goes_quiet_is_failed_and_says_which_stage():
    """Not recovered. D13 puts recovery on warm standbys with shards already
    paged in, and there are none, so saying so beats showing `running` forever."""
    d, q, job, reg, ids = planned()
    nodes = [s.node_id for s in job.progress.stages.values()]
    q.record_progress(job, nodes[0], [{"event": "step", "step": 0}], at=300.0)
    assert job.state is JobState.RUNNING
    report = d.tick(now=300.0 + d.stall_after_s + 1)
    assert job.state is JobState.FAILED
    assert report.failed[0][0] == job.job_id
    assert nodes[1] in job.reason


def test_a_running_job_that_is_still_reporting_is_left_alone():
    d, q, job, reg, ids = planned()
    nodes = [s.node_id for s in job.progress.stages.values()]
    q.record_progress(job, nodes[0], [{"event": "step", "step": 0}], at=300.0)
    assert d.tick(now=300.0 + 1).acted is False
    assert job.state is JobState.RUNNING


def test_a_finished_job_is_never_touched_again():
    d, q, job, reg, ids = planned()
    for n in [s.node_id for s in job.progress.stages.values()]:
        q.record_progress(job, n, [{"event": "done", "steps": 4}])
    assert job.state is JobState.DONE
    assert d.tick(now=1e9).acted is False
    assert job.state is JobState.DONE


def test_one_bad_job_does_not_stop_the_loop_seeing_the_others():
    """A tick raising would leave every other job unwatched, which is the
    failure that matters: nobody notices the pool has died."""
    d, q, job, reg, ids = planned()
    job.plan = None                        # a shape tick() has to survive
    assert d.tick(now=300.0) is not None
