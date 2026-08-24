"""Tests for the worker registry and the job queue.

Two behaviours carry the weight here.

Liveness must reach the solver. `topology.solve()` has no notion of a node being
gone, so it will place a pipeline stage on a machine that stopped answering two
minutes ago unless something filters first.

And D16 must actually bite: a job that only fits when volunteers happen to be
online has to be rejected, not queued in hope. That is the difference between a
queue and a gang-scheduling problem under churn.
"""

from __future__ import annotations

import pytest

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.failure import NodeHealth
from daemon.scheduler.jobs import JobQueue, JobState
from daemon.scheduler.topology import ModelProfile

GB = 1_000_000_000


def model(layers: int = 16, layer_gb: float = 0.2, hidden: int = 2048) -> ModelProfile:
    n = int(layer_gb * GB)
    return ModelProfile(
        name="test-model",
        hidden_size=hidden,
        per_layer_bytes=tuple([n] * layers),
        per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0,
        lm_head_bytes=0,
    )


def lab(i: int, vram: float = 8.0) -> WorkerReport:
    return WorkerReport(node_id=f"lab{i}", tier=1, vram_free_gb=vram, tflops=12.7)


def laptop(i: int, vram: float = 6.0) -> WorkerReport:
    return WorkerReport(node_id=f"lap{i}", tier=2, vram_free_gb=vram, tflops=10.0)


def beat(reg: WorkerRegistry, node_id: str, count: int = 10, interval: float = 30.0,
         start: float = 0.0) -> float:
    t = start
    for _ in range(count):
        t += interval
        reg.heartbeat(node_id, at=t)
    return t


def populate(reg: WorkerRegistry, reports, count: int = 10) -> float:
    for r in reports:
        reg.register(r, at=0.0)
    t = 0.0
    for r in reports:
        t = beat(reg, r.node_id, count=count)
    return t


def all_links(reg: WorkerRegistry, mb_s: float = 25.0) -> None:
    ids = list(reg._workers)  # noqa: SLF001 - test setup
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, mb_s)


# ───────────────────────── the report itself ─────────────────────────


@pytest.mark.parametrize("kwargs", [
    {"node_id": "", "tier": 1, "vram_free_gb": 8.0},
    {"node_id": "n", "tier": 3, "vram_free_gb": 8.0},
    {"node_id": "n", "tier": 1, "vram_free_gb": -1.0},
])
def test_a_nonsense_report_is_refused(kwargs):
    with pytest.raises(ValueError):
        WorkerReport(**kwargs)


# ───────────────────────── registry ─────────────────────────


def test_a_heartbeat_from_an_unregistered_node_is_refused():
    """A heartbeat carries no capabilities, so it cannot create a worker."""
    reg = WorkerRegistry()
    with pytest.raises(KeyError, match="has not registered"):
        reg.heartbeat("ghost")


def test_a_freshly_registered_worker_is_dispatchable():
    reg = WorkerRegistry()
    reg.register(lab(0), at=0.0)
    assert [p.node_id for p in reg.dispatchable_peers(now=1.0)] == ["lab0"]


def test_a_worker_that_stops_answering_is_withheld_from_the_solver():
    """The behaviour the whole registry exists for."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1)])
    assert len(reg.dispatchable_peers(now=t)) == 2
    # lab0 keeps to its rhythm; lab1 says nothing more.
    later = beat(reg, "lab0", count=10, interval=30.0, start=t)
    live = [p.node_id for p in reg.dispatchable_peers(now=later)]
    assert live == ["lab0"]


def test_a_yielded_worker_is_withheld_without_being_called_dead():
    """D18's guard fired. It stepped aside; it did not fail."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(0), laptop(1)])
    reg.set_yielded("lap1")
    assert [p.node_id for p in reg.dispatchable_peers(now=t)] == ["lab0"]
    health = {v.report.node_id: v.health for v in reg.snapshot(now=t)}
    assert health["lap1"] is NodeHealth.YIELDED


def test_a_heartbeat_can_refresh_free_vram():
    """A machine someone just logged into has less to offer than its spec."""
    reg = WorkerRegistry()
    reg.register(lab(0, vram=8.0), at=0.0)
    reg.heartbeat("lab0", vram_free_gb=2.5, at=30.0)
    assert reg.dispatchable_peers(now=30.0)[0].vram_free_gb == 2.5


def test_tier1_peers_are_only_the_lab_machines():
    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1), laptop(0), laptop(1)])
    assert sorted(p.node_id for p in reg.tier1_peers(now=t)) == ["lab0", "lab1"]
    assert len(reg.dispatchable_peers(now=t)) == 4


def test_dropping_a_worker_removes_it_from_both_halves():
    reg = WorkerRegistry()
    t = populate(reg, [lab(0)])
    reg.drop("lab0")
    assert reg.dispatchable_peers(now=t) == []
    assert reg.detector.status("lab0") is NodeHealth.UNKNOWN


# ───────────────────────── links ─────────────────────────


def test_a_link_measurement_must_be_positive():
    """Absence of a measurement is not the same as a throughput of zero."""
    reg = WorkerRegistry()
    with pytest.raises(ValueError, match="absence is not zero"):
        reg.record_link("a", "b", 0.0)


def test_links_are_directional():
    """Spike 1 measured 26.6 MB/s one way and 9.8 the other between two laptops."""
    reg = WorkerRegistry()
    reg.record_link("a", "b", 26.6)
    reg.record_link("b", "a", 9.8)
    assert reg.links() == {("a", "b"): 26.6, ("b", "a"): 9.8}


def test_unmeasured_pairs_are_reported():
    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1)])
    assert set(reg.unmeasured_pairs(now=t)) == {("lab0", "lab1"), ("lab1", "lab0")}
    reg.record_link("lab0", "lab1", 25.0)
    assert reg.unmeasured_pairs(now=t) == [("lab1", "lab0")]


# ───────────────────────── admission (D16) ─────────────────────────


def test_a_job_is_rejected_when_no_lab_machine_is_online():
    reg = WorkerRegistry()
    t = populate(reg, [laptop(0), laptop(1), laptop(2), laptop(3)])
    all_links(reg)
    q = JobQueue(reg)
    job = q.admit(q.submit("m", model()), now=t)
    assert job.state is JobState.REJECTED
    assert "Tier 1" in job.reason


def test_a_job_that_only_fits_with_volunteers_is_rejected(): 
    """The heart of D16.

    Four laptops would hold this model comfortably. One lab machine cannot. The
    job is refused rather than queued, because needing volunteers present at a
    particular moment is gang scheduling under churn, and it fails at the worst
    possible time rather than at submission.
    """
    reg = WorkerRegistry()
    t = populate(reg, [lab(0, vram=4.0), laptop(0, vram=8.0), laptop(1, vram=8.0),
                       laptop(2, vram=8.0), laptop(3, vram=8.0)])
    all_links(reg)
    q = JobQueue(reg)
    job = q.admit(q.submit("big", model(layers=32, layer_gb=0.5)), now=t)
    assert job.state is JobState.REJECTED
    assert "Tier 1 alone cannot hold" in job.reason
    assert job.plan is None


def test_a_job_within_tier1_capacity_is_admitted():
    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(4)])
    all_links(reg)
    q = JobQueue(reg)
    job = q.admit(q.submit("m", model()), now=t)
    assert job.state is JobState.ADMITTED
    assert job.anchored


# ───────────────────────── planning ─────────────────────────


def test_planning_uses_volunteers_once_the_job_is_anchored():
    """Tier 2 is acceleration, which is exactly D16's framing."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1), lab(2), lab(3),
                       laptop(0), laptop(1), laptop(2), laptop(3)])
    all_links(reg)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=t)
    assert job.state is JobState.PLANNED
    assert job.plan is not None
    placed = {s.node_id for g in job.plan.groups for s in g.stages}
    assert any(n.startswith("lap") for n in placed), "volunteers should be used"


def test_planning_never_places_work_on_a_silent_node():
    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(4)] + [laptop(0)])
    all_links(reg)
    # Every lab machine keeps beating; only the laptop goes quiet.
    later = t
    for node in ("lab0", "lab1", "lab2", "lab3"):
        later = beat(reg, node, count=10, interval=30.0, start=t)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=later)
    placed = {s.node_id for g in job.plan.groups for s in g.stages}
    assert "lap0" not in placed


def test_a_plan_over_unmeasured_links_says_so():
    """Otherwise the boundary time reads as zero, which is worse than unknown."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(4)])
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=t)
    assert job.state is JobState.PLANNED
    assert any("never been measured" in w for w in job.warnings)
    assert job.plan.slowest_boundary_seconds() == float("inf")


def test_submitting_does_not_plan_anything_on_its_own():
    reg = WorkerRegistry()
    q = JobQueue(reg)
    job = q.submit("m", model())
    assert job.state is JobState.QUEUED
    assert job.plan is None
    assert q.get(job.job_id) is job
    assert q.all() == [job]


def test_a_rejected_job_stays_rejected_when_planned():
    reg = WorkerRegistry()
    t = populate(reg, [laptop(0)])
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=t)
    assert job.state is JobState.REJECTED
    assert job.plan is None
