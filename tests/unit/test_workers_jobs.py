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

from pathlib import Path

import pytest

from daemon.node.workers import PROBING_S, WorkerRegistry, WorkerReport
from daemon.scheduler.assignments import assignments_for_plan
from daemon.scheduler.failure import NodeHealth
from daemon.scheduler.jobs import (
    LINK_WAIT_S,
    MAX_CHECKPOINT_DOUBLINGS,
    JobQueue,
    JobState,
    checkpoint_interval,
    group_mtbf_s,
    problem_now,
)
from daemon.scheduler.topology import ModelProfile

GB = 1_000_000_000


def model(layers: int = 16, layer_gb: float = 1.8, hidden: int = 2048) -> ModelProfile:
    """Heavy enough to need every stage of a four-machine pool. See the note in
    tests/unit/test_dispatch.py: the solver no longer floors pipeline depth, so
    a model's weight is what decides how many stages it gets."""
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


def test_a_machine_s_uplink_is_timed_from_its_uploads():
    """O16: nothing probes a machine's link to the coordinator, and every outer
    step crosses it. The pilot's laptop reaches node-c through a relay at about
    half a megabyte a second; a 10.6 MB sync takes it some twenty seconds."""
    reg = WorkerRegistry()
    assert reg.uplink_of("a") is None
    reg.record_upload("a", 10_656_432, 21.0)
    assert reg.uplink_of("a") == pytest.approx(0.507, abs=1e-3)


def test_a_small_upload_says_nothing_about_the_link():
    """Below a megabyte an upload is mostly round trips, and a relay's latency
    would read as a slow link."""
    reg = WorkerRegistry()
    reg.record_upload("a", 900, 0.13)
    assert reg.uplink_of("a") is None


def test_the_uplink_is_the_median_of_the_last_few():
    """A checkpoint sharing the link slows one upload, not the machine."""
    reg = WorkerRegistry()
    for seconds in (20.0, 20.0, 100.0, 20.0, 20.0):
        reg.record_upload("a", 10_000_000, seconds)
    assert reg.uplink_of("a") == pytest.approx(0.5)
    for _ in range(5):
        reg.record_upload("a", 10_000_000, 5.0)
    assert reg.uplink_of("a") == pytest.approx(2.0), "older uploads should age out"


def test_a_link_timed_hours_ago_is_not_this_link():
    """A laptop's link is the network it is on now, and a machine left out of
    pre-training for a slow one sends no sync to time it again: after its
    person opens a direct path it would be refused for good (RELAYED_MACHINE
    3.1). Six hours on, it is unknown, and tried."""
    reg = WorkerRegistry()
    reg.record_upload("a", 10_000_000, 20.0, at=1000.0)
    assert reg.uplink_of("a", now=1000.0 + 6 * 3600) == pytest.approx(0.5)
    assert reg.uplink_of("a", now=1001.0 + 6 * 3600) is None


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
    # And as the catalogue says it, which is what the job's page shows.
    assert problem_now(job)["code"] == "job-needs-lab"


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
    said = problem_now(job)
    assert said["code"] == "job-too-large" and said["kind"] == "cannot-run"
    assert said["sentence"] == (
        "test-model needs 16.0 GB of GPU memory, and 3.3 GB is free across the 1 machine it could run on."
    )
    assert "{" not in said["sentence"] + said["remedy"]


def test_rejection_problem_populated_when_discrete_stage_exceeds_vram():
    """Reproduce 3825a6a76ff2: a model fits _min_stages on total bytes, but
    discrete stage allocation exceeds usable VRAM. The rejection must carry
    code 'job-too-large' and a catalogue sentence, not an empty problem."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(0, vram=3.50)])  # 3.50 - 0.70 = 2.80 GB usable
    q = JobQueue(reg)
    # Total model weights = 2.46 + 0.08 + 0.05 = 2.59 GB (fits _min_stages),
    # but discrete stage adds activations and head -> 2.83 GB > 2.80 GB.
    m = ModelProfile(
        name="SmolLM2-360M",
        hidden_size=2048,
        per_layer_bytes=(int(2.46 * 1e9),),
        per_layer_kv_bytes=(0,),
        embedding_bytes=int(0.08 * 1e9),
        lm_head_bytes=int(0.05 * 1e9),
        activation_bytes_per_token=58593,
    )
    job = q.admit(q.submit("repro", m), now=t)
    assert job.state is JobState.REJECTED
    said = problem_now(job)
    assert said is not None, "problem must not be empty on discrete stage overflow"
    assert said["code"] == "job-too-large"
    assert said["kind"] == "cannot-run"
    assert "2.83 GB" in said["sentence"]
    assert "2.80 GB" in said["sentence"]
    assert "1 machine" in said["sentence"]
    assert "{" not in said["sentence"] + said["remedy"]


def test_a_stage_over_its_card_is_said_as_the_whole_pool_s_need_and_room():
    """A 7B across a 12 GB and a 6 GB card read "needs 12.0 GB, and 10.9 GB is
    free across the 2 machines": one stage beside one card, said as the pool."""
    from daemon.scheduler.topology import Peer, TopologyError, _assign_layers

    # The embedding alone is over the first machine's card: no layer moved
    # anywhere fixes that stage, though the two cards hold the model.
    m = ModelProfile(
        name="Wide-vocab",
        hidden_size=4096,
        per_layer_bytes=(int(0.1 * 1e9),) * 8,
        per_layer_kv_bytes=(0,) * 8,
        embedding_bytes=int(5.0 * 1e9),
        lm_head_bytes=int(0.1 * 1e9),
        activation_bytes_per_token=0,
    )
    small, big = Peer("node-a", 1, 5.3, 12.7), Peer("node-c", 1, 11.9, 30.9)
    with pytest.raises(TopologyError) as got:
        _assign_layers(m, [small, big], 0)
    # Both cards' room, 4.6 + 11.2, not the first card's alone.
    assert got.value.fields["have"] == "15.8 GB", got.value.fields
    assert got.value.fields["machines"] == "2 machines"


def test_rejection_problem_populated_when_no_machines_left_to_plan():
    """An admitted job that has no machines left when planning must carry code
    'job-no-machines' and the catalogue sentence."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(0, vram=8.0)])
    q = JobQueue(reg)
    job = q.admit(q.submit("m", model(layers=1, layer_gb=1.0)), now=t)
    assert job.state is JobState.ADMITTED
    # Advance time beyond heartbeat timeout so the node is no longer dispatchable
    job = q.plan(job, now=t + 100.0, soft=False)
    assert job.state is JobState.REJECTED
    said = problem_now(job)
    assert said["code"] == "job-no-machines"
    assert said["kind"] == "cannot-run"
    assert said["sentence"] == "No machine in the pool is online to run this job."
    assert said["remedy"] == "Bring a machine in: dscp coordinator invite"


def test_rejection_problem_populated_when_disk_shortfall(tmp_path, monkeypatch):
    """A full-weight run that exceeds orchestrator disk must carry code
    'job-no-disk' and the catalogue sentence."""
    import dataclasses
    import shutil as shutil_mod
    from collections import namedtuple

    from daemon.store.sqlite import Store

    Usage = namedtuple("Usage", "total used free")
    store = Store(tmp_path / "o.db")
    reg = WorkerRegistry()
    t = populate(reg, [lab(0, vram=8.0)])
    q = JobQueue(reg, store)
    prof = dataclasses.replace(model(layers=1, layer_gb=1.0), weight_bytes_per_param=2.0)
    monkeypatch.setattr(shutil_mod, "disk_usage", lambda p: Usage(0, 0, 1_000_000))
    job = q.plan(q.submit("m", prof, dtype="bfloat16", mode="pretrain"), now=t)
    assert job.state is JobState.REJECTED
    said = problem_now(job)
    assert said["code"] == "job-no-disk"
    assert said["kind"] == "one-action"
    assert "coordinator's disk" in said["sentence"]
    assert "Free space" in said["remedy"]


def test_rejection_problem_populated_when_insufficient_credit():
    """A job submitted with insufficient credit past the overdraft floor must
    carry code 'job-no-credit' and the catalogue sentence."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(i, vram=8.0) for i in range(4)])
    all_links(reg)
    q = JobQueue(reg, max_overdraft=1.0)
    job = q.plan(q.submit("m", model(), submitter_id="broke"), now=t)
    assert job.state is JobState.REJECTED
    said = problem_now(job)
    assert said["code"] == "job-no-credit"
    assert said["kind"] == "one-action"
    assert "broke holds 0.00 credits" in said["sentence"]
    assert "Lend a machine" in said["remedy"]


def test_a_problem_stands_only_while_it_is_still_the_reason(tmp_path):
    """A job refused for now and placed later must not go on showing why it
    once could not be, and a restart must not lose why a job was turned away."""
    from daemon.store.sqlite import Store

    reg = WorkerRegistry()
    t = populate(reg, [laptop(0)])
    store = Store(tmp_path / "o.db")
    q = JobQueue(reg, store)
    job = q.admit(q.submit("m", model()), now=t)
    assert problem_now(job)["code"] == "job-needs-lab"

    again = JobQueue(WorkerRegistry(), Store(tmp_path / "o.db")).get(job.job_id)
    assert problem_now(again) == problem_now(job)

    job.reason = "anchored on 1 Tier 1 machine"
    assert problem_now(job) is None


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


@pytest.mark.parametrize(("gpu", "dtype", "warned"), [
    ("NVIDIA GeForce GTX 1650 Ti", "float16", True),
    ("NVIDIA GeForce GTX 1660 SUPER", "float16", True),
    ("NVIDIA GeForce GTX 1660Ti", "float16", True),
    ("NVIDIA GeForce MX450", "float16", True),
    ("NVIDIA GeForce MX550", "float16", True),
    ("NVIDIA GeForce RTX 2060", "float16", False),
    ("NVIDIA GeForce GTX 1650 Ti", "bfloat16", False),
    ("NVIDIA GeForce RTX 3060 Laptop GPU", "float16", False),
])
def test_float16_on_a_card_with_no_tensor_cores_is_warned_of(gpu, dtype, warned):
    """A GTX 16-series card has no tensor cores: its float16 matmuls ran at a
    quarter of bfloat16's speed on node-b, 39.3 s a step against 11.0, and
    nothing said so (D99, 2026-11-09)."""
    import dataclasses

    reg = WorkerRegistry()
    t = populate(reg, [dataclasses.replace(lab(i), gpu_name=gpu) for i in range(4)])
    all_links(reg)
    q = JobQueue(reg)
    job = q.submit("m", model(), dtype=dtype)
    # A dry run says what the submission will (review, 2026-11-09).
    told = [w for w in q.preview(job, now=t)["warnings"] if "tensor cores" in w]
    assert bool(told) is warned, told
    job = q.plan(job, now=t)
    assert job.state is JobState.PLANNED, job.reason
    said = [w for w in job.warnings if "tensor cores" in w]
    assert bool(said) is warned, job.warnings
    if warned:
        assert gpu in said[0] and "bfloat16" in said[0], said


@pytest.mark.parametrize(("config", "seq_len", "warned"), [
    ({"max_position_embeddings": 4096}, 8192, True),
    ({"max_position_embeddings": 4096}, 4096, False),
    ({"max_position_embeddings": 4096, "rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, 8192, False),
    ({"max_position_embeddings": 4096, "rope_scaling": {"rope_type": "default"}}, 8192, True),
    ({"text_config": {"max_position_embeddings": 4096}}, 8192, True),
    ({}, 8192, False),
])
def test_a_context_past_the_models_trained_positions_is_warned_of(config, seq_len, warned):
    """Yi-1.5-6B-Chat was trained on 4,096 positions and served at 8,192
    without a word (2026-11-09); transformers itself warns about it."""
    import json

    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(4)])
    all_links(reg)
    q = JobQueue(reg)
    job = q.submit("m", model(), seq_len=seq_len, model_config=json.dumps(config))
    told = [w for w in q.preview(job, now=t)["warnings"] if "positions" in w]
    assert bool(told) is warned, told
    job = q.plan(job, now=t)
    said = [w for w in job.warnings if "positions" in w]
    assert bool(said) is warned, job.warnings
    if warned:
        assert "8192" in said[0] and "4096" in said[0], said


def test_a_job_submitted_as_another_is_cancelled_waits_for_its_machines():
    """D115. Yi-1.5-6B-Chat serving was cancelled and submitted again ten
    seconds later; the cancelled trainers still held the cards, and the new
    job was refused as too large for the pool rather than left to wait."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(4)])
    all_links(reg)
    q = JobQueue(reg)
    first = q.plan(q.submit("m", model()), now=t)
    assert first.state is JobState.PLANNED, first.reason
    for group in first.plan.groups:
        for stage in group.stages:
            q.record_progress(first, stage.node_id, [{"event": "ready", "tokens_per_step": 512},
                                                     {"event": "step", "step": 1, "loss": 1.0}])
    q.cancel(first, "the operator stopped it")
    # The cancelled trainers have not let go yet: the cards still read busy.
    for i in range(4):
        reg.heartbeat(f"lab{i}", vram_free_gb=1.0, at=t)
    second = q.plan(q.submit("m", model()), now=t)
    assert second.state is JobState.ADMITTED, second.reason
    assert first.job_id in second.reason, second.reason
    # Each machine registers again once its trainer has gone, its card free.
    for i in range(4):
        reg.register(lab(i), at=t)
    second = q.plan(second, now=t)
    assert second.state is JobState.PLANNED, second.reason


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


# ───────────────────── assignments (what a worker launches) ─────────────────────


def planned_pool(vram: float = 8.0, laptops: int = 2):
    """Four lab machines and some laptops, planned.

    Four is the floor, not a round number: D16 admits against Tier 1 alone and
    D6 wants 4-6 stages, so a job can never be admitted on fewer lab machines
    however many volunteers are online.
    """
    reg = WorkerRegistry()
    nodes = []
    for i in range(4):
        nodes.append(f"lab{i}")
        reg.register(WorkerReport(node_id=f"lab{i}", tier=1, vram_free_gb=vram,
                                  tflops=12.7, host=f"192.168.10.{10 + i}",
                                  port=47600), at=0.0)
    for i in range(laptops):
        nodes.append(f"lap{i}")
        reg.register(WorkerReport(node_id=f"lap{i}", tier=2, vram_free_gb=vram,
                                  tflops=10.0, host=f"192.168.10.{20 + i}",
                                  port=47600), at=0.0)
    t = 0.0
    for n in nodes:
        t = beat(reg, n, count=10)
    all_links(reg)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model(layers=16, layer_gb=0.2)), now=t)
    assert job.state is JobState.PLANNED, job.reason
    return reg, q, job, t


def by_group(job, reg):
    """Assignments grouped and ordered by stage index."""
    out = {}
    for a in assignments_for_plan(job, reg):
        out.setdefault(a.group_id, []).append(a)
    return {g: sorted(v, key=lambda a: a.stage_index) for g, v in out.items()}


def test_the_ends_of_the_pipeline_have_only_one_neighbour_each():
    reg, q, job, t = planned_pool()
    for stages in by_group(job, reg).values():
        assert stages[0].upstream is None, "the first stage has nothing above it"
        assert stages[-1].downstream is None, "the last stage has nothing below it"
        for a in stages[1:-1]:
            assert a.upstream is not None and a.downstream is not None


def test_each_link_has_exactly_one_listener_and_one_dialler():
    """Two listeners and nobody connects; none and both block on a read."""
    reg, q, job, t = planned_pool()
    for stages in by_group(job, reg).values():
        for j in range(len(stages) - 1):
            down = stages[j].downstream       # stage j's end of link j
            up = stages[j + 1].upstream       # stage j+1's end of the same link
            assert down is not None and up is not None
            listeners = [x for x in (down, up) if x.listen_port is not None]
            diallers = [x for x in (down, up) if x.dial is not None]
            assert len(listeners) == 1 and len(diallers) == 1
            # And the dialler must be pointed at the port the listener opened.
            assert diallers[0].dial.endswith(f":{listeners[0].listen_port}")


def test_a_dialler_is_pointed_at_the_listener_s_registered_address():
    """Reported by the worker, not taken from the HTTP connection: behind NAT
    those differ and the wrong one is unreachable."""
    reg, q, job, t = planned_pool()
    for stages in by_group(job, reg).values():
        for j in range(len(stages) - 1):
            down, up = stages[j].downstream, stages[j + 1].upstream
            listener_stage = stages[j] if down.listen_port is not None else stages[j + 1]
            dialler = up if down.listen_port is not None else down
            assert dialler.dial.startswith(reg.report(listener_stage.node_id).host + ":")


def test_a_lab_machine_answers_rather_than_a_laptop():
    """A volunteer sits behind a firewall nobody administers, so it dials out."""
    reg, q, job, t = planned_pool(laptops=4)
    for stages in by_group(job, reg).values():
        for j in range(len(stages) - 1):
            pair = (stages[j], stages[j + 1])
            tiers = [reg.report(x.node_id).tier for x in pair]
            if 1 not in tiers:
                continue
            listener = pair[0] if pair[0].downstream.listen_port is not None else pair[1]
            assert reg.report(listener.node_id).tier == 1


def test_a_node_holding_two_links_binds_two_different_ports():
    """Otherwise the second bind fails with the port already in use."""
    reg, q, job, t = planned_pool()
    for stages in by_group(job, reg).values():
        for a in stages:
            ports = [x.listen_port for x in (a.upstream, a.downstream)
                     if x is not None and x.listen_port is not None]
            assert len(ports) == len(set(ports)), f"{a.node_id} binds {ports} twice"


def test_the_stages_tile_the_model_and_know_how_many_there_are():
    reg, q, job, t = planned_pool()
    for stages in by_group(job, reg).values():
        covered: list[int] = []
        for a in stages:
            assert a.total_stages == len(stages)
            covered.extend(range(a.layer_start, a.layer_end))
        assert covered == list(range(16))


def test_a_worker_with_no_planned_job_has_no_assignment():
    reg = WorkerRegistry()
    reg.register(WorkerReport(node_id="lab0", tier=1, vram_free_gb=8.0), at=0.0)
    q = JobQueue(reg)
    assert q.assignment_for("lab0", reg) is None


def test_an_unplanned_job_yields_no_assignments():
    reg = WorkerRegistry()
    q = JobQueue(reg)
    assert assignments_for_plan(q.submit("m", model()), reg) == []


def test_a_group_of_only_laptops_still_picks_a_deterministic_listener():
    """Admission forbids this, but the derivation must not leave a link with
    nobody answering."""
    reg = WorkerRegistry()
    for i in range(4):
        reg.register(WorkerReport(node_id=f"lap{i}", tier=2, vram_free_gb=8.0,
                                  host=f"10.0.0.{i}"), at=0.0)
    t = 0.0
    for i in range(4):
        t = beat(reg, f"lap{i}", count=10)
    all_links(reg)
    q = JobQueue(reg)
    job = q.submit("m", model())
    job.state = JobState.PLANNED
    from daemon.scheduler.topology import solve
    job.plan = solve(reg.dispatchable_peers(t), reg.links(), job.profile)
    for stages in by_group(job, reg).values():
        for j in range(len(stages) - 1):
            # With no lab machine anywhere, the upper stage answers.
            assert stages[j].downstream.listen_port is not None
            assert stages[j + 1].upstream.dial is not None


# ───────────────────── precision travels with the plan ─────────────────────


def test_the_planned_dtype_reaches_every_worker():
    """A plan is only valid for the dtype it was sized against.

    The orchestrator defaults to nf4 while the trainer used to hardcode
    float32, so a job admitted as "4 GB, fits on four laptops" would have tried
    to load 33 GB and died. The planner and the stage have to agree.
    """
    reg = WorkerRegistry()
    for i in range(4):
        reg.register(WorkerReport(node_id=f"lab{i}", tier=1, vram_free_gb=8.0,
                                  host=f"10.0.0.{i}"), at=0.0)
    t = 0.0
    for i in range(4):
        t = beat(reg, f"lab{i}", count=10)
    all_links(reg)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model(layers=16, layer_gb=0.2), dtype="bfloat16"), now=t)
    assert job.dtype == "bfloat16"
    assert {a.dtype for a in assignments_for_plan(job, reg)} == {"bfloat16"}


def test_a_group_keeps_its_machines_as_long_as_its_departure_rates_allow():
    """T14b. Any machine leaving costs the group its progress since the last
    checkpoint, so the rates add: two laptops are half of one."""
    hour = 3600.0
    assert group_mtbf_s([2]) == pytest.approx(3 * hour)
    assert group_mtbf_s([2, 2]) == pytest.approx(1.5 * hour)
    assert group_mtbf_s([1, 2]) == pytest.approx(2.4 * hour)
    assert group_mtbf_s([1, 1, 1]) == pytest.approx(4 * hour)


def test_a_checkpoint_interval_is_daly_s_on_doublings_of_twenty():
    """T14b. Twenty steps for every job wrote a 1-2B stage's weights and moments,
    gigabytes, faster than Wi-Fi could send them. Daly: sqrt(2 x cost x MTBF)."""
    hour = 3600.0
    # A 2 MB adapter sent in 0.02 s on a 1 s step: about 21 steps; stays 20.
    assert checkpoint_interval(20, 1.0, 0.02, 3 * hour) == 20
    assert checkpoint_interval(20, 1.0, 0.1, 3 * hour) == 40
    # A 1B pre-train stage: 5 GB at 25 MB/s, a 5 s step, two laptops (1.5 h).
    assert checkpoint_interval(20, 5.0, 205.0, 1.5 * hour) == 320
    # Unmeasured: the interval it starts with.
    assert checkpoint_interval(20, 0.0, 205.0, hour) == 20
    assert checkpoint_interval(20, 5.0, 0.0, hour) == 20
    assert checkpoint_interval(20, 5.0, 205.0, 0.0) == 20
    assert checkpoint_interval(20, 1e-3, 1e6, 1e9) == 20 * 2 ** MAX_CHECKPOINT_DOUBLINGS


def test_a_launch_s_readings_are_its_step_time_and_checkpoint_size(tmp_path):
    """T14b. What the next launch is sized from: the slowest group's step, and
    weights plus moments per layer from the shards the stages last sent."""
    from daemon.store.sqlite import Store

    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1)])
    q = JobQueue(reg, Store(str(tmp_path / "o.db")))
    job = q.plan(q.submit("m", model(layers=16, layer_gb=0.8), mode="pretrain"), now=t)
    assert job.state is JobState.PLANNED and job.checkpoint_every == 20, "a first launch"
    assert q._checkpoint_readings(job) == (0.0, 0.0)  # noqa: SLF001
    stages = {s.node_id: s for g in job.plan.groups for s in g.stages}
    for n in stages:
        q.record_progress(job, n, [{"event": "step", "step": 3, "ms": 5000.0}])
        for kind in ("adapter", "optimizer"):
            q.store.put_adapter(job.job_id, n, b"x" * (100 * stages[n].num_layers),
                                tensors=1, rank=0, alpha=0, targets="", step=3, kind=kind,
                                at=t)
    step_s, per_layer = q._checkpoint_readings(job)  # noqa: SLF001
    assert step_s == pytest.approx(5.0)
    assert per_layer == pytest.approx(200.0)


def test_every_stage_of_a_launch_is_sized_alike_from_the_last(tmp_path, monkeypatch):
    """T14b. One interval for the whole launch, in every assignment: stages that
    chose their own could hold no step in common among the two shards the
    store keeps of each, and a group is recoverable only at one."""
    from daemon.store.sqlite import Store

    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1)])
    q = JobQueue(reg, Store(str(tmp_path / "o.db")))
    job = q.plan(q.submit("m", model(layers=16, layer_gb=0.8), mode="pretrain"), now=t)
    assert job.sync_every == 0
    # 250 MB a layer over 2.5 MB/s, a 5 s step, two lab machines (6 h).
    monkeypatch.setattr(q, "_checkpoint_readings", lambda j: (5.0, 2.5e8))
    for n in ("lab0", "lab1"):
        reg.record_upload(n, 10_000_000, 4.0)
    job = q.plan(job, now=t)
    assert job.checkpoint_every > 20
    every = {a.checkpoint_every for a in assignments_for_plan(job, reg)}
    assert every == {job.checkpoint_every}
    # A job that syncs keeps one per sync interval, whatever was measured.
    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1)])
    q = JobQueue(reg, Store(str(tmp_path / "p.db")))
    monkeypatch.setattr(q, "_checkpoint_readings", lambda j: (5.0, 2.5e8))
    for n in ("lab0", "lab1"):
        reg.record_upload(n, 10_000_000, 4.0)
    lora = q.plan(q.submit("m", model(layers=16, layer_gb=0.8)), now=t)
    lora = q.plan(lora, now=t)
    assert lora.sync_every > 0 and lora.checkpoint_every == 20


def test_a_launch_with_nothing_measured_keeps_the_interval_the_last_one_sized(tmp_path, monkeypatch):
    """A wake after a night (uplinks are fresh for 6 h), a coordinator restart
    (step times are held in memory) or a recovery before the new launch
    reported a step has no readings, and the sized interval went back to 20:
    gigabytes every 20 steps again from each morning (review, 2026-11-08)."""
    from daemon.store.sqlite import Store

    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1)])
    q = JobQueue(reg, Store(str(tmp_path / "o.db")))
    job = q.plan(q.submit("m", model(layers=16, layer_gb=0.8), mode="pretrain"), now=t)
    monkeypatch.setattr(q, "_checkpoint_readings", lambda j: (5.0, 2.5e8))
    for n in ("lab0", "lab1"):
        reg.record_upload(n, 10_000_000, 4.0)
    job = q.plan(job, now=t)
    sized = job.checkpoint_every
    assert sized > 20

    # The next morning: the same machines, nothing measured yet.
    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1)])
    q.registry = reg
    monkeypatch.setattr(q, "_checkpoint_readings", lambda j: (0.0, 0.0))
    job = q.plan(job, now=t)
    assert job.checkpoint_every == sized
    # Measured but no uplink timed: the same.
    monkeypatch.setattr(q, "_checkpoint_readings", lambda j: (5.0, 2.5e8))
    job = q.plan(job, now=t)
    assert job.checkpoint_every == sized


def _two_labs_one_pipeline() -> tuple[WorkerRegistry, JobQueue, float]:
    """Two lab machines that hold the model only as two stages of one group."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(0), lab(1)])
    return reg, JobQueue(reg), t


def test_a_first_plan_waits_for_a_probing_machine_to_measure_its_boundary():
    """S11. A job submitted as its machines join was planned before either had
    probed the other, and two laptops on Wi-Fi with client isolation got a
    boundary that could never connect. It waits while the link is measured."""
    reg, q, t = _two_labs_one_pipeline()
    reg.probe_targets("lab0", now=t)
    job = q.plan(q.submit("m", model(layers=16, layer_gb=0.8)), now=t)
    assert job.state is JobState.ADMITTED, job.reason
    assert job.problem["code"] == "job-measures-links"
    assert "lab0 and lab1" in job.reason
    # Asked again on the next tick, with the link measured: placed.
    reg.record_link("lab0", "lab1", 25.0)
    job = q.plan(job, now=t)
    assert job.state is JobState.PLANNED
    assert job.problem == {} and not job.plan.has_unmeasured_links


def test_a_first_plan_waits_two_minutes_at_most():
    """S11. After `LINK_WAIT_S` it is placed on what is known, with the warning,
    as every job was before."""
    reg, q, t = _two_labs_one_pipeline()
    reg.probe_targets("lab0", now=t)
    job = q.submit("m", model(layers=16, layer_gb=0.8))
    job.submitted_at -= LINK_WAIT_S
    job = q.plan(job, now=t)
    assert job.state is JobState.PLANNED
    assert any("never been measured" in w for w in job.warnings)


def test_no_job_waits_for_a_measurement_nobody_will_take():
    """S11. A machine that has not asked for its probe targets lately (an
    older worker, or none of the pool probing) sends no measurement, and a
    job held for one would wait two minutes for nothing."""
    reg, q, t = _two_labs_one_pipeline()
    job = q.plan(q.submit("m", model(layers=16, layer_gb=0.8)), now=t)
    assert job.state is JobState.PLANNED
    # One that probed, but not within `PROBING_S`: gone quiet, not measuring.
    reg, q, t = _two_labs_one_pipeline()
    reg.probe_targets("lab1", now=t - PROBING_S - 1)
    job = q.plan(q.submit("m", model(layers=16, layer_gb=0.8)), now=t)
    assert job.state is JobState.PLANNED


def test_the_default_precision_is_the_one_d2_asks_for():
    """D2 makes QLoRA the default, so an unqualified job is planned at nf4."""
    reg = WorkerRegistry()
    q = JobQueue(reg)
    assert q.submit("m", model()).dtype == "nf4"


def test_a_worker_that_registers_and_dies_stops_being_dispatchable():
    """The registry exists to stop the solver placing a stage on a machine that
    is no longer answering. A worker that never beat after registering used to
    slip through: with no intervals recorded it never accrued suspicion."""
    reg = WorkerRegistry()
    reg.register(lab(0), at=0.0)
    assert [p.node_id for p in reg.dispatchable_peers(now=30.0)] == ["lab0"]
    assert reg.dispatchable_peers(now=300.0) == []


def test_a_job_is_not_admitted_against_anchors_that_have_gone_quiet():
    """D16 anchors admission on Tier 1. An anchor that stopped answering is not
    capacity, and admitting against it promises a job a machine that is gone."""
    reg = WorkerRegistry()
    for i in range(4):
        reg.register(lab(i), at=0.0)
    q = JobQueue(reg)
    assert q.plan(q.submit("m", model()), now=30.0).state is JobState.PLANNED
    assert q.plan(q.submit("m", model()), now=300.0).state is JobState.REJECTED


def test_the_machine_others_can_reach_answers_even_when_tier_says_otherwise():
    """`_link_owners` picks by tier, which is a proxy for having a reachable
    address. When a measurement contradicts the proxy, the measurement wins."""
    from daemon.scheduler.assignments import _link_owners
    from daemon.scheduler.topology import Stage

    stages = [Stage("up", 0, 4, True, False, 1), Stage("down", 4, 8, False, True, 1)]
    reports = [
        WorkerReport(node_id="up", tier=1, vram_free_gb=8.0, host="10.0.0.1", port=47600),
        WorkerReport(node_id="down", tier=1, vram_free_gb=8.0, host="10.0.0.2", port=47600),
    ]

    # Both Tier 1, so the upper stage answers and the lower dials it.
    assert _link_owners(stages, reports, {})[0][0] == 0

    # But nobody has ever reached "up", and "down" has been reached. Swap.
    assert _link_owners(stages, reports, {("up", "down"): 20.0})[0][0] == 1

    # Evidence for the tier's choice keeps it, even with evidence both ways.
    both = {("up", "down"): 20.0, ("down", "up"): 20.0}
    assert _link_owners(stages, reports, both)[0][0] == 0


def test_the_tier1_fallback_sizes_a_job_the_same_way_the_main_path_does():
    """Both paths must agree, or the fallback quietly reverts a fixed bug.

    `plan()` falls back to Tier 1 alone when the full pool cannot hold a job.
    That branch was left behind when `batch` and `microbatches` joined the job,
    so it went on sizing against weights and calling it memory - a 42%
    undercount, on the one branch taken when the pool has just shrunk.
    """
    import inspect
    import re

    from daemon.scheduler import jobs as jobs_mod

    # One call does it now, so they cannot disagree: every path plans through
    # `_solve`, and the dry run (F8) too, so it cannot disagree with them.
    for method, calls in (("plan", 2), ("admit", 1), ("preview", 3)):
        src = inspect.getsource(getattr(jobs_mod.JobQueue, method))
        assert src.count("self._solve(job, ") == calls, method
        assert not re.search(r"(?<![._])solve\(", src), f"{method} calls solve() directly"
    helper = inspect.getsource(jobs_mod.JobQueue._solve)
    for arg in ("batch=job.batch", "microbatches=job.microbatches", "mode=job.mode",
                "optimizer=job.optimizer", "recompute=job.recompute"):
        assert arg in helper, arg


def test_cancelling_a_running_job_stops_it_and_pays_for_what_it_did():
    """A cancel is terminal and settles, like a failure, because the work is real.

    What separates it from a failure is that nothing went wrong, so it must not
    be recovered: `Dispatcher.tick` skips terminal jobs, and `resume_step` is
    left alone so a re-submit starts clean rather than inheriting a half
    finished run's checkpoint.
    """
    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(4)])
    all_links(reg)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=t)
    node = next(iter(job.progress.stages))
    q.record_progress(job, node, [{"event": "ready", "tokens_per_step": 512},
                                  {"event": "step", "step": 5, "loss": 1.0}])
    assert job.state is JobState.RUNNING

    q.cancel(job, why="asked to stop")

    assert job.state is JobState.CANCELLED
    assert job.reason == "asked to stop"
    assert job.settled, "work already done is still work"
    assert job.resume_step == -1, "a cancel must not leave a resume point behind"


def test_cancelling_twice_is_not_an_error():
    """The dashboard cannot know whether the first press landed."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(4)])
    all_links(reg)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=t)

    q.cancel(job)
    first = job.reason
    q.cancel(job, why="again")

    assert job.state is JobState.CANCELLED
    assert job.reason == first, "the second cancel must not rewrite the first"


def test_a_cancelled_job_is_never_handed_to_a_worker_again():
    """Terminal states are what stop a finished job being relaunched on a poll."""
    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(4)])
    all_links(reg)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=t)
    node = next(iter(job.progress.stages))

    q.cancel(job)

    assert q.assignment_for(node, reg) is None


# ───────────── G>1: one group is the artefact, the rest are waste (#12) ─────


def two_group_job(tmp_path):
    """A job the solver split into two data-parallel groups.

    Built by hand rather than solved, because reproducing a G>1 plan needs a
    pool shape the solver only reaches sometimes, and what is under test is what
    happens *after* it does.
    """
    from daemon.models.adapter import Tensor, write
    from daemon.store.sqlite import Store

    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(1, 5)])
    queue = JobQueue(reg, Store(str(tmp_path / "o.db")))
    job = queue.submit("m", model(layers=4, layer_gb=0.1))
    queue.plan(job, now=t)

    # Two groups of two stages, holding layers 0-1 and 2-3 each.
    job.progress.stages.clear()
    for g in (0, 1):
        for i in (0, 1):
            job.progress.track(f"g{g}s{i}", group_id=g, stage_index=i)

    def shard(layers):
        return write([
            Tensor(name=f"base_model.model.layers.{n}.self_attn.q_proj.lora_{ab}.weight",
                   dtype="F32", shape=(2, 2), data=b"\x01" * 16)
            for n in layers for ab in ("A", "B")
        ])

    return queue, job, shard


def test_a_two_group_job_assembles_from_one_group(tmp_path):
    """Before this, `merge` raised `layer 0 is in shards from both ...` and
    `GET /jobs/{id}/adapter` answered 409 forever."""
    queue, job, shard = two_group_job(tmp_path)
    for g in (0, 1):
        queue.record_adapter(job, f"g{g}s0", shard([0, 1]), rank=8, alpha=16, targets="q")
        queue.record_adapter(job, f"g{g}s1", shard([2, 3]), rank=8, alpha=16, targets="q")

    blob, warnings = queue.merged_adapter(job)
    assert blob
    assert any("2 data-parallel groups" in w for w in warnings)
    assert any("group 0 was assembled" in w for w in warnings)


def test_the_redundancy_is_reported_rather_than_silent(tmp_path):
    """Silently wasting half a pool is a different bug from silently producing
    an unassemblable plan, but it is still a silent one."""
    queue, job, shard = two_group_job(tmp_path)
    for g in (0, 1):
        queue.record_adapter(job, f"g{g}s0", shard([0, 1]), rank=8, alpha=16, targets="q")
        queue.record_adapter(job, f"g{g}s1", shard([2, 3]), rank=8, alpha=16, targets="q")

    status = queue.adapter_status(job)
    assert status["assembled_from"] == 0
    assert status["redundant_groups"] == [1]
    assert status["groups"] == {0: ["g0s0", "g0s1"], 1: ["g1s0", "g1s1"]}
    assert status["complete"] is True


def test_group_zero_is_preferred_so_the_bytes_are_stable(tmp_path):
    """With nothing to distinguish the groups the arbitrary choice should at
    least be the same one twice: a job assembled twice must produce the same
    adapter."""
    queue, job, shard = two_group_job(tmp_path)
    for g in (0, 1):
        queue.record_adapter(job, f"g{g}s0", shard([0, 1]), rank=8, alpha=16, targets="q")
        queue.record_adapter(job, f"g{g}s1", shard([2, 3]), rank=8, alpha=16, targets="q")

    assert queue.merged_adapter(job)[0] == queue.merged_adapter(job)[0]
    assert queue.assemble_from(job, queue.store.adapter_shards(job.job_id))[0] == 0


def test_an_incomplete_group_zero_does_not_block_a_complete_one(tmp_path):
    """Preference, not a rule. Refusing because the preferred group is short
    while a complete one sits beside it throws away the run to honour a
    tie-break."""
    queue, job, shard = two_group_job(tmp_path)
    queue.record_adapter(job, "g0s0", shard([0, 1]), rank=8, alpha=16, targets="q")
    for i in (0, 1):
        queue.record_adapter(job, f"g1s{i}", shard([0, 1] if i == 0 else [2, 3]),
                             rank=8, alpha=16, targets="q")

    chosen, redundant = queue.assemble_from(job, queue.store.adapter_shards(job.job_id))
    assert chosen == 1 and redundant == [0]
    assert queue.merged_adapter(job)[0]


def test_no_complete_group_is_still_a_refusal(tmp_path):
    """A partial adapter loads as the untouched base for the missing layers,
    which is a different model rather than a partial result."""
    from daemon.models.adapter import AdapterError

    queue, job, shard = two_group_job(tmp_path)
    queue.record_adapter(job, "g0s0", shard([0, 1]), rank=8, alpha=16, targets="q")
    queue.record_adapter(job, "g1s0", shard([0, 1]), rank=8, alpha=16, targets="q")

    with pytest.raises(AdapterError, match="no data-parallel group"):
        queue.merged_adapter(job)


def test_a_two_group_job_can_be_recovered(tmp_path):
    """`freeze_checkpoint` returned -1 for every G>1 job, so `_recover` refused
    and the job could never be restarted either."""
    queue, job, shard = two_group_job(tmp_path)
    for g in (0, 1):
        for i, layers in ((0, [0, 1]), (1, [2, 3])):
            queue.record_adapter(job, f"g{g}s{i}", shard(layers),
                                 rank=8, alpha=16, targets="q", step=7)

    assert queue.checkpoint_step(job) == 8
    assert queue.freeze_checkpoint(job) == 8
    blob, step = queue.resume_checkpoint(job)
    assert blob and step == 8


def test_a_frozen_checkpoint_keeps_one_group_s_moments_and_not_all_of_them(tmp_path):
    """The weights were filtered to one group and the moments were not.

    Two groups that have both trained hold shards claiming the same layers, so
    merging all of them raises an overlap - which is caught, logged as
    "optimiser state incomplete", and resumed from zero moments. It is not
    incomplete. It is two groups' worth of a thing only one group's worth of
    which is wanted, and the result is that **every multi-group job on this path
    threw away the optimiser state Sprint A exists to keep**, while saying
    something else had gone wrong.
    """
    queue, job, shard = two_group_job(tmp_path)
    for g in (0, 1):
        for i, layers in ((0, [0, 1]), (1, [2, 3])):
            node = f"g{g}s{i}"
            queue.record_adapter(job, node, shard(layers),
                                 rank=8, alpha=16, targets="q", step=7)
            queue.record_adapter(job, node, shard(layers), rank=8, alpha=16,
                                 targets="q", step=7, kind="optimizer")

    assert queue.freeze_checkpoint(job) == 8
    blob, step = queue.resume_checkpoint(job, kind="optimizer")
    assert blob, "a multi-group job froze no moments at all"
    assert step == 8


def test_a_resume_from_the_sync_weights_gets_the_stage_its_own_moments(tmp_path):
    """The global weights carry no moments, and a stage keeps its own across a
    sync (`inner_moments` keep, O4). So a stage resumed at a boundary takes its
    own from the interval's last step, which is what it would have carried into
    the boundary had nothing stopped it. The pilot's rewinds started Adam at zero."""
    queue, job, shard = two_group_job(tmp_path)
    job.sync_every = 20
    queue.store.put_sync(job.job_id, outer_step=3, weights=b"w" * 64, momentum=b"m" * 16,
                         drift=0.0, groups=[0, 1], at=0.0)
    # As a worker sends them: a file, not bytes in the database.
    for node, layers, step in (("g1s0", [0, 1], 59), ("g0s1", [2, 3], 39)):
        f = tmp_path / f"{node}.optim.safetensors"
        f.write_bytes(shard(layers))
        queue.record_adapter(job, node, rank=8, alpha=16, targets="q", step=step,
                             kind="optimizer", path=str(f), size=f.stat().st_size)

    own = queue.own_moments_path(job, "g1s0", 60)
    assert own is not None and own[1] == 60 and own[0].exists()
    # Not moments from after the weights, and not where the weights are not the sync's.
    assert queue.own_moments_path(job, "g1s0", 40) is None
    assert queue.own_moments_path(job, "nobody", 60) is None


def test_a_stage_resumed_after_sitting_out_gets_its_last_moments(tmp_path):
    """With a sync every 10 and a checkpoint every 20 the trainer writes one
    every other boundary, and a stage that sat out intervals resumes after
    them: either way it held no moments from the step before the boundary,
    and Adam restarted at zero, at eleven resumes of twelve in one
    `netns_pilot` run (2026-11-08). Its newest moments are what it would
    have carried on from, however old; a stage with none starts at zero."""
    queue, job, shard = two_group_job(tmp_path)
    job.sync_every, job.checkpoint_every = 10, 20
    queue.store.put_sync(job.job_id, outer_step=13, weights=b"w" * 64, momentum=b"m" * 16,
                         drift=0.0, groups=[0, 1], at=0.0)
    for node, layers, steps in (("g1s0", [0, 1], (99, 119)), ("g0s1", [2, 3], (39,))):
        for step in steps:
            f = tmp_path / f"{node}-{step}.optim.safetensors"
            f.write_bytes(shard(layers))
            queue.record_adapter(job, node, rank=8, alpha=16, targets="q", step=step,
                                 kind="optimizer", path=str(f), size=f.stat().st_size)

    own = queue.own_moments_path(job, "g1s0", 130)
    assert own is not None and own[1] == 130 and own[0].name == "g1s0-119.optim.safetensors"
    stale = queue.own_moments_path(job, "g0s1", 130)
    assert stale is not None and stale[0].name == "g0s1-39.optim.safetensors"
    assert queue.own_moments_path(job, "g1s1", 130) is None


def test_a_stage_that_left_gets_its_moments_back_when_it_returns(tmp_path):
    """A group replaced, or a job re-planned (each night's wake, each stand-
    aside), dropped every leaving machine's shards, and a sync job resumes
    from the global weights, so nothing froze its moments: the stage came
    back with Adam at zero, at eight resumes of ten in a `netns_pilot` run
    (2026-11-08). A machine's newest moments outlive the clear, one file a
    machine, where no merge reads them."""
    queue, job, shard = two_group_job(tmp_path)
    job.sync_every = 20
    queue.store.put_sync(job.job_id, outer_step=4, weights=b"w" * 64, momentum=b"m" * 16,
                         drift=0.0, groups=[0, 1], at=0.0)
    for node, layers in (("g1s0", [0, 1]), ("g0s1", [2, 3])):
        for step in (39, 59):
            f = tmp_path / f"{node}-{step}.optim.safetensors"
            f.write_bytes(shard(layers))
            queue.record_adapter(job, node, rank=8, alpha=16, targets="q", step=step,
                                 kind="optimizer", path=str(f), size=f.stat().st_size)

    queue.clear_group_shards(job, {"g1s0"})
    assert "g1s0" not in queue.store.adapter_history(job.job_id, "optimizer")
    own = queue.own_moments_path(job, "g1s0", 80)
    assert own is not None and own[0] == tmp_path / "moments-g1s0-59.optim.safetensors" and own[0].exists()
    assert not (tmp_path / "g1s0-39.optim.safetensors").exists()

    queue.clear_shards(job)
    assert queue.store.adapter_history(job.job_id, "optimizer") == {}
    own = queue.own_moments_path(job, "g0s1", 80)
    assert own is not None and own[0] == tmp_path / "moments-g0s1-59.optim.safetensors"
    assert queue.own_moments_path(job, "g1s0", 80) is not None

    # Back, it trains and checkpoints, leaves again: one kept file, the newest.
    f = tmp_path / "g1s0-99.optim.safetensors"
    f.write_bytes(shard([0, 1]))
    queue.record_adapter(job, "g1s0", rank=8, alpha=16, targets="q", step=99,
                         kind="optimizer", path=str(f), size=f.stat().st_size)
    queue.clear_group_shards(job, {"g1s0"})
    queue.store.put_sync(job.job_id, outer_step=6, weights=b"w" * 64, momentum=b"m" * 16,
                         drift=0.0, groups=[0, 1], at=0.0)
    own = queue.own_moments_path(job, "g1s0", 120)
    assert own is not None and own[0] == tmp_path / "moments-g1s0-99.optim.safetensors"
    assert not (tmp_path / "moments-g1s0-59.optim.safetensors").exists()


def test_kept_moments_have_a_name_of_their_own_and_go_when_the_stage_sends_new_ones(tmp_path):
    """Kept under the shard's own name, a rollback's re-upload of that step
    landed on the kept file and a later rotation deleted it while the kept
    row still named it; and nothing ever removed one (review, 2026-11-08)."""
    queue, job, shard = two_group_job(tmp_path)
    job.sync_every = 20
    queue.store.put_sync(job.job_id, outer_step=4, weights=b"w" * 64, momentum=b"m" * 16,
                         drift=0.0, groups=[0, 1], at=0.0)

    def send(step: int) -> Path:
        f = tmp_path / f"optimizer-g1s0-{step}.safetensors"
        f.write_bytes(shard([0, 1]) + bytes([step]))
        queue.record_adapter(job, "g1s0", rank=8, alpha=16, targets="q", step=step,
                             kind="optimizer", path=str(f), size=f.stat().st_size)
        return f

    send(59)
    queue.clear_group_shards(job, {"g1s0"})
    kept = queue.own_moments_path(job, "g1s0", 80)
    assert kept is not None and kept[0].name != "optimizer-g1s0-59.safetensors"
    held = kept[0].read_bytes()
    # The same step sent again lands on its own name and leaves the kept file be.
    send(59)
    assert kept[0].read_bytes() == held
    # Back and checkpointing: the kept moments are not needed and are gone.
    send(79)
    assert queue.store.kept_moments(job.job_id, "g1s0") is None
    assert not kept[0].exists()


def test_a_kept_file_that_is_gone_falls_back_to_the_stage_s_older_moments(tmp_path):
    queue, job, shard = two_group_job(tmp_path)
    job.sync_every = 20
    queue.store.put_sync(job.job_id, outer_step=4, weights=b"w" * 64, momentum=b"m" * 16,
                         drift=0.0, groups=[0, 1], at=0.0)
    for step in (39, 59):
        f = tmp_path / f"g1s0-{step}.optim.safetensors"
        f.write_bytes(shard([0, 1]))
        queue.record_adapter(job, "g1s0", rank=8, alpha=16, targets="q", step=step,
                             kind="optimizer", path=str(f), size=f.stat().st_size)
    (tmp_path / "g1s0-59.optim.safetensors").unlink()
    own = queue.own_moments_path(job, "g1s0", 80)
    assert own is not None and own[0].name == "g1s0-39.optim.safetensors"


def test_a_stage_asking_again_is_not_promised_a_step_its_group_holds_no_checkpoint_at(tmp_path):
    """The lowest of each stage's newest shard said the group could resume at
    40 where one stage held 79 and 59 and the other 39 alone: no freeze can
    make that point, so the stage launched at step 40 on fresh weights (the
    worker starts fresh when the fetch fails). The same rule as
    `checkpoint_step`: a step every stage of the group holds (review, 2026-11-08)."""
    queue, job, shard = two_group_job(tmp_path)
    for step in (39, 59, 79):
        queue.record_adapter(job, "g0s0", shard([0, 1]), rank=8, alpha=16, targets="q", step=step)
    queue.record_adapter(job, "g0s1", shard([2, 3]), rank=8, alpha=16, targets="q", step=39)
    assert queue._rejoin_step(job, 0) == -1  # noqa: SLF001
    queue.record_adapter(job, "g0s1", shard([2, 3]), rank=8, alpha=16, targets="q", step=59)
    assert queue._rejoin_step(job, 0) == 60  # noqa: SLF001


def test_a_spiked_group_rewinds_to_its_own_checkpoint_when_another_group_is_ahead(tmp_path):
    """The rollback asked for the best checkpoint of any group, here group 1's
    at 80, which group 0's shards (59) cannot make, and refused the rewind on
    every pass (review, 2026-11-08)."""
    queue, job, shard = two_group_job(tmp_path)
    for node, layers, step in (("g0s0", [0, 1], 59), ("g0s1", [2, 3], 59),
                               ("g1s0", [0, 1], 79), ("g1s1", [2, 3], 79)):
        queue.record_adapter(job, node, shard(layers), rank=8, alpha=16, targets="q", step=step)
    queue.record_progress(job, "g0s1", [{
        "event": "step", "step": 85, "loss": 99.0,
        "spike": {"step": 85, "loss": 99.0, "ema": 2.0, "reason": "above threshold"},
    }], at=0.0)
    assert [(d["group"], d["rewound_to"]) for d in queue.rollback_spiked_groups(job)] == [(0, 60)]


def test_a_stage_asking_again_resumes_from_its_own_group_not_the_one_ahead(tmp_path):
    """The rejoin froze the job's best checkpoint, group 0's at 60, and promised
    it to a group-1 stage whose group holds 39 (review, 2026-11-08)."""
    queue, job, shard = two_group_job(tmp_path)
    for node, layers, step in (("g0s0", [0, 1], 59), ("g0s1", [2, 3], 59),
                               ("g1s0", [0, 1], 39), ("g1s1", [2, 3], 39)):
        queue.record_adapter(job, node, shard(layers), rank=8, alpha=16, targets="q", step=step)
    assert queue._rejoin_step(job, 1) == 40  # noqa: SLF001
    assert queue.resume_checkpoint(job, at_most=40)[1] == 40


def test_a_group_admitted_at_a_boundary_the_sync_has_since_passed_resumes_from_it(tmp_path):
    """`netns_pilot` (2026-11-08): a machine admitted at 310 stood aside and
    asked after outer step 32 closed. `/resume?step=310` fell back to the
    frozen point from 220, served as 310, and no moments went with it,
    while the weights of 310 were kept beside the sync (`keep_step_weights`)."""
    queue, job, shard = two_group_job(tmp_path)
    job.sync_every = 10
    for o, fill in ((31, b"a"), (32, b"b")):
        if o == 32:
            queue.store.keep_step_weights(job.job_id, 31)
        queue.store.put_sync(job.job_id, outer_step=o, weights=fill * 64, momentum=b"m" * 16,
                             drift=0.0, groups=[0, 1], at=0.0)
    f = tmp_path / "g1s0-219.optim.safetensors"
    f.write_bytes(shard([0, 1]))
    queue.record_adapter(job, "g1s0", rank=8, alpha=16, targets="q", step=219,
                         kind="optimizer", path=str(f), size=f.stat().st_size)
    got = queue.resume_checkpoint_path(job, "adapter", 310)
    assert got is not None and got[1] == 310 and got[0].read_bytes() == b"a" * 64
    own = queue.own_moments_path(job, "g1s0", 310)
    assert own is not None and own[0] == f


def test_one_group_still_needs_every_stage(tmp_path):
    """The G=1 path is unchanged: there is no other group to fall back to."""
    from daemon.models.adapter import AdapterError

    queue, job, shard = two_group_job(tmp_path)
    job.progress.stages.clear()
    for i in (0, 1):
        job.progress.track(f"s{i}", group_id=0, stage_index=i)
    queue.record_adapter(job, "s0", shard([0, 1]), rank=8, alpha=16, targets="q")

    with pytest.raises(AdapterError, match="still waiting on s1"):
        queue.merged_adapter(job)


def test_a_split_pretraining_artefact_is_described_as_untied(tmp_path, monkeypatch):
    """The last stage of a split run trains a head of its own (T3), and the
    artefact carries it as `lm_head.weight`. Served with the submitted
    `tie_word_embeddings: true`, a loader drops that tensor and ties the head
    to the embedding again."""
    import json as _json
    from array import array as _array
    from types import SimpleNamespace

    from daemon.models.adapter import Tensor, write
    from daemon.models.diloco import from_floats

    def shard(names):
        data = from_floats(_array("f", [1.0, 1.0]), "F32")
        path = tmp_path / f"{len(names)}-{names[0].replace('.', '_')}.safetensors"
        path.write_bytes(write([Tensor(name=n, dtype="F32", shape=(1, 2), data=data) for n in names]))
        return path

    q = JobQueue(WorkerRegistry())
    job = SimpleNamespace(job_id="j", mode="pretrain", dtype="bfloat16",
                          model_config=_json.dumps({"model_type": "llama", "tie_word_embeddings": True}))

    split = {"a": shard(["model.embed_tokens.weight"]), "b": shard(["model.norm.weight", "lm_head.weight"])}
    monkeypatch.setattr(JobQueue, "artefact_sources", lambda self, job: (split, 0, []))
    assert q.adapter_config(job)["tie_word_embeddings"] is False

    whole = {"a": shard(["model.embed_tokens.weight", "model.norm.weight"])}
    monkeypatch.setattr(JobQueue, "artefact_sources", lambda self, job: (whole, None, []))
    assert q.adapter_config(job)["tie_word_embeddings"] is True
