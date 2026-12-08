"""Tests for elastic group admission (D17) and lease renewal (D25).

Defends:
1. Dynamic group admission at outer-sync boundary without restarting existing groups.
2. Lease renewal at outer-sync boundary: completing old leases and issuing fresh ones.
3. Reclaiming expired leases on timeout so abandoned ranges return to free.
4. Trainer online lease updates via companion lease JSON and WindowSource.
"""

from __future__ import annotations

import json
import sys
import time
from array import array
from unittest.mock import MagicMock

import pytest

from daemon.data.leases import DEFAULT_LEASE_TIMEOUT_S, Ledger
from daemon.models.adapter import Tensor, write
from daemon.models.diloco import from_floats
from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import DEFAULT_SYNC_EVERY, JobQueue, JobState
from daemon.scheduler.outer import accept_sync
from daemon.scheduler.topology import ModelProfile
from daemon.store.sqlite import Store

GB = 1_000_000_000

# The registry runs on `time.monotonic()` and nothing converts for it, so these
# tests drive it on that clock too. Picking one flat number for the heartbeats
# and the leases alike is what let a live clock mismatch through: in a test the
# two agree, and in production `accept_sync` stamps wall time while the registry
# reads monotonic, so every node looked about fifty years old and
# `dispatchable_peers` returned nothing.
CLOCK = time.monotonic()


@pytest.fixture(autouse=True)
def _fresh_clock(monkeypatch):
    """Re-anchor `CLOCK` per test, so the fixtures' "now" (`CLOCK + 120`) is the
    real monotonic now. Admission asks the registry on its own clock - the test
    below requires that - and a `CLOCK` frozen at collection made every
    heartbeat stale for a test that ran minutes later, as a full suite does:
    no spare was healthy, nobody was admitted. Reproduced with a four-minute
    pause between collection and the run.
    """
    monkeypatch.setattr(sys.modules[__name__], "CLOCK", time.monotonic() - 120.0)


# Registrations happen at `CLOCK - 300`, where the heartbeats start, never at
# 0.0: on a runner booted minutes ago `CLOCK - 300` is negative, so a machine
# registered at 0.0 then heard from "earlier" read as dead, and two tests here
# failed on CI twice and never on a laptop up for days (2026-11-07).


def model(layers: int = 8, layer_gb: float = 1.2) -> ModelProfile:
    n = int(layer_gb * GB)
    return ModelProfile(
        name="test-model", hidden_size=2048,
        per_layer_bytes=tuple([n] * layers), per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0, lm_head_bytes=0,
    )


def beat(reg: WorkerRegistry, ids: list[str], upto: float, start: float | None = None) -> None:
    # Defaults read CLOCK when called, not when this module was imported: the
    # fixture re-anchors CLOCK per test, and a full run is minutes past import.
    t = CLOCK - 300.0 if start is None else start
    while t < upto:
        t += 30.0
        for n in ids:
            reg.heartbeat(n, at=t)


def pool(n: int, upto: float | None = None) -> tuple[WorkerRegistry, list[str]]:
    upto = CLOCK if upto is None else upto
    reg = WorkerRegistry()
    ids = [f"lab{i}" for i in range(n)]
    for i, node in enumerate(ids):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{10 + i}"),
            at=CLOCK - 300.0,
        )
    beat(reg, ids, upto)
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, 25.0)
    return reg, ids


def adapter_bytes(layers: range) -> bytes:
    return write([
        Tensor(
            name=f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight",
            dtype="F32", shape=(1, 2),
            data=from_floats(array("f", [1.0, 1.0]), "F32"),
        )
        for i in layers for ab in ("A", "B")
    ])


@pytest.fixture
def running_two_groups(tmp_path):
    """A 2-group job with 4 nodes, plus 2 spare nodes registered after planning."""
    reg, ids = pool(4)
    store = Store(tmp_path / "test.db")
    q = JobQueue(reg, store)
    job = q.plan(q.submit("test-job", model()), now=CLOCK)
    assert job.state is JobState.PLANNED
    assert job.plan.num_groups == 2
    assert job.sync_every == DEFAULT_SYNC_EVERY

    # Seed the ledger so leases are tracked
    job.corpus_windows = 10000
    led = Ledger(total=10000)
    q._save_ledger(job, led)

    # Register 2 spare nodes after planning
    spares = ["spare0", "spare1"]
    for i, node in enumerate(spares):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{50 + i}"),
            at=CLOCK,
        )
    everyone = ids + spares
    for a in everyone:
        for b in everyone:
            if a != b:
                reg.record_link(a, b, 25.0)
    beat(reg, everyone, upto=CLOCK + 120.0, start=CLOCK)

    held = {s.node_id: s.bytes_required for g in job.plan.groups for s in g.stages}
    for node, taken in held.items():
        report = reg.report(node)
        assert report is not None
        reg.heartbeat(node, vram_free_gb=report.vram_free_gb - taken / 1e9, at=CLOCK + 120.0)

    # Initial progress and lease for groups 0 and 1
    for node in list(job.progress.stages):
        q.record_progress(job, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 20, "loss": 1.5},
        ])
    q.lease_for(job, 0, job.plan.groups[0].stages[0].node_id, at=CLOCK + 120.0)
    q.lease_for(job, 1, job.plan.groups[1].stages[0].node_id, at=CLOCK + 120.0)

    return q, job, reg, spares, store


def test_dynamic_group_admission_g2_to_g3(running_two_groups):
    """Admit a 3rd group mid-run when spares appear, with zero disruption to groups 0 and 1."""
    q, job, reg, spares, _ = running_two_groups

    assert len(job.plan.groups) == 2
    assert job.group_resume.get(2) is None

    # Admit new group
    ok, why = q.try_admit_group(job, now=CLOCK + 120.0)
    assert ok, f"admission failed: {why}"
    assert len(job.plan.groups) == 3
    assert job.plan.groups[2].group_id == 2
    assert set(s.node_id for s in job.plan.groups[2].stages) == set(spares)

    # Group 2 resume step is set to current sync boundary
    expected_resume = q.sync_step(job) * job.sync_every
    assert job.group_resume[2] == expected_resume

    # Check that Group 2 was issued an initial lease
    led = q.ledger_for(job)
    g2_leases = [lease for lease in led.outstanding.values() if lease.group_id == 2]
    assert len(g2_leases) == 1
    assert g2_leases[0].start >= 0
    assert g2_leases[0].end > g2_leases[0].start

    # Second try fails because spares are now committed
    ok2, why2 = q.try_admit_group(job, now=CLOCK + 120.0)
    assert not ok2
    assert "spare" in why2.lower() or "fits" in why2.lower()


def test_outer_sync_closes_renews_leases_and_admits_waiting_group(running_two_groups):
    """Closing an outer sync renews completed group leases and admits waiting spares (D17, D25)."""
    q, job, reg, spares, _ = running_two_groups

    # Both groups submit weights for outer step 0
    for group_id, nodes in q.groups(job).items():
        for node in nodes:
            span = next(
                (s.layer_start, s.layer_end)
                for g in job.plan.groups if g.group_id == group_id
                for s in g.stages if s.node_id == node
            )
            accept_sync(q, job, node, adapter_bytes(range(*span)), 0, at=CLOCK + 120.0)

    assert q.sync_step(job) == 1
    # Check that Group 2 was admitted during outer step closure
    assert len(job.plan.groups) == 3
    assert job.group_resume[2] == 1 * job.sync_every

    # Check that leases for group 0, group 1, and group 2 are all outstanding
    led = q.ledger_for(job)
    held_groups = {lease.group_id for lease in led.outstanding.values()}
    assert held_groups == {0, 1, 2}

    # Verify no overlapping spans among live leases
    spans = sorted((ls.start, ls.end) for ls in led.outstanding.values())
    for (s1, e1), (s2, e2) in zip(spans, spans[1:], strict=False):
        assert e1 <= s2, f"overlapping leases: [{s1}, {e1}) and [{s2}, {e2})"


def test_no_group_is_admitted_where_the_run_ends(running_two_groups):
    """A group admitted at the last boundary has nothing to train. On
    d864906461a3 one was admitted at step 220 of a 200-step run, took one
    microbatch, missed every sync after, and was dropped and admitted again at
    260 (2026-10-29). The same spares are admitted by the test above, where the
    run goes on past the boundary."""
    q, job, _, _, _ = running_two_groups
    job.steps = job.sync_every

    for group_id, nodes in q.groups(job).items():
        for node in nodes:
            span = next(
                (s.layer_start, s.layer_end)
                for g in job.plan.groups if g.group_id == group_id
                for s in g.stages if s.node_id == node
            )
            accept_sync(q, job, node, adapter_bytes(range(*span)), 0, at=CLOCK + 120.0)

    assert q.sync_step(job) * job.sync_every == job.steps
    assert len(job.plan.groups) == 2
    assert q.try_admit_group(job, now=CLOCK + 120.0) == (False, "the run ends at this boundary")


def test_a_whole_job_plan_forgets_the_old_plans_group_resume_points(running_two_groups):
    """Group 1 was admitted at step 20, so `group_resume[1] = 20`. The job ran
    to 1420 and hibernated; on waking, a new plan numbered its groups 0 and 1
    again, and group 1 was handed `resume_step=20` over the job's 1420. Its
    `/resume?step=20` found nothing, so it started from fresh weights reported
    as step 20 (T4). A whole-job plan is a new set of groups: none of the old
    plan's per-group points applies to it."""
    from daemon.scheduler.assignments import assignments_for_plan

    q, job, reg, spares, store = running_two_groups
    job.group_resume[1] = 20
    job.group_spiked_at[1] = 18
    job.group_skip[1] = 200
    job.resume_step = 1420
    job.state = JobState.HIBERNATING

    # The pool is alive when the job wakes. Without these beats the machines
    # were "healthy" at CLOCK + 600 only because their first interval, from a
    # registration at 0.0 to a heartbeat at CLOCK - 270, was hours long and
    # swamped the detector's variance; on a runner booted minutes ago it was
    # negative and every machine read as draining.
    beat(reg, [v.report.node_id for v in reg.snapshot()], upto=CLOCK + 600.0, start=CLOCK + 120.0)
    woke = q.plan(job, now=CLOCK + 600.0, soft=True)
    assert woke.state is JobState.PLANNED
    assert {a.resume_step for a in assignments_for_plan(job, reg)} == {1420}
    assert not job.group_resume and not job.group_spiked_at and not job.group_skip


def test_reclaim_leases_on_timeout(running_two_groups):
    """Leases whose groups have been silent past the timeout go back to free."""
    q, job, reg, spares, _ = running_two_groups

    led = q.ledger_for(job)
    assert len(led.outstanding) == 2

    # Past the timeout, and every stage silent since the leases were issued.
    for s in job.progress.stages.values():
        s.heard_at = CLOCK + 120.0
    now = CLOCK + 120.0 + DEFAULT_LEASE_TIMEOUT_S + 10.0
    reclaimed = q.reclaim_leases(job, at=now)
    assert len(reclaimed) == 2

    # After reclaim, outstanding leases are empty and positions are back in free
    led_after = q.ledger_for(job)
    assert len(led_after.outstanding) == 0
    assert len(led_after.free) >= 2


def test_window_source_and_batches_online_lease_update():
    """WindowSource and Batches update span dynamically without restarting."""
    pytest.importorskip("torch", reason="requires torch; run with ./scripts/ops/test.sh --torch")
    from worker.trainer import Batches, WindowSource

    class FakeCorpus:
        def window(self, wid: int, width: int):
            return [wid] * width, None

    spec = MagicMock()
    spec.seed = 42
    spec.holdout = 0.0

    ws = WindowSource(
        corpus=FakeCorpus(),
        total=1000,
        width=16,
        seed=42,
        lo=0,
        hi=100,
        base_epoch=0,
        offset=0,
    )
    batches = Batches(ws, count=20, batch=2, held_out=lambda *_: False, spec=spec)

    # Read first 2 batches (4 windows) from initial lease [0, 100)
    b0 = batches[0]
    b1 = batches[1]
    assert len(b0) == 2
    assert len(b1) == 2
    assert batches._read == 4

    # Now simulate outer sync renewing lease to [100, 200)
    batches.update_lease(start=100, end=200, epoch=0)

    # Read batch 2 from new lease
    b2 = batches[2]
    assert len(b2) == 2
    assert batches._read == 6
    # Check that windows produced came from the new lease span [100, 200)
    from daemon.data.schedule import permute
    assert b2[0].ids[0] == permute(100, 1000, 42, 0)
    assert b2[1].ids[0] == permute(101, 1000, 42, 0)


def test_outer_sync_companion_lease(tmp_path):
    """outer_sync reads companion lease json and updates args and batches."""
    pytest.importorskip("torch", reason="requires torch; run with ./scripts/ops/test.sh --torch")
    from worker.trainer import outer_sync

    adapter_out = tmp_path / "adapter.safetensors"
    theirs = tmp_path / "adapter.global-0.safetensors"
    theirs.write_bytes(b"dummy")
    # One that arrived after an earlier sync timed out, and another job's.
    stale = tmp_path / "adapter.global-7.safetensors"
    stale.write_bytes(b"late")
    other = tmp_path / "other.global-0.safetensors"
    other.write_bytes(b"theirs")

    lease_path = tmp_path / "adapter.global-0.lease.json"
    lease_path.write_text(json.dumps({
        "span_start": 2500,
        "span_end": 5000,
        "span_epoch": 1,
    }))

    mock_batches = MagicMock()
    args = MagicMock()
    args.job_id = "j1"
    args.stage_idx = 0
    args.adapter_out = str(adapter_out)
    args.model_dir = str(tmp_path)
    args.layer_start = 0
    args.layer_end = 4
    args.sync_timeout = 5.0
    args.span_start = 0
    args.span_end = 2500
    args.span_epoch = 0

    mock_model = MagicMock()
    mock_opt = MagicMock()

    # Monkeypatch save_adapter and load_adapter
    import worker.trainer as trainer_mod
    orig_save = trainer_mod.save_adapter
    orig_load = trainer_mod.load_adapter
    orig_recode = trainer_mod._recode
    try:
        trainer_mod.save_adapter = lambda *_: (1, 10)
        trainer_mod.load_adapter = lambda *_: 1
        trainer_mod._recode = lambda *_, **__: 10

        ok = outer_sync(args, mock_model, mock_opt, 0, batches=mock_batches)
        assert ok
        # Check args updated
        assert args.span_start == 2500
        assert args.span_end == 5000
        assert args.span_epoch == 1
        # Check batches updated
        mock_batches.update_lease.assert_called_once_with(2500, 5000, 1)
        # Check companion lease deleted
        assert not lease_path.exists()
        # The global it was served stays for a successor to collect (D39);
        # an older one goes, and another job's is not this one's to touch.
        assert theirs.exists() and not stale.exists() and other.exists()
    finally:
        trainer_mod.save_adapter = orig_save
        trainer_mod.load_adapter = orig_load
        trainer_mod._recode = orig_recode


# ───────────────── coverage, which is the point of the ledger ─────────────────


def test_a_lease_is_no_larger_than_the_interval_that_consumes_it(running_two_groups):
    """Renewal marks the whole outgoing lease `complete`, so a lease bigger than
    an interval actually reads marks positions trained that nobody ever looked
    at. That is a **gap**, and a gap is the one thing this ledger exists to
    prevent: a duplicate costs compute and shows up in a number, a hole is
    silent and permanent.

    A lease sized at or below what an interval consumes cannot do that. The
    trainer wraps inside its span when held-out windows push it past the end, so
    it re-reads a little rather than leaving anything unread - which is exactly
    the trade D25 already makes on a reclaimed range.
    """
    q, job, _reg, _spares, _ = running_two_groups
    consumed = job.sync_every * job.microbatches * job.batch

    assert q.interval_windows(job) <= consumed, (
        "a lease larger than the interval is marked complete without being read"
    )


def test_renewing_a_lease_leaves_no_position_unread(running_two_groups):
    """The same property from the other side, over the ledger's own arithmetic.

    Everything the ledger has handed out and marked complete has to be something
    a group actually read. `issued_positions` counts what left the cursor;
    what an interval reads is `sync_every x microbatches x batch` per group.
    """
    q, job, _reg, _spares, _ = running_two_groups
    per_group = job.sync_every * job.microbatches * job.batch

    led = q.ledger_for(job)
    outstanding = sorted(led.outstanding.values(), key=lambda x: x.start)
    assert outstanding, "the fixture has no live leases"
    for lease in outstanding:
        assert lease.size <= per_group, (
            f"group {lease.group_id} holds {lease.size} positions but reads "
            f"{per_group} in an interval; the difference is never trained and is "
            "marked complete anyway"
        )


def test_only_one_group_is_admitted_per_boundary(running_two_groups):
    """D17 in its own words: "admitting a group means a full model transfer to
    each of its nodes, a bandwidth burst at sync boundaries - schedule against
    relay capacity."

    This admitted every spare machine at once. Twenty spare laptops would have
    pulled twenty full models off a 7 GB orchestrator in one moment, on a campus
    measured at 9.8-26.6 MB/s. One at a time needs no scheduler and paces
    itself: a boundary comes round every `sync_every` steps, so a room filling
    up over a morning is absorbed over a morning.
    """
    q, job, reg, spares, _ = running_two_groups
    # Enough spare capacity for *two* more groups, which the shared fixture does
    # not have: its model needs two machines per group and it offers two spares,
    # so it can only ever produce one group however the loop is written. A test
    # that cannot tell the two behaviours apart is worse than no test.
    extra = ["spare2", "spare3"]
    for i, node in enumerate(extra):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{60 + i}"),
            at=CLOCK,
        )
    everyone = list(job.progress.stages) + spares + extra
    for a in everyone:
        for b in everyone:
            if a != b:
                reg.record_link(a, b, 25.0)
    beat(reg, spares + extra, upto=CLOCK + 120.0, start=CLOCK)

    before = len(job.plan.groups)
    for group_id, nodes in q.groups(job).items():
        for node in nodes:
            span = next(
                (s.layer_start, s.layer_end)
                for g in job.plan.groups if g.group_id == group_id
                for s in g.stages if s.node_id == node
            )
            accept_sync(q, job, node, adapter_bytes(range(*span)), 0, at=CLOCK + 120.0)

    assert len(job.plan.groups) == before + 1, (
        "more than one group joined at a single boundary"
    )


def test_admission_asks_the_registry_on_the_registry_s_own_clock(running_two_groups):
    """Two clocks, and neither mentioned the other.

    `accept_sync` stamps `now` with `time.time()`, because a lease is timed in
    wall clock. The registry runs entirely on `time.monotonic()`. Passing one to
    the other made every heartbeat look about fifty years old, phi saturated,
    every node read as draining, and `dispatchable_peers` returned nothing - so
    admission could never fire and reported only "no spare machines".

    Every unit test passed throughout, because a test picks one number and uses
    it for the heartbeats and the lease alike, so the two clocks agree in a test
    and disagree everywhere else. This one makes them disagree on purpose.
    """
    import time as _time

    q, job, _reg, _spares, _ = running_two_groups
    before = len(job.plan.groups)

    # Exactly what `accept_sync` passes: a wall-clock reading, against a registry
    # whose heartbeats were recorded on the monotonic clock.
    ok, why = q.try_admit_group(job, now=_time.time())

    assert ok, f"admission refused on a wall-clock reading: {why}"
    assert len(job.plan.groups) == before + 1


def test_a_lora_on_one_anchor_syncs_alone_and_takes_on_a_laptop(tmp_path):
    """D16 promises that laptops accelerate a job anchored on Tier 1. The
    planner gives one group per Tier 1 machine, and a group is admitted only at
    an outer close (D17) - so a job on one anchor, which never synced, never
    grew: in the 2026-09-30 pilot rehearsal two laptops sat idle for good. A
    lone LoRA group now syncs, and the first close admits a laptop."""
    reg = WorkerRegistry()
    nodes = {"lab0": 1, "lap0": 2, "lap1": 2}
    for i, (node, tier) in enumerate(nodes.items()):
        reg.register(WorkerReport(node_id=node, tier=tier, vram_free_gb=8.0, tflops=12.7,
                                  host=f"192.168.10.{10 + i}"), at=CLOCK - 300.0)
    beat(reg, list(nodes), CLOCK)
    for a in nodes:
        for b in nodes:
            if a != b:
                reg.record_link(a, b, 25.0)
    q = JobQueue(reg, Store(tmp_path / "t.db"))
    job = q.plan(q.submit("lora-job", model(layers=4, layer_gb=1.0)), now=CLOCK)
    assert job.plan.num_groups == 1, "one Tier 1 anchor, one group (D16)"
    assert job.mode == "lora" and job.sync_every == DEFAULT_SYNC_EVERY

    job.corpus_windows = 10000
    q._save_ledger(job, Ledger(total=10000))
    beat(reg, list(nodes), CLOCK + 120.0, start=CLOCK)
    (node,) = job.progress.stages
    q.record_progress(job, node, [{"event": "ready", "microbatches": 1, "tokens_per_step": 512},
                                  {"event": "step", "step": 19, "loss": 1.5}])
    stage = job.plan.groups[0].stages[0]
    answer = accept_sync(q, job, node, adapter_bytes(range(stage.layer_start, stage.layer_end)),
                         0, at=1.0)
    assert answer["closed"], answer
    assert answer["admitted_groups"], "the first close should take on a laptop"
    new = {s.node_id for s in job.plan.groups[-1].stages}
    assert new <= {"lap0", "lap1"}


def test_admission_clears_obsolete_tier1_group_limit_warning(tmp_path):
    reg = WorkerRegistry()
    nodes = {"lab0": 1, "lap0": 2}
    for i, (node, tier) in enumerate(nodes.items()):
        reg.register(WorkerReport(node_id=node, tier=tier, vram_free_gb=8.0, tflops=12.7,
                                  host=f"192.168.10.{10 + i}"), at=CLOCK - 300.0)
    # Admission asks the registry on its own clock (see `try_admit_group`), so
    # the heartbeats run up to the real now. Up to CLOCK they were 120 s stale
    # at the admission, and passed only while a registration at 0.0 gave the
    # detector one hours-long interval to average them against.
    beat(reg, list(nodes), time.monotonic() + 1.0)
    reg.record_link("lab0", "lap0", 25.0)
    reg.record_link("lap0", "lab0", 25.0)

    store = Store(tmp_path / "admission-warning.db")
    q = JobQueue(reg, store)
    job = q.plan(q.submit("lora-job", model(layers=4, layer_gb=1.0)), now=CLOCK)
    assert job.plan.num_groups == 1
    assert any("limited to 1 group " in warning for warning in job.warnings)
    assert job.sync_every == DEFAULT_SYNC_EVERY

    job.state = JobState.RUNNING
    job.corpus_windows = 10000
    q._save_ledger(job, Ledger(total=10000))
    q._persist(job)

    ok, why = q.try_admit_group(job, now=CLOCK + 120.0)
    assert ok, f"admission failed: {why}"
    assert len(job.plan.groups) == 2
    assert not any("limited to 1 group " in warning for warning in job.warnings)

    restored = JobQueue(reg, store).get(job.job_id)
    assert restored is not None
    assert not any("limited to 1 group " in warning for warning in restored.warnings)


def test_the_dispatcher_takes_back_the_lease_of_a_group_a_new_plan_does_not_have(
    running_two_groups,
):
    """Leases are stamped on the wall clock and the dispatcher passed its
    monotonic one, so `at - issued_at` was hugely negative and nothing was ever
    taken back. A plan with fewer groups left the vanished group's span
    outstanding for good: a hole of one interval in the corpus at every such
    wake (T11)."""
    from daemon.scheduler.dispatch import Dispatcher

    q, job, reg, spares, _ = running_two_groups
    led = q.ledger_for(job)
    assert {x.group_id for x in led.outstanding.values()} == {0, 1}
    lost = next(x for x in led.outstanding.values() if x.group_id == 1)
    # Overnight the job sleeps, and by morning group 1's machines are gone.
    job.state = JobState.HIBERNATING
    for node in [s.node_id for s in job.plan.groups[1].stages] + spares:
        reg.drop(node)
    # Their trainers stopped for the night, so the card they come back with is
    # free, and a sleeping job holds none of it (`credit_own_footprint`).
    for node in [s.node_id for s in job.plan.groups[0].stages]:
        reg.heartbeat(node, vram_free_gb=8.0)
    woke = q.plan(job, now=CLOCK + 120.0, soft=True)
    assert woke.plan is not None and woke.plan.num_groups == 1, woke.reason
    for node in list(job.progress.stages):
        q.assignment_for(node, reg)
        q.record_progress(job, node, [{"event": "step", "step": 21, "loss": 1.4}])
    assert job.state is JobState.RUNNING
    Dispatcher(reg, q).tick(now=CLOCK + 120.0)
    led = q.ledger_for(job)
    # No group the new plan lacks holds one; a whole-job plan gives every
    # lease back, to be issued again at the step each group resumes at.
    assert {x.group_id for x in led.outstanding.values()} <= set(q.groups(job))
    assert any(e == lost.epoch and a <= lost.start and lost.end <= b for e, a, b in led.free)


def test_a_lease_whose_group_still_reports_is_kept_past_the_timeout(running_two_groups):
    """The timeout is of the holder's silence, as the ledger says, not of the
    lease's age: an interval longer than fifteen minutes is ordinary for a 1B
    model, and taking its span back mid-interval reads it twice."""
    q, job, reg, spares, _ = running_two_groups
    led = q.ledger_for(job)
    oldest = min(x.issued_at for x in led.outstanding.values())
    later = oldest + DEFAULT_LEASE_TIMEOUT_S + 10.0
    for s in job.progress.stages.values():
        s.heard_at = later - 5.0
    assert q.reclaim_leases(job, at=later) == []
    assert len(q.ledger_for(job).outstanding) == 2


def test_a_machine_that_never_collects_its_admitted_group_is_not_admitted_again(running_two_groups):
    """The pilot, 2026-11-04: node-c's trainer hung in the driver, its agent
    never asked for work again, and its heartbeats went on. The coordinator
    admitted it as a new group at eleven boundaries in a row, from 05:09 to
    07:49, and every one cost the laptop a barrier deadline waiting for a group
    that never trained (BACKLOG D27)."""
    from daemon.scheduler.dispatch import Dispatcher

    q, job, reg, spares, _ = running_two_groups
    ok, why = q.try_admit_group(job)
    assert ok, why
    newcomers = {s.node_id for g in job.plan.groups if g.group_id == 2 for s in g.stages}
    assert newcomers == set(spares)

    d = Dispatcher(reg, q)
    t0 = CLOCK + 120.0
    d._hold_out_the_uncollected(t0)
    later = t0 + d.start_within_s + 30.0
    beat(reg, list(reg._workers), upto=later, start=t0)      # answering, never asking
    d._hold_out_the_uncollected(later)

    assert all(reg.held_out(n) for n in spares)
    assert not {p.node_id for p in reg.dispatchable_peers(later)} & set(spares)
