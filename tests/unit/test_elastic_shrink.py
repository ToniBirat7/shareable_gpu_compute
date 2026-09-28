"""Tests for elastic shrink without restarting (Sprint D / Phase 3).

Defends:
1. Mid-interval departure excuses a group from the active outer step rather than
   re-planning the whole job or restarting surviving groups.
2. An excused group's outstanding lease is returned whole to Ledger.free immediately (D25).
3. Excused groups do not block the DiLoCo outer-sync barrier.
4. Consecutive outer sync misses are tracked; a group is dropped only after N consecutive misses.
5. Dropping a group decrements G without restarting surviving groups or disturbing their leases.
6. Shrinking to G=1 allows the single survivor to continue training and syncing cleanly.
"""

from __future__ import annotations

import time
from array import array

import pytest

from daemon.data.leases import Ledger
from daemon.models.adapter import Tensor, write
from daemon.models.diloco import from_floats
from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.dispatch import Dispatcher
from daemon.scheduler.jobs import (
    DEFAULT_SYNC_EVERY,
    JobQueue,
    JobState,
    _finish_outer_step,
    accept_sync,
    close_stalled_sync,
)
from daemon.scheduler.topology import ModelProfile
from daemon.store.sqlite import Store

GB = 1_000_000_000
CLOCK = 300.0


def model(layers: int = 4, layer_gb: float = 1.0) -> ModelProfile:
    """Sized so 1 machine = 1 stage = 1 group."""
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


def pool(n: int, upto: float = CLOCK) -> tuple[WorkerRegistry, list[str]]:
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


def adapter_bytes(layers: range, value: float = 1.0) -> bytes:
    return write([
        Tensor(
            name=f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight",
            dtype="F32", shape=(1, 2),
            data=from_floats(array("f", [value, value]), "F32"),
        )
        for i in layers for ab in ("A", "B")
    ])


@pytest.fixture
def running_three_groups(tmp_path):
    """A 3-group job on 3 nodes (G=3, P=1), with active leases and ledger."""
    reg, ids = pool(3)
    store = Store(tmp_path / "test.db")
    q = JobQueue(reg, store)
    job = q.plan(q.submit("shrink-job", model()), now=CLOCK)
    assert job.state is JobState.PLANNED
    assert job.plan.num_groups == 3
    assert job.sync_every == DEFAULT_SYNC_EVERY

    # Seed the ledger so leases are tracked
    job.corpus_windows = 1000
    job.corpus_seed = 42
    led = Ledger(total=job.corpus_windows)
    q._save_ledger(job, led)

    # Transition to running
    job.state = JobState.RUNNING
    q._persist(job)

    # Each group requests initial lease: [0, 40), [40, 80), [80, 120)
    now_wall = time.time()
    l0 = q.lease_for(job, 0, "lab0", at=now_wall)
    l1 = q.lease_for(job, 1, "lab1", at=now_wall)
    l2 = q.lease_for(job, 2, "lab2", at=now_wall)
    assert l0 is not None and l1 is not None and l2 is not None

    return reg, store, q, job


def test_mid_interval_departure_excuses_group(running_three_groups):
    """When a worker dies mid-interval with no spares, its group is excused
    rather than re-planning the job. Surviving groups continue training."""
    reg, store, q, job = running_three_groups
    disp = Dispatcher(reg, q)

    # Initial state: 3 groups running, 0 restarts
    assert len(job.plan.groups) == 3
    assert job.restarts == 0
    assert job.excused_groups == set()

    # Pass while all 3 are answering (registers them into _seen_live)
    disp.tick(now=CLOCK)

    # lab2 stops heartbeating and goes quiet; lab0 and lab1 continue heartbeating
    beat(reg, ["lab0", "lab1"], upto=900.0, start=300.0)
    # Surviving stages report progress so job stall clock does not fire
    q.record_progress(job, "lab0", [{"event": "step", "step": 10}], at=900.0)
    q.record_progress(job, "lab1", [{"event": "step", "step": 10}], at=900.0)

    disp.tick(now=900.0)

    # Job is still RUNNING
    assert job.state is JobState.RUNNING
    # Restarts did not increase
    assert job.restarts == 0
    # Group 2 is excused
    assert 2 in job.excused_groups
    # Group 2's lease returned to ledger free list (D25)
    led = q.ledger_for(job)
    assert led is not None
    # Group 2 has no outstanding leases
    assert not any(ls.group_id == 2 for ls in led.outstanding.values())
    # Free list contains group 2's span [80, 120)
    assert (0, 80, 120) in led.free


def test_excused_group_does_not_block_outer_sync_barrier(running_three_groups):
    """The outer-sync barrier closes immediately over ready groups without
    waiting for excused groups."""
    reg, store, q, job = running_three_groups

    # Excuse group 2
    q.excuse_group(job, 2, why="lab2 departed")
    assert 2 in job.excused_groups

    # Group 0 and Group 1 reach outer step 0 and upload
    now_wall = time.time()
    blob = adapter_bytes(range(4))
    r0 = accept_sync(q, job, "lab0", blob, 0, at=now_wall)
    # Group 0 alone is not enough (group 1 still training)
    assert r0["accepted"] is True
    assert r0["closed"] is False

    # Group 1 finishes and uploads
    r1 = accept_sync(q, job, "lab1", blob, 0, at=now_wall + 1.0)
    # Step closes immediately! Did NOT wait for excused group 2
    assert r1["accepted"] is True
    assert r1["closed"] is True
    assert r1["groups"] == [0, 1]
    assert r1["dropped_groups"] == [2]


def test_lease_reissued_from_free_to_completed_groups(running_three_groups):
    """When an excused group's lease returns to free, the completed groups
    are issued those positions at sync renewal before cursor advances (D25)."""
    reg, store, q, job = running_three_groups

    # Group 2 held [80, 120). Excuse group 2 -> [80, 120) goes to free
    q.excuse_group(job, 2, why="lab2 departed")
    led_before = q.ledger_for(job)
    assert led_before.free == [(0, 80, 120)]

    # Groups 0 and 1 sync
    now_wall = time.time()
    blob = adapter_bytes(range(4))
    accept_sync(q, job, "lab0", blob, 0, at=now_wall)
    accept_sync(q, job, "lab1", blob, 0, at=now_wall + 1.0)

    # After sync, group 0 or 1 should have been issued [80, 120) from free!
    led_after = q.ledger_for(job)
    # free list was consumed!
    assert (0, 80, 120) not in led_after.free
    # Group 0's renewed lease received [80, 120)
    g0_lease = next(ls for ls in led_after.outstanding.values() if ls.group_id == 0)
    assert g0_lease.start == 80 and g0_lease.end == 120


def test_drop_group_after_n_consecutive_misses(running_three_groups):
    """A group is dropped only after it misses N consecutive outer steps (default N=2)."""
    reg, store, q, job = running_three_groups
    job.max_missed_syncs = 2

    # lab2 departed the pool
    reg.drop("lab2")

    # Excuse group 2
    q.excuse_group(job, 2, why="lab2 departed")

    # Boundary 1: Groups 0 and 1 sync
    now_wall = time.time()
    blob = adapter_bytes(range(4))
    accept_sync(q, job, "lab0", blob, 0, at=now_wall)
    r1 = accept_sync(q, job, "lab1", blob, 0, at=now_wall + 1.0)
    assert r1["closed"] is True

    # After 1 miss: misses == 1 < 2, so group 2 is NOT dropped yet
    assert job.group_missed_syncs.get(2) == 1
    assert len(job.plan.groups) == 3
    assert "lab2" in job.progress.stages

    # Boundary 2: Groups 0 and 1 sync outer_step=1
    accept_sync(q, job, "lab0", blob, 1, at=now_wall + 10.0)
    r2 = accept_sync(q, job, "lab1", blob, 1, at=now_wall + 11.0)
    assert r2["closed"] is True

    # After 2 consecutive misses: misses == 2 >= max_missed_syncs -> group 2 DROPPED!
    assert len(job.plan.groups) == 2
    assert [g.group_id for g in job.plan.groups] == [0, 1]
    assert "lab2" not in job.progress.stages
    # Surviving groups had ZERO restarts throughout
    assert job.restarts == 0


def test_drop_group_after_1_miss_when_configured(running_three_groups):
    """When configured with max_missed_syncs=1, the group drops at the first boundary."""
    reg, store, q, job = running_three_groups
    job.max_missed_syncs = 1

    # lab2 departed the pool
    reg.drop("lab2")

    # Excuse group 2
    q.excuse_group(job, 2, why="lab2 departed")

    now_wall = time.time()
    blob = adapter_bytes(range(4))
    accept_sync(q, job, "lab0", blob, 0, at=now_wall)
    r = accept_sync(q, job, "lab1", blob, 0, at=now_wall + 1.0)
    assert r["closed"] is True

    # Dropped immediately on 1st miss
    assert len(job.plan.groups) == 2
    assert [g.group_id for g in job.plan.groups] == [0, 1]
    assert "lab2" not in job.progress.stages
    assert job.restarts == 0


def test_shrink_down_to_one_group(running_three_groups):
    """Shrinking from G=2 to G=1 allows the single survivor to continue training."""
    reg, store, q, job = running_three_groups
    job.max_missed_syncs = 1

    # lab2 and lab1 depart the pool
    reg.drop("lab2")
    reg.drop("lab1")

    # Drop group 2
    q.drop_group(job, 2)
    assert len(job.plan.groups) == 2

    # Now group 1 departs and is excused
    q.excuse_group(job, 1, why="lab1 departed")

    now_wall = time.time()
    blob = adapter_bytes(range(4))
    # Group 0 alone uploads
    r = accept_sync(q, job, "lab0", blob, 0, at=now_wall)
    # Barrier closes over group 0 alone!
    assert r["closed"] is True
    assert r["groups"] == [0]

    # Group 1 had 1 miss, so it drops -> G becomes 1!
    assert len(job.plan.groups) == 1
    assert job.plan.groups[0].group_id == 0

    # Group 0 can continue to sync outer_step=1 alone without error
    r_next = accept_sync(q, job, "lab0", blob, 1, at=now_wall + 10.0)
    assert r_next["closed"] is True
    assert r_next["groups"] == [0]
    assert job.restarts == 0


def _work(q, job, nodes: list[str], upto: int, at: float) -> None:
    """Make every stage look like it really trained, so D14 has a basis to pay."""
    for node in nodes:
        q.record_progress(
            job, node,
            [{"event": "ready", "microbatches": 1, "tokens_per_step": 1024}],
            at=at,
        )
        q.record_progress(job, node, [{"event": "step", "step": upto}], at=at)


def test_a_dropped_machine_is_still_paid_for_what_it_ran(running_three_groups):
    """D14 meters completed work, and a group that shrank out of a job did some.

    `drop_group` removes the stage rows the credit basis lives in, so by the time
    the job settles there is nothing left to pay against - not a zero entry, no
    entry at all. This is `_reject`'s bug at a second site: the machine trained
    for hours and the ledger says it was never there.
    """
    reg, store, q, job = running_three_groups
    job.submitter_id = "prof"
    _work(q, job, ["lab0", "lab1", "lab2"], upto=20, at=CLOCK)

    q.drop_group(job, 2)
    assert job.plan.num_groups == 2
    q.settle(job, at=CLOCK)

    # The whole ledger for this job, not one call's return: a departing machine
    # is paid when it departs, because that is the last moment it can be.
    paid = {
        e.node_id: e
        for e in q.credit_entries(job.job_id) if e.kind == "earned"
    }
    assert "lab0" in paid and "lab1" in paid
    assert "lab2" in paid, "the dropped machine ran 20 steps and earned nothing"
    assert paid["lab2"].credits > 0
    # And exactly once. Paying at the drop and again at settlement would be the
    # same defect with the sign flipped.
    assert [e.node_id for e in q.credit_entries(job.job_id)].count("lab2") == 1
    # The ledger still sums to zero: the submitter is debited for both payouts.
    assert sum(e.credits for e in q.credit_entries(job.job_id)) == pytest.approx(0.0)


def test_a_replaced_machine_is_still_paid_for_what_it_ran(running_three_groups):
    """Same site, older: `replan_group` deletes the stage rows too."""
    reg, store, q, job = running_three_groups
    _work(q, job, ["lab0", "lab1", "lab2"], upto=20, at=CLOCK)

    # One spare, so group 2 is rebuilt onto it rather than excused.
    reg.register(
        WorkerReport(node_id="lab9", tier=1, vram_free_gb=8.0, tflops=12.7,
                     host="192.168.10.99"),
        at=0.0,
    )
    beat(reg, ["lab9"], upto=CLOCK)
    for other in ["lab0", "lab1", "lab2"]:
        reg.record_link("lab9", other, 25.0)
        reg.record_link(other, "lab9", 25.0)

    ok, why = q.replan_group(job, 2, avoid=["lab2"], resume_step=20, now=CLOCK)
    assert ok, why

    paid = {
        e.node_id: e
        for e in q.credit_entries(job.job_id) if e.kind == "earned"
    }
    assert "lab2" in paid, "the replaced machine ran 20 steps and earned nothing"
    assert paid["lab2"].credits > 0


def test_a_renewed_lease_names_its_holder_after_a_missed_boundary(running_three_groups):
    """A group that missed a boundary holds nothing to copy a holder from.

    Renewal took the node id off the outgoing lease, so a group renewing after a
    miss was issued a lease held by `""` - a range the ledger says is spoken for
    and no machine is named against.
    """
    reg, store, q, job = running_three_groups
    q.release_lease(job, 0)
    led = q.ledger_for(job)
    assert not any(ls.group_id == 0 for ls in led.outstanding.values())

    q.renew_leases_for_completed_groups(job, [0], at=time.time())
    fresh = [ls for ls in led.outstanding.values() if ls.group_id == 0]
    assert len(fresh) == 1
    assert fresh[0].node_id == "lab0"


def test_a_barrier_nobody_will_arrive_at_closes_on_its_own(running_three_groups):
    """The deadlock the acceptance run found, and the reason `G` could not drop.

    A barrier's deadline was only ever evaluated by an upload. The group that
    has not uploaded is the one that left, so after the last arrival nothing
    looked at that deadline again - and an open outer step is precisely what
    forbids condemning a quiet machine, the rule that exists because averaging
    takes minutes and heartbeats stall through it. Each rule is right. Together
    they park the survivors forever.

    On hardware: two stages sat at step 59 while the dispatcher logged "not
    condemning a machine while the outer step is open" every ten seconds, for a
    machine killed eleven minutes earlier.
    """
    reg, store, q, job = running_three_groups
    blob = adapter_bytes(range(4))
    t0 = time.time()

    # Two of three arrive. The third is gone and will never upload.
    assert accept_sync(q, job, "lab0", blob, 0, at=t0)["closed"] is False
    assert accept_sync(q, job, "lab1", blob, 0, at=t0 + 1.0)["closed"] is False
    assert q.sync_open(job) is True

    # Before the deadline nothing may close: a slow group is not a gone one.
    assert close_stalled_sync(q, job, 0, at=t0 + 60.0) is None
    assert q.sync_step(job) == 0

    # After it, the stages still waiting close the step over whoever arrived.
    answer = close_stalled_sync(q, job, 0, at=t0 + 400.0)
    assert answer is not None and answer["closed"] is True
    assert answer["groups"] == [0, 1]
    assert answer["dropped_groups"] == [2]
    assert q.sync_step(job) == 1
    assert q.sync_open(job) is False       # the machine can be condemned now
    assert job.group_missed_syncs.get(2) == 1


def test_one_boundary_is_closed_once_however_many_callers_race_for_it(
    running_three_groups,
):
    """Two stages both gave up waiting and both averaged the same outer step.

    The averaging runs with no lock held, so both passed the "this can close"
    test. That used to be harmless - same inputs, same pure function, one row
    written. Sprint D put a group's consecutive-miss count, the lease renewal
    and group admission inside the commit, and none of those survive running
    twice for one boundary.

    On hardware the two closes landed 2m25s apart, contending for one disk. The
    second dropped group 2 after a single real miss and moved both survivors'
    leases over forty positions neither of them had read.
    """
    reg, store, q, job = running_three_groups
    blob = adapter_bytes(range(4))
    t0 = time.time()
    accept_sync(q, job, "lab0", blob, 0, at=t0)
    accept_sync(q, job, "lab1", blob, 0, at=t0 + 1.0)

    led = q.ledger_for(job)
    before = {ls.group_id: (ls.start, ls.end) for ls in led.outstanding.values()}

    first = close_stalled_sync(q, job, 0, at=t0 + 400.0)
    assert first is not None and first["closed"] is True
    assert job.group_missed_syncs.get(2) == 1
    after_one = {ls.group_id: (ls.start, ls.end) for ls in led.outstanding.values()}
    assert after_one != before          # the survivors were renewed, once

    # The straggler that was still averaging when the first caller committed.
    # `_finish_outer_step` directly, and not `close_stalled_sync`, because that
    # is where the second caller already was: it passed the "this can close"
    # test before anybody had committed, and no later guard can un-pass it.
    second = _finish_outer_step(q, job, 0, t0 + 401.0)
    assert second["closed"] is True
    assert job.group_missed_syncs.get(2) == 1, "one missed boundary, one miss"
    assert {
        ls.group_id: (ls.start, ls.end) for ls in led.outstanding.values()
    } == after_one, "a second close advanced leases over positions nobody read"
    assert q.sync_step(job) == 1


def test_late_group_merges_with_staleness_damping(running_three_groups):
    """Sprint H: A late group arriving within MAX_STALENESS merges with polynomial damping."""
    reg, store, q, job = running_three_groups
    blob0 = adapter_bytes(range(4), value=1.0)
    blob1 = adapter_bytes(range(4), value=1.0)
    t0 = time.time()
    accept_sync(q, job, "lab0", blob0, 0, at=t0)
    accept_sync(q, job, "lab1", blob1, 0, at=t0 + 1.0)

    # Step 0 closes after deadline without group 2
    closed = close_stalled_sync(q, job, 0, at=t0 + 400.0)
    assert closed is not None and closed["closed"] is True
    assert q.sync_step(job) == 1
    assert job.group_missed_syncs[2] == 1

    # Group 2 arrives 1 step late for step 0
    blob2 = adapter_bytes(range(4), value=1.0)
    ans = accept_sync(q, job, "lab2", blob2, 0, at=t0 + 410.0)
    assert ans["accepted"] is True
    assert ans["closed"] is True
    assert ans["late"] is True
    assert ans["merged"] is True
    assert ans["staleness"] == 1
    # damping for staleness 1 is (1+1)^(-0.8) ~= 0.5743
    assert abs(ans["damping"] - (2.0 ** -0.8)) < 1e-4
    assert job.group_missed_syncs[2] == 0


def test_late_group_exceeding_max_staleness_is_rejected_and_reseeded(running_three_groups):
    """Sprint H: A group arriving > MAX_STALENESS late is rejected and marked for re-seed."""
    reg, store, q, job = running_three_groups
    job.max_missed_syncs = 10
    blob = adapter_bytes(range(4), value=1.0)
    t0 = time.time()

    # Close 5 outer steps with groups 0 and 1
    for step in range(5):
        accept_sync(q, job, "lab0", blob, step, at=t0 + step * 500.0)
        accept_sync(q, job, "lab1", blob, step, at=t0 + step * 500.0 + 1.0)
        close_stalled_sync(q, job, step, at=t0 + step * 500.0 + 400.0)

    assert q.sync_step(job) == 5
    assert job.group_missed_syncs[2] == 5

    # Group 2 arrives with step 0 (staleness = 5 - 0 = 5 > MAX_STALENESS = 4)
    ans = accept_sync(q, job, "lab2", blob, 0, at=t0 + 2600.0)
    assert ans["accepted"] is False
    assert ans["reseed"] is True
    assert "staleness 5" in ans["reason"]
    assert 2 in job.reseeded_groups


def test_late_group_with_opposing_direction_is_rejected_and_reseeded(running_three_groups):
    """Sprint H: Late pseudo-gradient with cos < 0 against rolling direction is rejected."""
    reg, store, q, job = running_three_groups
    job.max_missed_syncs = 10
    # Step 0: seed step
    blob0 = adapter_bytes(range(4), value=1.0)
    blob1 = adapter_bytes(range(4), value=1.0)
    t0 = time.time()
    accept_sync(q, job, "lab0", blob0, 0, at=t0)
    accept_sync(q, job, "lab1", blob1, 0, at=t0 + 1.0)
    close_stalled_sync(q, job, 0, at=t0 + 400.0)

    # Step 1: groups 0 and 1 move in positive direction (value decreases to 0.8)
    blob0_step1 = adapter_bytes(range(4), value=0.8)
    blob1_step1 = adapter_bytes(range(4), value=0.8)
    accept_sync(q, job, "lab0", blob0_step1, 1, at=t0 + 500.0)
    accept_sync(q, job, "lab1", blob1_step1, 1, at=t0 + 501.0)
    close_stalled_sync(q, job, 1, at=t0 + 900.0)
    assert q.sync_step(job) == 2

    # Now rolling direction is established pointing in the +0.2 direction.
    # Group 2 arrives late for step 1, but its weights moved in OPPOSITE direction (value=1.5)
    blob2_opposing = adapter_bytes(range(4), value=1.5)
    ans = accept_sync(q, job, "lab2", blob2_opposing, 1, at=t0 + 910.0)
    assert ans["accepted"] is False
    assert ans["reseed"] is True
    assert ans["merged"] is False
    assert ans["cos"] < 0
    assert 2 in job.reseeded_groups
