"""The lease ledger: what makes `G` free to change mid-run.

The property under test throughout is coverage. A stage used to derive its share
of the corpus from `G`, which is exact only while every group agrees on `G` -
and against the real 124,267-window corpus, admitting a third group while two
still believe `G=2` trains 41,423 windows twice, a third of it. Leases replace
the derivation, so the only thing that can go wrong is the ledger, and the only
thing worth testing is that it cannot.
"""

from __future__ import annotations

import random

import pytest

from daemon.data.leases import DEFAULT_LEASE_TIMEOUT_S, LeaseError, Ledger

TOTAL = 1000


def ledger(total: int = TOTAL) -> Ledger:
    return Ledger(total=total)


def take(led: Ledger, group: int, size: int, at: float = 0.0):
    return led.issue("j", group, f"node-{group}", size, at)


# ───────────────────────── coverage ─────────────────────────


def test_no_position_is_ever_leased_to_two_groups_at_once():
    """The whole reason this module exists."""
    led = ledger()
    held = [take(led, g, 100) for g in range(5)]
    seen: set[tuple[int, int]] = set()
    for lease in held:
        for pos in range(lease.start, lease.end):
            key = (lease.epoch, pos)
            assert key not in seen, f"position {pos} of epoch {lease.epoch} leased twice"
            seen.add(key)
    assert len(seen) == 500


def test_a_group_joining_midway_takes_only_what_is_left():
    """`G` changes and nothing is re-derived. Two groups run, a third arrives,
    and the third gets the next unissued range rather than a slice computed from
    a group count the other two have never heard of."""
    led = ledger()
    a, b = take(led, 0, 200), take(led, 1, 200)
    assert (a.start, a.end) == (0, 200)
    assert (b.start, b.end) == (200, 400)

    joiner = take(led, 2, 200)
    assert (joiner.start, joiner.end) == (400, 600)
    assert joiner.epoch == a.epoch
    # And the two that were already running were not disturbed.
    assert led.outstanding[(a.epoch, a.start)] == a
    assert led.outstanding[(b.epoch, b.start)] == b


def test_a_group_that_leaves_gives_its_range_back_whole():
    """Partly trained, and it goes back entire. Tracking progress inside a lease
    needs the holder to report it, and the holder is the thing that stopped
    reporting. Duplicate over gap."""
    led = ledger()
    a = take(led, 0, 100)
    take(led, 1, 100)
    led.release_group(0)

    assert not [x for x in led.outstanding.values() if x.group_id == 0]
    again = take(led, 2, 100)
    assert (again.start, again.end) == (a.start, a.end), "the range was not re-issued"


def test_a_reclaimed_range_is_re_issued_before_the_cursor_moves_on():
    """A range skipped here is never trained by anyone, and a corpus with a hole
    in it is silent about having one."""
    led = ledger()
    take(led, 0, 100)                 # [0, 100)
    take(led, 1, 100)                 # [100, 200)
    led.release_group(0)

    assert take(led, 3, 100).start == 0, "the free range was not drained first"
    assert take(led, 4, 100).start == 200, "the cursor did not resume where it was"


def test_a_reclaimed_range_larger_than_the_next_lease_is_split_not_lost():
    led = ledger()
    take(led, 0, 300)
    led.release_group(0)

    first = take(led, 1, 100)
    second = take(led, 2, 100)
    third = take(led, 3, 100)
    assert [(first.start, first.end), (second.start, second.end), (third.start, third.end)] == [
        (0, 100), (100, 200), (200, 300)
    ]
    assert take(led, 4, 100).start == 300, "the cursor moved on before the range drained"


def test_the_whole_corpus_is_covered_exactly_once_per_epoch():
    """Issue until the epoch turns, and check every position was handed out."""
    led = ledger(total=1000)
    seen: list[int] = []
    group = 0
    while led.epoch == 0:
        lease = take(led, group, 137)     # coprime with 1000, so the last is short
        seen.extend(range(lease.start, lease.end))
        led.complete(lease)
        group += 1
    assert sorted(seen) == list(range(1000))


# ───────────────────────── epochs ─────────────────────────


def test_the_last_lease_of_an_epoch_is_short_rather_than_wrapping():
    """A lease that straddled the end would name positions from two different
    permutations, and the epoch is what makes a second pass a different order
    rather than the same one."""
    led = ledger(total=250)
    take(led, 0, 200)
    tail = take(led, 1, 200)
    assert (tail.start, tail.end) == (200, 250)
    assert tail.epoch == 0
    assert led.epoch == 1 and led.cursor == 0

    nxt = take(led, 2, 100)
    assert nxt.epoch == 1 and (nxt.start, nxt.end) == (0, 100)


# ───────────────────────── refusals ─────────────────────────


def test_a_group_cannot_hold_two_leases_at_once():
    """Two live leases on one group means it has forgotten one, and a forgotten
    lease is a hole that only shows up as a corpus never fully seen."""
    led = ledger()
    take(led, 0, 100)
    with pytest.raises(LeaseError, match="already holds"):
        take(led, 0, 100)


def test_completing_a_lease_twice_is_refused():
    led = ledger()
    lease = take(led, 0, 100)
    led.complete(lease)
    with pytest.raises(LeaseError, match="not outstanding"):
        led.complete(lease)


def test_a_completed_range_does_not_come_back():
    led = ledger()
    lease = take(led, 0, 100)
    led.complete(lease)
    assert take(led, 1, 100).start == 100, "a completed range was re-issued"


def test_an_empty_corpus_has_nothing_to_lease():
    with pytest.raises(LeaseError, match="nothing to lease"):
        Ledger(total=0)


def test_a_lease_of_nothing_is_refused():
    with pytest.raises(LeaseError, match="not a lease"):
        take(ledger(), 0, 0)


# ───────────────────────── timeouts ─────────────────────────


def test_a_silent_holder_loses_its_lease_only_after_the_timeout():
    """Reclaiming while a holder is merely slow is work done twice for nothing,
    which is why this is longer than the dispatcher's own patience."""
    led = ledger()
    take(led, 0, 100, at=0.0)
    assert led.reclaim(at=DEFAULT_LEASE_TIMEOUT_S - 1) == []
    assert len(led.outstanding) == 1

    reclaimed = led.reclaim(at=DEFAULT_LEASE_TIMEOUT_S + 1)
    assert [x.group_id for x in reclaimed] == [0]
    assert take(led, 1, 100).start == 0, "the reclaimed range was not re-issued"


def test_reclaim_says_what_was_lost():
    """So an operator learns which groups dropped work from the report, rather
    than from a corpus that came up short."""
    led = ledger()
    take(led, 0, 100, at=0.0)
    take(led, 1, 100, at=0.0)
    take(led, 2, 100, at=1000.0)
    lost = led.reclaim(at=DEFAULT_LEASE_TIMEOUT_S + 1)
    assert sorted(x.group_id for x in lost) == [0, 1]


# ───────────────────────── the property that matters ─────────────────────────


def test_coverage_survives_an_arbitrary_storm_of_joins_and_departures():
    """The requirement, as a property rather than a scenario.

    People arrive, leave mid-interval, come back, and run at different speeds, in
    an order nobody chose. Under all of it exactly one thing must hold: within an
    epoch, every position is trained at least once and the ledger never claims a
    position is finished when it is not.

    Duplicates are allowed and counted - a range reclaimed from a departure goes
    back whole, so some of it is trained twice, which is the trade this module
    makes on purpose. Gaps are not allowed at all.
    """
    rng = random.Random(20260907)
    led = ledger(total=2000)
    live: dict[int, object] = {}
    completed: list[tuple[int, int, int]] = []
    now = 0.0
    next_group = 0

    for _ in range(4000):
        now += rng.uniform(0.5, 30.0)
        roll = rng.random()

        if roll < 0.40 and len(live) < 8:
            # Somebody joins, or a group asks for its next interval.
            gid = next_group if rng.random() < 0.3 else (
                rng.choice(sorted(live)) if live else next_group
            )
            if gid in live:
                continue
            if gid == next_group:
                next_group += 1
            live[gid] = take(led, gid, rng.choice([50, 137, 400]), at=now)
        elif roll < 0.75 and live:
            # A group finishes its interval.
            gid = rng.choice(sorted(live))
            lease = live.pop(gid)
            led.complete(lease)                                    # type: ignore[arg-type]
            completed.append((lease.epoch, lease.start, lease.end))  # type: ignore[attr-defined]
        elif roll < 0.90 and live:
            # A group vanishes mid-interval.
            gid = rng.choice(sorted(live))
            live.pop(gid)
            led.release_group(gid)
        else:
            # Time passes and the ledger takes back what it has not heard about.
            for lease in led.reclaim(at=now):
                live.pop(lease.group_id, None)

    # The storm has to have got somewhere, or the assertion below never runs and
    # this test passes by doing nothing.
    assert led.epoch >= 1, f"the storm never finished an epoch (cursor {led.cursor})"
    assert len(completed) > 20, f"only {len(completed)} intervals completed"

    # Whatever happened, epoch 0 must be covered without a hole.
    epoch0 = [(s, e) for ep, s, e in completed if ep == 0]
    seen = [0] * 2000
    for start, end in epoch0:
        for pos in range(start, end):
            seen[pos] += 1
    # Still-outstanding and still-free ranges of epoch 0 are accounted for as
    # not-yet-done rather than as holes.
    pending = [
        (x.start, x.end) for x in led.outstanding.values() if x.epoch == 0
    ] + [(s, e) for ep, s, e in led.free if ep == 0]
    for start, end in pending:
        for pos in range(start, end):
            seen[pos] += 1
    holes = [i for i, c in enumerate(seen) if c == 0]
    assert not holes, f"{len(holes)} positions of epoch 0 belong to nobody, e.g. {holes[:5]}"

    # And no group ever held two leases, at any point, or `issue` would have raised.
    assert len(led.outstanding) == len(
        {x.group_id for x in led.outstanding.values()}
    ), "a group ended up holding two leases"


# ───────────────────────── surviving a restart ─────────────────────────


def test_a_ledger_comes_back_exactly_as_it_went_away():
    """An orchestrator restart that forgot the ledger would re-issue `[0, ...)`
    to the first asker and retrain the corpus from the beginning. The old
    derivation from `G` at least had the virtue of being stable across a
    restart; a ledger that forgets is worse than the thing it replaced."""
    led = ledger(total=1000)
    take(led, 0, 300, at=5.0)
    take(led, 1, 300, at=6.0)
    led.release_group(0)
    take(led, 2, 100, at=7.0)

    back = Ledger.from_json(led.as_json())

    assert back.total == led.total
    assert back.cursor == led.cursor
    assert back.epoch == led.epoch
    assert back.free == led.free
    assert back.outstanding == led.outstanding
    assert back.issued_positions() == led.issued_positions()
    # And it goes on issuing exactly what the original would have, rather than
    # starting over: the remainder of group 0's reclaimed range, not position 0.
    restored, original = take(back, 3, 100), take(led, 4, 100)
    assert (restored.start, restored.end) == (original.start, original.end)
    assert restored.start != 0, "the reclaimed range was re-issued from its start"


def test_a_restored_ledger_keeps_issuing_from_the_free_list_first():
    led = ledger(total=1000)
    take(led, 0, 200)
    take(led, 1, 200)
    led.release_group(0)

    back = Ledger.from_json(led.as_json())
    assert take(back, 5, 200).start == 0, "the reclaimed range was forgotten"
    assert take(back, 6, 200).start == 400, "the cursor was forgotten"


# ───────────────────── the queue owns the answer ─────────────────────


def _queue_with_corpus(windows: int = 1000):
    """A planned two-group job whose corpus size has been reported."""
    from daemon.node.workers import WorkerRegistry, WorkerReport
    from daemon.scheduler.jobs import JobQueue
    from daemon.scheduler.topology import ModelProfile

    GB = 1_000_000_000
    reg = WorkerRegistry()
    ids = [f"lab{i}" for i in range(4)]
    for i, node in enumerate(ids):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{10 + i}"),
            at=0.0,
        )
    t = 0.0
    while t < 300.0:
        t += 30.0
        for node in ids:
            reg.heartbeat(node, at=t)
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, 25.0)

    profile = ModelProfile(
        name="m", hidden_size=2048,
        per_layer_bytes=tuple([int(0.4 * GB)] * 8),
        per_layer_kv_bytes=tuple([0] * 8),
        embedding_bytes=0, lm_head_bytes=0,
    )
    q = JobQueue(reg)
    job = q.plan(q.submit("m", profile, steps=100, microbatches=2, batch=2), now=300.0)
    q.note_corpus(job, {"event": "corpus", "windows": windows, "seed": 7})
    return q, job, reg


def test_a_job_has_no_ledger_until_a_worker_says_how_big_the_corpus_is():
    """The window count depends on the tokeniser, which lives in the runtime.
    Until a stage-0 worker reports it there is nothing to lease, and a trainer
    with no lease derives its span from `groups` exactly as it always did -
    which is what makes turning this on unable to break a running job."""
    from daemon.scheduler.topology import ModelProfile

    q, job, _ = _queue_with_corpus()
    fresh = ModelProfile(
        name="m", hidden_size=8, per_layer_bytes=(1,), per_layer_kv_bytes=(0,),
        embedding_bytes=0, lm_head_bytes=0,
    )
    unknown = q.submit("m", fresh)
    assert q.ledger_for(unknown) is None
    assert q.lease_for(unknown, 0, "lab0") is None

    assert q.ledger_for(job) is not None


def test_every_stage_of_a_group_is_told_the_same_span():
    """They must be: two stages of one group reading different windows compute a
    forward pass over one batch and a backward over another."""
    q, job, _ = _queue_with_corpus()
    first = q.lease_for(job, 0, "lab0")
    again = q.lease_for(job, 0, "lab1")

    assert first is not None
    assert (again.start, again.end, again.epoch) == (first.start, first.end, first.epoch)


def test_two_groups_are_leased_ranges_that_do_not_overlap():
    q, job, _ = _queue_with_corpus()
    a = q.lease_for(job, 0, "lab0")
    b = q.lease_for(job, 1, "lab2")

    assert a is not None and b is not None
    assert a.end <= b.start or b.end <= a.start
    assert (a.epoch, a.start) != (b.epoch, b.start)


def test_a_lease_covers_an_interval_and_not_the_whole_run():
    """One outer-sync interval, because that is exactly when membership is
    allowed to change and therefore the only moment a span can be replaced
    without restarting a trainer."""
    q, job, _ = _queue_with_corpus(windows=100_000)
    job.sync_every = 10
    lease = q.lease_for(job, 0, "lab0")

    assert lease is not None
    # 10 steps x 2 micro-batches x 2 windows, with room for the held-out ones a
    # stage steps over.
    assert 40 <= lease.size <= 60


def test_a_job_with_no_outer_sync_leases_the_whole_run_at_once():
    """No barrier means no moment at which a span could be replaced, so there is
    nothing to renew and splitting it would only add bookkeeping."""
    q, job, _ = _queue_with_corpus(windows=100_000)
    job.sync_every = 0
    lease = q.lease_for(job, 0, "lab0")

    assert lease is not None
    assert lease.size >= job.steps * job.microbatches * job.batch


def test_a_departing_group_gives_its_positions_back():
    q, job, _ = _queue_with_corpus()
    first = q.lease_for(job, 0, "lab0")
    assert first is not None

    assert [x.start for x in q.release_lease(job, 0)] == [first.start]
    # And the next asker is given them, rather than the cursor moving on.
    again = q.lease_for(job, 2, "lab3")
    assert again is not None and again.start == first.start


def test_the_ledger_survives_an_orchestrator_restart():
    """A ledger that forgets re-issues `[0, ...)` to the first asker and
    retrains the corpus from the beginning, which is worse than the derivation
    from `G` it replaces."""
    q, job, _ = _queue_with_corpus()
    q.lease_for(job, 0, "lab0")
    second = q.lease_for(job, 1, "lab2")
    assert second is not None
    assert job.ledger, "the ledger was never written to the job"

    # What `_restore` hands back: the job, with its ledger, and no memory.
    q._ledgers.clear()
    third = q.lease_for(job, 2, "lab3")

    assert third is not None
    assert third.start == second.end, "the cursor came back at zero"


def _read_by(q, job, reg, node, at):
    """The positions a stage's trainer reads of its lease, by the trainer's own
    arithmetic (`into_lease`, `skipped_into_lease` at no skip)."""
    from daemon.scheduler import rates

    a = q.assignment_for(node, reg, at=at)
    assert a is not None and a.span_start >= 0, a
    per_step = max(1, job.microbatches * job.batch)
    into = rates.updates_before(max(0, a.resume_step) % job.sync_every, a.rate) * per_step
    return a.group_id, (a.span_start + into, a.span_end)


def test_a_whole_job_plan_mid_interval_leaves_no_position_leased_unread():
    """A wake or a recovery resumes every group at its frozen step, mid-interval,
    and re-plans the whole job. A group kept its lease at the rate it no longer
    had, and a lease issued then was read from the resume's offset in: the head
    or the tail was marked trained and nobody read it (review, 2026-11-08)."""
    from daemon.scheduler.jobs import JobState

    q, job, reg = _queue_with_corpus(windows=100_000)
    assert job.sync_every > 0
    first = {sp.group_id: n for n, sp in job.progress.stages.items() if sp.stage_index == 0}
    job.group_rates[0] = 2.0
    for n in first.values():
        q.assignment_for(n, reg, at=300.0)

    job.state = JobState.HIBERNATING
    job.resume_step = job.sync_every + job.sync_every // 2
    for t in (330.0, 360.0, 390.0, 400.0):
        for n in [f"lab{i}" for i in range(4)]:
            reg.heartbeat(n, vram_free_gb=8.0, at=t)
    woke = q.plan(job, now=400.0, soft=True)
    assert woke.state is JobState.PLANNED, woke.reason
    led = q.ledger_for(job)
    for n in sorted({n for n, sp in job.progress.stages.items() if sp.stage_index == 0}):
        gid, read = _read_by(q, job, reg, n, 400.0)
        [lease] = [x for x in led.outstanding.values() if x.group_id == gid]
        assert read == (lease.start, lease.end), f"group {gid} reads {read} of {lease}"


def test_a_lease_issued_mid_interval_near_an_epochs_end_holds_its_whole_lead():
    """A range at the end of an epoch no longer than the lead had its lead cut
    to fit, and the trainer, which skips the whole of it (`into_lease`), read
    nothing of the lease: the position it held was marked trained and never
    was (data review, 2026-11-08). The short tail waits for a holder that reads
    it from its start, and this one takes the next epoch's range."""
    led = Ledger(total=1000, cursor=990)
    lease = led.issue("j", 0, "lab0", 200, 0.0, lead=50)
    assert lease.lead == 50
    assert lease.end - lease.start > 0
    # And the tail is not lost: a holder with no lead takes it.
    tail = led.issue("j", 1, "lab1", 200, 0.0)
    assert (tail.epoch, tail.start, tail.end) == (0, 990, 1000)


def test_what_a_group_trained_before_the_ledger_is_never_leased_again():
    """The group that builds the corpus trains before anyone knows its size,
    so with no lease, from `T * g // G`; the ledger made from its report then
    handed those positions out again, an interval trained twice (T28, data
    review, 2026-11-08). Its `corpus` event says what it is reading."""
    q, job, _ = _queue_with_corpus(windows=0)
    assert q.ledger_for(job) is None
    builder = job.plan.groups[1].stages[0].node_id
    q.record_progress(job, builder, [{
        "event": "corpus", "windows": 1000, "seed": 7, "leased": False,
        "span": [500, 1000], "span_epoch": 0, "resume_offset": 0,
    }])
    trained = (500, 500 + q.interval_windows(job, 1))
    nodes = {0: job.plan.groups[0].stages[0].node_id, 1: builder}
    led = q.ledger_for(job)
    seen = [trained]
    while led.epoch == 0:
        for gid, node in nodes.items():
            lease = q.lease_for(job, gid, node)
            assert lease is not None
            if lease.epoch == 0:
                seen.append((lease.start, lease.end))
            led.complete(lease)
    # Every position of the first pass once: none twice, none never.
    covered = sorted(seen)
    assert covered[0][0] == 0 and covered[-1][1] == 1000, covered
    assert all(a[1] == b[0] for a, b in zip(covered, covered[1:], strict=False)), covered


def test_a_leased_groups_report_carves_nothing():
    q, job, _ = _queue_with_corpus()
    lease = q.lease_for(job, 0, job.plan.groups[0].stages[0].node_id)
    before = (q.ledger_for(job).cursor, list(q.ledger_for(job).free))
    q.record_progress(job, job.plan.groups[0].stages[0].node_id, [{
        "event": "corpus", "windows": 1000, "seed": 7, "leased": True,
        "span": [lease.start, lease.end], "span_epoch": 0, "resume_offset": 0,
    }])
    assert (q.ledger_for(job).cursor, list(q.ledger_for(job).free)) == before


def test_carving_a_range_moves_the_cursor_past_it_and_keeps_the_gap():
    from daemon.data.leases import Ledger

    led = Ledger(total=100)
    led.carve(0, 40, 60)
    assert (led.cursor, led.free) == (60, [(0, 0, 40)])
    led.carve(0, 10, 20)
    assert led.free == [(0, 0, 10), (0, 20, 40)]
    led.carve(0, 90, 100)
    assert (led.epoch, led.cursor) == (1, 0) and (0, 60, 90) in led.free
