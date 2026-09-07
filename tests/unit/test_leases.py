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
