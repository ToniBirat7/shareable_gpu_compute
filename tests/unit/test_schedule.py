"""Deterministic global ordering and consumed ranges (D21, step 1).

The test that matters is `test_changing_G_...`: it is the measured failure this
module exists to remove, run against both the old scheme and the new one.
"""

from __future__ import annotations

import pytest

from daemon.data.corpus import order, shard
from daemon.data.schedule import Schedule, ScheduleError, Span, _halves, permute

# ───────────────────────── the permutation ─────────────────────────

@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 16, 17, 63, 64, 65, 100, 257, 1000])
def test_the_order_is_a_bijection_at_every_size(n):
    """A Feistel network is a bijection for any round function, and cycle-walking
    preserves that on a subset. If this ever fails, windows are being dropped or
    trained twice and no other test would say so."""
    assert sorted(permute(i, n, seed=42) for i in range(n)) == list(range(n))


def test_the_order_does_not_depend_on_how_many_groups_there_are():
    """The whole point. `permute` takes count, seed and epoch - there is no group
    argument to pass, which is the strongest form this guarantee can take."""
    a = [permute(i, 500, seed=7) for i in range(500)]
    b = [permute(i, 500, seed=7) for i in range(500)]
    assert a == b


def test_seed_and_epoch_both_change_the_order():
    base = [permute(i, 200, seed=1, epoch=0) for i in range(200)]
    assert [permute(i, 200, seed=2, epoch=0) for i in range(200)] != base
    assert [permute(i, 200, seed=1, epoch=1) for i in range(200)] != base
    # ...and each is still a permutation
    for kw in ({"seed": 2, "epoch": 0}, {"seed": 1, "epoch": 1}):
        assert sorted(permute(i, 200, **kw) for i in range(200)) == list(range(200))


def test_the_order_actually_shuffles():
    """A bijection that is the identity is a bijection. Check it moves things."""
    fixed = sum(1 for i in range(1000) if permute(i, 1000, seed=3) == i)
    assert fixed < 20, f"{fixed} positions unmoved; this is barely a shuffle"


def test_cycle_walking_is_bounded_because_the_domain_is_a_power_of_four():
    """Cost per lookup is (rounds x walks) hashes, and the walk count is
    domain/count. A power-of-two domain would be under 2x; a power of four is
    under 4x worst case and 1.72x at D21's real corpus size. If this bound ever
    breaks, `permute` gets slow rather than wrong, which is harder to notice."""
    for n in (7, 100, 1000, 65_537, 9_765_625):
        domain = 1 << (2 * _halves(n))
        assert n <= domain < 4 * n, f"count {n}: domain {domain} is not within 4x"

    # The real one, from D21: 1B model, 20B tokens, 2049-id windows.
    windows = 20_000_000_000 // 2048
    assert (1 << (2 * _halves(windows))) / windows < 2.0


def test_the_order_is_never_materialised():
    """The reason this is a Feistel network and not a shuffled list.

    A corpus of a trillion windows cannot be permuted by shuffling a list of that
    length in any amount of memory, and this answers position queries in it
    anyway. That is the property, and asking for one lookup in an absurd corpus
    is the only honest way to assert it.
    """
    import tracemalloc

    huge = 10**12
    tracemalloc.start()
    got = [permute(i, huge, seed=1) for i in (0, huge // 2, huge - 1)]
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert all(0 <= g < huge for g in got)
    assert len(set(got)) == 3
    assert peak < 100_000, f"{peak} bytes to permute in a corpus of {huge}"


def test_a_position_outside_the_corpus_is_refused():
    with pytest.raises(ScheduleError, match="outside"):
        permute(100, 100, seed=1)
    with pytest.raises(ScheduleError, match="outside"):
        permute(-1, 100, seed=1)
    with pytest.raises(ScheduleError, match="no order"):
        permute(0, 0, seed=1)


# ───────────── the bug this module exists to remove ─────────────

def test_changing_G_under_the_old_scheme_loses_and_duplicates_data():
    """The measured failure, pinned so it cannot come back unnoticed.

    `windows[g::G]` makes the sample-to-group mapping a function of G, so
    admitting a group re-serves most of what one group already trained and skips
    windows nobody has seen.
    """
    corpus = list(range(1000))
    seed, steps, per_step = 7, 100, 4

    def seen(G, g):
        s = shard(corpus, g, G)
        s = [s[i] for i in order(len(s), seed)]
        return set(s[: (steps * per_step) % len(s)])

    before, after = seen(2, 0), seen(3, 0)
    assert len(after - before) == 45      # skipped: never trained, marked seen
    assert len(before - after) == 379     # re-served: trained again
    assert len(set(shard(corpus, 0, 2)) & set(shard(corpus, 0, 3))) == 167


def test_changing_G_under_the_new_scheme_loses_and_duplicates_nothing():
    """The same event, with positions assigned as ranges over a fixed order.

    Two groups train 400 positions between them, a third joins, and the run
    continues. Every window is trained exactly once because a position means the
    same window whatever G is.
    """
    s = Schedule(count=1000, seed=7)

    at_G2 = [s.assign(200), s.assign(200)]
    for span in at_G2:
        s.complete(span)

    # A third group arrives. Nothing is recomputed and nothing is re-sharded.
    at_G3 = []
    while (span := s.assign(200)) is not None:
        at_G3.append(span)
        s.complete(span)

    trained = [w for span in at_G2 + at_G3 for w in span.windows(1000, 7)]
    assert len(trained) == 1000
    assert sorted(trained) == list(range(1000)), "a window was skipped or repeated"
    assert s.done() == 1000
    assert s.exhausted()


# ───────────────────────── assignment ─────────────────────────

def test_assignment_is_disjoint_and_covers_the_epoch():
    s = Schedule(count=997, seed=1)          # deliberately not divisible
    spans = []
    while (span := s.assign(100)) is not None:
        spans.append(span)
    assert sum(len(x) for x in spans) == 997
    covered = [p for x in spans for p in range(x.lo, x.hi)]
    assert sorted(covered) == list(range(997))


def test_a_dead_group_returns_its_work_instead_of_losing_it():
    """`windows[g::G]` cannot do this: a departed group's slice simply stops
    being trained. torchft's own docstring concedes the same about disjoint
    sharding."""
    s = Schedule(count=300, seed=1)
    a, b, c = s.assign(100), s.assign(100), s.assign(100)
    s.complete(a)
    s.complete(c)
    s.release(b)                              # the group holding b died
    assert not s.exhausted()
    again = s.assign(100)
    assert again == b                         # reissued, not lost
    s.complete(again)
    assert s.done() == 300
    assert s.exhausted()


def test_a_group_that_dies_part_way_only_costs_what_it_had_left():
    """Releasing a span must not undo the part of it already finished."""
    s = Schedule(count=1000, seed=1)
    span = s.assign(1000)
    s.complete(Span(0, 900))                  # 900 positions did land
    s.release(span)
    assert s.done() == 900
    reissued = s.assign(1000)
    assert reissued == Span(900, 1000)        # only the remainder
    assert len(reissued) == 100


def test_returned_work_is_reissued_before_new_positions():
    """Otherwise a run drains the epoch and only then retries its failures, so a
    node that dies early is retried last."""
    s = Schedule(count=1000, seed=1)
    first = s.assign(100)
    s.release(first)
    assert s.assign(100) == first


def test_completing_twice_is_harmless():
    """A worker may report a span, time out, and report it again."""
    s = Schedule(count=100, seed=1)
    span = s.assign(50)
    s.complete(span)
    s.complete(span)
    assert s.done() == 50


def test_an_empty_or_reversed_span_is_refused():
    with pytest.raises(ScheduleError, match="empty or reversed"):
        Span(5, 5)
    with pytest.raises(ScheduleError, match="empty or reversed"):
        Span(9, 4)


def test_assigning_nothing_is_refused():
    s = Schedule(count=10, seed=1)
    with pytest.raises(ScheduleError, match="cannot assign"):
        s.assign(0)


def test_outstanding_counts_only_work_in_flight():
    s = Schedule(count=1000, seed=1)
    a, b = s.assign(300), s.assign(300)
    assert s.outstanding() == 600
    s.complete(a)
    assert s.outstanding() == 300
    s.release(b)
    assert s.outstanding() == 0


# ───────────────────────── replay and resume ─────────────────────────

def test_a_span_replays_to_the_same_windows_forever():
    """The precondition for a loss-spike rollback: what a stage trained must be
    recomputable long after the stage is gone."""
    span = Span(400, 420)
    once = span.windows(10_000, seed=99, epoch=2)
    assert span.windows(10_000, seed=99, epoch=2) == once
    assert len(once) == 20
    assert len(set(once)) == 20


def test_skipping_a_span_retires_it_without_training_it():
    """PaLM's mitigation is to restart before a spike and skip the batches that
    caused it. That needs 'finished with' to be sayable separately from 'trained',
    which `release` would undo."""
    s = Schedule(count=1000, seed=1)
    bad = s.assign(100)
    s.skip(bad)
    s.release(bad)                            # a late report from the dead worker
    assert s.assign(100).lo == 100            # the skipped span is not reissued


def test_state_round_trips_including_the_ragged_parts():
    s = Schedule(count=1000, seed=5, epoch=3)
    a, b = s.assign(200), s.assign(200)
    s.complete(a)
    s.release(b)
    back = Schedule.from_json(s.as_json())
    assert back.as_json() == s.as_json()
    assert back.assign(200) == b              # the free list survived
    assert back.done() == 200


def test_the_state_carries_count_and_seed_so_a_changed_corpus_is_detectable():
    """Resuming against a different corpus silently re-permutes every position.
    Streaming omits this and it is their worst hole."""
    s = Schedule(count=1000, seed=5)
    raw = s.as_json()
    assert raw["count"] == 1000
    assert raw["seed"] == 5


def test_a_new_epoch_reorders_and_starts_over():
    s = Schedule(count=100, seed=1)
    while s.assign(50) is not None:
        pass
    assert s.exhausted()
    first = Span(0, 100).windows(100, 1, epoch=0)
    s.advance_epoch()
    assert not s.exhausted()
    assert s.epoch == 1
    assert s.done() == 0
    assert Span(0, 100).windows(100, 1, epoch=1) != first


def test_a_corpus_of_zero_windows_is_refused():
    with pytest.raises(ScheduleError, match="cannot be scheduled"):
        Schedule(count=0, seed=1)


def test_the_ledger_stays_small_as_spans_accumulate():
    """Adjacent spans coalesce. Without it, a long run's state grows without
    bound and the resume payload with it."""
    s = Schedule(count=10_000, seed=1)
    for _ in range(100):
        s.complete(s.assign(100))
    assert len(s.as_json()["done"]) == 1      # one merged span, not 100
    assert s.done() == 10_000
