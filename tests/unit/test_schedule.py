"""Tests for 1F1B scheduling.

The schedule is pure ordering, so it can be checked exhaustively here rather
than discovered on two machines. A wrong order does not produce a wrong number;
it produces both peers blocked on a read, which is the worst failure mode this
system has.

Several tests pin figures that `docs/research/RESEARCH_FINDINGS.md`, `docs/design/ARCHITECTURE.md`
and D6 already quote, so the prose and the code cannot drift apart silently.
"""

from __future__ import annotations

import pytest

from daemon.pipeline.schedule import (
    Op,
    OpKind,
    ScheduleError,
    activation_bytes_in_flight,
    bubble_fraction,
    peak_in_flight,
    simulate,
    stage_schedule,
    warmup_count,
)


def kinds(ops, kind):
    return [o.microbatch for o in ops if o.kind is kind]


# ───────────────────── each stage's own ordering ─────────────────────


@pytest.mark.parametrize("p", [1, 2, 4, 6])
@pytest.mark.parametrize("m", [1, 2, 4, 16])
def test_every_microbatch_is_forwarded_and_backwarded_exactly_once(p, m):
    for s in range(p):
        ops = stage_schedule(s, p, m)
        assert kinds(ops, OpKind.FORWARD) == list(range(m))
        assert kinds(ops, OpKind.BACKWARD) == list(range(m))


@pytest.mark.parametrize("p", [1, 2, 4, 6])
@pytest.mark.parametrize("m", [1, 2, 4, 16])
def test_a_microbatch_is_never_backwarded_before_it_is_forwarded(p, m):
    """Its activation would not exist yet."""
    for s in range(p):
        seen: set[int] = set()
        for op in stage_schedule(s, p, m):
            if op.kind is OpKind.FORWARD:
                seen.add(op.microbatch)
            else:
                assert op.microbatch in seen, f"stage {s} backwards {op} before forwarding it"


def test_the_last_stage_never_warms_up():
    """It computes the loss itself, so nothing has to come back before it starts."""
    for p in (1, 2, 4, 8):
        assert warmup_count(p - 1, p, 8) == 0
        first = stage_schedule(p - 1, p, 8)[:2]
        assert first == (Op(OpKind.FORWARD, 0), Op(OpKind.BACKWARD, 0))


def test_warmup_fills_the_stages_downstream():
    for s in range(4):
        assert warmup_count(s, 4, 16) == 3 - s


def test_warmup_cannot_exceed_the_microbatches_available():
    """A deep pipeline with few microbatches would otherwise forward what it has not got."""
    assert warmup_count(0, 8, 2) == 2
    ops = stage_schedule(0, 8, 2)
    assert kinds(ops, OpKind.FORWARD) == [0, 1]


def test_one_microbatch_reproduces_what_spike_6_actually_ran():
    for s in (0, 1):
        assert stage_schedule(s, 2, 1) == (Op(OpKind.FORWARD, 0), Op(OpKind.BACKWARD, 0))
    assert bubble_fraction(2, 1) == 0.5


# ───────────── memory, which is why 1F1B and not GPipe ─────────────


@pytest.mark.parametrize("p", [2, 4, 6])
def test_in_flight_activations_are_bounded_by_stage_depth(p):
    for s in range(p):
        assert peak_in_flight(stage_schedule(s, p, 32)) == p - s


@pytest.mark.parametrize("m", [4, 16, 64, 256])
def test_in_flight_activations_do_not_grow_with_microbatches(m):
    """The whole justification for 1F1B over GPipe.

    GPipe holds all `m` activations until its backward sweep starts, so raising
    `m` to cut the bubble costs memory linearly. Under 1F1B the peak is fixed by
    the pipeline depth, which is what makes `m` a free parameter on a 6 GB card.
    """
    assert peak_in_flight(stage_schedule(0, 4, m)) == 4


def test_activation_reservation_matches_the_architecture_doc():
    """ARCHITECTURE.md quotes 168 MB in flight at p=10.

    That is 10 stages x a ~16.8 MB activation, which is 2048 x 4096 x 2 bytes,
    the shape Spike 1's numbers were computed against.
    """
    per_microbatch = 2048 * 4096 * 2
    got = activation_bytes_in_flight(0, 10, 100, per_microbatch)
    assert got == 10 * per_microbatch
    assert 160e6 < got < 175e6


# ───────────────────────── bubble arithmetic ─────────────────────────


def test_bubble_matches_the_documented_formula():
    for p, m, expected in [(10, 100, 9 / 109), (100, 100, 99 / 199), (2, 4, 0.2)]:
        assert bubble_fraction(p, m) == pytest.approx(expected)


def test_the_two_figures_d6_was_decided_on():
    """D6 rejected deep pipelines on these numbers; they should stay true."""
    assert bubble_fraction(100, 100) == pytest.approx(0.497, abs=0.001)
    assert bubble_fraction(10, 100) == pytest.approx(0.083, abs=0.001)


def test_microbatching_is_what_cuts_the_bubble_not_1f1b():
    """Same makespan as GPipe. Only `m` moves this number."""
    assert bubble_fraction(2, 1) == 0.5
    assert bubble_fraction(2, 4) == 0.2
    assert bubble_fraction(2, 16) < 0.06


def test_a_single_stage_has_no_bubble():
    assert bubble_fraction(1, 1) == 0.0


# ────────────────── the whole pipeline, run together ──────────────────


@pytest.mark.parametrize("p", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_the_schedule_never_deadlocks(p, m):
    order = simulate(p, m)
    assert len(order) == 2 * p * m, "every stage does m forwards and m backwards"


def test_simulation_respects_the_cross_stage_dependencies():
    """A stage cannot forward before its upstream, or backward before its downstream."""
    p, m = 4, 4
    at: dict[tuple[int, OpKind, int], int] = {}
    for t, (s, op) in enumerate(simulate(p, m)):
        at[(s, op.kind, op.microbatch)] = t
    for k in range(m):
        for s in range(1, p):
            assert at[(s - 1, OpKind.FORWARD, k)] < at[(s, OpKind.FORWARD, k)]
        for s in range(p - 1):
            assert at[(s + 1, OpKind.BACKWARD, k)] < at[(s, OpKind.BACKWARD, k)]


def test_overlap_actually_happens():
    """The point of the exercise.

    With m=1 stage 0 has nothing to do between sending its activation and
    receiving the gradient. With m=4 it forwards the next microbatch there, so
    a forward is interleaved between its first send and its first backward.
    """
    stage0 = stage_schedule(0, 2, 4)
    first_backward = next(i for i, o in enumerate(stage0) if o.kind is OpKind.BACKWARD)
    assert first_backward > 1, "stage 0 does more than one forward before its first backward"
    assert stage0[1] == Op(OpKind.FORWARD, 1)


# ───────────────────── refuse rather than hang ─────────────────────


@pytest.mark.parametrize("args", [(0, 0, 4), (-1, 2, 4), (2, 2, 4), (0, 2, 0)])
def test_impossible_schedules_are_refused(args):
    with pytest.raises(ScheduleError):
        stage_schedule(*args)


def test_bubble_of_an_empty_pipeline_is_refused():
    with pytest.raises(ScheduleError):
        bubble_fraction(0, 4)
