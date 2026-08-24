"""1F1B pipeline scheduling: which microbatch a stage touches, and when.

Spike 6 ran one microbatch in flight, so the two GPUs took turns and the run was
not parallel in any useful sense. It finished faster than the single-machine
baseline only because one card was contended and the other was idle. This module
is what makes the overlap real: while stage 0 computes microbatch k+1, stage 1
is computing k, and the activation for k+1 travels while both are busy.

Two quantities decide whether a pipeline is worth running, and they pull apart:

**Bubble** is `(p-1)/(m+p-1)`, and 1F1B does *not* improve it. GPipe has the same
makespan. Going from m=1 to m=4 on two stages takes the bubble from 50% to 20%;
that gain comes from microbatching, not from 1F1B.

**Memory** is where 1F1B earns its place, and on this project it is the binding
constraint. GPipe holds all `m` activations on every stage until its backward
sweep begins. 1F1B holds at most `p - i` on stage `i`, independent of `m`. On a
6 GB laptop that is the difference between raising `m` to cut the bubble and not
being able to.

The schedule is deliberately pure: no tensors, no sockets, no torch. It is a
list of operations per stage, which makes the ordering properties testable on
their own, and those are exactly the properties that deadlock a real run at 3am
if they are wrong.

See `docs/research/RESEARCH_FINDINGS.md` for the arithmetic and D6 for why p stays at 4-6.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class OpKind(StrEnum):
    FORWARD = "F"
    BACKWARD = "B"


@dataclass(frozen=True)
class Op:
    kind: OpKind
    microbatch: int

    def __repr__(self) -> str:  # keeps failed-test output readable
        return f"{self.kind.value}{self.microbatch}"


class ScheduleError(ValueError):
    """A schedule that cannot be run. Better here than as a hang."""


def warmup_count(stage: int, num_stages: int, num_microbatches: int) -> int:
    """Forwards a stage runs before it may start alternating.

    Stage `i` has to fill the `p - 1 - i` stages downstream of it before any
    gradient can come back, so it runs that many forwards first. The last stage
    computes the loss itself and therefore never warms up: it can begin
    backward on microbatch 0 immediately.
    """
    return min(num_stages - 1 - stage, num_microbatches)


def stage_schedule(stage: int, num_stages: int, num_microbatches: int) -> tuple[Op, ...]:
    """The full operation list for one stage: warmup, steady state, cooldown."""
    if num_stages < 1:
        raise ScheduleError("a pipeline needs at least one stage")
    if not 0 <= stage < num_stages:
        raise ScheduleError(f"stage {stage} is outside a {num_stages}-stage pipeline")
    if num_microbatches < 1:
        raise ScheduleError("a step needs at least one microbatch")

    warmup = warmup_count(stage, num_stages, num_microbatches)
    steady = num_microbatches - warmup

    ops: list[Op] = [Op(OpKind.FORWARD, k) for k in range(warmup)]
    for k in range(steady):
        ops.append(Op(OpKind.FORWARD, warmup + k))
        ops.append(Op(OpKind.BACKWARD, k))
    ops.extend(Op(OpKind.BACKWARD, k) for k in range(steady, num_microbatches))
    return tuple(ops)


def peak_in_flight(ops: tuple[Op, ...]) -> int:
    """Most activations alive at once, which is what the stage must hold.

    An activation is created by a forward and released by the matching backward,
    so the peak is the largest excess of forwards over backwards at any prefix.
    This is the number that decides whether raising `m` fits in VRAM.
    """
    peak = live = 0
    for op in ops:
        live += 1 if op.kind is OpKind.FORWARD else -1
        peak = max(peak, live)
    return peak


def bubble_fraction(num_stages: int, num_microbatches: int) -> float:
    """Idle share of the makespan, assuming equal per-stage cost.

    Identical for GPipe and 1F1B. Quoting this as a 1F1B benefit is a mistake;
    the benefit is `peak_in_flight`.
    """
    if num_stages < 1 or num_microbatches < 1:
        raise ScheduleError("stages and microbatches must both be positive")
    return (num_stages - 1) / (num_microbatches + num_stages - 1)


def activation_bytes_in_flight(
    stage: int, num_stages: int, num_microbatches: int, bytes_per_microbatch: int
) -> int:
    """VRAM this stage must reserve for in-flight activations."""
    ops = stage_schedule(stage, num_stages, num_microbatches)
    return peak_in_flight(ops) * bytes_per_microbatch


def simulate(num_stages: int, num_microbatches: int) -> list[tuple[int, Op]]:
    """Run every stage's schedule against the real dependencies, in order.

    A stage's forward for microbatch k needs the stage above to have forwarded k;
    its backward needs the stage below to have sent the gradient for k. If those
    orderings are wrong the real system deadlocks with both peers blocked on a
    read, which is unpleasant to debug across two machines. Failing here instead
    is the point.

    Returns the global order as `(stage, op)` pairs.
    """
    schedules = [stage_schedule(s, num_stages, num_microbatches) for s in range(num_stages)]
    cursor = [0] * num_stages
    done: list[set[tuple[int, OpKind, int]]] = [set() for _ in range(num_stages)]
    order: list[tuple[int, Op]] = []
    total = sum(len(s) for s in schedules)

    while len(order) < total:
        progressed = False
        for s in range(num_stages):
            if cursor[s] >= len(schedules[s]):
                continue
            op = schedules[s][cursor[s]]
            if op.kind is OpKind.FORWARD:
                # needs the activation from upstream
                ready = s == 0 or (s - 1, OpKind.FORWARD, op.microbatch) in done[s - 1]
            else:
                # needs the gradient from downstream
                ready = s == num_stages - 1 or (
                    s + 1, OpKind.BACKWARD, op.microbatch
                ) in done[s + 1]
            if ready:
                done[s].add((s, op.kind, op.microbatch))
                order.append((s, op))
                cursor[s] += 1
                progressed = True
        if not progressed:
            blocked = [
                (s, schedules[s][cursor[s]]) for s in range(num_stages)
                if cursor[s] < len(schedules[s])
            ]
            raise ScheduleError(f"schedule deadlocks; stages blocked on {blocked}")
    return order
