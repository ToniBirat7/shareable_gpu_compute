"""How many optimizer updates a data-parallel group takes per step (D35).

Groups meet at every outer sync, so without this a pool runs at its slowest
group's pace and the fast ones wait: node-a at 268 ms a step against node-c at
95 left node-c idle for most of every interval. A group `r` times faster than
the slowest now takes `r` updates in each step, each on its own batch, and
arrives at the barrier with everybody else.

Updates per step, not steps per interval. Every group keeps the same steps and
the same boundaries, so everything that counts in steps - checkpoints, resume,
rollback, the outer-step labels, the dispatcher's barrier test - is unchanged.

Pure and dependency-free: the trainer imports it, and the trainer and the
orchestrator must agree on the arithmetic to the update, or a lease is sized
for a different number of batches than the group reads.
"""

from __future__ import annotations

# The most updates a step may take. Past this a group is so much faster than
# the slowest that it would be better used as more than one group.
RATE_CAP = 8.0

# A rate is held in hundredths, so the per-step counts are integer arithmetic
# on both machines rather than floats that floor differently.
_SCALE = 100


def hundredths(rate: float) -> int:
    """The rate as an integer number of hundredths, clamped to [1, RATE_CAP]."""
    return max(_SCALE, min(int(round(RATE_CAP * _SCALE)), int(round(rate * _SCALE))))


def rate_for(slowest_ms: float, own_ms: float) -> float:
    """The rate that brings a group with this per-update time level with the slowest."""
    if own_ms <= 0 or slowest_ms <= own_ms:
        return 1.0
    return hundredths(slowest_ms / own_ms) / _SCALE


def updates_at(step_in_interval: int, rate: float) -> int:
    """Updates the step at this position in its interval takes: 1, 2, 1, 2... at 1.5."""
    r = hundredths(rate)
    j = max(0, step_in_interval)
    return ((j + 1) * r) // _SCALE - (j * r) // _SCALE


def updates_before(step_in_interval: int, rate: float) -> int:
    """Updates taken in this interval before the step at this position."""
    return (max(0, step_in_interval) * hundredths(rate)) // _SCALE


def updates_in_interval(sync_every: int, rate: float) -> int:
    """Updates over a whole interval: the sum of `updates_at` over its steps."""
    return updates_before(sync_every, rate)
