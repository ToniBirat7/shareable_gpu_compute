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


def rates_to_arrive_together(
    every: int,
    update_ms: dict[int, float],
    span_s: dict[int, float],
    current: dict[int, float],
) -> dict[int, float]:
    """Each group's rate, so that every group reaches the next barrier together.

    An interval costs a group its updates plus a fixed part that no rate
    shortens: fetching the weights, the held-out eval, saving and uploading its
    own. Per-update time alone left that out, and on node-a against node-c the
    fixed part was not the same on both sides - node-a uploads over Wi-Fi to an
    orchestrator node-c shares a host with - so node-c, levelled on compute,
    still waited about a second at every close (2026-09-29).

    `span_s` is each group's last interval as the orchestrator saw it, from one
    close to that group's next upload, and `current` the rate it ran that
    interval at. Its fixed part is what the span holds beyond the updates it
    took. Without a span for every group - the first interval, or after a
    restart - the fixed parts are taken as equal, which is per-update time alone.
    """
    if len(update_ms) < 2 or every <= 0 or any(ms <= 0 for ms in update_ms.values()):
        return {g: 1.0 for g in update_ms}
    if all(g in span_s for g in update_ms):
        fixed = {
            g: max(0.0, span_s[g] - updates_in_interval(every, current.get(g, 1.0)) * ms / 1000)
            for g, ms in update_ms.items()
        }
    else:
        fixed = dict.fromkeys(update_ms, 0.0)
    # The slowest group takes one update a step and sets the pace.
    target = max(fixed[g] + every * ms / 1000 for g, ms in update_ms.items())
    return {
        g: hundredths((target - fixed[g]) / (every * ms / 1000)) / _SCALE
        for g, ms in update_ms.items()
    }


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
