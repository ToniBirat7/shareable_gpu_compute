"""Phi-accrual failure detection (D13).

A fixed heartbeat timeout cannot separate "dead" from "slow", and Spike 1
measured multi-second latency spikes on the campus Wi-Fi this runs on. Every
false eviction costs a real group drain, and D13 puts recovery at tens of
seconds even with warm standbys, so a detector that is merely fast is worth
very little. What matters is being right.

So suspicion is continuous rather than boolean. The detector fits the mean and
variance of a node's recent heartbeat inter-arrival times and reports phi, the
negative log10 of the probability that a heartbeat this late is still normal
for *this* node. phi of 3 means roughly a 1-in-1000 chance of being wrong.

The consequence worth understanding: a node that heartbeats every 30 seconds
and one that heartbeats every second are judged against their own histories,
not a shared deadline. Ten seconds of silence is unremarkable for the first and
alarming for the second. That is the property a fixed timeout cannot have.

Two states are deliberately not failures, both from D13:

- **Yielded.** A Tier 2 worker that hits the gaming guard sends PAUSE_YIELD.
  It has not gone away, it has stepped aside, and evicting it would drain a
  group for a laptop that is behaving exactly as designed.
- **Migrating.** QUIC keys a session on its Connection ID, so a laptop moving
  between access points keeps the session across an IP change. The detector
  must consult transport state and must not evict a roaming node.

Neither is inferred. Both are told to the detector, because guessing them from
timing is precisely the mistake this module exists to avoid.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

# Enough samples to have any idea of the variance. Below this the detector
# reports zero suspicion rather than guessing, because the alternative is
# evicting healthy nodes during startup, when heartbeats are least regular.
MIN_SAMPLES = 5

# Rolling window. Long enough to see the shape of a link, short enough to track
# a machine whose conditions change (thermals, a student joining a call).
WINDOW = 100

# A node whose heartbeats have been perfectly regular has a variance near zero,
# and without a floor any jitter at all reads as certain death. The floor has to
# be set against real jitter, not chosen for tidiness: Spike 1 measured
# multi-second latency spikes between two laptops in one building, and
# `registry.py` heartbeats every 30 s. Two seconds against a 30 s interval means
# an ordinary Wi-Fi spike is well under one sigma, while a genuinely missed
# heartbeat is many. Set this too low and the detector evicts healthy laptops
# for being on a shared network, which is exactly what D13 forbids.
MIN_STD_SECONDS = 2.0

# The floor also scales with the interval. An absolute floor alone makes the
# graded response collapse: a metronomic node goes from healthy to drain-worthy
# within a couple of seconds, so SUSPECT never fires and D13's middle action,
# "stop sending new microbatches but do not drain the group yet", is unreachable.
# Ten percent of the mean keeps that band open and widens it for jittery links,
# which is the adaptive behaviour the whole detector is for.
MIN_STD_FRACTION_OF_MEAN = 0.1

# The normal tail underflows fast, and the approximation below overflows for
# heartbeats far earlier than the mean. Clamping keeps both ends finite without
# changing any decision: -8 sigma is already indistinguishable from "alive", and
# +40 sigma from "gone".
_Y_MIN, _Y_MAX = -8.0, 40.0


class NodeHealth(StrEnum):
    HEALTHY = "healthy"
    SUSPECT = "suspect"        # stop dispatching new microbatches here
    DRAINING = "draining"      # drain the group, promote a standby
    YIELDED = "yielded"        # stepped aside on purpose, not a failure
    MIGRATING = "migrating"    # roaming between access points, not a failure
    UNKNOWN = "unknown"        # never seen, or forgotten


@dataclass(frozen=True)
class Thresholds:
    """Where suspicion turns into action.

    `suspect` at 3 is about a 1-in-1000 chance of being wrong, which is cheap:
    it only stops *new* dispatch. `drain` at 8 is about 1-in-100,000,000,
    because it costs a group drain and a shard page-in.
    """

    suspect: float = 3.0
    drain: float = 8.0

    def __post_init__(self) -> None:
        if not 0 < self.suspect < self.drain:
            raise ValueError("thresholds must satisfy 0 < suspect < drain")


@dataclass
class _NodeState:
    intervals: deque[float] = field(default_factory=lambda: deque(maxlen=WINDOW))
    # None, not 0.0. A timestamp of exactly zero is a legitimate value, and
    # testing a float for truthiness silently discarded the first interval.
    last_seen: float | None = None
    yielded: bool = False
    migrating: bool = False


class PhiDetector:
    """Continuous suspicion per node, from heartbeat inter-arrival times."""

    def __init__(
        self,
        thresholds: Thresholds | None = None,
        min_samples: int = MIN_SAMPLES,
        min_std_seconds: float = MIN_STD_SECONDS,
    ):
        self.thresholds = thresholds or Thresholds()
        self.min_samples = min_samples
        self.min_std = min_std_seconds
        self._nodes: dict[str, _NodeState] = {}

    # ───────────────────────── input ─────────────────────────

    def heartbeat(self, node_id: str, at: float | None = None) -> None:
        """Record a heartbeat. A heartbeat also ends a migration."""
        now = time.monotonic() if at is None else at
        state = self._nodes.get(node_id)
        if state is None:
            self._nodes[node_id] = _NodeState(last_seen=now)
            return
        if state.last_seen is not None:
            gap = now - state.last_seen
            if gap > 0:
                state.intervals.append(gap)
        state.last_seen = now
        # Arriving at all means it found its way back.
        state.migrating = False

    def set_yielded(self, node_id: str, yielded: bool = True) -> None:
        """PAUSE_YIELD, or its release. Told to us, never inferred."""
        self._nodes.setdefault(node_id, _NodeState(last_seen=time.monotonic())).yielded = yielded

    def set_migrating(self, node_id: str, migrating: bool = True) -> None:
        """Transport reports a connection migration in progress."""
        self._nodes.setdefault(
            node_id, _NodeState(last_seen=time.monotonic())
        ).migrating = migrating

    def forget(self, node_id: str) -> None:
        self._nodes.pop(node_id, None)

    def known(self) -> list[str]:
        return list(self._nodes)

    # ───────────────────────── output ─────────────────────────

    def phi(self, node_id: str, now: float | None = None) -> float:
        """Suspicion for one node. 0.0 when there is not enough to say."""
        state = self._nodes.get(node_id)
        if state is None or len(state.intervals) < self.min_samples:
            return 0.0
        if state.last_seen is None:
            return 0.0
        elapsed = (time.monotonic() if now is None else now) - state.last_seen
        if elapsed <= 0:
            return 0.0
        mean = sum(state.intervals) / len(state.intervals)
        var = sum((x - mean) ** 2 for x in state.intervals) / len(state.intervals)
        std = max(math.sqrt(var), self.min_std, MIN_STD_FRACTION_OF_MEAN * mean)
        return _phi(elapsed, mean, std)

    def status(self, node_id: str, now: float | None = None) -> NodeHealth:
        """What to do about a node, which is the only question callers have."""
        state = self._nodes.get(node_id)
        if state is None:
            return NodeHealth.UNKNOWN
        # Both of these outrank timing. A yielded or roaming node is not late,
        # it is somewhere else, and treating it as late drains a healthy group.
        if state.yielded:
            return NodeHealth.YIELDED
        if state.migrating:
            return NodeHealth.MIGRATING
        value = self.phi(node_id, now)
        if value >= self.thresholds.drain:
            return NodeHealth.DRAINING
        if value >= self.thresholds.suspect:
            return NodeHealth.SUSPECT
        return NodeHealth.HEALTHY

    def dispatchable(self, node_id: str, now: float | None = None) -> bool:
        """Whether new microbatches may be sent here."""
        return self.status(node_id, now) is NodeHealth.HEALTHY

    def seconds_since_heartbeat(self, node_id: str, now: float | None = None) -> float | None:
        """How long since this node was last heard from. None if never."""
        state = self._nodes.get(node_id)
        if state is None or state.last_seen is None:
            return None
        return max(0.0, (time.monotonic() if now is None else now) - state.last_seen)

    def interval_stats(self, node_id: str) -> tuple[float, float, int]:
        """`(mean, stddev, samples)` for observability. Zeros when unknown."""
        state = self._nodes.get(node_id)
        if state is None or not state.intervals:
            return 0.0, 0.0, 0
        n = len(state.intervals)
        mean = sum(state.intervals) / n
        var = sum((x - mean) ** 2 for x in state.intervals) / n
        return mean, math.sqrt(var), n


def _phi(elapsed: float, mean: float, std: float) -> float:
    """-log10 P(a heartbeat is still to come), under a normal fit.

    Uses the logistic approximation to the normal tail from Hayashibara et al.,
    as Cassandra and Akka do. The closed form matters here: this is evaluated
    for every node on every scheduling decision.
    """
    y = max(_Y_MIN, min(_Y_MAX, (elapsed - mean) / std))
    e = math.exp(-y * (1.5976 + 0.070566 * y * y))
    p = e / (1.0 + e) if elapsed > mean else 1.0 - 1.0 / (1.0 + e)
    # Guard the log against a probability that has underflowed to zero.
    return -math.log10(max(p, 1e-300))
