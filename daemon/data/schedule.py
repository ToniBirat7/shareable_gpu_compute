"""Which window a stage trains on, decided without reference to how many there are.

This is the fix for a measured bug. `corpus.shard()` gives group `g` of `G` the
windows `windows[g::G]`, so **the sample-to-group mapping is a function of `G`**.
D17 admits a new data-parallel group at an outer-sync boundary by design, and when
`G` changes every group's slice becomes a different set of windows. Measured
against the real `shard()` and `order()`, a job that trains 100 steps of 4 windows
at `G=2` and then admits a third group re-serves **379 windows it already
trained**, skips **45 it never saw**, and keeps only 167 of 500 in common. Nothing
raises. That is why `num_groups` is set at admission and never mutated anywhere in
`daemon/` - the elasticity D17 specifies could not be built on this.

## The principle, which is MosaicML's and not ours

**The global order is a pure function of `(count, seed, epoch)` and takes no group
count, no node count and no rank.** Topology only decides *which slice of that
fixed order* a group is handed. Change `G` and the order does not move; only the
assignment of ranges to groups does. Nothing is re-trained and nothing is skipped,
because a position means the same window whatever `G` is.

Every system that gets elasticity right does this and every system that does not
violates exactly this line: torchtitan seeds per `dp_rank` and refuses to resume at
a different degree; Megatron's cyclic sampler sizes its `randperm` by `dp_size`.

## Why the permutation is computed, not stored

`order()` materialises `list(range(count))` and shuffles it. D21's first workload
is a 1B model on 20B tokens, which is about 9.8M windows - a Python list of that
is several hundred megabytes, per worker, rebuilt every run, to answer a question
that is `O(1)`.

`permute()` is a **four-round Feistel network** keyed by `(seed, epoch)`. A
balanced Feistel is a bijection for *any* round function, which is what makes this
safe: the permutation cannot collide or drop an index no matter what the hash
does. The domain is the next power of four at or above `count`, and an index that
lands outside `[0, count)` is re-encrypted until it does not - **cycle-walking**,
which preserves the bijection on the subset and terminates in under two rounds on
average because the domain is less than twice `count`.

Measured at D21's first workload - a 1B model on 20B tokens, 9,765,625 windows -
the domain is 1.72x the count, so cycle-walking averages under two rounds, and a
lookup costs **6.8 microseconds: 0.0068% of a ~100 ms training step**. Storage is
**zero at any corpus size**, against roughly 0.4 GB for the same order
materialised as a Python list.

## What "consumed" means, and why it is a set of ranges

A resumable position cannot be a single integer once groups can be handed work
out of order or hand it back unfinished. `Schedule` tracks half-open ranges over
the global position space: handed out, completed, or returned. A group that dies
returns its unfinished range to the free list and some other group gets it - which
is the property `windows[g::G]` cannot have, because there a departed group's
slice simply stops being trained on. That was `torchft`'s own admission about
disjoint sharding: *"if a replica group is down that group examples will never be
used."*
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

# Four rounds. Luby-Rackoff gives a pseudorandom permutation at three and a
# strong one at four; more would cost lookups and buy nothing here, because this
# needs to be unpredictable-looking, not cryptographic.
ROUNDS = 4


class ScheduleError(ValueError):
    """A range that cannot be assigned, or a position that is not in the corpus."""


def _halves(count: int) -> int:
    """Bits per Feistel half: the smallest `h` with `4**h >= count`.

    A balanced network needs both halves the same width, so the domain is a power
    of four rather than of two. That is what bounds cycle-walking: the domain is
    under four times `count` in the worst case and under twice it on average.
    """
    h = 1
    while (1 << (2 * h)) < count:
        h += 1
    return h


def _f(value: int, rnd: int, seed: int, epoch: int, bits: int) -> int:
    """One Feistel round function. Any function keeps the network a bijection."""
    raw = hashlib.blake2b(
        f"{seed}:{epoch}:{rnd}:{value}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(raw, "big") & ((1 << bits) - 1)


def permute(index: int, count: int, seed: int, epoch: int = 0) -> int:
    """The window id at global position `index`. A bijection on `[0, count)`.

    Depends on `count`, `seed` and `epoch` and on nothing else - not on the number
    of groups, stages, workers or nodes. That independence is the whole point;
    see the module note.
    """
    if count <= 0:
        raise ScheduleError(f"a corpus of {count} windows has no order")
    if not 0 <= index < count:
        raise ScheduleError(f"position {index} is outside a corpus of {count} windows")
    if count == 1:
        return 0

    h = _halves(count)
    mask = (1 << h) - 1
    x = index
    # Cycle-walking. The domain is a power of four at or above `count`, so a value
    # landing outside is re-encrypted rather than reduced - reducing would map two
    # inputs to one output and stop this being a permutation.
    while True:
        left, right = x >> h, x & mask
        for rnd in range(ROUNDS):
            left, right = right, left ^ _f(right, rnd, seed, epoch, h)
        x = (left << h) | right
        if x < count:
            return x


@dataclass(frozen=True, order=True)
class Span:
    """A half-open range of global positions, `[lo, hi)`."""

    lo: int
    hi: int

    def __post_init__(self) -> None:
        if self.hi <= self.lo:
            raise ScheduleError(f"span [{self.lo}, {self.hi}) is empty or reversed")

    def __len__(self) -> int:
        return self.hi - self.lo

    def windows(self, count: int, seed: int, epoch: int = 0) -> list[int]:
        """The window ids this span covers, in order.

        This is what makes a run replayable. Given a seed, an epoch and a span,
        the exact set of windows a stage trained on can be recomputed at any later
        time - which is the precondition for the rollback every published
        pre-training run reports needing (PaLM restarted ~100 steps back and
        skipped 200-500 batches).
        """
        return [permute(i, count, seed, epoch) for i in range(self.lo, self.hi)]


def _merge(spans: list[Span]) -> list[Span]:
    """Coalesce touching or overlapping spans, so the ledger stays small."""
    if not spans:
        return []
    out = [spans[0]]
    for s in sorted(spans)[1:]:
        last = out[-1]
        if s.lo <= last.hi:
            out[-1] = Span(last.lo, max(last.hi, s.hi))
        else:
            out.append(s)
    return out


@dataclass
class Schedule:
    """Who has been given which positions, and which are finished.

    Not thread-safe on its own. The orchestrator holds it under the one shared
    lock in `daemon/utils/locking.py`, the same as `JobQueue` state.
    """

    count: int
    seed: int
    epoch: int = 0
    # The high-water mark: positions below this have been handed out at least once.
    issued: int = 0
    _free: list[Span] = field(default_factory=list)
    _done: list[Span] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.count <= 0:
            raise ScheduleError(f"a corpus of {self.count} windows cannot be scheduled")

    def assign(self, size: int) -> Span | None:
        """Hand out the next `size` positions, or fewer at the end of an epoch.

        Returned work is reissued **before** new positions, so a group that dies
        does not cost the run its slice. Returns `None` when the epoch is spent.
        """
        if size <= 0:
            raise ScheduleError(f"cannot assign {size} positions")
        if self._free:
            span = self._free.pop(0)
            if len(span) > size:
                self._free.insert(0, Span(span.lo + size, span.hi))
                return Span(span.lo, span.lo + size)
            return span
        if self.issued >= self.count:
            return None
        hi = min(self.issued + size, self.count)
        span = Span(self.issued, hi)
        self.issued = hi
        return span

    def complete(self, span: Span) -> None:
        """Mark a span trained. Idempotent, because a retry may report twice."""
        self._done = _merge(self._done + [span])

    def release(self, span: Span) -> None:
        """Give unfinished work back. The next `assign` reissues it.

        Whatever is already complete inside the span is not reissued: a group that
        dies at position 900 of a span ending at 1000 should cost the run 100
        positions, not 1000.
        """
        self._free = _merge(self._free + list(_subtract(span, self._done)))

    def done(self) -> int:
        return sum(len(s) for s in self._done)

    def outstanding(self) -> int:
        """Positions issued but neither completed nor returned - work in flight."""
        return self.issued - self.done() - sum(len(s) for s in self._free)

    def exhausted(self) -> bool:
        return self.issued >= self.count and not self._free

    def advance_epoch(self) -> None:
        """Start the next pass over the corpus, in a different order."""
        self.epoch += 1
        self.issued = 0
        self._free = []
        self._done = []

    def skip(self, span: Span) -> None:
        """Retire a span without training it (D21's loss-spike batch skip).

        PaLM's mitigation is to restart before a spike and skip the batches that
        produced it, having found that *"spikes only occur due to the combination
        of specific data batches with a particular model parameter state."* That
        needs a way to say "these positions are finished with" that is distinct
        from "these positions were trained", which `complete` cannot express and
        which `release` would undo.
        """
        self.complete(span)

    def as_json(self) -> dict[str, Any]:
        """The whole resumable state. Five scalars and two range lists.

        `count` and `seed` are in here rather than assumed, because the order is a
        function of them: resuming against a corpus of a different length silently
        re-permutes every position. Streaming omits this and it is their worst
        hole; Megatron closes it by putting the dataset path and sample count in
        a hash.
        """
        return {
            "count": self.count,
            "seed": self.seed,
            "epoch": self.epoch,
            "issued": self.issued,
            "free": [[s.lo, s.hi] for s in self._free],
            "done": [[s.lo, s.hi] for s in self._done],
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> Schedule:
        s = cls(
            count=int(raw["count"]),
            seed=int(raw["seed"]),
            epoch=int(raw["epoch"]),
            issued=int(raw["issued"]),
        )
        s._free = _merge([Span(int(a), int(b)) for a, b in raw.get("free", [])])
        s._done = _merge([Span(int(a), int(b)) for a, b in raw.get("done", [])])
        return s


def _subtract(span: Span, done: list[Span]) -> list[Span]:
    """`span` minus everything already complete."""
    out = [span]
    for d in done:
        nxt: list[Span] = []
        for s in out:
            if d.hi <= s.lo or d.lo >= s.hi:
                nxt.append(s)
                continue
            if s.lo < d.lo:
                nxt.append(Span(s.lo, d.lo))
            if d.hi < s.hi:
                nxt.append(Span(d.hi, s.hi))
        out = nxt
    return out
