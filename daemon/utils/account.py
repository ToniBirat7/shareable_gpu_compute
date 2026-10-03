"""Where one thread's wall clock went, in parts that can be added (D38, Q1).

A stage's main thread is at any moment doing one thing: its own arithmetic,
coding a boundary tensor, blocked on a peer, or writing a file. The account is
of that thread and no other, which is what lets its parts sum to the wall clock:
bytes a writer thread is sending while the main thread computes are not counted
twice, and are seen where they cost something, as the other end's blocked time.

    compute  the stage's own layers, loss, backward pass and optimizer update
    codec    turning a boundary tensor into bytes and back (D32), and the copy
             between the card and the host that goes with it
    wire     blocked while a frame's bytes were arriving, or while the outbox
             was full
    wait     blocked before the peer had sent anything, and at the barrier of
             an outer sync
    disk     checkpoints and outer-sync files
    eval     the held-out pass

`wire` is bytes in flight, so the latency of a small frame shows as `wait` at
the end that is waiting for it: one end cannot tell a slow link from a slow
peer. The other end's own account says how long it was busy, and the difference
is the link.

`settle` is what makes the parts mean what they say on a GPU. CUDA calls return
before the card has done the work, so without it a forward pass is charged to
whatever next blocks on the card, which is usually the encode's copy to host.

It is not free: ending compute and codec on a synchronize measured up to 2.3%
of a training step on node-a (2026-10-04), against a loop that never waits for
the card. So a training loop settles **one step in ten** (`begin_step`), and
only those steps carry a per-step account. Nothing else needs it: `wire`,
`wait`, `disk` and `eval` are wall-clock blocks whatever the card is doing, and
so is compute and codec together. Only the line between those two moves, and
the run's totals draw it where the settled steps did.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

PARTS = ("compute", "codec", "wire", "wait", "disk", "eval")
# The four a step or a token is made of; the other two happen between steps.
STEP_PARTS = ("compute", "codec", "wire", "wait")
# A training loop settles one step in this many. The second of each ten and not
# the first: step 0 carries the card's warm-up.
SETTLE_EVERY = 10
SETTLE_AT = 1


class Account:
    def __init__(
        self,
        settle: Callable[[], None] | None = None,
        enabled: bool = True,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.enabled = enabled
        self._settle = settle if enabled else None
        self._clock = clock
        self.total = dict.fromkeys(PARTS, 0.0)
        # Until `begin_step` says otherwise every block settles, which is right
        # for decoding: a token's blocks end on a copy to host or a sample, and
        # those wait for the card anyway.
        self.settling = True
        self._every = 0
        self._step_began: dict[str, float] = {}
        # Compute and codec over the settled steps only: where the line between
        # them really is.
        self._settled = {"compute": 0.0, "codec": 0.0}

    @contextmanager
    def spend(self, part: str, settle: bool = False) -> Iterator[None]:
        """Charge the time inside the block to `part`. Blocks do not nest."""
        if not self.enabled:
            yield
            return
        began = self._clock()
        try:
            yield
        finally:
            if settle and self.settling and self._settle is not None:
                self._settle()
            self.total[part] += self._clock() - began

    def begin_step(self, index: int, every: int = SETTLE_EVERY) -> None:
        """Start a training step, and decide whether it is one that settles."""
        self._every = max(1, every)
        self.settling = self._every == 1 or index % self._every == SETTLE_AT % self._every
        self._step_began = self.snapshot()

    def end_step(self) -> dict[str, float] | None:
        """The step's four parts in milliseconds, if it was a settled one."""
        if not self.enabled or not self.settling or not self._step_began:
            return None
        for part in self._settled:
            self._settled[part] += self.total[part] - self._step_began[part]
        return self.since(self._step_began)

    def add(self, part: str, seconds: float) -> None:
        if self.enabled:
            self.total[part] += max(0.0, seconds)

    def move(self, src: str, dst: str, seconds: float) -> None:
        """Some of what was charged to `src` was really `dst`."""
        if self.enabled:
            seconds = min(max(0.0, seconds), self.total[src])
            self.total[src] -= seconds
            self.total[dst] += seconds

    def snapshot(self) -> dict[str, float]:
        return dict(self.total)

    def since(self, before: dict[str, float], per: int = 1) -> dict[str, float] | None:
        """Milliseconds in each of a step's parts since `before`, or None when off."""
        if not self.enabled:
            return None
        per = max(1, per)
        return {
            part: round((self.total[part] - before[part]) * 1000 / per, 2)
            for part in STEP_PARTS
        }

    def report(self, wall: float) -> dict[str, float] | None:
        """Seconds in every part over `wall`, and what none of them covers."""
        if not self.enabled:
            return None
        total = dict(self.total)
        busy, settled = total["compute"] + total["codec"], sum(self._settled.values())
        if self._every > 1 and settled > 0:
            # Their sum is exact on every step; the line between them is only
            # where the settled steps put it.
            total["codec"] = busy * self._settled["codec"] / settled
            total["compute"] = busy - total["codec"]
        out = {f"{part}_s": round(seconds, 3) for part, seconds in total.items()}
        out["wall_s"] = round(wall, 3)
        out["unaccounted_s"] = round(wall - sum(self.total.values()), 3)
        return out
