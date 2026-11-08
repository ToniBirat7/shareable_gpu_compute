"""Who is training which windows, and the proof that nobody trains one twice.

A stage used to derive its share of the corpus from `G`: `lo = total * gid // G`.
That is exact and it is only exact while every group agrees on `G`, which stops
being true the moment one joins or leaves mid-run. Measured against the real
124,267-window corpus: admit a third group believing `G=3` while two still
believe `G=2` and the spans are `[0, 62133)`, `[62133, 124267)` and
`[82844, 124267)` - **41,423 windows trained by two groups, a third of the
corpus**. Re-slicing everyone restores an exact cover and moves every group's
span underneath it, so a group's position, which is derived from its step count
inside that span, now points somewhere else.

So the orchestrator hands out ranges instead. A group is *leased* a half-open
range of positions in the global order for the coming interval and asks for
another when it is done. Nothing derives a share from `G`, and `G` may therefore
change whenever it likes.

**Positions, not window ids.** The lease is over positions in the permuted order;
`schedule.permute` turns a position into the window it names. Keeping the lease
in position space is what lets the Feistel order stay as it is - the permutation
is still a pure function of `(count, seed, epoch)` and still takes no group
count.

**One mechanism for four problems.** Join: ask for a lease. Leave: the lease
expires and goes back. Return: ask for a lease. A machine twice as fast: asks
twice as often. None of those needed a special case.

## What a reclaimed lease costs, and why that is the right trade

A group that vanishes mid-interval leaves a range partly trained. The range goes
back whole, so some of it is trained twice. The alternative - tracking progress
inside a lease - needs the holder to report it, and the holder is the thing that
just stopped reporting. Re-training a few hundred windows is a rounding error
against a corpus; a *hole* is silent and permanent, and a corpus with holes in it
cannot be reasoned about at all. Duplicate over gap, deliberately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# How long an outstanding lease survives its holder's silence before the ledger
# takes it back. Deliberately longer than the dispatcher's own patience: the
# orchestrator condemns a machine on its own schedule, and a lease reclaimed
# while its holder is merely slow is work done twice for nothing.
DEFAULT_LEASE_TIMEOUT_S = 900.0


class LeaseError(ValueError):
    """A lease that cannot be issued, or one returned that was never held."""


@dataclass(frozen=True)
class Lease:
    """A half-open range of positions in the global order, held by one group."""

    job_id: str
    group_id: int
    node_id: str
    epoch: int
    start: int
    end: int
    issued_at: float
    # Positions its holder counts as read before `start`: a lease issued
    # mid-interval is read from the resume's offset in, so it is handed out
    # as starting `lead` earlier and holds only what the interval has left;
    # the `lead` positions before it went back to the free list (`issue`).
    lead: int = 0

    @property
    def size(self) -> int:
        return self.end - self.start

    @property
    def read_from(self) -> int:
        """Where its holder's addressing begins: every span handed out starts here."""
        return self.start - self.lead

    def as_json(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id, "group_id": self.group_id,
            "node_id": self.node_id, "epoch": self.epoch,
            "start": self.start, "end": self.end, "issued_at": self.issued_at,
            "lead": self.lead,
        }


@dataclass
class Ledger:
    """The corpus's positions, and which of them are spoken for.

    `total` is the window count, which the orchestrator learns from the first
    stage's `corpus` event rather than deriving: the count depends on the
    tokeniser and the window width, and the worker is the only thing that has
    both.
    """

    total: int
    cursor: int = 0
    epoch: int = 0
    # Ranges handed back before they were finished. Re-issued before the cursor
    # advances, because a range skipped here is never trained by anyone.
    free: list[tuple[int, int, int]] = field(default_factory=list)
    outstanding: dict[tuple[int, int], Lease] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.total < 1:
            raise LeaseError(f"a corpus of {self.total} windows has nothing to lease")

    # ───────────────────────── issuing ─────────────────────────

    def issue(
        self, job_id: str, group_id: int, node_id: str, size: int, at: float,
        lead: int = 0,
    ) -> Lease:
        """The next range for this group. Reclaimed ranges first.

        A group already holding a lease is refused rather than given a second:
        two live leases on one group means the group is either training both -
        which it is not, it trains one interval at a time - or has forgotten one,
        and a forgotten lease is a hole that only shows up as a corpus that was
        never fully seen.
        """
        if size < 1:
            raise LeaseError(f"a lease of {size} positions is not a lease")
        held = [lease for lease in self.outstanding.values() if lease.group_id == group_id]
        if held:
            raise LeaseError(
                f"group {group_id} already holds "
                f"[{held[0].start}, {held[0].end}) of epoch {held[0].epoch}"
            )

        # A holder starting `lead` in reads nothing of a range no longer than
        # that, so it takes the first one it can read past its lead.
        usable = [i for i, (_, a, b) in enumerate(self.free) if b - a > lead]
        if usable:
            epoch, start, end = self.free.pop(usable[0])
            if end - start > size:
                # Split, and keep the remainder at the front so a reclaimed range
                # is drained before the cursor moves on.
                self.free.insert(0, (epoch, start + size, end))
                end = start + size
        parked: tuple[int, int, int] | None = None
        if not usable:
            epoch, start, end = self._advance(size)
            if end - start <= lead < self.total:
                # The end of an epoch, no longer than the lead: a holder that
                # skips `lead` in reads none of it, and cutting the lead to fit
                # left the trainer, which skips the whole of it, reading past
                # the lease (data review, 2026-11-08). It waits for a holder
                # that reads from its start, and this one takes the next range.
                parked = (epoch, start, end)
                epoch, start, end = self._advance(size)

        # The head a holder starting `lead` in never reads goes back first in
        # line, for the next group to ask; the lease holds the rest.
        lead = max(0, min(lead, end - start - 1))
        if lead:
            self.free.insert(0, (epoch, start, start + lead))
            start += lead
        if parked is not None:
            self.free.insert(0, parked)
        lease = Lease(
            job_id=job_id, group_id=group_id, node_id=node_id,
            epoch=epoch, start=start, end=end, issued_at=at, lead=lead,
        )
        self.outstanding[(epoch, start)] = lease
        return lease

    def _advance(self, size: int) -> tuple[int, int, int]:
        """The next `size` positions at the cursor, as `(epoch, start, end)`."""
        epoch, start = self.epoch, self.cursor
        end = min(start + size, self.total)
        self.cursor = end
        if self.cursor >= self.total:
            # A pass over the corpus is finished. The next epoch permutes the
            # same windows into a different order, which is what makes a
            # second pass a second pass rather than a repeat.
            self.cursor = 0
            self.epoch += 1
        return epoch, start, end

    def carve(self, epoch: int, start: int, end: int) -> None:
        """Mark `[start, end)` of `epoch` spoken for, with no lease.

        For what a group trained before there was a ledger: the group that
        builds the corpus starts before anyone knows its size, reading from
        where `groups` puts it, and the ledger made from its report handed
        those positions out again (T28). What the cursor skips to get past
        the range goes to `free`, so it leaves no hole; a part of it already
        leased to another group stays leased, a duplicate, never a gap.
        """
        if not 0 <= start < end <= self.total:
            raise LeaseError(f"[{start}, {end}) is not a range of {self.total} windows")
        if epoch == self.epoch and start >= self.cursor:
            if start > self.cursor:
                self.free.append((epoch, self.cursor, start))
            self.cursor = end
            if self.cursor >= self.total:
                self.cursor = 0
                self.epoch += 1
        kept: list[tuple[int, int, int]] = []
        for e, a, b in self.free:
            if e != epoch or b <= start or a >= end:
                kept.append((e, a, b))
                continue
            if a < start:
                kept.append((e, a, start))
            if b > end:
                kept.append((e, end, b))
        self.free = sorted(kept)

    # ───────────────────────── returning ─────────────────────────

    def complete(self, lease: Lease) -> None:
        """This range was trained. It does not come back."""
        if self.outstanding.pop((lease.epoch, lease.start), None) is None:
            raise LeaseError(
                f"[{lease.start}, {lease.end}) of epoch {lease.epoch} is not outstanding"
            )

    def release(self, lease: Lease) -> None:
        """This range was not trained, or not all of it. It goes back whole."""
        if self.outstanding.pop((lease.epoch, lease.start), None) is None:
            raise LeaseError(
                f"[{lease.start}, {lease.end}) of epoch {lease.epoch} is not outstanding"
            )
        self.free.append((lease.epoch, lease.start, lease.end))
        self.free.sort()

    def reclaim(self, at: float, timeout: float = DEFAULT_LEASE_TIMEOUT_S) -> list[Lease]:
        """Take back every lease whose holder has been silent too long.

        Returns what was reclaimed, so the caller can say which groups lost work
        rather than discovering it from a corpus that came up short.
        """
        stale = [
            lease for lease in self.outstanding.values()
            if at - lease.issued_at > timeout
        ]
        for lease in stale:
            self.release(lease)
        return stale

    def release_group(self, group_id: int) -> list[Lease]:
        """Take back whatever this group holds. For a departure we already know
        about, where waiting out the timeout is waiting for nothing."""
        held = [
            lease for lease in self.outstanding.values() if lease.group_id == group_id
        ]
        for lease in held:
            self.release(lease)
        return held

    # ───────────────────────── reporting ─────────────────────────

    def issued_positions(self) -> int:
        """How far through the corpus this job has got, counting every epoch."""
        return self.epoch * self.total + self.cursor - sum(
            end - start for _, start, end in self.free
        )

    def as_json(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "outstanding": [lease.as_json() for lease in self.outstanding.values()],
            "free": [
                {"epoch": e, "start": s, "end": t} for e, s, t in self.free
            ],
            "issued_positions": self.issued_positions(),
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> Ledger:
        """Read one back. The inverse of `as_json`, and it has to exist.

        Without it an orchestrator restart hands every group a fresh ledger,
        which re-issues `[0, ...)` to the first asker and retrains the corpus
        from the beginning. The old derivation from `G` at least had the virtue
        of being stable across a restart; a ledger that forgets is worse than
        the thing it replaced.
        """
        led = cls(total=int(raw["total"]))
        led.cursor = int(raw.get("cursor", 0))
        led.epoch = int(raw.get("epoch", 0))
        led.free = [
            (int(f["epoch"]), int(f["start"]), int(f["end"]))
            for f in raw.get("free", [])
        ]
        led.free.sort()
        for entry in raw.get("outstanding", []):
            lease = Lease(
                job_id=str(entry["job_id"]), group_id=int(entry["group_id"]),
                node_id=str(entry["node_id"]), epoch=int(entry["epoch"]),
                start=int(entry["start"]), end=int(entry["end"]),
                issued_at=float(entry["issued_at"]), lead=int(entry.get("lead", 0)),
            )
            led.outstanding[(lease.epoch, lease.start)] = lease
        return led
