"""The windows a machine is leased, without the corpus they are in (D25, D37).

A lease is a range of positions an outer-sync interval long: hundreds of
windows out of a corpus that D21's first workload makes 40 GB. Until this, a
machine fetched all 40 to read them. The coordinator holds the corpus and owns
the order, so it cuts the leased windows out and sends those, with a digest,
and a laptop's `datasets/` holds what it is about to train on and nothing else.

Two halves, both arithmetic and both without torch: what the coordinator cuts
(`leased`, `held`), and how a trainer reads what it was sent (`Leased`).

**A span carries the start of the next pass.** A stage steps over held-out
windows, so it reads a few positions more than it is leased, and wraps to the
same positions an epoch later for them (`interval_windows` in the job queue is
why a lease is never padded instead). Those few are in the same file as the
lease, so an interval is one fetch and not two.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from daemon.data.prepare import held_ids
from daemon.data.schedule import permute
from daemon.data.store import Corpus, Span, cut

# The most one span may hold. Past it the asker is told to fetch the corpus:
# a lease that large is most of a corpus, and a span is built in memory.
MAX_WINDOWS = 65_536
MAX_BYTES = 64 << 20
MAX_HELD = 4_096
# Positions a held-out ask may scan for its windows. A job's own (256 at a
# holdout of 0.05) scans about 5,000; past this it is the corpus whole, and
# the asker scans its own copy rather than the coordinator a request thread's
# worth of hours (input review, 2026-11-09).
HELD_SCAN_MAX = 1_000_000


class TooLarge(ValueError):
    """What was asked for is not a span; the corpus itself is the answer."""


def _bounded(corpus: Corpus, windows: int, width: int) -> None:
    if windows > MAX_WINDOWS or windows * width * corpus.width > MAX_BYTES:
        raise TooLarge(f"{windows} windows of {width} is not a span")


def leased(
    corpus: Corpus, width: int, seed: int, start: int, end: int, epoch: int, wrap: int = 0,
) -> bytes:
    """Positions `[start, end)` of an epoch, then the first `wrap` of the next."""
    total = corpus.windows(width)
    end = min(end, total)
    if not 0 <= start < end:
        raise ValueError(f"positions [{start}, {end}) are not in a corpus of {total} windows")
    wrap = max(0, min(wrap, end - start))
    _bounded(corpus, end - start + wrap, width)
    ids = [permute(p, total, seed, epoch) for p in range(start, end)]
    ids += [permute(p, total, seed, epoch + 1) for p in range(start, start + wrap)]
    return cut(corpus, ids, width, start=start, epoch=epoch, wrap=wrap)


def held(corpus: Corpus, width: int, seed: int, holdout: float, want: int) -> bytes:
    """`want` held-out windows (`held_ids`): the set every group evaluates on."""
    want = max(0, min(want, MAX_HELD))
    _bounded(corpus, want, width)
    if want and holdout > 0 and want / holdout > HELD_SCAN_MAX:
        raise TooLarge(f"{want} held-out windows at {holdout} is a scan of the corpus")
    return cut(corpus, held_ids(corpus.windows(width), holdout, seed, want), width)


def chosen(corpus: Corpus, ids: list[int], width: int) -> bytes:
    """These windows, in this order: what a verifier recomputes a claim from
    (D20). Bounded as a lease is: the ids are the asker's."""
    _bounded(corpus, len(ids), width)
    return cut(corpus, ids, width)


def wrap_for(positions: int, holdout: float, guard: int) -> int:
    """How far into the next pass a stage reading `positions` may get.

    What it steps over, which is the held-out share of what it reads, and the
    slack `scan_guard` allows one batch.
    """
    keep = max(0.05, 1.0 - min(0.95, max(0.0, float(holdout or 0.0))))
    return min(positions, math.ceil(positions * (1.0 - keep) / keep) + guard)


class Leased:
    """A stage's windows by position, read from the spans it has been sent.

    `fetch(start, end, epoch, wrap)` returns the file a span arrived in, and is
    whatever asks the pool for it: the trainer's is an event to its supervisor
    and a wait. A position no span holds is fetched when it is read, so a stage
    that reads further than anybody sized for is slow once, not wrong.
    """

    def __init__(self, fetch: Callable[[int, int, int, int], Path], first: Span):
        self._fetch = fetch
        self._spans = [first]
        self.total = first.total
        self.width = first.width

    def lease(self, start: int, end: int, epoch: int, wrap: int) -> None:
        """A renewed lease: its span replaces everything held."""
        fresh = Span(self._fetch(start, min(end, self.total), epoch, wrap))
        for old in self._spans:
            old.close()
            if old.path != fresh.path:
                old.path.unlink(missing_ok=True)
        self._spans = [fresh]

    def at(self, position: int, epoch: int) -> tuple[list[int], list[bool] | None]:
        for span in self._spans:
            index = span.holds(position, epoch)
            if index is not None:
                return span.window(index)
        end = min(self.total, position + 64)
        span = Span(self._fetch(position, end, epoch, 0))
        self._spans.append(span)
        index = span.holds(position, epoch)
        if index is None:
            raise ValueError(f"the span sent for position {position} of epoch {epoch} does not hold it")
        return span.window(index)
