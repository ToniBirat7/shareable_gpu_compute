"""Turning documents into the fixed-shape windows a pipeline step consumes.

Every job so far trained on three hardcoded sentences. The loss curve that
produced was a **correctness** signal - real proof that three machines compute
what one process would - and never a learning signal, because the only thing
being learned was a repeated string.

This is the half of that gap that needs no tokeniser and no network: packing,
shuffling, sharding, splitting and loss masking are arithmetic over lists of
integers. Keeping them here means they are tested in the fast image, where the
suite actually runs, and it means the tokeniser-facing code in
`daemon/data/source.py` has nothing in it worth testing except I/O.

Four things shape the design.

**Packing, with a separator.** Concatenating documents and chopping the result
into windows is standard and wastes nothing, but a model trained on a stream
with no boundaries learns that documents run into each other. So every document
ends with the tokeniser's EOS, which is one token per document against a
sequence of hundreds.

**Sharding is by position, not by assignment.** Group `g` of `G` takes every
`G`-th window. No coordination, no message, and no way for two groups to be
handed the same data by a scheduler that thought it had already sent it -
which matters because the groups are averaged rather than merged (#31): two
groups handed the same windows would count one gradient twice and call it two.

**Shuffling is a seeded permutation, not `random.shuffle`.** A resumed run has
to produce the same order as the run it replaces, and a run on a machine that
took over from a dead one has to as well. Anything reading global RNG state
cannot promise that.

**Loss masking is what makes instruction tuning work at all.** Training a model
to predict its own prompt teaches it to write prompts. The prompt's positions
carry `IGNORE_INDEX`, which is torch's `cross_entropy` default for "skip this",
so nothing downstream has to know.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

# torch's `cross_entropy(ignore_index=...)` default. Named rather than repeated,
# because a label tensor built with the wrong sentinel trains on the prompt and
# nothing anywhere fails.
IGNORE_INDEX = -100


@dataclass(frozen=True)
class Window:
    """One packed training example: `seq + 1` ids, and the labels to score.

    Both are the full length. The trainer slices `ids[:-1]` and `labels[1:]`,
    which is the shift that makes this causal - done there rather than here so
    a window can be inspected and tested as the thing it is.
    """

    ids: tuple[int, ...]
    labels: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.ids) != len(self.labels):
            raise ValueError(
                f"a window has {len(self.ids)} ids and {len(self.labels)} labels; "
                f"they are the same positions and must be the same length"
            )

    @property
    def scored(self) -> int:
        """How many positions contribute to the loss. Zero is a wasted window."""
        return sum(1 for x in self.labels if x != IGNORE_INDEX)


def pack(
    documents: Iterable[Sequence[int]],
    width: int,
    eos: int,
    *,
    masks: Iterable[Sequence[bool]] | None = None,
) -> Iterator[Window]:
    """Concatenate documents into `width`-long windows, EOS between each.

    `masks`, when given, is one bool per token saying whether it is scored. That
    is how a prompt is excluded: the prompt's positions arrive False and leave
    as `IGNORE_INDEX`. Without it every token is scored, which is what plain
    language-model training wants.

    A trailing partial window is dropped rather than padded. Padding would need
    an attention mask through every stage boundary to stop the model attending
    to it, and dropping at most `width - 1` tokens from a corpus is cheaper than
    carrying that everywhere for the last window of a run. `boundary_kwargs`
    accepts an `attention_mask` for the day that changes.
    """
    if width < 2:
        raise ValueError(f"width must be at least 2, got {width}")

    ids: list[int] = []
    scored: list[bool] = []
    mask_iter = iter(masks) if masks is not None else None

    for doc in documents:
        doc_mask = next(mask_iter, None) if mask_iter is not None else None
        if doc_mask is None:
            doc_mask = [True] * len(doc)
        elif len(doc_mask) != len(doc):
            raise ValueError(
                f"a document has {len(doc)} tokens and {len(doc_mask)} mask "
                f"entries; the mask is per token"
            )
        ids.extend(doc)
        scored.extend(doc_mask)
        # The separator is scored: predicting where a document ends is part of
        # what the model is being taught.
        ids.append(eos)
        scored.append(True)

        while len(ids) >= width:
            head, ids = ids[:width], ids[width:]
            head_mask, scored = scored[:width], scored[width:]
            yield Window(
                ids=tuple(head),
                labels=tuple(
                    t if m else IGNORE_INDEX for t, m in zip(head, head_mask, strict=True)
                ),
            )


def order(count: int, seed: int, epoch: int = 0) -> list[int]:
    """A deterministic permutation of `range(count)`.

    **Superseded by `daemon.data.schedule.permute` (D21).** No production caller
    remains. It is kept because `tests/unit/test_schedule.py` runs it against the
    replacement to pin the failure the replacement removes, and a regression test
    that reimplements the code it is testing proves nothing. Do not add callers:
    this materialises the whole order, which at D21's first workload is ~0.4 GB
    per worker to answer an O(1) question.

    Seeded from `(seed, epoch)` and nothing else, so a run that is resumed, or
    taken over by a replacement machine, reproduces the order the original had.
    `random.shuffle` reads global state and cannot promise that.
    """
    import random

    out = list(range(count))
    # A string rather than a tuple: `Random` accepts one but mypy's stub does
    # not, and the seeding is identical either way.
    random.Random(f"{seed}:{epoch}").shuffle(out)
    return out


def split_holdout(windows: Sequence[Window], fraction: float, seed: int) -> tuple[
    list[Window], list[Window]
]:
    """Divide into (train, held-out), by hash rather than by position.

    **Superseded by `daemon.data.prepare.held_out` (D21).** Hashing contents means
    reading every window to decide, which is a full pass over a 40 GB file, and it
    has a failure the id-keyed version does not: two windows with identical ids
    always land on the same side, so a repeated document cannot be split - and
    repetition is exactly what a web corpus has. No production caller remains.

    By hash so the same window lands on the same side whatever else is in the
    corpus. Taking the last N% instead would move every example's assignment
    when a document is added, and a held-out set that changes between runs
    cannot say whether the second run was better.

    Without a held-out set there is no way to tell overfitting from convergence,
    which is the difference between a fine-tune that worked and one that
    memorised - and it is the thing a student actually wants to know.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")
    if fraction == 0.0:
        return list(windows), []

    train: list[Window] = []
    held: list[Window] = []
    cut = int(fraction * (1 << 32))
    for w in windows:
        digest = hashlib.blake2b(
            repr((seed, w.ids)).encode(), digest_size=4
        ).digest()
        (held if int.from_bytes(digest, "big") < cut else train).append(w)
    return train, held


def shard(windows: Sequence[Window], group_id: int, groups: int) -> list[Window]:
    """The slice of the corpus that data-parallel group `group_id` trains on.

    **Superseded by contiguous spans over `schedule.permute` (D21), and unsafe.**
    `windows[g::G]` makes the window-to-group mapping a function of `G`, so
    admitting a data-parallel group - which D17 specifies - re-serves windows
    already trained and skips windows never seen, silently. Measured: 379
    re-served and 45 skipped going from `G=2` to `G=3`. No production caller
    remains; `tests/unit/test_schedule.py` keeps it to pin exactly that.

    Every `groups`-th window, offset by the group. By position rather than by
    assignment, so no message has to say which group got what and no two groups
    can be handed the same window by a scheduler that thought it had already
    sent it.

    With one group this is the whole corpus, which is the common case.

    With more, each group holds a disjoint slice and the slices only come back
    together at the outer sync (#31). Before that existed this was a quiet way
    to lose data rather than to parallelise it: `#12` ships one group's adapter,
    so at G=2 half the corpus trained weights nobody kept.
    """
    if groups < 1:
        raise ValueError(f"groups must be at least 1, got {groups}")
    if not 0 <= group_id < groups:
        raise ValueError(f"group_id {group_id} is not in range({groups})")
    return list(windows[group_id::groups])


def batches(
    windows: Sequence[Window], batch: int, count: int, *,
    repeat: bool = True, offset: int = 0,
) -> list[list[Window]]:
    """`count` batches of `batch` windows each, starting `offset` windows in.

    `offset` is what makes a resume continue rather than start again. The loop
    that consumes these indexes by its own step, which is 0 on a replacement
    machine however far the job had got, so the position has to be baked in
    here: without it a job recovered at step 400 trains the first 400 steps'
    data a second time, which is not a resume, it is an epoch the run did not
    ask for.

    Repeats the corpus when it is shorter than the run asks for, which is the
    ordinary case for a small dataset and a long run: that is an epoch boundary,
    not an error. Refuses when there is nothing at all, because a run over an
    empty corpus computes gradients from nothing and reports a loss curve for it.
    """
    if not windows:
        raise ValueError("no windows to train on: the corpus is empty after packing")
    if batch < 1 or count < 1:
        raise ValueError(f"batch and count must be positive, got {batch} and {count}")
    if offset < 0:
        raise ValueError(f"offset cannot be negative, got {offset}")

    need = batch * count
    if not repeat and offset + need > len(windows):
        raise ValueError(
            f"{need} windows needed for {count} steps of {batch} from offset "
            f"{offset}, corpus has {len(windows)}"
        )
    picked = [windows[(offset + i) % len(windows)] for i in range(need)]
    return [picked[i * batch : (i + 1) * batch] for i in range(count)]
