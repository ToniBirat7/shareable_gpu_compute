"""Turning a `DatasetSpec` into a file, once, and finding it again.

`training_batches` used to tokenise the corpus, pack it, split it, shard it and
shuffle it **on every stage-0 worker, on every run and every resume**. Five passes
over everything, all of it resident, to answer questions that are properties of
the corpus rather than of the run. At D21's first workload that is 322 GB of
resident Python objects (measured) and several minutes of tokenisation, repeated
per restart, and a pre-training run restarts often.

This does it once and writes a file. The second run opens it.

## And it writes that file streaming

The first version of this module read every document, packed every window, and
flattened the lot before opening the output - four resident copies of a corpus
whose whole purpose was not to be resident. Building 100M tokens cost 4.3 GB and
reading them costs 0.18 bytes per token, so the *build* was the limit on how much
data a run could have. `Documents` yields one document and `store.Writer` buffers
a megabyte of ids; nothing else is held.

That rewrite also removed a silent loss. `pack` **tiles** - `ids[:width]`,
`ids[width:]` - and the flattening took `w.ids[:stride]` from each window, which
is only correct if they **abut**. One token in every `width` was discarded, in
every corpus ever built. Windows overlap by one when they are *read*, which is
where the stride belongs; the corpus on disk is now exactly the documents with a
separator between them. `BUILD` is in the cache key so a corpus written by the
old rule is rebuilt rather than reused.

## The cache key is the answer, not the question

Named by a hash of everything that changes the bytes: the spec, the tokeniser's
identity and vocabulary, and the window width. Two runs that would produce the
same corpus share a file; two that would not cannot collide. The alternative -
naming it after the dataset - silently reuses a corpus tokenised by a different
tokeniser, which reads back as valid ids that mean different words.

**The vocabulary size is in the key and not just the tokeniser name.** A tokeniser
that gains a special token keeps its name, changes its ids, and would otherwise hit
a cached corpus written before the change.

## Held-out windows are chosen by id, not by content

`split_holdout` hashes each window's ids, which means reading every window to
decide - fine for a list in memory, and a full pass over a 40 GB file here. Hashing
the *window id* instead is O(1), needs no read, and has the property that actually
matters: **the same window is held out for every seed, every epoch and every group**,
so two runs over one corpus are comparable. Hashing content also had a subtle
failure - two identical windows always landed on the same side, so a repeated
document could not be split, and repetition is exactly what a web corpus has.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections.abc import Collection
from pathlib import Path
from typing import Any

from daemon.data.source import DatasetError, DatasetSpec, Documents
from daemon.data.store import Corpus, Writer
from daemon.utils.logging import get_logger

log = get_logger(__name__)

# A window is `seq + 1` ids; see `Corpus.windows`.
HOLDOUT_SPACE = 1 << 32

# Bumped when the bytes this module writes change for unchanged inputs, so a
# corpus built by an older build is rebuilt rather than reused. Version 1 built
# the stream by flattening `pack`'s windows, which tile rather than abut, and so
# discarded one token in every `width`. Two nodes on either side of that change
# would agree on the cache name and disagree on window contents.
BUILD = 2

# What built corpora may take of a disk before the least recently used go, in
# gigabytes; 0 is no cap. A corpus is a cache: one that went is built again, or
# fetched from the pool, by the next job that names it.
DEFAULT_CAP_GB = 20.0


def cap_bytes() -> int:
    """The cap a person set in `DSCP_MAX_DATASETS_GB`, or the default."""
    try:
        gb = float(os.environ.get("DSCP_MAX_DATASETS_GB") or DEFAULT_CAP_GB)
    except ValueError:
        gb = DEFAULT_CAP_GB
    return int(gb * 1e9)


def used(path: Path) -> None:
    """Mark a corpus as used now, which is what `trim` orders by.

    The access time alone: the modification time says when the bytes were
    written, and a reused corpus has not been rewritten.
    """
    with contextlib.suppress(OSError):
        os.utime(path, ns=(time.time_ns(), path.stat().st_mtime_ns))


def trim(
    cache: Path, keep: Path, cap: int | None = None, in_use: Collection[str] = (),
) -> list[str]:
    """Remove the least recently used corpora until the directory fits the cap.

    Never `keep`, which is the one a job is about to read: a corpus larger than
    the cap is still a corpus the job needs. Nor one named in `in_use`, the
    corpora of jobs still running, whose stages ask for spans of them: on a
    coordinator that serves spans, removing one stopped a running job (data
    review, 2026-11-08). A file another trainer has open keeps its bytes until
    that trainer closes it; only the name goes. Returns the names removed.
    """
    cap = cap_bytes() if cap is None else cap
    if cap <= 0 or not cache.is_dir():
        return []
    files = [(f, f.stat()) for f in cache.glob("*.bin")]
    total = sum(st.st_size for _, st in files)
    gone: list[str] = []
    for f, st in sorted(files, key=lambda item: item[1].st_atime):
        if total <= cap:
            break
        if f == keep or f.name in in_use:
            continue
        with contextlib.suppress(OSError):
            f.unlink()
            f.with_suffix(".sha256").unlink(missing_ok=True)
            total -= st.st_size
            gone.append(f.name)
    if gone:
        log.info("corpora removed to fit the cap", removed=gone, cap_bytes=cap, left_bytes=total)
    return gone


def cache_key(spec: DatasetSpec, tokenizer: Any, width: int) -> str:
    """A name for the corpus these inputs produce. Stable across processes.

    And across **machines**, which it was not. The identity used to be
    `name_or_path`, which for a locally loaded tokeniser is the directory it was
    read from - `/run/media/.../models/x` on one node and `~/.dscp/models/x` on
    another. Three nodes therefore computed three names for one corpus, so every
    one of them built it independently, and the key could not be used to tell
    whether they had built the same thing. A path does not change the bytes, and
    this module's rule is that the name is a hash of everything that does.

    The identity is now the vocabulary itself - `get_vocab()` is what decides
    which ids a document becomes, so two tokenisers that agree on it produce the
    same corpus wherever they live. Roughly 0.2 s on a 150k-token vocabulary,
    once per run, against a model load measured in tens of seconds.
    """
    material = json.dumps(
        {
            "spec": spec.as_json(),
            "tokenizer": _identity(tokenizer),
            # Not just the vocabulary: a tokeniser that gains a special token
            # keeps its vocabulary and changes the ids it emits.
            "vocab": int(getattr(tokenizer, "vocab_size", 0)),
            "eos": getattr(tokenizer, "eos_token_id", None),
            "width": width,
            "build": BUILD,
        },
        sort_keys=True,
    )
    return hashlib.blake2b(material.encode(), digest_size=16).hexdigest()


def _identity(tokenizer: Any) -> str:
    """What this tokeniser turns text into, as a string. Not where it lives.

    Falls back to the name for anything without a vocabulary to read - which is
    a test double, since a tokeniser that cannot report its vocabulary cannot be
    the thing that tokenised a corpus.
    """
    try:
        vocab = tokenizer.get_vocab()
    except (AttributeError, TypeError, NotImplementedError):
        name = getattr(tokenizer, "name_or_path", "") or type(tokenizer).__name__
        return f"name:{name}"
    digest = hashlib.blake2b(digest_size=16)
    for token, index in sorted(vocab.items(), key=lambda kv: kv[1]):
        digest.update(f"{index}\x00{token}\x00".encode())
    return f"vocab:{digest.hexdigest()}"


def held_out(window_id: int, fraction: float, seed: int) -> bool:
    """Whether a window is held out. A property of its id, not its contents.

    O(1) and needs no read, so deciding the split does not mean a pass over the
    corpus. Keyed by `seed` so two corpora can disagree deliberately, and by
    nothing else, so the same window is held out at every epoch and in every
    group - which is what makes two runs comparable.
    """
    if not 0.0 <= fraction < 1.0:
        raise DatasetError(f"holdout must be in [0, 1), got {fraction}")
    if fraction == 0.0:
        return False
    digest = hashlib.blake2b(
        f"holdout:{seed}:{window_id}".encode(), digest_size=4
    ).digest()
    return int.from_bytes(digest, "big") < int(fraction * HOLDOUT_SPACE)


# The order the held-out windows are taken in: a permutation of the ids under an
# epoch no training pass has.
HELD_ORDER = -1


def held_ids(total: int, fraction: float, seed: int, want: int) -> list[int]:
    """The held-out windows a job is scored on: `want` of them, spread over the corpus.

    Taken in a permuted order of the ids, then sorted, and not scanned from id 0:
    ids are in document order, so the first few hundred held out were the first
    few thousand documents, and a dataset sorted by source or by date was scored
    on one slice of itself (T16). One function for the coordinator's span and
    the trainer's own scan, so a stage fed by spans and one holding the corpus
    whole score the same windows.
    """
    from daemon.data.schedule import permute

    if total <= 0 or want <= 0 or fraction <= 0.0:
        return []
    ids: list[int] = []
    for position in range(total):
        wid = permute(position, total, seed, HELD_ORDER)
        if held_out(wid, fraction, seed):
            ids.append(wid)
            if len(ids) >= want:
                break
    return sorted(ids)


def prepare(
    spec: DatasetSpec, tokenizer: Any, uploads: Path, cache: Path, width: int
) -> tuple[Path, dict[str, int]]:
    """Ensure the corpus exists on disk. Returns its path and what went into it.

    Idempotent: an existing, readable file for this key is returned untouched. A
    file that fails to open is rebuilt rather than trusted, because the failure
    modes `Corpus` refuses - truncation, a partial write - are exactly the ones a
    cache accumulates.
    """
    key = cache_key(spec, tokenizer, width)
    path = cache / f"{key}.bin"
    if path.exists():
        try:
            with Corpus(path) as c:
                log.info(
                    "corpus cache hit",
                    path=str(path), tokens=c.count, windows=c.windows(width),
                )
                used(path)
                trim(cache, keep=path)
                return path, {"tokens": c.count, "windows": c.windows(width)}
        except ValueError as exc:
            log.warning("cached corpus unusable, rebuilding", path=str(path), why=str(exc))
            path.unlink(missing_ok=True)

    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        raise DatasetError(
            f"{getattr(tokenizer, 'name_or_path', 'this tokeniser')} has no "
            f"eos_token_id, so documents cannot be separated. Packing without a "
            f"separator teaches the model that documents run into each other."
        )

    # Read, tokenised, packed and written in one pass, a document at a time.
    # Nothing here holds the corpus: `Documents` yields one document, `Writer`
    # buffers a megabyte of ids, and the windowing is arithmetic the reader does.
    # Doing it the other way measured 33.9 bytes per token for the packing and
    # flattening, on top of the 8.7 the tokenised documents cost: 4.3 GB for the
    # 100M tokens a 0.5B run wants, on a machine with 7. This peaks at 2.4 MB for
    # a 4M-token corpus and at 2.4 MB for a 100M-token one.
    #
    # A `text` corpus scores every token by construction - `parts` puts the whole
    # record in the completion - so it carries no mask, and that is decidable
    # from the spec before a byte is read. `Writer` needs it decided there.
    masked = spec.fmt != "text"
    docs = Documents(spec, tokenizer, uploads)
    cache.mkdir(parents=True, exist_ok=True)
    writer = Writer(path, vocab_size=_vocabulary(tokenizer), mask=masked)
    try:
        for ids, scored in docs:
            # The separator is scored: predicting where a document ends is part
            # of what the model is being taught.
            writer.add(ids + [eos], (scored + [True]) if masked else None)
        if docs.counts["used"] == 0:
            writer.abort()
            raise docs.empty()
        # The trailing partial window is dropped rather than padded, which is
        # `pack`'s rule. Padding would need an attention mask through every stage
        # boundary to stop the model attending to it.
        tokens = writer.close(align=width)
    except BaseException:
        writer.abort()
        raise

    if tokens == 0:
        path.unlink(missing_ok=True)
        raise DatasetError(
            f"{spec.source} produced no windows of {width} ids from "
            f"{docs.counts['used']} documents; the corpus is smaller than one window"
        )

    with Corpus(path) as c:
        made = c.windows(width)
    log.info(
        "corpus written",
        path=str(path), documents=docs.counts["used"], skipped=docs.counts["skipped"],
        tokens=tokens, windows=made, masked=masked,
    )
    trim(cache, keep=path)
    return path, {
        "tokens": tokens, "windows": made,
        "documents": docs.counts["used"], "skipped": docs.counts["skipped"],
    }


def _vocabulary(tokenizer: Any) -> int:
    """The largest id this tokeniser can emit, as a count.

    `vocab_size` alone is not it: Llama-3 reports 128,000 and emits ids up to
    128,255, because added special tokens are outside the base vocabulary.
    `len(tokenizer)` includes them. The old code took `max(tokens) + 1` over the
    finished corpus instead, which is correct and requires having the finished
    corpus - the one thing a streamed build does not have. Both land on the same
    dtype in every real case, because the uint16 threshold has a 36-token margin
    for exactly this.
    """
    declared = int(getattr(tokenizer, "vocab_size", 0) or 0)
    try:
        added = len(tokenizer)
    except TypeError:
        added = 0
    return max(declared, added, 1)
