"""Turning a `DatasetSpec` into a file, once, and finding it again.

`training_batches` used to tokenise the corpus, pack it, split it, shard it and
shuffle it **on every stage-0 worker, on every run and every resume**. Five passes
over everything, all of it resident, to answer questions that are properties of
the corpus rather than of the run. At D21's first workload that is 322 GB of
resident Python objects (measured) and several minutes of tokenisation, repeated
per restart, and a pre-training run restarts often.

This does it once and writes a file. The second run opens it.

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

import hashlib
import json
from pathlib import Path
from typing import Any

from daemon.data.corpus import pack
from daemon.data.source import DatasetError, DatasetSpec, tokenise
from daemon.data.store import Corpus, write
from daemon.utils.logging import get_logger

log = get_logger(__name__)

# A window is `seq + 1` ids; see `Corpus.windows`.
HOLDOUT_SPACE = 1 << 32


def cache_key(spec: DatasetSpec, tokenizer: Any, width: int) -> str:
    """A name for the corpus these inputs produce. Stable across processes."""
    ident = getattr(tokenizer, "name_or_path", "") or type(tokenizer).__name__
    material = json.dumps(
        {
            "spec": spec.as_json(),
            "tokenizer": str(ident),
            # Not just the name: a tokeniser that gains a special token keeps its
            # name and changes its ids.
            "vocab": int(getattr(tokenizer, "vocab_size", 0)),
            "eos": getattr(tokenizer, "eos_token_id", None),
            "width": width,
        },
        sort_keys=True,
    )
    return hashlib.blake2b(material.encode(), digest_size=16).hexdigest()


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
    documents, masks, counts = tokenise(spec, tokenizer, uploads)
    windows = list(pack(documents, width=width, eos=eos, masks=masks))
    if not windows:
        raise DatasetError(
            f"{spec.source} produced no windows of {width} ids from "
            f"{counts['used']} documents; the corpus is smaller than one window"
        )

    # Flattened back into a stream. `pack` already inserted the EOS separators and
    # cut at the window boundary, so consecutive windows abut and the corpus is
    # exactly the packed stream - which is what makes `Corpus.window` arithmetic.
    stride = width - 1
    tokens: list[int] = []
    scored: list[bool] = []
    for w in windows:
        tokens.extend(w.ids[:stride])
        scored.extend(x != -100 for x in w.labels[:stride])
    tokens.extend(windows[-1].ids[stride:])
    scored.extend(x != -100 for x in windows[-1].labels[stride:])

    everything_scored = all(scored)
    cache.mkdir(parents=True, exist_ok=True)
    write(
        path, tokens,
        vocab_size=max(int(getattr(tokenizer, "vocab_size", 0)), max(tokens) + 1),
        # Pre-training scores every token, so the bitmap is omitted entirely
        # rather than written as all-ones.
        scored=None if everything_scored else scored,
    )
    with Corpus(path) as c:
        made = c.windows(width)
    log.info(
        "corpus written",
        path=str(path), documents=counts["used"], skipped=counts["skipped"],
        tokens=len(tokens), windows=made, masked=not everything_scored,
    )
    return path, {
        "tokens": len(tokens), "windows": made,
        "documents": counts["used"], "skipped": counts["skipped"],
    }
