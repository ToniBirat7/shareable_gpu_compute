#!/usr/bin/env python3
"""Build one corpus, once, so three machines do not each build it.

`prepare()` runs on the worker and caches by a key that is now a pure function
of the corpus's inputs - the spec, the tokeniser's *vocabulary*, and the window
width - rather than of the machine. So a corpus built here and copied into
another node's `datasets/corpora/` is a cache hit there, and that node never
needs the `datasets` package, never streams from the hub, and cannot end up with
a different number of windows than its peers.

That last one is the point. A stage is handed a contiguous span of a global
order derived from the window count. Three nodes that each stream the corpus and
disagree by one document produce three different orders, and the spans then
overlap and leave gaps - silently, with a falling loss curve.

    scripts/ops/ingest.py --model <dir> --seq 1024 \
        --source hf:HuggingFaceFW/fineweb-edu --config sample-10BT \
        --revision <sha> --documents 110000 --out <dir>

Prints the cache key, which is the filename every node must see.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from daemon.data.prepare import cache_key, prepare  # noqa: E402
from daemon.data.source import DatasetSpec  # noqa: E402
from daemon.data.store import Corpus  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model directory, for its tokeniser")
    ap.add_argument("--seq", type=int, required=True, help="the job's seq_len")
    ap.add_argument("--source", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--revision", default="")
    ap.add_argument("--split", default="train")
    ap.add_argument("--documents", type=int, default=110_000)
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True, help="the corpora cache directory")
    ap.add_argument("--uploads", default="", help="for a file: source")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    width = args.seq + 1
    tok = AutoTokenizer.from_pretrained(args.model)
    spec = DatasetSpec(
        source=args.source, config=args.config, revision=args.revision,
        split=args.split, max_documents=args.documents,
        holdout=args.holdout, seed=args.seed,
    )
    key = cache_key(spec, tok, width)
    out = Path(args.out)
    print(f"key      {key}", flush=True)
    print(f"target   {out / (key + '.bin')}", flush=True)

    started = time.monotonic()
    path, stats = prepare(
        spec, tok, Path(args.uploads or out.parent), out, width
    )
    took = time.monotonic() - started

    with Corpus(path) as corpus:
        first = corpus.window(0, width)[0]
        last = corpus.window(corpus.windows(width) - 1, width)[0]
    print(
        f"\nbuilt in {took / 60:.1f} min\n"
        f"  documents {stats['documents']:,} used, {stats['skipped']:,} skipped\n"
        f"  tokens    {stats['tokens']:,}\n"
        f"  windows   {stats['windows']:,} of {width} ids\n"
        f"  bytes     {path.stat().st_size / 1e6:.1f} MB "
        f"({path.stat().st_size / stats['tokens']:.1f}/token)\n"
        f"  first     {tok.decode(first[:24])!r}\n"
        f"  last      {tok.decode(last[:24])!r}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    code = main()
    # `pyarrow`'s threads die badly at interpreter shutdown - "PyGILState_Release:
    # thread state must be current when releasing", after `main` has returned and
    # the corpus has been written and renamed. Exiting here skips finalisation
    # entirely, so a completed build reports as one. The file is already durable:
    # `Writer` renames over the temporary name before this line is reached.
    sys.stdout.flush()
    sys.stderr.flush()
    import os

    os._exit(code)
