"""Build one corpus in a process of its own, for the coordinator (N5).

A job's corpus is the same bytes whichever machine tokenises it, and the
coordinator already holds an uploaded dataset. When it also has the model's
tokeniser it builds the corpus at submission, so no worker spends the start of
its job on it and the others on waiting for that worker.

A process and not a thread. `transformers` is a few hundred megabytes the
coordinator should not keep for the rest of its life, tokenising is minutes of
CPU at the sizes D21 names, and the coordinator's own interpreter may not have
the library at all: the one the binary builds for itself is tens of megabytes
with no PyTorch in it, and the training runtime beside it is what can do this.

It says the corpus's name on its first line, before the build, so the
coordinator can tell a machine that asks to wait; and what it built on its last.
One JSON object a line on stdout, and nothing else there.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from daemon.data.prepare import cache_key, prepare
from daemon.data.source import DatasetError, DatasetSpec


def run(
    spec: DatasetSpec, tokenizer: Any, uploads: Path, into: Path, width: int,
    say: Callable[[dict[str, Any]], None],
) -> Path:
    """Name the corpus, then build it under `into`."""
    say({"key": cache_key(spec, tokenizer, width)})
    path, stats = prepare(spec, tokenizer, uploads, into, width)
    say({"built": path.name, **stats})
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--spec", required=True, help="the job's dataset, as JSON")
    ap.add_argument("--model-dir", required=True, help="where the tokeniser is")
    ap.add_argument("--uploads", required=True, help="where uploaded datasets are")
    ap.add_argument("--into", required=True, help="the directory to build in")
    ap.add_argument("--width", required=True, type=int, help="ids in a window: seq + 1")
    args = ap.parse_args(argv)

    def say(what: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(what) + "\n")
        sys.stdout.flush()

    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        spec = DatasetSpec.from_json(json.loads(args.spec))
        run(spec, tokenizer, Path(args.uploads), Path(args.into), args.width, say)
    except (DatasetError, ImportError, OSError, ValueError) as exc:
        say({"error": str(exc)})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
