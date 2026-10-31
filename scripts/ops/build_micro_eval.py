#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build a reproducible 100 item multiple choice evaluation from validation rows."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any


def preprocess(text: str) -> str:
    """Apply the lm-evaluation-harness HellaSwag text cleanup."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def arc_items(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    items = []
    skipped = 0
    for row in rows:
        labels = [str(label) for label in row["choices"]["label"]]
        key = str(row["answerKey"])
        if key not in labels:
            skipped += 1
            continue
        items.append({
            "id": f"arc_easy/{row['id']}",
            "benchmark": "arc_easy",
            "question": row["question"],
            "choices": row["choices"]["text"],
            "answer": labels.index(key),
            "source": {
                "dataset": "allenai/ai2_arc:ARC-Easy",
                "split": "validation",
                "row": row["id"],
            },
        })
    return items, skipped


def hellaswag_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for row in rows:
        row_id = row["ind"]
        context = preprocess(f"{row['ctx_a']} {row['ctx_b'].capitalize()}")
        items.append({
            "id": f"hellaswag/{row_id}",
            "benchmark": "hellaswag",
            "question": context,
            "choices": [preprocess(ending) for ending in row["endings"]],
            "answer": int(row["label"]),
            "source": {
                "dataset": "Rowan/hellaswag",
                "split": "validation",
                "row": row_id,
            },
        })
    return items


def sample_rows(
    items: list[dict[str, Any]], count: int, seed: int
) -> list[dict[str, Any]]:
    selected = random.Random(seed).sample(items, min(count, len(items)))
    return sorted(selected, key=lambda item: item["source"]["row"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arc", type=Path, required=True)
    parser.add_argument("--hellaswag", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-benchmark", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args()
    if args.per_benchmark < 0:
        parser.error("--per-benchmark must be non-negative")

    arc_rows = read_jsonl(args.arc)
    hellaswag_rows = read_jsonl(args.hellaswag)
    arc_valid, arc_skipped = arc_items(arc_rows)
    hellaswag_valid = hellaswag_items(hellaswag_rows)
    arc_sample = sample_rows(arc_valid, args.per_benchmark, args.seed)
    hellaswag_sample = sample_rows(
        hellaswag_valid, args.per_benchmark, args.seed
    )
    output = arc_sample + hellaswag_sample
    args.out.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"arc_easy: rows read {len(arc_rows)}, sampled {len(arc_sample)}, skipped {arc_skipped}")
    print(
        f"hellaswag: rows read {len(hellaswag_rows)}, sampled {len(hellaswag_sample)}, skipped 0"
    )
    print(f"total: rows read {len(arc_rows) + len(hellaswag_rows)}, sampled {len(output)}, skipped {arc_skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
