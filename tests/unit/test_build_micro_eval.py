from __future__ import annotations

import json

from scripts.ops.build_micro_eval import (
    arc_items,
    hellaswag_items,
    main,
    preprocess,
    read_jsonl,
)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_arc_answer_key_accepts_letter_and_digit_labels(tmp_path):
    rows = [
        {"id": "letter", "question": "Q?", "choices": {"label": ["A", "B"], "text": ["a", "b"]}, "answerKey": "B"},
        {"id": "digit", "question": "Q?", "choices": {"label": ["1", "2"], "text": ["a", "b"]}, "answerKey": "2"},
    ]
    source = tmp_path / "arc.jsonl"
    write_rows(source, rows)
    items, skipped = arc_items(read_jsonl(source))
    assert [item["answer"] for item in items] == [1, 1]
    assert skipped == 0


def test_arc_rows_with_missing_answer_key_are_skipped(tmp_path):
    row = {"id": "bad", "question": "Q?", "choices": {"label": ["A"], "text": ["a"]}, "answerKey": "Z"}
    source = tmp_path / "arc.jsonl"
    write_rows(source, [row])
    items, skipped = arc_items(read_jsonl(source))
    assert items == []
    assert skipped == 1


def test_hellaswag_preprocesses_context_and_endings(tmp_path):
    row = {
        "ind": 7, "ctx_a": "[header]header", "ctx_b": "middle [title]phrase",
        "endings": ["[header]one [title]two[end]"], "label": "0",
    }
    source = tmp_path / "hellaswag.jsonl"
    write_rows(source, [row])
    item = hellaswag_items(read_jsonl(source))[0]
    assert item["question"] == "header Middle. phrase"
    assert item["choices"] == ["one. two"]
    assert item["answer"] == 0
    assert preprocess(" [header]x [title]y [z] ") == "x. y "


def test_cli_output_is_deterministic_and_seed_changes_sample(tmp_path, monkeypatch):
    arc = tmp_path / "arc.jsonl"
    hellaswag = tmp_path / "hellaswag.jsonl"
    rows = [
        {"id": f"{i:02}", "question": f"Q{i}", "choices": {"label": ["A", "B"], "text": ["a", "b"]}, "answerKey": "A"}
        for i in range(8)
    ]
    arc.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    hellaswag.write_text("", encoding="utf-8")

    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    third = tmp_path / "third.json"
    monkeypatch.setattr("sys.argv", ["build_micro_eval", "--arc", str(arc), "--hellaswag", str(hellaswag), "--out", str(first), "--per-benchmark", "3", "--seed", "17"])
    assert main() == 0
    monkeypatch.setattr("sys.argv", ["build_micro_eval", "--arc", str(arc), "--hellaswag", str(hellaswag), "--out", str(second), "--per-benchmark", "3", "--seed", "17"])
    assert main() == 0
    monkeypatch.setattr("sys.argv", ["build_micro_eval", "--arc", str(arc), "--hellaswag", str(hellaswag), "--out", str(third), "--per-benchmark", "3", "--seed", "18"])
    assert main() == 0
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() != third.read_bytes()
