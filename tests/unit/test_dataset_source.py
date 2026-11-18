"""Tests for dataset specs, record parsing, and which half gets scored.

No tokeniser here on purpose: the parsing is pure functions over dicts, so the
format handling is tested where the suite runs and the tokeniser-facing code has
nothing left in it but I/O.
"""

from __future__ import annotations

import json

import pytest

from daemon.data.source import DatasetError, DatasetSpec, parts, read_lines, records


def spec(**kw) -> DatasetSpec:
    return DatasetSpec(**{"source": "file:corpus.jsonl", **kw})


# ───────────────────────── the spec ─────────────────────────


def test_a_bare_path_is_refused():
    """It would name a file on the worker's disk, which is a different machine
    from the one that submitted the job and not the submitter's to read."""
    with pytest.raises(DatasetError, match="hf:<name>` or `file:<id>"):
        DatasetSpec(source="/etc/passwd")


def test_an_unknown_format_is_refused_rather_than_defaulted():
    with pytest.raises(DatasetError, match="format must be one of"):
        spec(fmt="chat")


def test_a_holdout_of_everything_is_refused():
    with pytest.raises(DatasetError, match=r"\[0, 1\)"):
        spec(holdout=1.0)


def test_a_spec_round_trips_through_json():
    original = spec(fmt="instruction", split="validation", holdout=0.1, seed=7)
    assert DatasetSpec.from_json(original.as_json()) == original


def test_kind_and_name_split_the_source():
    assert spec(source="hf:tatsu-lab/alpaca").kind == "hf"
    assert spec(source="hf:tatsu-lab/alpaca").name == "tatsu-lab/alpaca"


# ───────────────────────── records ─────────────────────────


def test_jsonl_and_plain_lines_both_read():
    """Both, because both are what people actually have."""
    got = list(records([
        '{"text": "a record"}',
        "a bare line",
        "",
        '{"prompt": "q", "completion": "a"}',
    ]))
    assert got == [
        {"text": "a record"},
        {"text": "a bare line"},
        {"prompt": "q", "completion": "a"},
    ]


def test_one_unparseable_line_does_not_fail_the_corpus():
    """Refusing the whole file would make a 40 GB corpus unusable for a typo in
    the middle of it."""
    got = list(records(['{"text": "good"}', '{"text": broken', '{"text": "also good"}']))
    assert [r["text"] for r in got] == ["good", "also good"]


def test_a_line_that_is_not_a_json_object_is_read_as_a_document():
    """A JSON array has no field names, so nothing downstream could read one -
    and in a plain-text corpus it is just a line."""
    assert list(records(['{"text": "kept"}', "[1, 2, 3]"])) == [
        {"text": "kept"}, {"text": "[1, 2, 3]"}
    ]


# ───────────────────── which half gets scored ─────────────────────


def test_text_format_scores_everything():
    got = parts({"text": "a document"}, spec())
    assert got == ("", "a document")


def test_instruction_format_separates_prompt_from_completion():
    """The whole difference between an adapter that answers questions and one
    that writes them."""
    got = parts({"prompt": "What is 2+2?", "completion": "4"}, spec(fmt="instruction"))
    assert got == ("What is 2+2?", "4")


def test_the_conventional_field_names_are_found_without_being_told():
    for prompt_key, completion_key in (
        ("prompt", "completion"), ("instruction", "output"),
        ("question", "answer"), ("input", "response"),
    ):
        got = parts({prompt_key: "p", completion_key: "c"}, spec(fmt="instruction"))
        assert got == ("p", "c"), (prompt_key, completion_key)


def test_an_explicit_field_name_wins_over_the_conventions():
    record = {"text": "the wrong one", "body": "the right one"}
    assert parts(record, spec(text_field="body")) == ("", "the right one")


def test_a_record_that_does_not_fit_is_skipped_rather_than_fatal():
    """A hundred thousand documents will have some, and failing the job over one
    is worse than dropping it."""
    assert parts({"nothing": "useful"}, spec()) is None
    assert parts({"prompt": "q"}, spec(fmt="instruction")) is None


def test_an_empty_completion_is_nothing_to_learn_from():
    assert parts({"prompt": "q", "completion": ""}, spec(fmt="instruction")) is None


def test_an_empty_prompt_is_an_ordinary_unconditional_example():
    assert parts({"prompt": "", "completion": "c"}, spec(fmt="instruction")) == ("", "c")


# ───────────────────────── reading a file ─────────────────────────


def test_an_uploaded_file_is_read_a_line_at_a_time(tmp_path):
    (tmp_path / "corpus.jsonl").write_text(
        "\n".join(json.dumps({"text": f"doc {i}"}) for i in range(3)), encoding="utf-8"
    )
    got = list(records(read_lines(spec(), tmp_path)))
    assert [r["text"] for r in got] == ["doc 0", "doc 1", "doc 2"]


def test_a_dataset_id_cannot_escape_the_upload_directory(tmp_path):
    """The id comes from a job, and a job comes from the network."""
    (tmp_path.parent / "secret.jsonl").write_text("{}", encoding="utf-8")
    with pytest.raises(DatasetError, match="escapes the upload directory"):
        list(read_lines(spec(source="file:../secret.jsonl"), tmp_path))


def test_a_missing_upload_says_so(tmp_path):
    with pytest.raises(DatasetError, match="no uploaded dataset"):
        list(read_lines(spec(source="file:absent.jsonl"), tmp_path))


def test_a_config_and_revision_survive_the_round_trip():
    """Both reach the worker inside the job's dataset blob, which crosses the
    wire as an opaque JSON value - so unlike a job field, adding one here is one
    edit rather than five."""
    spec = DatasetSpec(
        source="hf:HuggingFaceFW/fineweb-edu",
        config="sample-10BT",
        revision="3c452cb",
    )
    back = DatasetSpec.from_json(spec.as_json())
    assert back == spec
    assert back.config == "sample-10BT"
    assert back.revision == "3c452cb"


def test_a_config_on_an_uploaded_file_is_refused_rather_than_ignored():
    """It names a Hugging Face subset. On a file it would do nothing at all,
    which is worse than an error because the corpus still builds."""
    with pytest.raises(DatasetError, match="uploaded file"):
        DatasetSpec(source="file:c.jsonl", config="sample-10BT")
    with pytest.raises(DatasetError, match="uploaded file"):
        DatasetSpec(source="file:c.jsonl", revision="3c452cb")


def test_a_dataset_with_no_revision_is_allowed_but_is_not_pinned():
    """Three groups build the corpus independently, and a dataset that gains a
    shard between two builds gives them different window counts - which makes
    their spans overlap and leave gaps. Fine for one machine, not for three."""
    assert DatasetSpec(source="hf:x/y").revision == ""


@pytest.mark.parametrize("name", ["/home/alice/thesis", "./notes", "../notes", "json", "text",
                                  "a/../b", "~/notes", "a/b/c", "a\\b", "C:/notes", ""])
def test_a_hub_name_that_could_be_a_folder_is_refused(name):
    """`load_dataset` reads a name that is a folder as a local dataset, and a
    bare builder name (`json`) with no files globs the working folder: a job
    read the worker's own files and its corpus was then uploaded to the
    coordinator (trust review, 2026-11-08)."""
    with pytest.raises(DatasetError):
        DatasetSpec(source=f"hf:{name}")


def test_a_hub_name_that_is_also_a_local_folder_is_not_read(tmp_path, monkeypatch):
    """`owner/name` relative to the trainer's working folder is still a folder."""
    (tmp_path / "alice" / "thesis").mkdir(parents=True)
    (tmp_path / "alice" / "thesis" / "notes.txt").write_text("hunter2\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DatasetError, match="local folder"):
        list(read_lines(DatasetSpec(source="hf:alice/thesis"), tmp_path / "uploads"))


def test_the_names_jobs_use_are_hub_ids():
    for name in ("HuggingFaceFW/fineweb-edu", "tatsu-lab/alpaca", "allenai/c4", "a.b/c_d-e.1"):
        assert DatasetSpec(source=f"hf:{name}").name == name


def test_an_unpinned_hub_dataset_is_pinned_to_the_commit_the_hub_serves_now():
    """A Hub dataset with no revision was keyed as "whatever the Hub serves", so a
    machine's month-old cached corpus and another's fresh build had one name and
    trained the same positions on different windows (T27). Pinned to the Hub's
    commit before anything is built or looked up, the old corpus is a miss."""
    from daemon.data.source import DatasetSpec, pin_revision

    spec = DatasetSpec(source="hf:org/corpus")
    asked: list[str] = []

    def head(name: str) -> str:
        asked.append(name)
        return "a1b2c3"

    pinned = pin_revision(spec, head)
    assert pinned.revision == "a1b2c3" and asked == ["org/corpus"]
    # A revision the submitter named is theirs: nothing is asked.
    named = DatasetSpec(source="hf:org/corpus", revision="v1")
    assert pin_revision(named, head) is named and asked == ["org/corpus"]
    # An upload has no commit.
    upload = DatasetSpec(source="file:abc")
    assert pin_revision(upload, head) is upload

    # Offline: the spec as it was, so a cached corpus is still found.
    def offline(name: str) -> str:
        raise OSError("no route to the Hub")

    assert pin_revision(spec, offline) is spec
