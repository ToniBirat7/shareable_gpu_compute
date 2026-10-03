"""One catalogue of problems (ZERO_SETUP 4.6): what it must hold to be shown."""

from __future__ import annotations

import re

from daemon import problems


def test_every_entry_is_whole_and_of_a_known_kind():
    assert problems.CATALOGUE
    for code, entry in problems.CATALOGUE.items():
        assert re.fullmatch(r"[a-z]+(-[a-z]+)*", code), code
        assert set(entry) == {"kind", "sentence", "remedy"}, code
        assert entry["kind"] in problems.KINDS, code
        assert entry["sentence"].endswith((".", "}")), code
        # One that fixes itself asks for nothing; one action names the action,
        # except where what to do depends on what the refusal said.
        if entry["kind"] == "fixing-itself":
            assert entry["remedy"] == "", code
        # No long dashes: the sentence is printed in a terminal and on a page.
        assert not re.search("[–—]", entry["sentence"] + entry["remedy"]), code


def test_a_problem_is_said_with_its_numbers():
    said = problems.say("version-differs", pool="0.11.0", mine="0.10.1")
    assert said == {
        "code": "version-differs", "kind": "one-action",
        "sentence": "This pool runs 0.11.0 and this machine runs 0.10.1: "
                    "every machine in a pool runs one version.",
        "remedy": "dscp upgrade v0.11.0",
    }


def test_what_a_worker_reports_is_cut_to_the_catalogue():
    kept = problems.reported([
        {"code": "disk-low", "kind": "cannot-run", "sentence": "1.2 GB is left.", "remedy": "x" * 900},
        {"code": "not-a-code", "sentence": "<b>anything</b>", "remedy": ""},
        "not even a dict",
        {"sentence": "no code"},
    ])
    assert [p["code"] for p in kept] == ["disk-low"]
    # The kind is the catalogue's, not the worker's, and text is bounded.
    assert kept[0]["kind"] == "one-action" and len(kept[0]["remedy"]) == problems.MAX_TEXT
    assert problems.reported(None) == [] and problems.reported({"code": "disk-low"}) == []
    many = [{"code": "disk-low", "sentence": "s", "remedy": ""}] * 100
    assert len(problems.reported(many)) == problems.MAX_REPORTED
