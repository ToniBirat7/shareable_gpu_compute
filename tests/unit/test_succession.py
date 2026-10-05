"""The order machines would coordinate in, held to the cases the worker is held to (D37)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daemon.models import succession

CASES = json.loads((Path(succession.__file__).parents[1] / "succession.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_the_order_is_the_one_the_cases_say(case):
    assert succession.rank(case["roster"]) == case["order"]
    assert succession.unable(case["roster"]) == case["unable"]


def test_the_order_does_not_depend_on_the_order_the_roster_came_in():
    """Each machine reads the roster out of its own copy, in whatever order."""
    import random

    rng = random.Random(7)
    for case in CASES:
        for _ in range(20):
            shuffled = case["roster"][:]
            rng.shuffle(shuffled)
            assert succession.rank(shuffled) == case["order"], case["name"]


def test_every_machine_is_placed_or_said_to_be_unable_and_never_both():
    for case in CASES:
        ids = sorted(e["id"] for e in case["roster"])
        assert sorted(case["order"] + case["unable"]) == ids, case["name"]
