"""Tier 1 remains the pool owner's decision (D16)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daemon.models.roles import ANCHOR_UPTIME_S, suggests_anchor

CASES = json.loads((Path(__file__).resolve().parents[2] / "daemon/roles.json").read_text())


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda case: str(case["name"]))
def test_anchor_suggestion_follows_shared_cases(case: dict[str, object]) -> None:
    assert CASES["anchor_uptime_s"] == ANCHOR_UPTIME_S
    assert suggests_anchor(
        has_battery=case["has_battery"], wired=case["wired"], uptime_s=case["uptime_s"],
    ) is case["expected"]
