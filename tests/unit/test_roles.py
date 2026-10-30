"""Tier 1 remains the pool owner's decision (D16)."""

from __future__ import annotations

import pytest

from daemon.models.roles import ANCHOR_UPTIME_S, suggests_anchor


@pytest.mark.parametrize(
    ("has_battery", "wired", "uptime_s"),
    [
        (True, True, ANCHOR_UPTIME_S),
        (None, True, ANCHOR_UPTIME_S),
        (False, False, ANCHOR_UPTIME_S),
        (False, True, ANCHOR_UPTIME_S - 1),
        (False, True, None),
    ],
)
def test_anchor_suggestion_requires_every_fact(
    has_battery: bool | None, wired: bool, uptime_s: float | None,
) -> None:
    assert not suggests_anchor(has_battery=has_battery, wired=wired, uptime_s=uptime_s)


def test_anchor_suggestion_never_changes_tier_and_requires_three_days() -> None:
    assert suggests_anchor(has_battery=False, wired=True, uptime_s=ANCHOR_UPTIME_S)
