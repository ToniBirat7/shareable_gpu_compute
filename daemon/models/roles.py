"""Role suggestions based on facts a machine can report without promoting itself."""

import json
from pathlib import Path

ANCHOR_UPTIME_S = int(json.loads((Path(__file__).resolve().parents[1] / "roles.json").read_text())["anchor_uptime_s"])


def suggests_anchor(*, has_battery: bool | None, wired: bool, uptime_s: float | None) -> bool:
    """A suggestion requires a desktop, a wire and at least three days uptime."""
    return has_battery is False and wired and uptime_s is not None and uptime_s >= ANCHOR_UPTIME_S
