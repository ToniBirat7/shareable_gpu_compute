"""Role suggestions based on facts a machine can report without promoting itself."""

ANCHOR_UPTIME_S = 3 * 24 * 60 * 60


def suggests_anchor(*, has_battery: bool | None, wired: bool, uptime_s: float | None) -> bool:
    """A suggestion requires a desktop, a wire and at least three days uptime."""
    return has_battery is False and wired and uptime_s is not None and uptime_s >= ANCHOR_UPTIME_S
