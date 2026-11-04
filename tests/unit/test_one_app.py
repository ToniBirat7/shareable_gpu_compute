"""Tests reach the orchestrator through the app that ships (M1).

Two apps serve `/api/v1`: `daemon.coordinator.create_app`, which `dscp
coordinator` runs, and the inference-era `daemon.api.server.create_app`. Most
tests built the second, so the shipped app's own wiring (its middleware, its
body cap, its handlers) was barely tested, which is how M9 hid. Only the tests
that are about the legacy app itself may build it.
"""

from __future__ import annotations

from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
LEGACY = "from daemon.api.server import create_app"
ABOUT_THE_LEGACY_APP = {
    "integration/test_api.py",
    "integration/test_route_owners.py",
    "unit/test_entrypoint.py",
}


def test_only_the_legacy_apps_own_tests_build_it():
    building = {
        str(p.relative_to(TESTS))
        for p in TESTS.rglob("test_*.py")
        if LEGACY in p.read_text(encoding="utf-8") and p.name != Path(__file__).name
    }
    assert building <= ABOUT_THE_LEGACY_APP, (
        f"{sorted(building - ABOUT_THE_LEGACY_APP)} build the legacy app: "
        "use `from daemon.coordinator import create_app`, the one that ships"
    )
