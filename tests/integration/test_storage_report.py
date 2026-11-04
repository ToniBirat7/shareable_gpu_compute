"""A machine's storage, from its heartbeat to the page (N7).

`dscp storage` prints it on the machine; the heartbeat carries the same report
to the coordinator so the Fleet page shows the same numbers. What a worker
sends ends up displayed, so only what is known is kept.
"""

from __future__ import annotations

import httpx
import pytest

REPORT = {
    "free_bytes": 17_000_000_000, "total_bytes": 5_400_000_000, "removable": False,
    "folders": [
        {"name": "models", "what": "base model weights", "kind": "cache", "bytes": 4_100_000_000},
        {"name": "runtime", "what": "Python and PyTorch", "kind": "rebuilt", "bytes": 1_300_000_000},
        {"name": "everything else", "what": "", "kind": None, "bytes": 70},
    ],
}


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    yield
    reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        await c.post("/api/v1/workers/register", json={
            "node_id": "lab0", "tier": 1, "vram_free_gb": 12.0, "vram_total_gb": 12.0,
            "tflops": 12.7, "gpu_name": "RTX 3060", "host": "10.0.0.1"})
        yield c


async def _storage(c) -> dict | None:
    (worker,) = (await c.get("/api/v1/workers")).json()["workers"]
    return worker["storage"]


async def test_a_machine_that_has_not_measured_shows_nothing_rather_than_zeroes(client):
    assert await _storage(client) is None
    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0"})
    assert await _storage(client) is None


async def test_the_page_gets_the_numbers_the_machine_measured(client):
    r = await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0", "storage": REPORT})
    assert r.status_code == 200
    assert await _storage(client) == REPORT
    # A later heartbeat without one keeps the last: it is measured every few
    # minutes and a heartbeat is every few seconds.
    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0"})
    assert await _storage(client) == REPORT


async def test_only_what_is_known_is_kept(client):
    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0", "storage": {
        "root": "/home/asha/.dscp", "free_bytes": "lots", "total_bytes": -4, "removable": "no",
        "script": "<img src=x>",
        "folders": [{"name": "m" * 500, "bytes": 3, "extra": 1}, "not a folder",
                    *({"name": f"f{i}", "bytes": i} for i in range(100))],
    }})
    got = await _storage(client)
    assert set(got) == {"free_bytes", "total_bytes", "removable", "folders"}
    assert (got["free_bytes"], got["total_bytes"], got["removable"]) == (None, 0, None)
    assert len(got["folders"]) <= 32
    assert got["folders"][0] == {"name": "m" * 40, "what": "", "kind": None, "bytes": 3}


async def test_a_machine_that_left_takes_its_numbers_with_it(client):
    from daemon.api.orchestrator import get_registry

    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0", "storage": REPORT})
    get_registry().drop("lab0")
    assert get_registry().storage_of("lab0") is None
