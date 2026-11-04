"""A machine turned away at the door is shown to the pool's owner (Sprint O).

It never registers, so it is on no list: to the person at that machine the
refusal is a sentence, and to the owner it was nothing at all.
"""

from __future__ import annotations

import httpx
import pytest

SECRET = "enrol-me-please"
OPERATOR = "operator-only"
BODY = {"node_id": "laptop7", "tier": 2, "vram_free_gb": 6.0, "vram_total_gb": 6.0,
        "tflops": 9.0, "gpu_name": "RTX 3060", "host": "10.0.0.7"}


@pytest.fixture(autouse=True)
def _secured(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    monkeypatch.delenv("DSCP_POOL_VERSION", raising=False)
    from daemon.api import auth
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    auth.configure(SECRET, OPERATOR)
    yield
    auth.configure("", "")
    reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def bearer(token: str) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


async def refused(client, token: str = OPERATOR) -> list[dict]:
    return (await client.get("/api/v1/workers", headers=bearer(token))).json()["refused"]


async def test_another_version_is_shown_with_what_to_run_there(client, monkeypatch):
    monkeypatch.setenv("DSCP_POOL_VERSION", "0.11.0")
    for _ in range(3):
        r = await client.post("/api/v1/workers/register", json={**BODY, "version": "0.10.1"},
                              headers=bearer(SECRET))
        assert r.status_code == 409
    (seen,) = await refused(client)
    assert seen["code"] == "joiner-version" and seen["tries"] == 3
    assert "laptop7" in seen["sentence"] and "0.10.1" in seen["sentence"]
    assert seen["remedy"] == "On that machine: dscp upgrade v0.11.0"
    assert seen["address"] and seen["address"] in seen["sentence"]

    # Once it is in the pool it is a machine like any other, and off this list.
    ok = await client.post("/api/v1/workers/register", json={**BODY, "version": "0.11.0"},
                           headers=bearer(SECRET))
    assert ok.status_code == 200
    assert await refused(client) == []


async def test_a_refused_invitation_is_shown_from_either_door(client):
    assert (await client.post("/api/v1/workers/register", json=BODY,
                              headers=bearer("expired"))).status_code == 401
    assert (await client.post("/api/v1/devices/enrol", json={
        "public_key": "ab" * 32, "node_id": "laptop8"}, headers=bearer("expired"))).status_code == 401
    seen = await refused(client)
    assert [s["name"] for s in seen] == ["laptop8", "laptop7"], "newest first"
    assert {s["code"] for s in seen} == {"joiner-refused"}
    assert seen[0]["remedy"] == "dscp coordinator invite"


async def test_the_list_is_the_owners_and_is_bounded(client):
    from daemon.api.orchestrator import get_registry
    from daemon.node.workers import REFUSED_FOR_S, REFUSED_KEPT

    for i in range(REFUSED_KEPT + 5):
        name = f"x{i}" + "\x1b[31m" + "y" * 200
        await client.post("/api/v1/workers/register", json={**BODY, "node_id": name})
    seen = await refused(client)
    assert len(seen) == REFUSED_KEPT
    assert all(len(s["name"]) <= 64 and s["name"].isprintable() for s in seen)
    # A name and an address a stranger typed are not for every reader.
    assert (await client.get("/api/v1/workers")).json()["refused"] == []
    token = (await client.post("/api/v1/workers/register", json=BODY,
                               headers=bearer(SECRET))).json()["token"]
    assert await refused(client, token) == []

    registry = get_registry()
    assert registry.refused(now=seen[0]["at"] + REFUSED_FOR_S + 1) == []
