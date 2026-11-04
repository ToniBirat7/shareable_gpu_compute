"""Why no work comes (F20).

A healthy machine with nothing to do read the same on every page whatever
the reason: an empty pool, a job too big for it, a job that would take it at
its next sync, or one the planner left it out of. Its person could not tell
"wait" from "this machine will never be used", so each idle machine now
carries one code for why.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"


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
        yield c


async def machine(client, node_id: str, vram: float = 8.0, tier: int = 1) -> None:
    r = await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": tier, "vram_free_gb": vram,
        "vram_total_gb": vram, "tflops": 12.7, "gpu_name": "RTX 3060",
    })
    assert r.status_code == 200, r.text


async def reasons(client) -> dict[str, str | None]:
    return {w["node_id"]: w["idle_reason"] for w in (await client.get("/api/v1/workers")).json()["workers"]}


async def submit(client, **extra) -> dict:
    r = await client.post("/api/v1/jobs", json={
        "model_name": "Qwen3-8B", "dtype": "bfloat16", "seq_len": 256,
        "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()), **extra,
    })
    assert r.status_code == 200, r.text
    return r.json()


async def test_an_empty_pool_says_there_is_no_job(client):
    await machine(client, "lab0")
    assert await reasons(client) == {"lab0": "no-job"}


async def test_a_machine_holding_a_stage_is_not_idle_and_the_rest_say_why(client):
    for i in range(4):
        await machine(client, f"lab{i}")
    job = await submit(client)
    held = {s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]}
    # Arrived after the plan: the run takes a new group only at an outer sync.
    await machine(client, "late")
    await machine(client, "tiny", vram=1.0)
    got = await reasons(client)
    assert all(got[n] is None for n in held)
    assert got["late"] == "standing-by"
    assert got["tiny"] == "too-little-memory"


async def test_a_machine_that_stepped_aside_says_which_kind(client):
    await machine(client, "lab0")
    await machine(client, "lab1")
    for node, why in (("lab0", "paused"), ("lab1", "battery")):
        r = await client.post("/api/v1/workers/heartbeat", json={
            "node_id": node, "yielded": True, "yield_reason": why,
        })
        assert r.status_code == 200, r.text
    assert await reasons(client) == {"lab0": "paused", "lab1": "stepped-aside"}


async def test_a_served_model_does_not_grow_so_a_machine_beside_it_is_left_out(client):
    for i in range(4):
        await machine(client, f"lab{i}")
    job = await submit(client, mode="generate", serve=True, batch=2)
    held = {s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]}
    await machine(client, "late")
    got = await reasons(client)
    assert got["late"] == "excluded" and all(got[n] is None for n in held)
