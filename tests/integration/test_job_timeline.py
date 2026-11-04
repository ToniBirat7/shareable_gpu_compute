"""A job's timeline (F2), and when and by whom it was submitted (F10).

A job carried its latest reason and nothing before it: a run that slept,
woke, was recovered and revived read exactly like one that never stopped,
and the only history was the audit channel, a log file nothing can ask a
question of. The page could not say when a job was submitted either, though
the store had always written it down.
"""

from __future__ import annotations

import json
import time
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


async def planned(client) -> tuple[str, list[str]]:
    for i in range(4):
        r = await client.post("/api/v1/workers/register", json={
            "node_id": f"lab{i}", "tier": 1, "vram_free_gb": 8.0,
            "vram_total_gb": 8.0, "tflops": 12.7, "gpu_name": "RTX 3060",
        })
        assert r.status_code == 200, r.text
    r = await client.post("/api/v1/jobs", json={
        "model_name": "Qwen3-8B", "dtype": "bfloat16", "seq_len": 256,
        "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
    })
    assert r.status_code == 200, r.text
    job = r.json()
    return job["job_id"], [s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]]


async def test_a_job_says_when_it_was_submitted_and_by_whom(client):
    before = time.time()
    job_id, _ = await planned(client)
    job = (await client.get(f"/api/v1/jobs/{job_id}")).json()
    assert before <= job["submitted_at"] <= time.time()
    # No credit account was named: an anonymous job, and it says so.
    assert job["submitter"] is None
    listed = (await client.get("/api/v1/jobs")).json()["jobs"]
    assert [j["submitted_at"] for j in listed if j["job_id"] == job_id] == [job["submitted_at"]]


async def test_a_timeline_names_each_change_and_who_made_it(client):
    job_id, nodes = await planned(client)
    r = await client.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": nodes[0],
        "events": [{"event": "ready", "stage": 0}, {"event": "step", "step": 0, "ms": 90.0}],
    })
    assert r.status_code == 200, r.text
    r = await client.delete(f"/api/v1/jobs/{job_id}", params={"reason": "wrong dataset"})
    assert r.status_code == 200, r.text

    r = await client.get(f"/api/v1/jobs/{job_id}/timeline")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["job_id"] == job_id
    events = body["events"]
    assert [e["kind"] for e in events] == ["queued", "admitted", "planned", "running", "cancelled"]
    assert events[0]["was"] == "new" and events[0]["by"] == "operator"
    # A stage's first report is what started it, and the stage is named.
    assert events[3]["by"] == nodes[0] and events[3]["was"] == "planned"
    assert events[4]["by"] == "operator" and "wrong dataset" in events[4]["why"]
    ats = [e["at"] for e in events]
    assert ats == sorted(ats)
    assert set(events[0]) == {"at", "was", "kind", "by", "why"}


async def test_a_timeline_outlives_the_coordinator(client, tmp_path):
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "o.db"))
    job_id, _ = await planned(client)
    await client.delete(f"/api/v1/jobs/{job_id}", params={"reason": "a test"})
    submitted = (await client.get(f"/api/v1/jobs/{job_id}")).json()["submitted_at"]
    told = (await client.get(f"/api/v1/jobs/{job_id}/timeline")).json()["events"]

    reset_state(str(tmp_path / "o.db"))
    assert (await client.get(f"/api/v1/jobs/{job_id}/timeline")).json()["events"] == told
    assert (await client.get(f"/api/v1/jobs/{job_id}")).json()["submitted_at"] == submitted


async def test_the_timeline_of_no_job_is_a_404(client):
    assert (await client.get("/api/v1/jobs/nosuchjob/timeline")).status_code == 404
