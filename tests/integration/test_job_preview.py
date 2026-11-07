"""A dry run before a submission (F8).

A job that would not fit was found out by submitting it, which left a
rejected job behind on every page and in the ledger's history, and a
researcher learnt the split only after the pool had committed to it. The
dry run is the same decision, made and not kept: these tests hold it to
agreeing with the submission it stands for.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"
BODY = {
    "model_name": "Qwen3-8B", "dtype": "bfloat16", "seq_len": 256,
    "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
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
        yield c


async def machines(client, n: int = 4) -> None:
    for i in range(n):
        r = await client.post("/api/v1/workers/register", json={
            "node_id": f"lab{i}", "tier": 1, "vram_free_gb": 8.0,
            "vram_total_gb": 8.0, "tflops": 12.7, "gpu_name": "RTX 3060",
        })
        assert r.status_code == 200, r.text


async def test_a_dry_run_shows_the_split_and_keeps_nothing(client):
    await machines(client)
    r = await client.post("/api/v1/jobs/plan", json=BODY)
    assert r.status_code == 200, r.text
    told = r.json()
    assert told["fits"] is True and told["reason"] == "" and told["problem"] is None
    assert set(told) == {"fits", "waits", "reason", "problem", "plan", "warnings", "credits"}
    assert told["waits"] is False
    assert told["credits"] > 0
    stages = [s for g in told["plan"]["assignments"] for s in g["stages"]]
    assert stages and all(s["bytes_required"] > 0 for s in stages)
    assert told["plan"]["activation_bytes"] > 0

    # Nothing was made: no job, so nothing on any page and nothing to settle.
    assert (await client.get("/api/v1/jobs")).json()["jobs"] == []

    # And the submission it stands for is planned the same way.
    job = (await client.post("/api/v1/jobs", json=BODY)).json()
    assert job["plan"]["assignments"] == told["plan"]["assignments"]
    assert job["plan"]["groups"] == told["plan"]["groups"]


async def test_a_dry_run_says_why_not_as_the_submission_would(client):
    r = await client.post("/api/v1/jobs/plan", json=BODY)
    assert r.status_code == 200, r.text
    told = r.json()
    assert told["fits"] is False and told["plan"] is None
    assert told["reason"] == "no Tier 1 machine is online to anchor the job"
    assert told["problem"]["code"] == "job-needs-lab"
    assert (await client.get("/api/v1/jobs")).json()["jobs"] == []

    refused = await client.post("/api/v1/jobs", json=BODY)
    assert refused.status_code == 409
    assert refused.json()["detail"]["job"]["reason"] == told["reason"]


async def test_a_dry_run_refuses_what_a_submission_refuses(client):
    await machines(client)
    r = await client.post("/api/v1/jobs/plan", json={**BODY, "init": "random"})
    assert r.status_code == 422
    assert "init=random" in r.text


async def test_a_sliding_window_model_is_refused_at_the_submission(client):
    """G6, 2026-11-07: a Mistral 7B was planned across two machines, both
    loaded it, one stage raised I18's refusal, and the job was then rejected
    for "11.65 GB across 1 peers". The file said so before any of that."""
    await machines(client)
    gemma = {
        "model_name": "gemma-3-4b", "dtype": "bfloat16", "seq_len": 256,
        "config": json.loads((CONFIGS / "gemma-3-4b.json").read_text()),
    }
    for path in ("/api/v1/jobs/plan", "/api/v1/jobs"):
        r = await client.post(path, json={**gemma, "mode": "generate", "prompts": ["hi"]})
        assert r.status_code == 422, r.text
        assert "sliding-window" in r.text
    assert (await client.get("/api/v1/jobs")).json()["jobs"] == []
    # Training runs whole sequences under a mask: the same model is fine there.
    r = await client.post("/api/v1/jobs/plan", json={**gemma, "mode": "lora"})
    assert r.status_code == 200, r.text
