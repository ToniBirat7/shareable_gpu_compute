"""Integration tests for post-training evaluation API routes (D14, D21, docs/design/EVALS.md)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from daemon.api import auth

SECRET = "test-secret"
OPERATOR = "test-operator"
CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch, tmp_path):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    db_path = str(tmp_path / "test-dscp.db")
    monkeypatch.setenv("DSCP_DB_PATH", db_path)

    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state(db_path=db_path)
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


def load_config(slug: str = "smollm2-135m") -> dict:
    return json.loads((CONFIGS / f"{slug}.json").read_text())


async def submit_test_job(client, job_id: str = "job-eval-test") -> str:
    r = await client.post(
        "/api/v1/jobs",
        json={
            "model_name": "SmolLM2-135M",
            "config": load_config("smollm2-135m"),
            "dtype": "bfloat16",
            "seq_len": 256,
            "steps": 10,
        },
        headers={"authorization": f"Bearer {OPERATOR}"},
    )
    assert r.status_code == 200
    return r.json()["job_id"]


async def register_worker(client, node_id: str = "node-1") -> str:
    r = await client.post(
        "/api/v1/workers/register",
        json={"node_id": node_id, "tier": 1, "vram_free_gb": 16.0},
        headers={"authorization": f"Bearer {SECRET}"},
    )
    assert r.status_code == 200
    return r.json()["token"]


async def test_submit_and_get_job_eval(client):
    token = await register_worker(client, "node-1")
    job_id = await submit_test_job(client)

    payload = {
        "node_id": "node-1",
        "eval_loss": 2.145,
        "perplexity": 8.542,
        "benchmarks": {
            "micro_eval": {
                "accuracy": 0.52,
                "correct": 78,
                "total": 150,
            }
        },
        "eval_duration_s": 4.5,
    }

    # 1. Unauthenticated POST rejected with 401
    r_unauth = await client.post(f"/api/v1/jobs/{job_id}/eval", json=payload)
    assert r_unauth.status_code == 401

    # 2. Authenticated POST with worker token succeeds
    r_post = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json=payload,
        headers={"authorization": f"Bearer {token}"},
    )
    assert r_post.status_code == 200
    data = r_post.json()
    assert data["job_id"] == job_id
    assert data["eval_loss"] == 2.145
    assert data["perplexity"] == 8.542
    assert data["accuracy"] == 0.52
    assert data["benchmarks"]["micro_eval"]["correct"] == 78
    assert data["problem"] == {}

    # 3. GET /jobs/{job_id}/eval is unauthenticated (ANYONE)
    r_get = await client.get(f"/api/v1/jobs/{job_id}/eval")
    assert r_get.status_code == 200
    get_data = r_get.json()
    assert get_data["job_id"] == job_id
    assert get_data["eval_loss"] == 2.145
    assert get_data["perplexity"] == 8.542
    assert get_data["accuracy"] == 0.52


async def test_eval_degraded_problem_code(client):
    token = await register_worker(client, "node-1")
    job_id = await submit_test_job(client)

    # Accuracy 0.15 is below 0.20 threshold
    payload = {
        "node_id": "node-1",
        "eval_loss": 3.5,
        "perplexity": 33.1,
        "benchmarks": {
            "micro_eval": {
                "accuracy": 0.15,
                "correct": 22,
                "total": 150,
            }
        },
    }

    r_post = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json=payload,
        headers={"authorization": f"Bearer {token}"},
    )
    assert r_post.status_code == 200
    data = r_post.json()
    assert data["problem"].get("code") == "eval-degraded"


async def test_eval_diverged_problem_code(client):
    token = await register_worker(client, "node-1")
    job_id = await submit_test_job(client)

    # Catastrophic divergence: loss > 50.0 or perplexity > 10000.0
    payload = {
        "node_id": "node-1",
        "eval_loss": 95.5,
        "perplexity": 50000.0,
        "benchmarks": {},
    }

    r_post = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json=payload,
        headers={"authorization": f"Bearer {token}"},
    )
    assert r_post.status_code == 200
    data = r_post.json()
    assert data["problem"].get("code") == "eval-diverged"


async def test_eval_nonexistent_job_returns_404(client):
    token = await register_worker(client, "node-1")

    r_get = await client.get("/api/v1/jobs/nonexistent-job-id/eval")
    assert r_get.status_code == 404

    r_post = await client.post(
        "/api/v1/jobs/nonexistent-job-id/eval",
        json={"node_id": "node-1"},
        headers={"authorization": f"Bearer {token}"},
    )
    assert r_post.status_code == 404
