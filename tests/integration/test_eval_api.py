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
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    token_1 = await register_worker(client, "node-1")
    job_id = await submit_test_job(client)
    token_outsider = await register_worker(client, "node-outsider")

    job = _jobs.get(job_id)
    assert job is not None
    job.progress.track("node-1", group_id=0, stage_index=0)

    payload = {
        "node_id": "node-1",
        "eval_loss": 2.145,
        "perplexity": 8.542,
        "micro_eval": {
            "correct": 52,
            "total": 100,
            "by_benchmark": {
                "arc_easy": {"correct": 26, "total": 50},
                "hellaswag": {"correct": 26, "total": 50},
            },
        },
        "eval_duration_s": 4.5,
    }

    # 1. Unauthenticated POST rejected with 401
    r_unauth = await client.post(f"/api/v1/jobs/{job_id}/eval", json=payload)
    assert r_unauth.status_code == 401

    # 2. Member worker (node-1) on job that is not DONE rejected with 409 Conflict
    assert job.state is not JobState.DONE
    r_not_done = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json=payload,
        headers={"authorization": f"Bearer {token_1}"},
    )
    assert r_not_done.status_code == 409

    # 3. Non-member worker (node-outsider) rejected with 403 Forbidden even when job is DONE
    job.state = JobState.DONE
    payload_outsider = dict(payload, node_id="node-outsider")
    r_non_member = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json=payload_outsider,
        headers={"authorization": f"Bearer {token_outsider}"},
    )
    assert r_non_member.status_code == 403

    # 4. Member worker on DONE job succeeds with 200 OK
    job.state = JobState.DONE
    job.evaluator = "node-1"  # as `_init_job_eval` designates one
    r_post = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json=payload,
        headers={"authorization": f"Bearer {token_1}"},
    )
    assert r_post.status_code == 200
    data = r_post.json()
    assert data["job_id"] == job_id
    assert data["eval_loss"] == 2.145
    assert data["perplexity"] == 8.542
    assert data["accuracy"] == 0.52
    assert data["benchmarks"]["micro_eval"]["correct"] == 52
    assert data["problem"] == {}

    # 5. GET /jobs/{job_id}/eval is unauthenticated (ANYONE)
    r_get = await client.get(f"/api/v1/jobs/{job_id}/eval")
    assert r_get.status_code == 200
    get_data = r_get.json()
    assert get_data["job_id"] == job_id
    assert get_data["eval_loss"] == 2.145
    assert get_data["perplexity"] == 8.542
    assert get_data["accuracy"] == 0.52


async def test_eval_degraded_problem_code(client):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    token = await register_worker(client, "node-1")
    job_id = await submit_test_job(client)

    job = _jobs.get(job_id)
    assert job is not None
    job.progress.track("node-1", group_id=0, stage_index=0)
    job.state = JobState.DONE
    job.evaluator = "node-1"  # as `_init_job_eval` designates one

    # Accuracy 0.10 is below chance minus 2 standard errors (threshold ~= 0.163 on 100 items)
    payload = {
        "node_id": "node-1",
        "eval_loss": 3.5,
        "perplexity": 33.1,
        "micro_eval": {
            "correct": 10,
            "total": 100,
            "by_benchmark": {
                "arc_easy": {"correct": 5, "total": 50},
                "hellaswag": {"correct": 5, "total": 50},
            },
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
    assert data["problem"].get("kind") == "one-action"


async def test_eval_diverged_problem_code(client):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    token = await register_worker(client, "node-1")
    job_id = await submit_test_job(client)

    job = _jobs.get(job_id)
    assert job is not None
    job.progress.track("node-1", group_id=0, stage_index=0)
    job.state = JobState.DONE
    job.evaluator = "node-1"  # as `_init_job_eval` designates one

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
    assert data["problem"].get("kind") == "one-action"


async def test_eval_payload_bounds_rejected(client):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    token = await register_worker(client, "node-1")
    job_id = await submit_test_job(client)

    job = _jobs.get(job_id)
    assert job is not None
    job.progress.track("node-1", group_id=0, stage_index=0)
    job.state = JobState.DONE
    job.evaluator = "node-1"  # as `_init_job_eval` designates one

    # 1. Negative count rejected with 422
    r1 = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json={"node_id": "node-1", "micro_eval": {"correct": -5, "total": 100}},
        headers={"authorization": f"Bearer {token}"},
    )
    assert r1.status_code == 422

    # 2. correct > total rejected with 422
    r2 = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json={"node_id": "node-1", "micro_eval": {"correct": 105, "total": 100}},
        headers={"authorization": f"Bearer {token}"},
    )
    assert r2.status_code == 422

    # 3. by_benchmark correct > total rejected with 422
    r3 = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json={
            "node_id": "node-1",
            "micro_eval": {
                "correct": 10,
                "total": 50,
                "by_benchmark": {"arc_easy": {"correct": 60, "total": 50}},
            },
        },
        headers={"authorization": f"Bearer {token}"},
    )
    assert r3.status_code == 422

    # 4. Unknown benchmark name rejected with 422
    r4 = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json={
            "node_id": "node-1",
            "micro_eval": {
                "correct": 10,
                "total": 50,
                "by_benchmark": {"unknown_benchmark": {"correct": 5, "total": 50}},
            },
        },
        headers={"authorization": f"Bearer {token}"},
    )
    assert r4.status_code == 422


async def test_eval_diverged_flag_and_large_loss(client):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    token = await register_worker(client, "node-1")
    job_id = await submit_test_job(client)

    job = _jobs.get(job_id)
    assert job is not None
    job.progress.track("node-1", group_id=0, stage_index=0)
    job.state = JobState.DONE
    job.evaluator = "node-1"  # as `_init_job_eval` designates one

    # Worker reports diverged: true with null losses
    r_div = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json={
            "node_id": "node-1",
            "diverged": True,
            "eval_loss": None,
            "perplexity": None,
        },
        headers={"authorization": f"Bearer {token}"},
    )
    assert r_div.status_code == 200
    data = r_div.json()
    assert data["problem"]["code"] == "eval-diverged"
    assert data["eval_loss"] is None

    # Subsequent GET /jobs/{id} and /jobs listings remain 200 OK (not 500 from non-finite JSON)
    r_job = await client.get(
        f"/api/v1/jobs/{job_id}",
        headers={"authorization": f"Bearer {OPERATOR}"},
    )
    assert r_job.status_code == 200
    assert r_job.json()["problem"]["code"] == "eval-diverged"

    r_jobs_list = await client.get(
        "/api/v1/jobs",
        headers={"authorization": f"Bearer {OPERATOR}"},
    )
    assert r_jobs_list.status_code == 200

    # Non-finite numbers (Infinity) are rejected with 422 Unprocessable Entity
    # (Pydantic allow_inf_nan=False prevents 500s on subsequent JSON serialization)
    r_inf_loss = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        content=json.dumps({"node_id": "node-1", "eval_loss": float("inf")}),
        headers={"authorization": f"Bearer {token}", "content-type": "application/json"},
    )
    assert r_inf_loss.status_code == 422

    r_inf_ppl = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        content=json.dumps({"node_id": "node-1", "perplexity": float("inf")}),
        headers={"authorization": f"Bearer {token}", "content-type": "application/json"},
    )
    assert r_inf_ppl.status_code == 422

    # Worker reports large loss (e.g. 20000.0 or 1e6) without 422 validation failure.
    # A result clears the evaluator, so a second run is designated again.
    job.evaluator = "node-1"
    r_large = await client.post(
        f"/api/v1/jobs/{job_id}/eval",
        json={
            "node_id": "node-1",
            "diverged": False,
            "eval_loss": 1000000.0,
            "perplexity": 500000.0,
        },
        headers={"authorization": f"Bearer {token}"},
    )
    assert r_large.status_code == 200
    data_large = r_large.json()
    assert data_large["problem"]["code"] == "eval-diverged"
    assert data_large["eval_loss"] == 1000000.0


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


async def test_job_eval_unavailable_field(client):
    from daemon.api.orchestrator import _jobs

    await register_worker(client, "node-1")
    job_id = await submit_test_job(client)
    job = _jobs.get(job_id)
    assert job is not None
    assert job.eval_unavailable is None

    # Check GET /api/v1/jobs/{id} returns null eval_unavailable
    r = await client.get(
        f"/api/v1/jobs/{job_id}",
        headers={"authorization": f"Bearer {OPERATOR}"},
    )
    assert r.status_code == 200
    assert r.json()["eval_unavailable"] is None

    # Update eval_unavailable
    job.eval_unavailable = "full-weight evaluation is not built yet"
    _jobs._persist(job)

    r2 = await client.get(
        f"/api/v1/jobs/{job_id}",
        headers={"authorization": f"Bearer {OPERATOR}"},
    )
    assert r2.status_code == 200
    assert r2.json()["eval_unavailable"] == "full-weight evaluation is fail" or r2.json()["eval_unavailable"] == "full-weight evaluation is not built yet"


async def test_eval_assignment_and_adapter_route(client, tmp_path):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    token_1 = await register_worker(client, "node-1")
    token_2 = await register_worker(client, "node-2")
    job_id = await submit_test_job(client)
    job = _jobs.get(job_id)
    assert job is not None

    # Track stage progress
    job.progress.track("node-1", group_id=0, stage_index=0)
    job.progress.track("node-2", group_id=0, stage_index=1)

    # 1. Before job is DONE: GET /jobs/{id}/eval/adapter returns 409
    r_not_done = await client.get(
        f"/api/v1/jobs/{job_id}/eval/adapter?node_id=node-1",
        headers={"authorization": f"Bearer {token_1}"},
    )
    assert r_not_done.status_code == 409

    # 2. Mark stages done and complete job
    job.progress.stages["node-1"].state = "done"
    job.progress.stages["node-2"].state = "done"
    _jobs._complete(job)
    assert job.state is JobState.DONE
    assert job.evaluator in ("node-1", "node-2")

    evaluator = job.evaluator
    assert _jobs.store is not None
    _jobs.store.put_adapter(
        job_id,
        evaluator,
        b"dummy_shard",
        tensors=4,
        rank=8,
        alpha=16,
        targets="q_proj,k_proj,v_proj,o_proj",
        at=100.0,
    )
    other = "node-2" if evaluator == "node-1" else "node-1"
    token_eval = token_1 if evaluator == "node-1" else token_2
    token_other = token_2 if evaluator == "node-1" else token_1

    # Evaluator is counted in busy_nodes() and evaluators()
    assert evaluator in _jobs.busy_nodes()
    assert evaluator in _jobs.evaluators()

    # 3. GET /workers/{evaluator}/assignment returns kind: "eval" with all LoRA parameters
    r_assign_eval = await client.get(
        f"/api/v1/workers/{evaluator}/assignment",
        headers={"authorization": f"Bearer {token_eval}"},
    )
    assert r_assign_eval.status_code == 200
    data_eval = r_assign_eval.json()
    assert data_eval["assigned"] is True
    assert data_eval["kind"] == "eval"
    assert data_eval["job_id"] == job_id
    assert data_eval["adapter_url"] == f"/api/v1/jobs/{job_id}/eval/adapter"
    assert data_eval["dtype"] == "bfloat16"
    assert data_eval["lora_rank"] == 8
    assert data_eval["lora_alpha"] == 16
    assert data_eval["lora_mode"] == "all-linear"
    assert data_eval["batch"] == 2
    assert data_eval["seq"] == 256
    assert data_eval["eval_batches"] == 4

    # Other worker does not get eval assignment
    r_assign_other = await client.get(
        f"/api/v1/workers/{other}/assignment",
        headers={"authorization": f"Bearer {token_other}"},
    )
    assert r_assign_other.status_code == 200
    assert r_assign_other.json().get("kind") != "eval"

    # 4. Other worker calling GET /jobs/{id}/eval/adapter is rejected with 403 Forbidden
    r_forbidden = await client.get(
        f"/api/v1/jobs/{job_id}/eval/adapter?node_id={other}",
        headers={"authorization": f"Bearer {token_other}"},
    )
    assert r_forbidden.status_code == 403

    # Worker with token for other node trying to pass node_id=evaluator is rejected with 403
    r_mismatch = await client.get(
        f"/api/v1/jobs/{job_id}/eval/adapter?node_id={evaluator}",
        headers={"authorization": f"Bearer {token_other}"},
    )
    assert r_mismatch.status_code == 403

    # 5. Create a dummy shard so _stream_adapter succeeds
    shard_file = tmp_path / "dummy_shard.safetensors"
    shard_file.write_bytes(b"dummy safetensors adapter content")
    job.shards = {evaluator: str(shard_file)}

    from unittest.mock import patch

    with patch("daemon.api.orchestrator.merge_artefact_to") as mock_merge:
        def fake_merge(jobs, j, dest):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"merged adapter bytes")
            return []
        mock_merge.side_effect = fake_merge

        # Auth ON: designated evaluator succeeds with 200 OK
        r_adapter = await client.get(
            f"/api/v1/jobs/{job_id}/eval/adapter?node_id={evaluator}",
            headers={"authorization": f"Bearer {token_eval}"},
        )
        assert r_adapter.status_code == 200
        assert r_adapter.content == b"merged adapter bytes"
        assert "x-dscp-sha256" in r_adapter.headers

        # Auth OFF: designated evaluator succeeds with 200 OK, other rejected with 403
        auth.configure("", "")
        r_off_eval = await client.get(
            f"/api/v1/jobs/{job_id}/eval/adapter?node_id={evaluator}"
        )
        assert r_off_eval.status_code == 200
        assert r_off_eval.content == b"merged adapter bytes"
        assert "x-dscp-sha256" in r_off_eval.headers

        r_off_other = await client.get(
            f"/api/v1/jobs/{job_id}/eval/adapter?node_id={other}"
        )
        assert r_off_other.status_code == 403

        r_off_empty = await client.get(
            f"/api/v1/jobs/{job_id}/eval/adapter"
        )
        assert r_off_empty.status_code == 403

        auth.configure(SECRET, OPERATOR)


async def test_eval_candidate_handover_and_unavailable(client):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    token_1 = await register_worker(client, "node-1")
    token_2 = await register_worker(client, "node-2")
    job_id = await submit_test_job(client)
    job = _jobs.get(job_id)
    assert job is not None

    job.progress.track("node-1", group_id=0, stage_index=0)
    job.progress.track("node-2", group_id=0, stage_index=1)
    job.progress.stages["node-1"].state = "done"
    job.progress.stages["node-2"].state = "done"
    _jobs._complete(job)
    assert job.state is JobState.DONE

    cand_1 = job.evaluator
    cand_2 = [c for c in job.eval_candidates if c != cand_1][0]
    token_cand_1 = token_1 if cand_1 == "node-1" else token_2
    token_cand_2 = token_2 if cand_1 == "node-1" else token_1

    # Candidate 1 departs registry
    r_detach_1 = await client.post(
        f"/api/v1/workers/{cand_1}/detach",
        json={"node_id": cand_1, "reason": "shutdown"},
        headers={"authorization": f"Bearer {token_cand_1}"},
    )
    assert r_detach_1.status_code == 200

    # Coordinator advances to candidate 2
    eval_job = _jobs.eval_assignment_for(cand_2)
    assert eval_job is not None
    assert job.evaluator == cand_2

    # Candidate 2 departs registry
    r_detach_2 = await client.post(
        f"/api/v1/workers/{cand_2}/detach",
        json={"node_id": cand_2, "reason": "shutdown"},
        headers={"authorization": f"Bearer {token_cand_2}"},
    )
    assert r_detach_2.status_code == 200

    # Both failed: eval_unavailable is set
    eval_job_none = _jobs.eval_assignment_for(cand_2)
    assert eval_job_none is None
    assert job.evaluator is None
    assert job.eval_unavailable == "no machine could finish the evaluation"


async def test_full_weight_job_marks_eval_unavailable(client):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    await register_worker(client, "node-1")
    job_id = await submit_test_job(client)
    job = _jobs.get(job_id)
    assert job is not None

    # Full-weight pretrain job
    job.mode = "pretrain"
    job.progress.track("node-1", group_id=0, stage_index=0)
    job.progress.stages["node-1"].state = "done"
    _jobs._complete(job)

    assert job.state is JobState.DONE
    assert job.evaluator is None
    assert job.eval_unavailable == "full-weight evaluation is not built yet"


async def test_post_training_eval_is_unmetered(client):
    import time

    from daemon.accounting.credits import meter
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    await register_worker(client, "node-1")
    job_id = await submit_test_job(client)
    job = _jobs.get(job_id)
    assert job is not None

    job.progress.track("node-1", group_id=0, stage_index=0)
    job.progress.stages["node-1"].state = "done"
    job.state = JobState.DONE
    job.evaluator = "node-1"  # as `_init_job_eval` designates one

    # Meter before evaluation
    entries_before = meter(job, at=time.time())

    # Record evaluation
    _jobs.record_eval(
        job_id,
        "node-1",
        eval_loss=2.0,
        perplexity=7.39,
        micro_eval=None,
    )

    # Meter after evaluation
    entries_after = meter(job, at=time.time())

    # D14: Post-training evaluation is unmetered (0 extra credit entries)
    assert len(entries_before) == len(entries_after)
    for b, a in zip(entries_before, entries_after, strict=True):
        assert b.credits == a.credits
        assert b.node_id == a.node_id


async def test_an_evaluation_result_is_published(client, monkeypatch):
    """A job's evaluation reached a page only on its 30 s poll (U4)."""
    from daemon.api import orchestrator
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    seen: list[str] = []

    class Hub:
        def publish(self, kind: str, data: dict) -> None:
            if kind == "job_state":
                seen.append(data["job_id"])

    token = await register_worker(client, "node-1")
    job_id = await submit_test_job(client)
    job = _jobs.get(job_id)
    assert job is not None
    job.progress.track("node-1", group_id=0, stage_index=0)
    job.state = JobState.DONE
    job.evaluator = "node-1"  # as `_init_job_eval` designates one
    monkeypatch.setattr(orchestrator.events, "hub", lambda: Hub())
    r = await client.post(f"/api/v1/jobs/{job_id}/eval", json={
        "node_id": "node-1", "eval_loss": 2.0, "perplexity": 7.4},
        headers={"authorization": f"Bearer {token}"})
    assert r.status_code == 200, r.text
    assert seen == [job_id]


async def test_eval_failed_endpoint(client):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    token_1 = await register_worker(client, "node-1")
    token_2 = await register_worker(client, "node-2")
    token_3 = await register_worker(client, "node-3")
    job_id = await submit_test_job(client)
    job = _jobs.get(job_id)
    assert job is not None

    job.progress.track("node-1", group_id=0, stage_index=0)
    job.progress.track("node-2", group_id=0, stage_index=1)
    job.progress.stages["node-1"].state = "done"
    job.progress.stages["node-2"].state = "done"
    _jobs._complete(job)
    assert job.state is JobState.DONE

    cand_1 = job.evaluator
    cand_2 = [c for c in job.eval_candidates if c != cand_1][0]
    token_cand_1 = token_1 if cand_1 == "node-1" else token_2
    token_cand_2 = token_2 if cand_1 == "node-1" else token_1

    # 1. Unauthenticated call gets 401
    r_unauth = await client.post(
        f"/api/v1/jobs/{job_id}/eval/failed",
        json={"node_id": cand_1, "reason": "model failed to load"},
    )
    assert r_unauth.status_code == 401

    # 2. Worker node-3 (outsider) attempting to report failure gets 403
    r_outsider = await client.post(
        f"/api/v1/jobs/{job_id}/eval/failed",
        json={"node_id": cand_1, "reason": "model failed to load"},
        headers={"authorization": f"Bearer {token_3}"},
    )
    assert r_outsider.status_code == 403

    # 3. Candidate 1 reports failure
    r_fail_1 = await client.post(
        f"/api/v1/jobs/{job_id}/eval/failed",
        json={"node_id": cand_1, "reason": "model failed to load"},
        headers={"authorization": f"Bearer {token_cand_1}"},
    )
    assert r_fail_1.status_code == 200
    assert r_fail_1.json()["evaluator"] == cand_2

    # 4. Candidate 2 reports failure - no candidates left
    r_fail_2 = await client.post(
        f"/api/v1/jobs/{job_id}/eval/failed",
        json={"node_id": cand_2, "reason": "CUDA out of memory"},
        headers={"authorization": f"Bearer {token_cand_2}"},
    )
    assert r_fail_2.status_code == 200
    data_2 = r_fail_2.json()
    assert data_2["evaluator"] is None
    assert data_2["eval_unavailable"] == "no machine could finish the evaluation"


async def test_generate_job_has_no_eval(client):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    await register_worker(client, "node-1")
    job_id = await submit_test_job(client)
    job = _jobs.get(job_id)
    assert job is not None

    job.mode = "generate"
    job.progress.track("node-1", group_id=0, stage_index=0)
    job.progress.stages["node-1"].state = "done"
    _jobs._complete(job)

    assert job.state is JobState.DONE
    assert job.evaluator is None
    assert job.eval_candidates == []
    assert job.eval_unavailable is None


async def test_evaluator_excluded_from_job_planning(client):
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState

    await register_worker(client, "node-1")
    await register_worker(client, "node-2")
    job1_id = await submit_test_job(client)
    job1 = _jobs.get(job1_id)
    assert job1 is not None

    # Complete job1 with node-1 as evaluator
    job1.progress.track("node-1", group_id=0, stage_index=0)
    job1.progress.stages["node-1"].state = "done"
    _jobs._complete(job1)
    assert job1.state is JobState.DONE
    assert job1.evaluator == "node-1"

    assert "node-1" in _jobs.evaluators()

    # Now submit job2
    job2_id = await submit_test_job(client, job_id="job-eval-2")
    job2 = _jobs.get(job2_id)
    assert job2 is not None

    # Planning job2 should exclude node-1 and place on node-2
    planned = _jobs.plan(job2)
    assert planned is not None
    assert planned.state is JobState.PLANNED
    # None of the assigned nodes in planned should be node-1
    for grp in planned.plan.groups:
        for stage in grp.stages:
            assert stage.node_id != "node-1"
            assert stage.node_id == "node-2"





async def test_only_the_designated_evaluator_writes_the_evaluation(client):
    """Any member wrote a finished job's evaluation, and could again after the
    real one; `/eval/failed` was already the evaluator's (input review,
    2026-11-09)."""
    from daemon.api.orchestrator import _jobs
    from daemon.scheduler.jobs import JobState, NotJobMemberError

    await register_worker(client, "node-1")
    job_id = await submit_test_job(client)
    job = _jobs.get(job_id)
    job.progress.track("node-1", group_id=0, stage_index=0)
    job.progress.track("node-2", group_id=0, stage_index=1)
    job.state = JobState.DONE
    job.evaluator = "node-1"
    with pytest.raises(NotJobMemberError, match="designated evaluator"):
        _jobs.record_eval(job_id, "node-2", eval_loss=0.01, perplexity=1.01)
    _jobs.record_eval(job_id, "node-1", eval_loss=2.0, perplexity=7.39)
    assert job.eval_loss == 2.0
    with pytest.raises(NotJobMemberError):
        _jobs.record_eval(job_id, "node-2", eval_loss=0.01, perplexity=1.01)
    assert job.eval_loss == 2.0
