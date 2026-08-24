"""Integration tests for the orchestrator surface.

Uses a real HuggingFace config from `tests/fixtures/configs/`, so a job is
planned from the same bytes a real submission would carry. No weights are
downloaded and no GPU is needed: a few kilobytes of JSON is enough to decide
whether a job can run at all, which is the point of the profiler.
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
    # httpx.ASGITransport does not run the lifespan, which is what the rest of
    # the integration suite relies on: startup builds a hivemind DHT and the
    # test image never installs the gpu extra.
    from daemon.api.server import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def config(slug: str) -> dict:
    return json.loads((CONFIGS / f"{slug}.json").read_text())


async def enrol(client, node_id: str, tier: int, vram: float = 8.0):
    return await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": tier, "vram_free_gb": vram,
        "vram_total_gb": vram, "tflops": 12.7, "gpu_name": "RTX 3060",
    })


async def mesh(client, ids, mb_s: float = 25.0):
    for a in ids:
        for b in ids:
            if a != b:
                await client.post("/api/v1/workers/link", json={"src": a, "dst": b, "mb_s": mb_s})


# ───────────────────────── workers ─────────────────────────


async def test_a_worker_registers_and_then_appears(client):
    assert (await enrol(client, "lab0", 1)).status_code == 200
    body = (await client.get("/api/v1/workers")).json()
    assert body["count"] == 1
    assert body["dispatchable"] == 1
    assert body["workers"][0]["health"] == "healthy"


async def test_heartbeating_before_registering_says_to_register(client):
    """404 would suggest the endpoint is wrong. The fix is to register."""
    r = await client.post("/api/v1/workers/heartbeat", json={"node_id": "ghost"})
    assert r.status_code == 409
    assert "must register" in r.json()["detail"]


async def test_a_heartbeat_can_update_free_vram(client):
    await enrol(client, "lab0", 1, vram=8.0)
    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0", "vram_free_gb": 1.5})
    assert (await client.get("/api/v1/workers")).json()["workers"][0]["vram_free_gb"] == 1.5


async def test_yielding_is_reported_as_yielded_not_as_a_failure(client):
    await enrol(client, "lap0", 2)
    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lap0", "yielded": True})
    body = (await client.get("/api/v1/workers")).json()
    assert body["workers"][0]["health"] == "yielded"
    assert body["dispatchable"] == 0


async def test_an_invalid_tier_is_refused(client):
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "x", "tier": 7, "vram_free_gb": 8.0,
    })
    assert r.status_code == 422


async def test_a_worker_can_be_dropped(client):
    await enrol(client, "lab0", 1)
    assert (await client.delete("/api/v1/workers/lab0")).status_code == 200
    assert (await client.get("/api/v1/workers")).json()["count"] == 0


async def test_unmeasured_links_are_counted(client):
    await enrol(client, "lab0", 1)
    await enrol(client, "lab1", 1)
    assert (await client.get("/api/v1/workers")).json()["unmeasured_links"] == 2
    await client.post("/api/v1/workers/link", json={"src": "lab0", "dst": "lab1", "mb_s": 26.6})
    assert (await client.get("/api/v1/workers")).json()["unmeasured_links"] == 1


async def test_a_non_positive_link_measurement_is_refused(client):
    r = await client.post("/api/v1/workers/link", json={"src": "a", "dst": "b", "mb_s": 0})
    assert r.status_code == 422


# ───────────────────────── jobs ─────────────────────────


async def test_a_job_is_planned_across_the_lab_machines(client):
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1, vram=8.0)
    await mesh(client, ids)

    r = await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"), "dtype": "bfloat16",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["state"] == "planned"
    assert body["layers"] == 30
    plan = body["plan"]
    covered = []
    for stage in plan["assignments"][0]["stages"]:
        covered.extend(range(*stage["layers"]))
    assert covered == list(range(30)), "every layer assigned exactly once"
    assert plan["slowest_boundary_seconds"] is not None


async def test_a_job_with_no_lab_machine_online_is_refused(client):
    """D16: volunteers cannot anchor a job."""
    for i in range(4):
        await enrol(client, f"lap{i}", 2, vram=8.0)
    await mesh(client, [f"lap{i}" for i in range(4)])

    r = await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
    })
    assert r.status_code == 409
    assert "Tier 1" in r.json()["detail"]["job"]["reason"]


async def test_a_model_too_large_for_the_pool_is_refused_with_a_reason(client):
    for i in range(2):
        await enrol(client, f"lab{i}", 1, vram=6.0)
    await mesh(client, ["lab0", "lab1"])
    r = await client.post("/api/v1/jobs", json={
        "model_name": "Mixtral-8x7B", "config": config("mixtral-8x7b"), "dtype": "nf4",
    })
    assert r.status_code == 409
    assert r.json()["detail"]["job"]["state"] == "rejected"


async def test_an_unsupported_architecture_is_refused_not_guessed(client):
    """A wrong profile produces a wrong split, which produces wrong gradients."""
    await enrol(client, "lab0", 1)
    r = await client.post("/api/v1/jobs", json={
        "model_name": "mystery",
        "config": {"model_type": "some_unet_thing", "num_hidden_layers": 4,
                   "hidden_size": 64, "num_attention_heads": 4,
                   "vocab_size": 10, "intermediate_size": 64},
    })
    assert r.status_code == 422
    assert "not a known uniform-block" in r.json()["detail"]


async def test_a_plan_over_unmeasured_links_reports_no_boundary_time(client):
    """None, not a number. A figure would imply the cost is known."""
    for i in range(4):
        await enrol(client, f"lab{i}", 1, vram=8.0)
    r = await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"), "dtype": "bfloat16",
    })
    body = r.json()
    assert body["plan"]["slowest_boundary_seconds"] is None
    assert any("never been measured" in w for w in body["warnings"])


async def test_a_submitted_job_can_be_fetched_and_listed(client):
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    job_id = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"), "dtype": "bfloat16",
    })).json()["job_id"]

    assert (await client.get(f"/api/v1/jobs/{job_id}")).json()["job_id"] == job_id
    assert (await client.get("/api/v1/jobs")).json()["count"] == 1
    assert (await client.get("/api/v1/jobs/nope")).status_code == 404


async def test_the_submitter_keeps_the_first_layers_when_asked(client):
    """D12: raw-adjacent activations stay on the machine that owns the data."""
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await enrol(client, n, 1)
    await mesh(client, ids)
    body = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"),
        "dtype": "bfloat16", "submitter_id": "lab2", "pinned_first_k": 4,
    })).json()
    first = body["plan"]["assignments"][0]["stages"][0]
    assert first["node_id"] == "lab2"
    assert first["layers"] == [0, 4]


# ───────────────────── assignments (what a worker polls) ─────────────────────


async def lab_pool(client, n: int = 4):
    """Four lab machines with addresses, fully linked. Four is the floor: D16
    admits against Tier 1 alone and D6 wants 4-6 stages."""
    ids = [f"lab{i}" for i in range(n)]
    for i, node in enumerate(ids):
        await client.post("/api/v1/workers/register", json={
            "node_id": node, "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
            "tflops": 12.7, "host": f"192.168.10.{10 + i}", "port": 47600,
            "compute_capability": "sm_86",
        })
    await mesh(client, ids)
    return ids


async def test_asking_for_work_before_registering_says_to_register(client):
    r = await client.get("/api/v1/workers/ghost/assignment")
    assert r.status_code == 409
    assert "must register" in r.json()["detail"]


async def test_a_registered_worker_with_no_job_is_simply_unassigned(client):
    """Not an error. Idle is the normal state of a volunteer machine."""
    await lab_pool(client)
    body = (await client.get("/api/v1/workers/lab0/assignment")).json()
    assert body["assigned"] is False


async def test_after_planning_each_worker_can_fetch_its_own_stage(client):
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"), "dtype": "bfloat16",
    })
    covered: list[int] = []
    for node in ids:
        a = (await client.get(f"/api/v1/workers/{node}/assignment")).json()
        assert a["assigned"] is True
        covered.extend(range(a["layer_start"], a["layer_end"]))
    assert sorted(covered) == list(range(30)), "the stages must tile the model"


async def test_each_link_has_one_listener_and_one_dialler(client):
    """Two listeners and nobody connects; none and both block on a read."""
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"), "dtype": "bfloat16",
    })
    stages = sorted(
        [(await client.get(f"/api/v1/workers/{n}/assignment")).json() for n in ids],
        key=lambda a: a["stage_index"],
    )
    assert stages[0]["upstream"] is None
    assert stages[-1]["downstream"] is None
    for j in range(len(stages) - 1):
        down, up = stages[j]["downstream"], stages[j + 1]["upstream"]
        assert down is not None and up is not None
        ends = [down, up]
        listeners = [e for e in ends if e["listen_port"] is not None]
        diallers = [e for e in ends if e["dial"] is not None]
        assert len(listeners) == 1 and len(diallers) == 1
        assert diallers[0]["dial"].endswith(f":{listeners[0]['listen_port']}")


async def test_a_dialler_is_given_the_registered_address(client):
    """Reported by the worker, not read off the HTTP connection: behind NAT
    those differ and the wrong one is unreachable."""
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"), "dtype": "bfloat16",
    })
    stages = [(await client.get(f"/api/v1/workers/{n}/assignment")).json() for n in ids]
    dials = [
        e["dial"] for a in stages for e in (a["upstream"], a["downstream"])
        if e is not None and e["dial"] is not None
    ]
    assert dials, "a multi-stage plan must have someone dialling"
    assert all(d.startswith("192.168.10.") for d in dials)


async def test_a_node_with_two_links_is_given_two_distinct_ports(client):
    """Otherwise its second bind fails with the port already in use."""
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"), "dtype": "bfloat16",
    })
    for n in ids:
        a = (await client.get(f"/api/v1/workers/{n}/assignment")).json()
        ports = [
            e["listen_port"] for e in (a["upstream"], a["downstream"])
            if e is not None and e["listen_port"] is not None
        ]
        assert len(ports) == len(set(ports))


async def test_the_dtype_a_job_was_planned_at_is_handed_to_the_worker(client):
    """Otherwise a stage loads a precision the planner never sized for."""
    ids = await lab_pool(client)
    await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": config("smollm2-135m"), "dtype": "bfloat16",
    })
    for n in ids:
        a = (await client.get(f"/api/v1/workers/{n}/assignment")).json()
        assert a["dtype"] == "bfloat16"
