"""Two jobs in one pool (BACKLOG D25).

Reproduced through the API: two jobs submitted back to back were both planned
on the same machines, because the planner trusted each machine's reported free
memory, which is the whole card until a trainer loads. A machine polls for one
assignment and is handed one of the two, so the other waits out
`start_within_s` and goes to recovery. A machine is in one job at a time: a
second job takes what the first left free, or waits for it.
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


async def machines(client, names: list[str]) -> None:
    for node in names:
        r = await client.post("/api/v1/workers/register", json={
            "node_id": node, "tier": 1, "vram_free_gb": 8.0,
            "vram_total_gb": 8.0, "tflops": 12.7, "gpu_name": "RTX 3060",
        })
        assert r.status_code == 200, r.text


def nodes(job: dict) -> set[str]:
    return {s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]}


def tick() -> None:
    from daemon.api import orchestrator

    orchestrator._after_tick(orchestrator.get_dispatcher().tick())


async def test_a_second_job_waits_for_the_machines_the_first_holds(client):
    await machines(client, [f"lab{i}" for i in range(4)])
    first = (await client.post("/api/v1/jobs", json=BODY)).json()
    assert first["state"] == "planned"

    r = await client.post("/api/v1/jobs", json=BODY)
    assert r.status_code == 200, r.text
    second = r.json()
    assert second["state"] == "admitted", second
    assert "plan" not in second
    assert second["problem"]["code"] == "job-waits-for-machines"
    held = sorted(nodes(first))
    assert all(n in second["reason"] for n in held), second["reason"]

    # Asked again on every tick, and still waiting while the first holds them.
    tick()
    again = (await client.get(f"/api/v1/jobs/{second['job_id']}")).json()
    assert again["state"] == "admitted"

    # The machines come free, and the next tick places it.
    assert (await client.delete(f"/api/v1/jobs/{first['job_id']}")).status_code == 200
    tick()
    placed = (await client.get(f"/api/v1/jobs/{second['job_id']}")).json()
    assert placed["state"] == "planned", placed
    assert placed["problem"] is None
    assert placed["reason"] == "placed once machines it waited for came free"


async def test_a_second_job_takes_the_machines_the_first_left_free(client):
    await machines(client, [f"lab{i}" for i in range(4)])
    first = (await client.post("/api/v1/jobs", json=BODY)).json()
    await machines(client, [f"spare{i}" for i in range(4)])

    second = (await client.post("/api/v1/jobs", json=BODY)).json()
    assert second["state"] == "planned", second
    assert not nodes(first) & nodes(second)


async def test_a_dry_run_says_a_job_would_wait(client):
    await machines(client, [f"lab{i}" for i in range(4)])
    first = (await client.post("/api/v1/jobs", json=BODY)).json()

    told = (await client.post("/api/v1/jobs/plan", json=BODY)).json()
    assert told["fits"] is True and told["waits"] is True
    assert told["problem"]["code"] == "job-waits-for-machines"
    # The plan it gets once they are free, which is the first job's machines.
    assert nodes(told) == nodes(first)

    second = (await client.post("/api/v1/jobs", json=BODY)).json()
    assert second["state"] == "admitted"
    assert second["reason"] == told["reason"]


async def test_a_job_waits_for_a_machine_evaluating_a_finished_one(client):
    """A finished job keeps one of its machines a few minutes to run its
    benchmarks, and the planner left that machine out. The next job that needed
    it was refused outright rather than waiting for it, found by
    `netns_pair.py --scenario pipeline`: two machines, a fine-tune done, and
    the next pre-train rejected because the one machine left could not hold it
    alone."""
    from daemon.api.orchestrator import get_queue
    from daemon.scheduler.jobs import JobState

    # As few machines as the model fits on, so the next job needs every one.
    for n in range(1, 9):
        await machines(client, [f"lab{n - 1}"])
        if (await client.post("/api/v1/jobs/plan", json=BODY)).json()["fits"]:
            break
    first = (await client.post("/api/v1/jobs", json=BODY)).json()
    held = sorted(nodes(first))
    assert len(held) == n, (held, n)
    q = get_queue()
    done = q.get(first["job_id"])
    done.state = JobState.DONE
    done.evaluator = held[0]

    r = await client.post("/api/v1/jobs", json=BODY)
    assert r.status_code == 200, r.text
    second = r.json()
    assert second["state"] == "admitted", second
    assert second["problem"]["code"] == "job-waits-for-machines"
    assert held[0] in second["reason"], second["reason"]

    # While the benchmarks run the evaluator's card is mostly the model's, and
    # it says so. Waiting is still the answer: node-b ran a finished 1.7B's
    # evaluation and the serving job waiting for it was refused on the next
    # tick, "1.30 GB across 1 peers" (node-a with node-b, 2026-11-09).
    r = await client.post("/api/v1/workers/heartbeat",
                          json={"node_id": held[0], "vram_free_gb": 0.5})
    assert r.status_code == 200, r.text
    tick()
    waiting = (await client.get(f"/api/v1/jobs/{second['job_id']}")).json()
    assert waiting["state"] == "admitted", waiting["reason"]
    await client.post("/api/v1/workers/heartbeat", json={"node_id": held[0], "vram_free_gb": 8.0})

    # The benchmarks are in, the machine is free, and the next tick places it.
    done.eval_unavailable = "no benchmarks here"
    tick()
    placed = (await client.get(f"/api/v1/jobs/{second['job_id']}")).json()
    assert placed["state"] == "planned", placed
