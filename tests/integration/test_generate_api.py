"""Inference as a job: submit prompts, plan them onto stages, get the text back.

The trainer's half is `tests/unit/test_generate.py` (split generation equals the
whole model's) and `scripts/ops/netns_pair.py` (the same over a cable, on a
GPU). This is the orchestrator's half: that a generation job is planned like a
frozen model, handed to its stages with its prompts, never scheduled for outer
syncs, and that what the stages report comes back - and survives a restart.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"
PROMPTS = ["The capital of France is", "Two machines and a cable"]


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    yield
    reset_state()


def _app():
    from daemon.coordinator import create_app

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()),
                             base_url="http://test")


async def _pool(c, n: int = 2, vram: float = 12.0):
    for i in range(n):
        await c.post("/api/v1/workers/register", json={
            "node_id": f"lab{i}", "tier": 1, "vram_free_gb": vram, "vram_total_gb": vram,
            "tflops": 12.7, "gpu_name": "RTX 3060", "host": f"10.0.0.{i + 1}",
        })


def _body(**over):
    return {
        "model_name": "Qwen3-8B",
        "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
        "seq_len": 256, "dtype": "bfloat16", "mode": "generate",
        "prompts": PROMPTS, "max_new_tokens": 32, **over,
    }


async def test_a_generation_job_needs_prompts():
    async with _app() as c:
        await _pool(c)
        r = await c.post("/api/v1/jobs", json=_body(prompts=[]))
        assert r.status_code == 422


async def test_prompts_on_a_training_job_are_refused_rather_than_ignored():
    async with _app() as c:
        await _pool(c)
        r = await c.post("/api/v1/jobs", json=_body(mode="lora"))
        assert r.status_code == 422


async def test_each_stage_is_handed_the_prompts_and_no_outer_sync():
    async with _app() as c:
        await _pool(c)
        r = await c.post("/api/v1/jobs", json=_body())
        assert r.status_code == 200, r.text
        got = []
        for n in ("lab0", "lab1"):
            a = (await c.get(f"/api/v1/workers/{n}/assignment")).json()
            if a["assigned"]:
                got.append(a)
        assert got, "nobody was assigned the job"
        for a in got:
            assert a["mode"] == "generate"
            assert a["generate"] == {"prompts": PROMPTS, "max_new_tokens": 32,
                                     "temperature": 0.0}
            assert a["sync_every"] == 0


async def test_the_answers_come_back_in_prompt_order_and_survive_a_restart(tmp_path):
    from daemon.api.orchestrator import get_queue, reset_state

    db = str(tmp_path / "orchestrator.db")
    reset_state(db)
    async with _app() as c:
        await _pool(c)
        job = (await c.post("/api/v1/jobs", json=_body())).json()
        first = next(
            s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]
        )
        events = [
            {"event": "generated", "index": 1, "text": " and a switch", "tokens": 4,
             "ttft_ms": 40.0, "tok_s": 55.0, "prompt": PROMPTS[1]},
            {"event": "generated", "index": 0, "text": " Paris.", "tokens": 3,
             "ttft_ms": 38.0, "tok_s": 60.0, "prompt": PROMPTS[0]},
            # A resend is folded in once.
            {"event": "generated", "index": 0, "text": " Paris.", "tokens": 3},
        ]
        r = await c.post(f"/api/v1/jobs/{job['job_id']}/progress",
                         json={"node_id": first, "events": events})
        assert r.status_code == 200, r.text
        out = (await c.get(f"/api/v1/jobs/{job['job_id']}")).json()["progress"]["outputs"]
        assert [(o["index"], o["text"]) for o in out] == [(0, " Paris."), (1, " and a switch")]
        # A page watching the job leaves the answers out, and asks for them
        # apart only when their count changes (D12b).
        bare = (await c.get(f"/api/v1/jobs/{job['job_id']}?outputs=false")).json()["progress"]
        assert "outputs" not in bare and bare["output_count"] == 2
        apart = (await c.get(f"/api/v1/jobs/{job['job_id']}/outputs")).json()["outputs"]
        assert apart == out

    reset_state(db)
    restored = get_queue().get(job["job_id"])
    assert restored is not None
    assert [o["text"] for o in restored.progress.outputs] == [" Paris.", " and a switch"]
    assert json.loads(restored.generate)["prompts"] == PROMPTS
