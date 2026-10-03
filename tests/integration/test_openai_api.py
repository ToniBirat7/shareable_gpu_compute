"""The OpenAI-shaped endpoint over a served model (Q2), from the coordinator's side.

The stage's half - a split model answering a piece at a time - is the trainer's
and is proven on a GPU. Here a test plays the first stage's supervisor: it asks
for the next request, and reports tokens the way the reporter does. What is
checked is the meeting in the middle: a client's request reaches a stage, the
stage's words reach that client and nobody else, and the shapes are the ones an
unmodified OpenAI client parses.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"
MODEL = "Qwen3-8B"
ASK = {"model": MODEL, "messages": [{"role": "user", "content": "Say hello."}]}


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
    from daemon.api.server import create_app

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()),
                             base_url="http://test")


async def _serve(c, **over) -> tuple[str, str]:
    """A pool of two, one served model. Returns the job and its first stage's node."""
    for i in range(2):
        await c.post("/api/v1/workers/register", json={
            "node_id": f"lab{i}", "tier": 1, "vram_free_gb": 12.0, "vram_total_gb": 12.0,
            "tflops": 12.7, "gpu_name": "RTX 3060", "host": f"10.0.0.{i + 1}",
        })
    r = await c.post("/api/v1/jobs", json={
        "model_name": MODEL, "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
        "seq_len": 256, "dtype": "bfloat16", "mode": "generate", "serve": True, **over,
    })
    assert r.status_code == 200, r.text
    job = r.json()
    first = job["plan"]["assignments"][0]["stages"][0]["node_id"]
    return job["job_id"], first


async def _stage(c, job_id: str, node: str, said: list[dict]) -> dict:
    """Play a first stage: take one request, say `said` about it, return the request."""
    while True:
        got = (await c.get(f"/api/v1/jobs/{job_id}/requests",
                           params={"node_id": node, "wait": 0.2})).json()
        if got["request"]:
            break
    req = got["request"]
    for e in said:
        r = await c.post(f"/api/v1/jobs/{job_id}/progress", json={
            "node_id": node, "events": [{**e, "request": req["id"]}]})
        assert r.status_code == 200, r.text
    return req


TOKENS = [{"event": "token", "text": "Hel"}, {"event": "token", "text": "lo."},
          {"event": "answered", "finish": "stop", "prompt_tokens": 9, "tokens": 3}]


async def test_a_serving_job_needs_no_prompts_and_takes_none():
    async with _app() as c:
        job_id, _ = await _serve(c)
        a = (await c.get("/api/v1/workers/lab0/assignment")).json()
        assert a["generate"]["serve"] is True and a["generate"]["prompts"] == []
        # How many conversations at once and how long each may grow: every
        # stage sizes its cache from these, so they travel with the job.
        assert (a["generate"]["slots"], a["generate"]["context"]) == (a["batch"], 256)
        r = await c.post("/api/v1/jobs", json={
            "model_name": MODEL, "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
            "mode": "generate", "serve": True, "prompts": ["x"]})
        assert r.status_code == 422
        r = await c.post("/api/v1/jobs", json={
            "model_name": MODEL, "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
            "mode": "lora", "serve": True})
        assert r.status_code == 422


async def test_models_lists_what_is_served_and_stops_when_it_is_cancelled():
    async with _app() as c:
        assert (await c.get("/v1/models")).json() == {"object": "list", "data": []}
        job_id, _ = await _serve(c)
        data = (await c.get("/v1/models")).json()["data"]
        assert [(m["id"], m["object"]) for m in data] == [(MODEL, "model")]
        await c.delete(f"/api/v1/jobs/{job_id}")
        assert (await c.get("/v1/models")).json()["data"] == []


async def test_a_model_nobody_serves_is_refused_in_openais_own_shape():
    async with _app() as c:
        r = await c.post("/v1/chat/completions", json=ASK)
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "model_not_found"


async def test_what_would_be_silently_ignored_is_refused():
    async with _app() as c:
        await _serve(c)
        for extra in ({"n": 2}, {"tools": [{"type": "function"}]}, {"logprobs": True}):
            r = await c.post("/v1/chat/completions", json={**ASK, **extra})
            assert r.status_code == 400, extra
            assert "not supported" in r.json()["error"]["message"]


async def test_an_answer_comes_back_whole_with_its_usage():
    async with _app() as c:
        job_id, first = await _serve(c)
        answer, req = await asyncio.gather(
            c.post("/v1/chat/completions", json={
                **ASK, "max_tokens": 40, "temperature": 0, "stop": "\n", "seed": 7}),
            _stage(c, job_id, first, TOKENS),
        )
        assert answer.status_code == 200, answer.text
        got = answer.json()
        assert got["object"] == "chat.completion" and got["model"] == MODEL
        assert got["choices"][0]["message"] == {"role": "assistant", "content": "Hello."}
        assert got["choices"][0]["finish_reason"] == "stop"
        assert got["usage"] == {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}
        # What the stage was handed: the conversation, the client's settings,
        # and the context the placement was sized for.
        assert req["id"] == got["id"]
        assert req["messages"] == ASK["messages"]
        assert (req["max_tokens"], req["temperature"], req["stop"], req["seed"]) == (
            40, 0, ["\n"], 7)
        assert req["context"] == 256


async def test_a_stream_is_the_chunks_an_openai_client_parses():
    async with _app() as c:
        job_id, first = await _serve(c)
        answer, _ = await asyncio.gather(
            c.post("/v1/chat/completions", json={
                **ASK, "stream": True, "stream_options": {"include_usage": True}}),
            _stage(c, job_id, first, TOKENS),
        )
        assert answer.status_code == 200
        assert answer.headers["content-type"].startswith("text/event-stream")
        lines = [ln[6:] for ln in answer.text.split("\n\n") if ln.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        chunks = [json.loads(ln) for ln in lines[:-1]]
        assert all(ch["object"] == "chat.completion.chunk" for ch in chunks)
        assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
        text = "".join(ch["choices"][0]["delta"].get("content", "")
                       for ch in chunks if ch["choices"])
        assert text == "Hello."
        assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 3


async def test_content_given_as_parts_is_read_as_its_text():
    async with _app() as c:
        job_id, first = await _serve(c)
        parts = {"model": MODEL, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Say "}, {"type": "image_url", "image_url": {}},
            {"type": "text", "text": "hello."}]}]}
        _, req = await asyncio.gather(
            c.post("/v1/chat/completions", json=parts), _stage(c, job_id, first, TOKENS))
        assert req["messages"] == [{"role": "user", "content": "Say hello."}]


async def test_a_refusal_from_the_stage_is_a_status_not_an_empty_answer():
    said = [{"event": "answered", "status": 400, "code": "context_length_exceeded",
             "error": "the prompt is 300 tokens and this placement was sized for 256"}]
    async with _app() as c:
        job_id, first = await _serve(c)
        for stream in (False, True):
            answer, _ = await asyncio.gather(
                c.post("/v1/chat/completions", json={**ASK, "stream": stream}),
                _stage(c, job_id, first, said),
            )
            assert answer.status_code == 400
            assert answer.json()["error"]["code"] == "context_length_exceeded"


async def test_only_the_stage_that_took_a_request_may_answer_it():
    from daemon.api.orchestrator import get_serving

    async with _app() as c:
        job_id, first = await _serve(c)
        other = "lab1" if first == "lab0" else "lab0"
        ask = get_serving().ask(job_id, {"messages": []})
        got = (await c.get(f"/api/v1/jobs/{job_id}/requests",
                           params={"node_id": first, "wait": 0})).json()
        assert got["request"]["id"] == ask.id
        forged = await c.post(f"/api/v1/jobs/{job_id}/progress", json={
            "node_id": other, "events": [{"event": "token", "request": ask.id, "text": "x"}]})
        # Refused or counted out, depending on whether `other` holds a stage;
        # either way the client hears nothing.
        assert forged.status_code in (200, 409)
        assert ask.events.empty()
        await c.post(f"/api/v1/jobs/{job_id}/progress", json={
            "node_id": first, "events": [{"event": "token", "request": ask.id, "text": "y"}]})
        await asyncio.sleep(0)
        assert ask.events.get_nowait()["text"] == "y"


async def test_a_stage_is_told_when_its_client_has_gone():
    from daemon.api.orchestrator import get_serving

    async with _app() as c:
        job_id, first = await _serve(c)
        ask = get_serving().ask(job_id, {"messages": []})
        await c.get(f"/api/v1/jobs/{job_id}/requests", params={"node_id": first, "wait": 0})
        get_serving().drop(ask)
        r = await c.post(f"/api/v1/jobs/{job_id}/progress", json={
            "node_id": first, "events": [{"event": "token", "request": ask.id, "text": "y"}]})
        assert r.json()["dropped"] == [ask.id]


async def test_tokens_are_not_the_jobs_progress():
    from daemon.api.orchestrator import get_queue

    async with _app() as c:
        job_id, first = await _serve(c)
        await asyncio.gather(c.post("/v1/chat/completions", json=ASK),
                             _stage(c, job_id, first, TOKENS))
        job = get_queue().get(job_id)
        assert job.progress.outputs == []


async def test_asking_for_a_request_is_how_an_idle_model_stays_alive():
    from daemon.api.orchestrator import get_queue

    async with _app() as c:
        job_id, first = await _serve(c)
        job = get_queue().get(job_id)
        job.last_report_at = 1.0
        got = (await c.get(f"/api/v1/jobs/{job_id}/requests",
                           params={"node_id": first, "wait": 0})).json()
        assert got["request"] is None
        assert job.last_report_at > 1.0
        r = await c.get(f"/api/v1/jobs/{job_id}/requests",
                        params={"node_id": "stranger", "wait": 0})
        assert r.status_code == 409


async def test_a_cancelled_model_answers_whoever_was_waiting():
    async with _app() as c:
        job_id, first = await _serve(c)
        ask = asyncio.create_task(c.post("/v1/chat/completions", json=ASK))
        await asyncio.sleep(0.05)
        await c.delete(f"/api/v1/jobs/{job_id}")
        r = await asyncio.wait_for(ask, 5)
        assert r.status_code == 500
        assert "stopped being served" in r.json()["error"]["message"]
        got = (await c.get(f"/api/v1/jobs/{job_id}/requests",
                           params={"node_id": first, "wait": 5})).json()
        assert got == {"request": None, "state": "cancelled"}


async def test_a_full_queue_is_a_429_not_a_connection_left_open():
    from daemon.api.orchestrator import get_serving
    from daemon.scheduler.serving import MAX_WAITING

    async with _app() as c:
        job_id, _ = await _serve(c)
        for _ in range(MAX_WAITING):
            get_serving().ask(job_id, {})
        r = await c.post("/v1/chat/completions", json=ASK)
        assert r.status_code == 429
