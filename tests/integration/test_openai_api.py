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
from typing import Any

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
    from daemon.coordinator import create_app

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


async def test_a_served_model_says_so_on_its_job():
    """`serve` lived only inside the assignment's generate blob, so the job
    page could not tell a served model from a batch of prompts and said "No
    answers yet" for as long as it served (U38)."""
    async with _app() as c:
        job_id, _ = await _serve(c, batch=4)
        job = (await c.get(f"/api/v1/jobs/{job_id}")).json()
        assert job["serve"] == {"slots": 4, "context": 256, "answering": 0, "waiting": 0}
        listed = (await c.get("/api/v1/jobs")).json()["jobs"]
        assert [j["serve"] for j in listed if j["job_id"] == job_id] == [job["serve"]]
        r = await c.post("/api/v1/jobs", json={
            "model_name": MODEL, "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
            "seq_len": 256, "dtype": "bfloat16", "mode": "generate", "prompts": ["x"]})
        assert r.status_code == 200, r.text
        assert r.json()["serve"] is None


async def test_models_lists_what_is_served_and_stops_when_it_is_cancelled():
    async with _app() as c:
        assert (await c.get("/v1/models")).json() == {"object": "list", "data": []}
        job_id, _ = await _serve(c)
        data = (await c.get("/v1/models")).json()["data"]
        assert [(m["id"], m["object"]) for m in data] == [(MODEL, "model")]
        await c.delete(f"/api/v1/jobs/{job_id}")
        assert (await c.get("/v1/models")).json()["data"] == []


async def test_a_listed_model_says_whether_it_can_answer_yet():
    """Every placement was listed, and a request to one still loading its
    weights waited five minutes for a 504 (I17). Each model says where it is:
    `loading` until its first stage asks for a request, which it does only
    once its trainer is loaded and idle; `asleep` when it hibernated."""
    import time

    from daemon.api import orchestrator

    async with _app() as c:
        job_id, first = await _serve(c)
        status = lambda d: [(m["id"], m["status"]) for m in d["data"]]  # noqa: E731
        assert status((await c.get("/v1/models")).json()) == [(MODEL, "loading")]
        await c.get(f"/api/v1/jobs/{job_id}/requests", params={"node_id": first, "wait": 0})
        assert status((await c.get("/v1/models")).json()) == [(MODEL, "ready")]
        report = orchestrator.get_dispatcher().tick(now=time.time() + 3600)
        orchestrator._after_tick(report)
        assert report.hibernated, report
        assert status((await c.get("/v1/models")).json()) == [(MODEL, "asleep")]


async def test_a_model_nobody_serves_is_refused_in_openais_own_shape():
    async with _app() as c:
        r = await c.post("/v1/chat/completions", json=ASK)
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "model_not_found"


async def test_a_request_the_shipped_coordinator_cannot_read_is_refused_in_openais_shape():
    """FastAPI's own 422 `{"detail": ...}` is not what an OpenAI client parses,
    so the chat page said only "The coordinator answered 422." to someone who
    asked for 16384 tokens (I20). The app the binary runs, not the test one;
    the rest of the API keeps its `detail`."""
    from daemon.coordinator import create_app

    app = create_app(db_path=None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://test") as c:
        r = await c.post("/v1/chat/completions", json={**ASK, "max_tokens": 16384})
        assert r.status_code == 400, r.text
        error = r.json()["error"]
        assert (error["type"], error["param"]) == ("invalid_request_error", "max_tokens")
        assert "max_tokens" in error["message"] and "8192" in error["message"]
        r = await c.post("/v1/chat/completions", json={"model": MODEL})
        assert r.status_code == 400 and r.json()["error"]["param"] == "messages"
        r = await c.post("/api/v1/jobs", json={"model_name": MODEL, "seq_len": "long"})
        assert r.status_code == 422 and "detail" in r.json()


async def test_a_seed_the_trainer_cannot_take_is_refused_at_the_door():
    """A seed outside 64 bits reached the first stage's `manual_seed`, which
    raised and failed the served model for everyone (I1). Bounded so it never
    leaves the coordinator; the wait is there so a regression fails, not hangs
    for the pickup timeout."""
    async with _app() as c:
        await _serve(c)
        for seed in (2**64, -(2**63) - 1):
            r = await asyncio.wait_for(
                c.post("/v1/chat/completions", json={**ASK, "seed": seed}), timeout=5)
            assert r.status_code in (400, 422), seed


async def test_stop_strings_are_bounded_at_the_door():
    """The first stage looks for a stop string's start at the end of the
    answer after every token, at a cost that grows with the square of its
    length, on the loop every conversation shares. Four of 100k characters
    froze them all (I4). A fifth used to be dropped without a word, which is
    an answer the client did not ask for."""
    from daemon.api.openai import STOP_MAX_CHARS

    long = "x" * (STOP_MAX_CHARS + 1)
    async with _app() as c:
        job_id, first = await _serve(c)
        for stop in (long, [long], ["a", "b", "c", "d", "e"]):
            r = await asyncio.wait_for(
                c.post("/v1/chat/completions", json={**ASK, "stop": stop}), timeout=5)
            assert r.status_code in (400, 422), stop
        at_cap = ["y" * STOP_MAX_CHARS, "a", "b", "c"]
        answer, req = await asyncio.gather(
            c.post("/v1/chat/completions", json={**ASK, "stop": at_cap}),
            _stage(c, job_id, first, TOKENS),
        )
        assert answer.status_code == 200, answer.text
        assert req["stop"] == at_cap


async def test_what_would_be_silently_ignored_is_refused():
    """A client that asked for JSON and parses free text, or that biased a
    token away and gets it, was answered as if it had asked for nothing (I7)."""
    async with _app() as c:
        await _serve(c)
        for extra in ({"n": 2}, {"logprobs": True},
                      {"response_format": {"type": "json_object"}},
                      {"logit_bias": {"42": -100}}, {"tool_choice": "required"},
                      {"tool_choice": {"type": "function", "function": {"name": "f"}}},
                      {"functions": [{"name": "f"}]}, {"top_k": 40}, {"min_p": 0.05}):
            r = await asyncio.wait_for(
                c.post("/v1/chat/completions", json={**ASK, **extra}), timeout=5)
            assert r.status_code == 400, extra
            assert "not supported" in r.json()["error"]["message"], extra


async def test_the_values_that_ask_for_nothing_are_let_through():
    """What some clients send on every request whatever the user set: refusing
    these would refuse those clients outright."""
    async with _app() as c:
        job_id, first = await _serve(c)
        neutral = {"response_format": {"type": "text"}, "logit_bias": {},
                   "tool_choice": "none", "top_k": -1, "min_p": 0}
        answer, _ = await asyncio.gather(
            c.post("/v1/chat/completions", json={**ASK, **neutral}),
            _stage(c, job_id, first, TOKENS))
        assert answer.status_code == 200, answer.text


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


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "The weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}
CALLED = [{"event": "token", "text": "Checking.\n<tool_"},
          {"event": "token", "text": 'call>\n{"name": "get_weather", "arguments": '},
          {"event": "token", "text": '{"city": "Kathmandu"}}\n</tool_call>'},
          {"event": "answered", "finish": "stop", "prompt_tokens": 40, "tokens": 20}]


async def test_a_tool_call_comes_back_as_openai_shapes_it():
    """The tools reach the stage for the model's own template, and what the
    model wrote for a call is a `tool_calls` entry an OpenAI client runs."""
    async with _app() as c:
        job_id, first = await _serve(c)
        answer, req = await asyncio.gather(
            c.post("/v1/chat/completions", json={**ASK, "tools": [WEATHER], "tool_choice": "auto"}),
            _stage(c, job_id, first, CALLED))
        assert answer.status_code == 200, answer.text
        assert req["tools"] == [WEATHER]
        choice = answer.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["content"] == "Checking."
        (call,) = choice["message"]["tool_calls"]
        assert call["type"] == "function" and call["id"].startswith("call_")
        assert call["function"]["name"] == "get_weather"
        assert json.loads(call["function"]["arguments"]) == {"city": "Kathmandu"}


async def test_a_streamed_tool_call_is_one_delta_after_the_words():
    async with _app() as c:
        job_id, first = await _serve(c)
        answer, _ = await asyncio.gather(
            c.post("/v1/chat/completions", json={**ASK, "tools": [WEATHER], "stream": True}),
            _stage(c, job_id, first, CALLED))
        lines = [ln[6:] for ln in answer.text.split("\n\n") if ln.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        deltas = [json.loads(ln)["choices"][0] for ln in lines[:-1]]
        text = "".join(d["delta"].get("content", "") for d in deltas)
        assert text == "Checking.\n"
        calls = [d["delta"]["tool_calls"] for d in deltas if "tool_calls" in d["delta"]]
        assert len(calls) == 1 and calls[0][0]["index"] == 0
        assert calls[0][0]["function"]["name"] == "get_weather"
        assert deltas[-1]["finish_reason"] == "tool_calls"


async def test_the_tool_s_answer_goes_back_to_the_model_with_the_call_it_answers():
    """The second half of a tool loop: the assistant's call and the tool's
    result, in the shape Hugging Face templates read (arguments as an object)."""
    async with _app() as c:
        job_id, first = await _serve(c)
        convo = [{"role": "user", "content": "Weather in Kathmandu?"},
                 {"role": "assistant", "content": None, "tool_calls": [{
                     "id": "call_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": '{"city": "Kathmandu"}'}}]},
                 {"role": "tool", "tool_call_id": "call_1", "content": "18 C, clear"}]
        answer, req = await asyncio.gather(
            c.post("/v1/chat/completions", json={"model": MODEL, "messages": convo,
                                                 "tools": [WEATHER]}),
            _stage(c, job_id, first, TOKENS))
        assert answer.status_code == 200, answer.text
        assert answer.json()["choices"][0]["message"] == {"role": "assistant", "content": "Hello."}
        assert req["messages"][1]["tool_calls"][0]["function"] == {
            "name": "get_weather", "arguments": {"city": "Kathmandu"}}
        assert req["messages"][1]["content"] == ""
        assert req["messages"][2] == {"role": "tool", "content": "18 C, clear",
                                      "tool_call_id": "call_1"}


async def test_tool_choice_none_keeps_the_tools_from_the_model():
    async with _app() as c:
        job_id, first = await _serve(c)
        answer, req = await asyncio.gather(
            c.post("/v1/chat/completions", json={**ASK, "tools": [WEATHER], "tool_choice": "none"}),
            _stage(c, job_id, first, CALLED))
        assert "tools" not in req
        # Not asked for, so what the model wrote is its words.
        assert "<tool_call>" in answer.json()["choices"][0]["message"]["content"]


async def test_a_tool_that_is_not_one_is_refused_by_name():
    async with _app() as c:
        await _serve(c)
        for bad, said in (({"type": "function"}, "not a function tool"),
                          ({"type": "function", "function": {"name": ""}}, "name is missing"),
                          ({"type": "function", "function": {"name": "f", "parameters": 3}},
                           "parameters is not an object")):
            r = await asyncio.wait_for(
                c.post("/v1/chat/completions", json={**ASK, "tools": [bad]}), timeout=5)
            assert r.status_code == 400 and said in r.json()["error"]["message"], r.text
            assert r.json()["error"]["param"] == "tools"


async def test_a_completion_continues_the_prompt_as_it_is():
    """`/v1/completions`: no template, OpenAI's text_completion shape, and the
    same line and quota as a chat."""
    async with _app() as c:
        job_id, first = await _serve(c)
        answer, req = await asyncio.gather(
            c.post("/v1/completions", json={"model": MODEL, "prompt": "def add(a, b):",
                                            "max_tokens": 30, "temperature": 0, "stop": ["\n\n"]}),
            _stage(c, job_id, first, TOKENS))
        assert answer.status_code == 200, answer.text
        got = answer.json()
        assert got["object"] == "text_completion" and got["model"] == MODEL
        assert got["choices"] == [{"index": 0, "text": "Hello.", "logprobs": None,
                                   "finish_reason": "stop"}]
        assert got["usage"]["completion_tokens"] == 3
        assert req["prompt"] == "def add(a, b):" and "messages" not in req
        assert (req["max_tokens"], req["temperature"], req["stop"]) == (30, 0, ["\n\n"])
        # OpenAI's own default for this route is short, and clients count on it.
        _, req = await asyncio.gather(
            c.post("/v1/completions", json={"model": MODEL, "prompt": ["x"], "echo": True}),
            _stage(c, job_id, first, TOKENS))
        assert req["max_tokens"] == 16


async def test_a_streamed_completion_is_text_completion_chunks():
    async with _app() as c:
        job_id, first = await _serve(c)
        answer, _ = await asyncio.gather(
            c.post("/v1/completions", json={"model": MODEL, "prompt": "Say ", "stream": True,
                                            "echo": True,
                                            "stream_options": {"include_usage": True}}),
            _stage(c, job_id, first, TOKENS))
        lines = [ln[6:] for ln in answer.text.split("\n\n") if ln.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        chunks = [json.loads(ln) for ln in lines[:-1]]
        assert all(ch["object"] == "text_completion" for ch in chunks)
        assert "".join(ch["choices"][0]["text"] for ch in chunks if ch["choices"]) == "Say Hello."
        assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["usage"]["total_tokens"] == 12


async def test_what_a_completion_cannot_honour_is_refused():
    async with _app() as c:
        await _serve(c)
        for extra, said in (({"n": 2}, "n or best_of"), ({"best_of": 3}, "n or best_of"),
                            ({"logprobs": 5}, "logprobs"), ({"suffix": "}"}, "suffix"),
                            ({"logit_bias": {"1": 5}}, "logit_bias"), ({"prompt": ""}, "empty")):
            r = await asyncio.wait_for(c.post("/v1/completions", json={
                "model": MODEL, "prompt": "x", **extra}), timeout=5)
            assert r.status_code == 400 and said in r.json()["error"]["message"], (extra, r.text)
        r = await c.post("/v1/completions", json={"model": MODEL, "prompt": [1, 2, 3]})
        assert r.status_code == 400 and r.json()["error"]["param"].startswith("prompt")
        r = await c.post("/v1/completions", json={"model": "nobody", "prompt": "x"})
        assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


async def test_content_given_as_parts_is_read_as_its_text():
    async with _app() as c:
        job_id, first = await _serve(c)
        parts = {"model": MODEL, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Say "}, {"type": "text", "text": "hello."}]}]}
        _, req = await asyncio.gather(
            c.post("/v1/chat/completions", json=parts), _stage(c, job_id, first, TOKENS))
        assert req["messages"] == [{"role": "user", "content": "Say hello."}]


async def test_an_image_is_refused_not_dropped():
    """A question about an image was answered as if no image had been sent (I7)."""
    async with _app() as c:
        await _serve(c)
        for part in ({"type": "image_url", "image_url": {"url": "data:,"}},
                     {"type": "input_audio", "input_audio": {}}):
            body = {"model": MODEL, "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What is this?"}, part]}]}
            r = await asyncio.wait_for(c.post("/v1/chat/completions", json=body), timeout=5)
            assert r.status_code == 400, part
            assert "not supported" in r.json()["error"]["message"]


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


async def _stage_fails(c, job_id: str, node: str) -> Any:
    """The first stage's trainer dies, and the dispatcher's next pass sees it."""
    from daemon.api import orchestrator

    r = await c.post(f"/api/v1/jobs/{job_id}/progress", json={
        "node_id": node, "events": [{"event": "error", "error": "CUDA out of memory"}]})
    assert r.status_code == 200, r.text
    report = orchestrator.get_dispatcher().tick()
    orchestrator._after_tick(report)
    return report


async def test_a_model_placed_again_ends_what_it_was_answering_and_keeps_what_waits():
    """A served model is placed again when a stage fails (I3). An answer the
    old first stage was giving will never finish, so it ends at once, as a
    503 a client may retry; a request nobody had taken yet is the new first
    stage's to answer."""
    async with _app() as c:
        job_id, first = await _serve(c)
        await c.post("/api/v1/workers/register", json={
            "node_id": "lab2", "tier": 1, "vram_free_gb": 12.0, "vram_total_gb": 12.0,
            "tflops": 12.7, "gpu_name": "RTX 3060", "host": "10.0.0.3",
        })
        talking = asyncio.create_task(c.post("/v1/chat/completions", json=ASK))
        await _stage(c, job_id, first, [])
        waiting = asyncio.create_task(c.post("/v1/chat/completions", json=ASK))
        await asyncio.sleep(0.05)

        report = await _stage_fails(c, job_id, first)
        assert report.recovered, report
        r = await asyncio.wait_for(talking, 5)
        assert r.status_code == 503, r.text
        assert "ask again" in r.json()["error"]["message"]

        job = (await c.get(f"/api/v1/jobs/{job_id}")).json()
        now_first = job["plan"]["assignments"][0]["stages"][0]["node_id"]
        assert now_first != first
        # Until it has asked for its new stage, what asks from that machine is
        # the old launch's trainer, and takes no request (D102).
        stale = await c.get(f"/api/v1/jobs/{job_id}/requests",
                            params={"node_id": now_first, "wait": 0})
        assert stale.status_code == 409, stale.text
        # And its progress is told it was placed again, which its supervisor
        # acts on at once (D104).
        said = await c.post(f"/api/v1/jobs/{job_id}/progress", json={"node_id": now_first, "events": []})
        assert said.status_code == 409 and "placed again" in said.text, said.text
        # Its supervisor asks for the new stage before that stage's trainer runs.
        await c.get(f"/api/v1/workers/{now_first}/assignment")
        answer, _ = await asyncio.gather(
            asyncio.wait_for(waiting, 10), _stage(c, job_id, now_first, TOKENS))
        assert answer.status_code == 200, answer.text


async def test_a_served_model_with_nowhere_to_go_tells_whoever_was_waiting():
    """Failed by the dispatcher rather than by a report, a served model left
    its waiting requests to time out after five minutes."""
    async with _app() as c:
        job_id, first = await _serve(c)
        ask = asyncio.create_task(c.post("/v1/chat/completions", json=ASK))
        await asyncio.sleep(0.05)
        report = await _stage_fails(c, job_id, first)
        assert report.failed, report
        r = await asyncio.wait_for(ask, 5)
        assert r.status_code == 500
        assert "stopped being served" in r.json()["error"]["message"]


async def test_a_served_model_that_sleeps_ends_what_it_was_answering():
    """Every machine of a served model went quiet, so the dispatcher put it
    to sleep, and an answer its first stage was giving waited out the
    two-minute token timeout for a 504 (I16). It ends at once as a 503, as
    on a re-placement; a request nobody had taken waits for the wake."""
    import time

    from daemon.api import orchestrator

    async with _app() as c:
        job_id, first = await _serve(c)
        talking = asyncio.create_task(c.post("/v1/chat/completions", json=ASK))
        await _stage(c, job_id, first, [{"event": "token", "text": "Hel"}])
        report = orchestrator.get_dispatcher().tick(now=time.time() + 3600)
        orchestrator._after_tick(report)
        assert report.hibernated, report
        r = await asyncio.wait_for(talking, 5)
        assert r.status_code == 503, r.text
        assert "ask again" in r.json()["error"]["message"]


async def test_a_full_queue_is_a_429_not_a_connection_left_open():
    from daemon.api.orchestrator import get_serving
    from daemon.scheduler.serving import MAX_WAITING_EACH

    async with _app() as c:
        job_id, _ = await _serve(c)
        # On a pool that asks for no key, the machine asking is the person.
        for _ in range(MAX_WAITING_EACH):
            get_serving().ask(job_id, {}, "at:127.0.0.1")
        r = await c.post("/v1/chat/completions", json=ASK)
        assert r.status_code == 429
        # It is this caller's own queue that is full: somebody else still gets in.
        key = (await c.post("/api/v1/keys", json={"name": "asha"})).json()["key"]
        other = asyncio.create_task(c.post(
            "/v1/chat/completions", json=ASK, headers={"authorization": f"Bearer {key}"}))
        await asyncio.sleep(0.05)
        assert not other.done()
        other.cancel()


# ── a key per person, a fair queue, quotas (Q4) ──


def _auth(key: str) -> dict[str, str]:
    return {"authorization": f"Bearer {key}"}


async def _key(c, name: str, **over) -> tuple[str, str]:
    r = await c.post("/api/v1/keys", json={"name": name, **over})
    assert r.status_code == 200, r.text
    return r.json()["key_id"], r.json()["key"]


async def test_a_key_is_shown_once_and_only_its_digest_is_kept(tmp_path):
    from daemon.api.orchestrator import reset_state

    db = tmp_path / "o.db"
    reset_state(str(db))
    async with _app() as c:
        key_id, key = await _key(c, "asha", daily_tokens=1000)
        assert key.startswith("dscp-")
        listed = (await c.get("/api/v1/keys")).json()["keys"]
        assert [(k["key_id"], k["name"], k["daily_tokens"]) for k in listed] == [
            (key_id, "asha", 1000)]
        assert key not in json.dumps(listed)
    reset_state()
    assert key.encode() not in db.read_bytes()
    # And it survives a restart, which is the reason to store anything.
    reset_state(str(db))
    async with _app() as c:
        assert (await c.get("/v1/models", headers=_auth(key))).status_code == 200


async def test_a_revoked_key_is_refused_at_once_and_its_answer_ends():
    async with _app() as c:
        job_id, first = await _serve(c)
        key_id, key = await _key(c, "asha")
        talking = asyncio.create_task(
            c.post("/v1/chat/completions", json=ASK, headers=_auth(key)))
        await asyncio.sleep(0.05)
        req = (await c.get(f"/api/v1/jobs/{job_id}/requests",
                           params={"node_id": first, "wait": 1})).json()["request"]
        assert (await c.delete(f"/api/v1/keys/{key_id}")).json() == {
            "key_id": key_id, "revoked": True}
        ended = await asyncio.wait_for(talking, 5)
        assert "revoked" in ended.json()["error"]["message"]
        # Refused even though this pool asks nobody else for a key.
        r = await c.post("/v1/chat/completions", json=ASK, headers=_auth(key))
        assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
        assert (await c.get("/v1/models", headers=_auth(key))).status_code == 401
        # The stage hears that nobody is reading, as it does for a hang-up.
        r = await c.post(f"/api/v1/jobs/{job_id}/progress", json={
            "node_id": first, "events": [{"event": "token", "request": req["id"], "text": "x"}]})
        assert r.json()["dropped"] == [req["id"]]
        assert (await c.delete(f"/api/v1/keys/{key_id}")).status_code == 404


async def test_a_pool_with_a_secret_takes_a_persons_key_but_gives_it_nothing_else(monkeypatch):
    from daemon.api import auth

    monkeypatch.setattr(auth, "_enrolment_secret", "enrol-secret")
    monkeypatch.setattr(auth, "_operator_token", "operator-token")
    async with _app() as c:
        op = _auth("operator-token")
        r = await c.post("/api/v1/keys", json={"name": "asha"}, headers=op)
        key = r.json()["key"]
        assert (await c.get("/v1/models")).status_code == 401
        assert (await c.get("/v1/models", headers=_auth(key))).status_code == 200
        assert (await c.get("/v1/models", headers=op)).status_code == 200
        # A person's key opens the models and nothing an operator does.
        assert (await c.get("/api/v1/keys", headers=_auth(key))).status_code == 401
        assert (await c.post("/api/v1/keys", json={"name": "x"},
                             headers=_auth(key))).status_code == 401


async def test_the_next_row_goes_to_whoever_is_being_answered_least():
    """One person with a script and eight rows, then a ninth client arrives.

    First come first served would put the newcomer behind everything the script
    has queued. Here the next free row is theirs.
    """
    from daemon.api.orchestrator import get_serving

    async with _app() as c:
        job_id, first = await _serve(c)
        s = get_serving()
        flood = [s.ask(job_id, {"n": i}, "script") for i in range(12)]
        took = [s.take(job_id, first)["id"] for _ in range(8)]
        assert took == [a.id for a in flood[:8]]
        late = s.ask(job_id, {}, "ninth")
        assert s.take(job_id, first)["id"] == late.id
        # With both now talking, the script (eight rows to one) still waits its
        # turn behind a second person who has none.
        another = s.ask(job_id, {}, "tenth")
        assert s.take(job_id, first)["id"] == another.id
        assert s.take(job_id, first)["id"] == flood[8].id


async def test_people_with_as_much_in_progress_take_turns():
    from daemon.api.orchestrator import get_serving

    async with _app() as c:
        job_id, first = await _serve(c)
        s = get_serving()
        asks = {p: [s.ask(job_id, {}, p) for _ in range(3)] for p in ("a", "b", "c")}
        order = []
        for _ in range(9):
            taken = s.take(job_id, first)
            who = next(p for p, mine in asks.items() if any(a.id == taken["id"] for a in mine))
            order.append(who)
            # Answered at once, so nobody has anything in progress: only whose
            # turn it is decides.
            s.deliver(first, [{"event": "answered", "request": taken["id"]}])
        assert order == ["a", "b", "c"] * 3


async def test_a_days_quota_is_counted_from_what_was_answered_and_then_refuses():
    async with _app() as c:
        job_id, first = await _serve(c)
        key_id, key = await _key(c, "asha", daily_tokens=20)
        answer, req = await asyncio.gather(
            c.post("/v1/chat/completions", json={**ASK, "max_tokens": 500}, headers=_auth(key)),
            _stage(c, job_id, first, TOKENS),          # 9 prompt + 3 answer tokens
        )
        assert answer.status_code == 200
        # The request was cut to what the day had left, not let through at 500.
        assert req["max_tokens"] == 20
        (listed,) = (await c.get("/api/v1/keys")).json()["keys"]
        assert listed["today"] == {"requests": 1, "prompt_tokens": 9, "completion_tokens": 3}
        answer, req = await asyncio.gather(
            c.post("/v1/chat/completions", json=ASK, headers=_auth(key)),
            _stage(c, job_id, first, TOKENS))
        assert req["max_tokens"] == 8
        r = await c.post("/v1/chat/completions", json=ASK, headers=_auth(key))
        assert r.status_code == 429 and r.json()["error"]["code"] == "insufficient_quota"
        # Somebody else's day is their own.
        _, other = await _key(c, "binod", daily_tokens=20)
        answer, _ = await asyncio.gather(
            c.post("/v1/chat/completions", json=ASK, headers=_auth(other)),
            _stage(c, job_id, first, TOKENS))
        assert answer.status_code == 200


async def test_requests_sent_at_once_cannot_spend_one_day_several_times():
    """What was left was read once per request and nothing was set aside, so
    sixteen requests at once from a key with 1,000 tokens left could each be
    given 1,000 (I10). Each now holds what it may use until it is answered."""
    from daemon.api.orchestrator import get_serving

    async with _app() as c:
        job_id, first = await _serve(c)
        _, key = await _key(c, "asha", daily_tokens=1000)
        sent = [asyncio.create_task(c.post(
            "/v1/chat/completions", json={**ASK, "max_tokens": 1000}, headers=_auth(key)))
            for _ in range(4)]
        for _ in range(200):
            if sum(t.done() for t in sent) == 3:
                break
            await asyncio.sleep(0.01)
        refused = [t.result() for t in sent if t.done()]
        assert len(refused) == 3, f"{get_serving().waiting(job_id)} let through"
        assert all(r.status_code == 429 for r in refused)
        assert {r.json()["error"]["code"] for r in refused} == {"insufficient_quota"}
        req = await _stage(c, job_id, first, TOKENS)        # 9 prompt + 3 answer tokens
        assert req["max_tokens"] == 1000
        (answered,) = [await t for t in sent if not t.done() or t.result().status_code == 200]
        assert answered.status_code == 200
        # What the answer did not use is given back.
        _, req = await asyncio.gather(
            c.post("/v1/chat/completions", json={**ASK, "max_tokens": 1000}, headers=_auth(key)),
            _stage(c, job_id, first, TOKENS))
        assert req["max_tokens"] == 1000 - 12


async def test_what_was_generated_for_a_client_who_hung_up_is_still_counted():
    from daemon.api.orchestrator import get_serving

    async with _app() as c:
        job_id, first = await _serve(c)
        key_id, _ = await _key(c, "asha")
        s = get_serving()
        # A request as one arrives: the counts are held to its size and its
        # `max_tokens` (input review, 2026-11-09).
        ask = s.ask(job_id, {"messages": [{"role": "user", "content": "x" * 40}],
                             "max_tokens": 16}, key_id)
        s.take(job_id, first)
        s.drop(ask)
        await c.post(f"/api/v1/jobs/{job_id}/progress", json={"node_id": first, "events": [
            {"event": "answered", "request": ask.id, "finish": "cancelled",
             "prompt_tokens": 30, "tokens": 12}]})
        (listed,) = (await c.get("/api/v1/keys")).json()["keys"]
        assert listed["total"] == {"requests": 1, "prompt_tokens": 30, "completion_tokens": 12}


# ── adapters attached at request time (Q5) ──


async def _trained_adapter(c, tmp_path) -> str:
    """A finished LoRA job over MODEL, with every stage's shard uploaded."""
    from daemon.api.orchestrator import reset_state
    from tests.integration.test_orchestrator_api import lora_shard

    reset_state(str(tmp_path / "o.db"))
    for i in range(2):
        await c.post("/api/v1/workers/register", json={
            "node_id": f"lab{i}", "tier": 1, "vram_free_gb": 12.0, "vram_total_gb": 12.0,
            "tflops": 12.7, "gpu_name": "RTX 3060", "host": f"10.0.0.{i + 1}",
        })
    job = (await c.post("/api/v1/jobs", json={
        "model_name": MODEL, "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
        "seq_len": 256, "dtype": "bfloat16",
    })).json()
    for g in job["plan"]["assignments"]:
        for s in g["stages"]:
            r = await c.post(
                f"/api/v1/jobs/{job['job_id']}/adapter",
                params={"node_id": s["node_id"], "rank": 2, "alpha": 16},
                content=lora_shard(range(s["layers"][0], s["layers"][1])))
            assert r.status_code == 200, r.text
            await c.post(f"/api/v1/jobs/{job['job_id']}/progress", json={
                "node_id": s["node_id"],
                "events": [{"event": "ready"}, {"event": "connected"}, {"event": "done"}]})
    state = (await c.get(f"/api/v1/jobs/{job['job_id']}")).json()["state"]
    assert state == "done", state
    return job["job_id"]


async def test_an_adapter_the_pool_trained_is_a_model_a_request_can_name(tmp_path):
    async with _app() as c:
        adapter = await _trained_adapter(c, tmp_path)
        # Trained, but its base is not being served: nothing to attach it to.
        assert (await c.get("/v1/models")).json()["data"] == []
        job_id, first = await _serve(c)
        names = [m["id"] for m in (await c.get("/v1/models")).json()["data"]]
        assert names == [MODEL, f"{MODEL}:{adapter}"]

        answer, req = await asyncio.gather(
            c.post("/v1/chat/completions", json={**ASK, "model": f"{MODEL}:{adapter}"}),
            _stage(c, job_id, first, TOKENS))
        assert answer.status_code == 200, answer.text
        assert answer.json()["model"] == f"{MODEL}:{adapter}"
        # The stage is told which adapter and its alpha; the rank is the file's.
        assert req["adapter"] == {"id": adapter, "alpha": 16.0}
        # And the plain base carries none.
        _, plain = await asyncio.gather(
            c.post("/v1/chat/completions", json=ASK), _stage(c, job_id, first, TOKENS))
        assert "adapter" not in plain


async def test_a_stage_of_the_serving_job_can_fetch_the_adapter_and_nobody_else(tmp_path):
    import hashlib

    from daemon.models.adapter import read

    async with _app() as c:
        adapter = await _trained_adapter(c, tmp_path)
        job_id, first = await _serve(c)
        url = f"/api/v1/jobs/{job_id}/adapters/{adapter}"
        r = await c.get(url, params={"node_id": first})
        assert r.status_code == 200, r.text
        assert r.headers["x-dscp-sha256"] == hashlib.sha256(r.content).hexdigest()
        tensors, _ = read(r.content)
        assert {t.layer for t in tensors} == set(range(36)), "the whole model's adapter"
        assert (await c.get(url, params={"node_id": "stranger"})).status_code == 409
        # Not an adapter, or not over this model.
        assert (await c.get(f"/api/v1/jobs/{job_id}/adapters/{job_id}",
                            params={"node_id": first})).status_code == 404
        assert (await c.get(f"/api/v1/jobs/{job_id}/adapters/nope",
                            params={"node_id": first})).status_code == 404


async def test_an_adapter_that_is_not_one_is_refused_before_it_is_queued(tmp_path):
    async with _app() as c:
        await _trained_adapter(c, tmp_path)
        job_id, _ = await _serve(c)
        for name in (f"{MODEL}:nope", f"{MODEL}:{job_id}"):
            r = await c.post("/v1/chat/completions", json={**ASK, "model": name})
            assert r.status_code == 404, name
            assert "not a finished adapter" in r.json()["error"]["message"]
        r = await c.post("/v1/chat/completions", json={**ASK, "model": "other:nope"})
        assert "not being served" in r.json()["error"]["message"]


@pytest.mark.parametrize("stream", [False, True])
async def test_a_client_that_hangs_up_before_its_answer_leaves_the_line(stream):
    """Nothing listened for the client before its first token, so a request
    an SDK gave up on at 60 s stayed in the line, counted against its
    person's sixteen, and was then generated for nobody (I9)."""
    from daemon.api.orchestrator import get_serving
    from daemon.coordinator import create_app

    async with _app() as c:
        job_id, _ = await _serve(c)
    body = json.dumps({**ASK, "stream": stream}).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
        "root_path": "", "query_string": b"",
        "headers": [(b"host", b"test"), (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode())],
        "client": ("127.0.0.1", 1), "server": ("test", 80),
    }
    asked = False
    # The client hangs up once the test has seen it in the line: hanging up
    # at a fixed time let a loaded machine queue and drop it between two
    # looks, and the look then waited for ever.
    in_line = asyncio.Event()

    async def receive():
        nonlocal asked
        if not asked:
            asked = True
            return {"type": "http.request", "body": body, "more_body": False}
        await in_line.wait()
        return {"type": "http.disconnect"}

    said: list[dict] = []

    async def send(message):
        said.append(message)

    call = asyncio.create_task(create_app()(scope, receive, send))
    while not get_serving().waiting(job_id):
        assert not call.done(), f"the request was answered without joining the line: {said}"
        await asyncio.sleep(0.01)
    in_line.set()
    await asyncio.wait_for(call, timeout=10)
    assert get_serving().waiting(job_id) == 0, "the request left the line with its client"


async def test_only_a_first_stage_takes_requests():
    """Any stage of the job was let take requests, read every user's prompt
    and answer in the model's name (review, 2026-11-08)."""
    async with _app() as c:
        job_id, first = await _serve(c)
        job = (await c.get(f"/api/v1/jobs/{job_id}")).json()
        later = next(s["node_id"] for a in job["plan"]["assignments"] for s in a["stages"]
                     if s["node_id"] != first)
        r = await c.get(f"/api/v1/jobs/{job_id}/requests", params={"node_id": later, "wait": 0})
        assert r.status_code == 409, r.text


async def _no_request_taken(c, job_id: str, first: str, between) -> None:
    """A poll opened, `between` run while it is held, then a client asks."""
    poll = asyncio.create_task(c.get(f"/api/v1/jobs/{job_id}/requests",
                                     params={"node_id": first, "wait": 1.0}))
    await asyncio.sleep(0.1)
    between()
    chat = asyncio.create_task(c.post("/v1/chat/completions", json=ASK))
    try:
        got = (await poll).json()
        assert got["request"] is None, got
    finally:
        chat.cancel()


async def test_a_poll_held_across_a_re_placement_takes_nothing_for_the_stage_that_left():
    """The old first stage's poll took the next request after it left the
    plan, and the client waited out the pickup timeout (review, 2026-11-08)."""
    import dataclasses

    from daemon.api import orchestrator

    async with _app() as c:
        job_id, first = await _serve(c)
        job = orchestrator._jobs.get(job_id)

        def replan() -> None:
            job.plan = dataclasses.replace(job.plan)

        await _no_request_taken(c, job_id, first, replan)


async def test_a_poll_held_across_a_sleep_takes_nothing():
    from daemon.api import orchestrator
    from daemon.scheduler.jobs import JobState

    async with _app() as c:
        job_id, first = await _serve(c)
        job = orchestrator._jobs.get(job_id)

        def sleep() -> None:
            job.state = JobState.HIBERNATING

        await _no_request_taken(c, job_id, first, sleep)


async def test_a_sleeping_models_first_stage_asking_does_not_make_it_ready():
    """A fresh poll from a hibernating job's first stage counted it alive,
    and `/v1/models` said `ready` for a model that was asleep (I17,
    review, 2026-11-08)."""
    import time

    from daemon.api import orchestrator

    async with _app() as c:
        job_id, first = await _serve(c)
        await c.get(f"/api/v1/jobs/{job_id}/requests", params={"node_id": first, "wait": 0})
        report = orchestrator.get_dispatcher().tick(now=time.time() + 3600)
        orchestrator._after_tick(report)
        assert report.hibernated, report
        r = await c.get(f"/api/v1/jobs/{job_id}/requests", params={"node_id": first, "wait": 0})
        assert r.json()["request"] is None
        assert [m["status"] for m in (await c.get("/v1/models")).json()["data"]] == ["asleep"]


async def test_two_copies_of_a_model_send_a_request_to_the_one_that_can_answer():
    """Two serving jobs of one model, neither with anybody waiting: the tie
    went to the one submitted first even asleep, so a request waited minutes
    for it to wake while the other copy was idle, and `/v1/models` called the
    model asleep (serving review, 2026-11-08)."""
    from daemon.api import openai, orchestrator
    from daemon.scheduler.jobs import JobState

    async with _app() as c:
        asleep, _ = await _serve(c)
        for i in (2, 3):
            await c.post("/api/v1/workers/register", json={
                "node_id": f"lab{i}", "tier": 1, "vram_free_gb": 12.0, "vram_total_gb": 12.0,
                "tflops": 12.7, "gpu_name": "RTX 3060", "host": f"10.0.0.{i + 1}",
            })
        r = await c.post("/api/v1/jobs", json={
            "model_name": MODEL, "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
            "seq_len": 256, "dtype": "bfloat16", "mode": "generate", "serve": True,
        })
        assert r.status_code == 200, r.text
        awake = r.json()["job_id"]
        first = r.json()["plan"]["assignments"][0]["stages"][0]["node_id"]
        orchestrator._jobs.get(asleep).state = JobState.HIBERNATING
        await c.get(f"/api/v1/jobs/{awake}/requests", params={"node_id": first, "wait": 0})

        placed = await openai._place(MODEL, openai.OPERATOR)
        assert not isinstance(placed, openai.JSONResponse)
        assert placed[0].job_id == awake
        listed = (await c.get("/v1/models")).json()["data"]
        assert [(m["id"], m["status"]) for m in listed] == [(MODEL, "ready")]


async def test_an_adapter_trained_on_private_data_answers_its_submitter_alone(tmp_path):
    """The owner's decision (D42, 2026-11-09): an adapter trained on private
    data is prompted by the key its job names as submitter, and the operator;
    anybody else is told it is not there, and does not see it listed."""
    from daemon.api.orchestrator import get_queue

    async with _app() as c:
        adapter = await _trained_adapter(c, tmp_path)
        job_id, first = await _serve(c)
        owner_id, owner = await _key(c, "asha")
        _, other = await _key(c, "ravi")
        trained = get_queue().get(adapter)
        trained.dataset_privacy, trained.submitter_id = "private", owner_id
        name = f"{MODEL}:{adapter}"

        listed = [m["id"] for m in (await c.get("/v1/models", headers=_auth(other))).json()["data"]]
        assert name not in listed and MODEL in listed
        refused = await c.post("/v1/chat/completions", json={**ASK, "model": name}, headers=_auth(other))
        assert refused.status_code == 404, refused.text

        assert name in [m["id"] for m in (await c.get("/v1/models", headers=_auth(owner))).json()["data"]]
        answer, req = await asyncio.gather(
            c.post("/v1/chat/completions", json={**ASK, "model": name}, headers=_auth(owner)),
            _stage(c, job_id, first, TOKENS))
        assert answer.status_code == 200, answer.text
        assert req["adapter"]["id"] == adapter
