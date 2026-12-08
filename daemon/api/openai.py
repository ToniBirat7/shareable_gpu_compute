"""The OpenAI-shaped door onto a served model: `/v1/models`, `/v1/chat/completions`
and `/v1/completions`.

A model split across the pool's machines, answered from the address everybody
already has. The shape is OpenAI's because every client anybody owns speaks it,
so a notebook, an editor plugin or `curl` is pointed at the coordinator by
changing a base URL and nothing else.

What is served is a job: `mode=generate` with `serve=true`, placed and watched
like any other, kept loaded until it is cancelled. This module only finds that
job, queues the request (`daemon/scheduler/serving.py`) and turns what the
first stage reports into the stream a client expects.

The API key is a person's own (`daemon/api/keys.py`, Q4); the operator token
works too, and on a pool with authentication off no key is asked for.

Tools go to the model through its own chat template, and its answer is read
back into `tool_calls` (`daemon/api/tools.py`); `tool_choice` is `auto` or
`none`, because nothing here makes a model call a tool it chose not to.

Not here, said rather than faked: `n` above one, `tool_choice` `required` or
naming a function, logprobs, images and audio, `response_format`,
`logit_bias`, `top_k` and `min_p`. A request that asks for them is refused
with OpenAI's own error shape, because an answer that silently ignored one is
a client waiting for something that never comes.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Sequence
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from daemon.api import auth, tools
from daemon.api.keys import ANYONE, OPERATOR, Person
from daemon.api.keys import PREFIX as KEY_PREFIX
from daemon.scheduler.jobs import TERMINAL, Job, JobState
from daemon.scheduler.serving import Ask, Busy
from daemon.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter()

# How long a request waits for a first stage to take it. Long, because the
# usual reason nobody has is that the model is still loading, and that is
# minutes off a slow disk.
PICKUP_TIMEOUT_S = 300.0
# How long between two pieces of an answer before the stage is taken for dead.
TOKEN_TIMEOUT_S = 120.0
# How long to wait before reading again a message from the client that was not
# its hanging up (the body was read already, so there should be none).
HANGUP_POLL_S = 1.0
# llama.cpp's defaults rather than OpenAI's 1.0 and 1.0: plain sampling from a
# small model at temperature one is not what anybody means by an answer.
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 512
MAX_PROMPT_CHARS = 400_000
# Each stop string is looked for at the end of the answer after every token,
# at a cost that grows with the square of its length, on the first stage's loop
# that every conversation shares (I4). Real stop strings are a few characters.
STOP_MAX_CHARS = 256
Stop = Annotated[str, Field(max_length=STOP_MAX_CHARS)]
# A job keeps no submission time, and `created` is required: when this
# coordinator started is the one honest thing to put there.
_STARTED = int(time.time())


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    # A string, or OpenAI's list of parts; only the text parts are read.
    content: str | list[dict[str, Any]] | None = None


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")
    include_usage: bool = False


class ChatBody(BaseModel):
    # Clients send fields this does not know (`user`, `metadata`, penalties).
    # Those are let through; the ones that would change the answer are refused
    # below.
    model_config = ConfigDict(extra="allow")
    model: str
    messages: list[ChatMessage] = Field(min_length=1, max_length=512)
    max_tokens: int | None = Field(None, ge=1, le=8192)
    max_completion_tokens: int | None = Field(None, ge=1, le=8192)
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    stream: bool = False
    stream_options: StreamOptions | None = None
    # OpenAI's limit of four. A fifth used to be dropped without a word.
    stop: Stop | Annotated[list[Stop], Field(max_length=4)] | None = None
    # What `torch.Generator.manual_seed` takes, and what passes through the
    # supervisor's JSON as an integer: one outside it ended the served model.
    seed: int | None = Field(None, ge=-(2**63), le=2**63 - 1)
    n: int = 1
    tools: list[Any] | None = None
    logprobs: bool | None = None


class CompletionBody(BaseModel):
    """OpenAI's legacy completion: a prompt continued as it is, no template.
    What an editor's code completion and older clients send."""

    model_config = ConfigDict(extra="allow")
    model: str
    # One prompt. A list of several is `n` by another name; token ids are not
    # read (a client that has them has the tokenizer, and text is the same).
    prompt: str | Annotated[list[str], Field(min_length=1, max_length=1)]
    # OpenAI's own default for this route, which clients rely on being short.
    max_tokens: int | None = Field(16, ge=1, le=8192)
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: Stop | Annotated[list[Stop], Field(max_length=4)] | None = None
    seed: int | None = Field(None, ge=-(2**63), le=2**63 - 1)
    n: int = 1
    best_of: int | None = None
    echo: bool = False
    logprobs: int | None = None
    suffix: str | None = None


def _error(status: int, message: str, kind: str, code: str | None = None,
           param: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={
        "error": {"message": message, "type": kind, "param": param, "code": code},
    })


def unreadable(errors: Sequence[Any]) -> JSONResponse:
    """A request to `/v1` its models refused, answered as OpenAI answers one:
    a 400 whose `error` names the field. FastAPI's own 422 `detail` is not
    what an OpenAI client parses, so the chat page showed only the status
    (I20)."""
    first = errors[0] if errors else {}
    param = ".".join(str(p) for p in first.get("loc", ()) if p != "body") or None
    said = str(first.get("msg", "the request could not be read"))
    return _error(400, f"{param}: {said}" if param else said, "invalid_request_error", param=param)


def _who(request: Request) -> Person | JSONResponse:
    """Whose request this is, or the refusal.

    A person's key first. Something shaped like a key that is not one is
    refused even on an open pool: a key that was taken back must stop working
    at once, not quietly become "anyone".
    """
    from daemon.api.orchestrator import get_keys

    given = auth.presented(request)
    person = get_keys().find(given)
    if person is not None:
        return person
    if given.startswith(KEY_PREFIX):
        return _error(401, "this key is not known, or was revoked",
                      "invalid_request_error", "invalid_api_key")
    if not auth.enabled():
        # An open pool hands out no keys, so the machine asking is the nearest
        # thing to a person: the queue is fair between addresses, and one
        # laptop's script is not the whole room's turn.
        host = request.client.host if request.client else ""
        return Person(key_id=f"at:{host}", name=host or "anyone") if host else ANYONE
    try:
        auth.require_operator(request)
    except HTTPException as exc:
        return _error(exc.status_code, "a key for this pool is needed: ask whoever runs it",
                      "invalid_request_error", "invalid_api_key")
    return OPERATOR


def may_prompt(job: Job, who: Person) -> bool:
    """Whether `who` may prompt the adapter `job` trained (D42).

    An adapter trained on private data answers its submitter, the key the job
    names as `submitter_id`, and the operator; one trained on public data is
    the pool's. Anybody else is told it is not there, as for one that is not.
    """
    if job.dataset_privacy == "public":
        return True
    return who.key_id == OPERATOR.key_id or (bool(job.submitter_id) and who.key_id == job.submitter_id)


def served(jobs: list[Job]) -> list[Job]:
    """Jobs that are serving a model, in the order they were submitted."""
    return [j for j in jobs if j.serves and j.state not in TERMINAL]


# Fields this cannot honour, each with the values that ask for nothing. Let
# through, any other value would be answered as if it had not been sent: a
# client that asked for JSON parsing free text, a token biased away coming
# back anyway (I7). Some clients send the neutral values on every request.
NOT_HONOURED: dict[str, tuple[Any, ...]] = {
    "response_format": (None, {"type": "text"}),
    "logit_bias": (None, {}),
    "functions": (None, []),
    "function_call": (None, "none"),
    "top_k": (None, 0, -1),
    "min_p": (None, 0),
}


def _not_honoured(body: ChatBody | CompletionBody) -> str | None:
    """The first thing `body` asks for that the answer would silently ignore."""
    extra = body.model_extra or {}
    for name, neutral in NOT_HONOURED.items():
        if extra.get(name) not in neutral:
            return name
    if isinstance(body, CompletionBody):
        if body.n != 1 or body.best_of not in (None, 1):
            return "n or best_of above 1"
        if body.logprobs:
            return "logprobs"
        if body.suffix:
            return "suffix (fill-in-the-middle)"
        return None
    for m in body.messages:
        if isinstance(m.content, list) and any(p.get("type") != "text" for p in m.content):
            return "content other than text"
    return None


def _message(m: ChatMessage) -> dict[str, Any]:
    """A message as the stage's chat template reads it: its text, and the
    calls an assistant made or the call a tool's answer is to."""
    out: dict[str, Any] = {"role": m.role, "content": _text(m)}
    extra = m.model_extra or {}
    if m.role == "assistant" and extra.get("tool_calls"):
        out = tools.as_template_takes({**out, "tool_calls": extra["tool_calls"]})
    if m.role == "tool":
        out.update({k: str(extra[k]) for k in ("tool_call_id", "name") if extra.get(k)})
    return out


def _text(m: ChatMessage) -> str:
    if isinstance(m.content, str):
        return m.content
    if not m.content:
        return ""
    return "".join(str(p.get("text", "")) for p in m.content if p.get("type") == "text")


@router.get("/v1/models")
def list_models(request: Request) -> Any:
    from daemon.api.orchestrator import get_queue

    if isinstance(who := _who(request), JSONResponse):
        return who
    from daemon.api.artefact import attachable

    seen: dict[str, str] = {}
    # The copy that can answer soonest speaks for the model, as `_place` sends
    # its requests there.
    for j in sorted(served(get_queue().all()), key=lambda j: READINESS.index(_status(j))):
        if j.model_name in seen:
            continue
        seen[j.model_name] = status = _status(j)
        # And each adapter the pool has trained over it, under the name a
        # request attaches it by (Q5), answered by the same placement.
        for adapter, _ in attachable(j.model_name):
            if may_prompt(adapter, who):
                seen[f"{j.model_name}:{adapter.job_id}"] = status
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "created": _STARTED, "owned_by": "dscp", "status": status}
            for name, status in seen.items()
        ],
    }


# A model's states, from the one that answers soonest.
READINESS = ("ready", "loading", "waiting", "asleep")


def _status(job: Job) -> str:
    """Whether a served model can answer now (I17). A request to one that
    cannot waits for it rather than failing (I3), up to five minutes, and a
    client choosing a model is owed the difference: `ready`, `loading` (placed,
    its first stage not yet asking), `asleep` (hibernating) or `waiting` (no
    machines yet)."""
    from daemon.api.orchestrator import get_serving

    if get_serving().ready(job.job_id):
        return "ready"
    if job.state is JobState.HIBERNATING:
        return "asleep"
    return "loading" if job.state in (JobState.PLANNED, JobState.RUNNING, JobState.DRAINING) else "waiting"


def _chunk(ask: Ask, model: str, created: int, delta: dict[str, Any],
           finish: str | None = None) -> str:
    return "data: " + json.dumps({
        "id": ask.id, "object": "chat.completion.chunk", "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }) + "\n\n"


def _usage(e: dict[str, Any]) -> dict[str, int]:
    prompt, out = int(e.get("prompt_tokens", 0)), int(e.get("tokens", 0))
    return {"prompt_tokens": prompt, "completion_tokens": out, "total_tokens": prompt + out}


async def _hung_up(request: Request, ask: Ask) -> None:
    """End `ask` once its client hangs up, as an `answered` with a 499.

    Until its answer streams nothing listened: an SDK that gave up at 60 s
    and asked again left the first in the line, counted against its person's
    waiting, and then generated for nobody (I9). Ended, the caller drops it,
    which takes it out of the line or stops its row at the stage's next
    report. Cancelled once a stream begins, which listens on its own.

    It waits on `receive` itself: `is_disconnected` reads with its scope
    already cancelled, and through the app's HTTP middleware, which receives
    inside a task group, that read is cancelled every time and never says.
    """
    while (await request.receive()).get("type") != "http.disconnect":
        await asyncio.sleep(HANGUP_POLL_S)
    ask.events.put_nowait({"event": "answered", "error": "the client hung up", "status": 499})


async def _events(ask: Ask) -> AsyncIterator[dict[str, Any]]:
    """What the stage says about this request, until it says how it ended.

    A silence past the deadline ends it too, as an `answered` with an error:
    the client is holding a connection and has to be told something.
    """
    wait = PICKUP_TIMEOUT_S
    while True:
        try:
            e = await asyncio.wait_for(ask.events.get(), wait)
        except TimeoutError:
            what = ("no machine took the request" if wait == PICKUP_TIMEOUT_S
                    else "the model stopped answering")
            yield {"event": "answered", "error": f"{what} within {wait:.0f} s", "status": 504}
            return
        wait = TOKEN_TIMEOUT_S
        yield e
        if e.get("event") == "answered":
            return


async def _person(request: Request) -> Person | JSONResponse:
    """Who asks, refused if they have used today's tokens.

    Off the event loop, as every lookup that takes the shared lock or reads
    the store (D6): one waiting there stops uvicorn answering anybody.
    """
    from daemon.api.orchestrator import get_keys

    if isinstance(who := await run_in_threadpool(_who, request), JSONResponse):
        return who
    left = await run_in_threadpool(get_keys().left_today, who)
    if left == 0:
        return _error(429, f"{who.name} has used today's {who.daily_tokens} tokens",
                      "insufficient_quota", "insufficient_quota")
    return who


async def _place(model: str, who: Person) -> tuple[Job, dict[str, Any] | None] | JSONResponse:
    """The served job that answers `model`, the least waited on, and the
    adapter `<base>:<adapter>` attaches for this request only (Q5), if `who`
    may prompt it (D42)."""
    from daemon.api.artefact import attachable
    from daemon.api.orchestrator import get_queue, get_serving

    serving = get_serving()
    everything = served(await run_in_threadpool(get_queue().all))
    jobs = [j for j in everything if j.model_name == model]
    adapter: dict[str, Any] | None = None
    if not jobs and ":" in model:
        base, _, adapter_id = model.rpartition(":")
        jobs = [j for j in everything if j.model_name == base]
        found = await run_in_threadpool(attachable, base, adapter_id) if jobs else []
        found = [f for f in found if may_prompt(f[0], who)]
        if jobs and not found:
            return _error(
                404, f"`{adapter_id}` is not a finished adapter over `{base}`. "
                     "GET /v1/models lists the ones that can be attached.",
                "invalid_request_error", "model_not_found")
        if found:
            adapter = {"id": found[0][0].job_id, "alpha": found[0][1]}
    if not jobs:
        return _error(
            404, f"The model `{model}` is not being served. GET /v1/models lists "
                 "what is; a job with mode=generate and serve=true serves one.",
            "invalid_request_error", "model_not_found")
    # One that can answer before one that cannot, then the least waited on: a
    # tie went to the copy submitted first, even asleep (review, 2026-11-08).
    return min(jobs, key=lambda j: (READINESS.index(_status(j)), serving.waiting(j.job_id))), adapter


async def _hold(who: Person, wanted: int) -> Any:
    """`wanted` tokens set aside from `who`'s day until answered, or the 429.

    No more than is left of a day's quota: the last request of the day is cut
    short rather than allowed to run past it, and requests sent at once share
    what is left rather than each spending it. None on a pool with no quotas.
    """
    from daemon.api.orchestrator import get_keys

    hold = await run_in_threadpool(get_keys().reserve, who, wanted)
    if hold is not None and hold.tokens == 0:
        return _error(429, f"{who.name}'s requests in progress hold what is left of today's "
                           f"{who.daily_tokens} tokens", "insufficient_quota", "insufficient_quota")
    return hold


@router.post("/v1/chat/completions")
async def chat_completions(body: ChatBody, request: Request) -> Any:
    from daemon.api.orchestrator import get_keys, get_serving

    if isinstance(who := await _person(request), JSONResponse):
        return who
    if body.n != 1:
        return _error(400, "n above 1 is not supported", "invalid_request_error")
    choice = (body.model_extra or {}).get("tool_choice")
    if choice not in (None, "auto", "none"):
        return _error(400, f"tool_choice {json.dumps(choice)} is not supported: nothing here "
                           "makes a model call a tool; send auto or none",
                      "invalid_request_error", param="tool_choice")
    offer: list[dict[str, Any]] = []
    names: set[str] = set()
    if body.tools and choice != "none":
        given = tools.offered(body.tools)
        if isinstance(given, str):
            return _error(400, given, "invalid_request_error", param="tools")
        offer, names = given
    if body.logprobs:
        return _error(400, "logprobs are not supported", "invalid_request_error")
    if (asked := _not_honoured(body)) is not None:
        return _error(400, f"{asked} is not supported", "invalid_request_error")
    messages = [_message(m) for m in body.messages]
    size = sum(len(m["content"]) + len(json.dumps(m.get("tool_calls", ""))) for m in messages)
    if size + len(json.dumps(offer)) > MAX_PROMPT_CHARS:
        return _error(400, f"the messages are over {MAX_PROMPT_CHARS} characters",
                      "invalid_request_error", "context_length_exceeded")

    serving = get_serving()
    if isinstance(placed := await _place(body.model, who), JSONResponse):
        return placed
    job, adapter = placed

    stop = [body.stop] if isinstance(body.stop, str) else list(body.stop or [])
    wanted = body.max_completion_tokens or body.max_tokens or DEFAULT_MAX_TOKENS
    keys = get_keys()
    if isinstance(hold := await _hold(who, wanted), JSONResponse):
        return hold
    payload = {
        "messages": messages,
        "max_tokens": hold.tokens if hold is not None else wanted,
        "temperature": DEFAULT_TEMPERATURE if body.temperature is None else body.temperature,
        "top_p": DEFAULT_TOP_P if body.top_p is None else body.top_p,
        "stop": [s for s in stop if s],
        "seed": body.seed,
        # What the placement was sized for (the key-value cache is part of the
        # plan), so the stage refuses a prompt the plan never budgeted.
        "context": job.seq_len,
        **({"adapter": adapter} if adapter else {}),
        # In the model's own template, on the first stage.
        **({"tools": offer} if offer else {}),
    }
    try:
        ask = serving.ask(job.job_id, payload, who.key_id)
    except Busy as exc:
        keys.release(hold)
        return _error(429, str(exc), "rate_limit_error", "queue_full")
    ask.hold = hold
    created = int(time.time())
    log.info("chat request", request=ask.id, job_id=job.job_id, model=body.model,
             stream=body.stream, messages=len(messages),
             # Not an address: who used a model is not this log's to keep.
             key="anyone" if who.key_id.startswith("at:") else who.key_id,
             adapter=adapter["id"] if adapter else "")

    watch = asyncio.create_task(_hung_up(request, ask))
    if not body.stream:
        text: list[str] = []
        try:
            async for e in _events(ask):
                if e.get("event") == "token":
                    text.append(str(e.get("text", "")))
                    continue
                if e.get("error"):
                    return _error(int(e.get("status", 500)), str(e["error"]),
                                  "server_error" if int(e.get("status", 500)) >= 500
                                  else "invalid_request_error", e.get("code"))
                said, calls = tools.parse("".join(text), names) if names else ("".join(text), [])
                message: dict[str, Any] = {"role": "assistant", "content": said}
                if calls:
                    message = {"role": "assistant", "content": said.strip() or None,
                               "tool_calls": [c.openai() for c in calls]}
                return {
                    "id": ask.id, "object": "chat.completion", "created": created,
                    "model": body.model,
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls" if calls else str(e.get("finish", "stop")),
                        "message": message,
                    }],
                    "usage": _usage(e),
                }
        finally:
            watch.cancel()
            serving.drop(ask)
            keys.release(hold)
        return _error(500, "the answer ended without a reason", "server_error")

    # A refusal that comes before any text is still a status code, not a stream
    # that opens and then apologises: wait for the first thing the stage says.
    events = _events(ask)
    try:
        first = await anext(events)
    except BaseException:
        serving.drop(ask)
        keys.release(hold)
        raise
    finally:
        watch.cancel()
    if first.get("event") == "answered" and first.get("error"):
        serving.drop(ask)
        keys.release(hold)
        status = int(first.get("status", 500))
        return _error(status, str(first["error"]),
                      "server_error" if status >= 500 else "invalid_request_error",
                      first.get("code"))
    want_usage = bool(body.stream_options and body.stream_options.include_usage)

    held = tools.ToolStream(names) if names else None

    async def stream() -> AsyncIterator[str]:
        try:
            yield _chunk(ask, body.model, created, {"role": "assistant", "content": ""})
            e = first
            while True:
                if e.get("event") == "token":
                    piece = str(e.get("text", ""))
                    if held is not None:
                        piece = held.push(piece)
                    if piece:
                        yield _chunk(ask, body.model, created, {"content": piece})
                elif e.get("error"):
                    # Mid-answer there is no status left to send; OpenAI's own
                    # servers put the error object in the stream.
                    yield "data: " + json.dumps({"error": {
                        "message": str(e["error"]), "type": "server_error",
                        "param": None, "code": None}}) + "\n\n"
                    break
                else:
                    finish = str(e.get("finish", "stop"))
                    if held is not None:
                        rest, calls = held.finish()
                        if rest:
                            yield _chunk(ask, body.model, created, {"content": rest})
                        if calls:
                            yield _chunk(ask, body.model, created, {
                                "tool_calls": [c.openai(i) for i, c in enumerate(calls)]})
                            finish = "tool_calls"
                    yield _chunk(ask, body.model, created, {}, finish)
                    if want_usage:
                        yield "data: " + json.dumps({
                            "id": ask.id, "object": "chat.completion.chunk",
                            "created": created, "model": body.model, "choices": [],
                            "usage": _usage(e),
                        }) + "\n\n"
                    break
                e = await anext(events)
            yield "data: [DONE]\n\n"
        finally:
            # Reached when the client hangs up as well: the stage is told on
            # its next report and stops spending a pipeline on nobody.
            serving.drop(ask)
            keys.release(hold)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={
        "cache-control": "no-cache", "x-accel-buffering": "no",
    })


def _text_chunk(ask: Ask, model: str, created: int, text: str,
                finish: str | None = None) -> str:
    return "data: " + json.dumps({
        "id": ask.id, "object": "text_completion", "created": created, "model": model,
        "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish}],
    }) + "\n\n"


@router.post("/v1/completions")
async def completions(body: CompletionBody, request: Request) -> Any:
    """A prompt continued as it is: no chat template, special tokens added as
    the tokenizer adds them to any text. Otherwise the chat route's line, quota
    and placement, so a model is shared the same whichever door is used."""
    from daemon.api.orchestrator import get_keys, get_serving

    if isinstance(who := await _person(request), JSONResponse):
        return who
    if (asked := _not_honoured(body)) is not None:
        return _error(400, f"{asked} is not supported", "invalid_request_error")
    prompt = body.prompt if isinstance(body.prompt, str) else body.prompt[0]
    if len(prompt) > MAX_PROMPT_CHARS:
        return _error(400, f"the prompt is over {MAX_PROMPT_CHARS} characters",
                      "invalid_request_error", "context_length_exceeded")
    if not prompt:
        return _error(400, "the prompt is empty", "invalid_request_error", param="prompt")
    serving = get_serving()
    if isinstance(placed := await _place(body.model, who), JSONResponse):
        return placed
    job, adapter = placed
    wanted = body.max_tokens or 16
    keys = get_keys()
    if isinstance(hold := await _hold(who, wanted), JSONResponse):
        return hold
    stop = [body.stop] if isinstance(body.stop, str) else list(body.stop or [])
    payload = {
        "prompt": prompt,
        "max_tokens": hold.tokens if hold is not None else wanted,
        "temperature": DEFAULT_TEMPERATURE if body.temperature is None else body.temperature,
        "top_p": DEFAULT_TOP_P if body.top_p is None else body.top_p,
        "stop": [s for s in stop if s],
        "seed": body.seed,
        "context": job.seq_len,
        **({"adapter": adapter} if adapter else {}),
    }
    try:
        ask = serving.ask(job.job_id, payload, who.key_id)
    except Busy as exc:
        keys.release(hold)
        return _error(429, str(exc), "rate_limit_error", "queue_full")
    ask.hold = hold
    created = int(time.time())
    log.info("completion request", request=ask.id, job_id=job.job_id, model=body.model,
             stream=body.stream,
             key="anyone" if who.key_id.startswith("at:") else who.key_id,
             adapter=adapter["id"] if adapter else "")
    echo = prompt if body.echo else ""

    def refused(e: dict[str, Any]) -> JSONResponse:
        status = int(e.get("status", 500))
        return _error(status, str(e["error"]),
                      "server_error" if status >= 500 else "invalid_request_error", e.get("code"))

    watch = asyncio.create_task(_hung_up(request, ask))
    if not body.stream:
        text = [echo]
        try:
            async for e in _events(ask):
                if e.get("event") == "token":
                    text.append(str(e.get("text", "")))
                    continue
                if e.get("error"):
                    return refused(e)
                return {
                    "id": ask.id, "object": "text_completion", "created": created,
                    "model": body.model,
                    "choices": [{"index": 0, "text": "".join(text), "logprobs": None,
                                 "finish_reason": str(e.get("finish", "stop"))}],
                    "usage": _usage(e),
                }
        finally:
            watch.cancel()
            serving.drop(ask)
            keys.release(hold)
        return _error(500, "the answer ended without a reason", "server_error")

    # As the chat route: a refusal before any text is a status, not a stream.
    events = _events(ask)
    try:
        first = await anext(events)
    except BaseException:
        serving.drop(ask)
        keys.release(hold)
        raise
    finally:
        watch.cancel()
    if first.get("event") == "answered" and first.get("error"):
        serving.drop(ask)
        keys.release(hold)
        return refused(first)
    want_usage = bool(body.stream_options and body.stream_options.include_usage)

    async def stream() -> AsyncIterator[str]:
        try:
            if echo:
                yield _text_chunk(ask, body.model, created, echo)
            e = first
            while True:
                if e.get("event") == "token":
                    yield _text_chunk(ask, body.model, created, str(e.get("text", "")))
                elif e.get("error"):
                    yield "data: " + json.dumps({"error": {
                        "message": str(e["error"]), "type": "server_error",
                        "param": None, "code": None}}) + "\n\n"
                    break
                else:
                    yield _text_chunk(ask, body.model, created, "", str(e.get("finish", "stop")))
                    if want_usage:
                        yield "data: " + json.dumps({
                            "id": ask.id, "object": "text_completion", "created": created,
                            "model": body.model, "choices": [], "usage": _usage(e),
                        }) + "\n\n"
                    break
                e = await anext(events)
            yield "data: [DONE]\n\n"
        finally:
            serving.drop(ask)
            keys.release(hold)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={
        "cache-control": "no-cache", "x-accel-buffering": "no",
    })
