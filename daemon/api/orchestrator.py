"""Orchestrator endpoints: workers register and heartbeat, users submit jobs.

Steps 1 to 3 of the lifecycle in `docs/design/ARCHITECTURE.md` §4, plus as much of
step 5 as the workers themselves report. Not staging, outer sync or settlement,
and deliberately not auth or credits: those are real requirements, and stubbing
them here would make the surface look finished when the accounting behind it does
not exist.

Running is observed, not driven. Nothing dispatches a plan; a job becomes RUNNING
because a worker forwarded its trainer's output, and stays PLANNED forever if no
one picks it up. That is the honest reading of a system with no dispatcher yet.

Kept in its own router rather than added to `server.py`, which is already 3200
lines of the inference-era surface.

Jobs, their curves and their credits are persisted when a database path is
given, and held only in memory when it is not. **Workers are never persisted.**
One institution runs one orchestrator (D9) and a worker is recoverable in one
heartbeat interval, so a stored worker row would only ever be a claim that a
machine is present when nothing has heard from it since before the restart.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import hashlib
import hmac
import importlib.util
import itertools
import json
import os
import re
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import AfterValidator, BaseModel, Field
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from daemon import problems
from daemon.accounting.commit import MAX_WINDOWS as MAX_CLAIM_WINDOWS
from daemon.accounting.commit import CommitError, Evidence
from daemon.accounting.credits import INSUFFICIENT_CREDIT, MAX_OVERDRAFT_CREDITS
from daemon.api import auth, events
from daemon.api.keys import Keys
from daemon.data import prepare as corpora
from daemon.data import spans
from daemon.data.source import DatasetError, DatasetSpec
from daemon.data.store import Corpus
from daemon.evals.evaluator import MicroEvalReport
from daemon.models import election, identity, roles, succession
from daemon.models import pool as pools
from daemon.models.adapter import MAX_ADAPTER_BYTES, AdapterError
from daemon.models.diloco import SyncError, stage_part_to
from daemon.models.generate import GenerateError, check_config_json
from daemon.models.merger import MergeError
from daemon.models.profiler import QUANTISED_DTYPES, ProfileError, profile_config
from daemon.net.endpoints import (
    LINK_KINDS,
    MAX_ENDPOINTS,
    dial_candidates,
    parse_endpoints,
)
from daemon.net.wire import MAX_FRAME, link_key
from daemon.node.workers import LINK_KEPT_S, WorkerRegistry, WorkerReport, wired_islands
from daemon.scheduler.dispatch import EVACUATION_WINDOW_S, Dispatcher
from daemon.scheduler.failure import NodeHealth
from daemon.scheduler.jobs import (
    TERMINAL,
    Job,
    JobNotDoneError,
    JobQueue,
    JobState,
    Link,
    NotJobMemberError,
    _NotOnDisk,
    accept_sync,
    close_peer_step,
    close_stalled_sync,
    merge_artefact_to,
    problem_now,
    settle_freezes,
    sync_fetch_to,
)
from daemon.scheduler.serving import EVENTS as SERVING_EVENTS
from daemon.scheduler.serving import Ask, Serving
from daemon.scheduler.topology import TIER_LAB, ModelProfile, Plan, TopologyError
from daemon.store.sqlite import Store
from daemon.utils.logging import audit, get_logger
from daemon.utils.text import printable

log = get_logger(__name__)

router = APIRouter()

# One institution, one orchestrator (D9). Module level so the router can be
# mounted without threading state through every call site.
_registry = WorkerRegistry()
_store: Store | None = None
_jobs = JobQueue(_registry)
_dispatcher = Dispatcher(_registry, _jobs)
# Requests for served models (Q2). In memory: a request lives as long as the
# connection that made it.
_keys = Keys()


def _count_usage(ask: Ask, event: dict[str, Any]) -> None:
    """An answered request is counted against whoever asked (Q4).

    The counts are the first stage's word, so they are held to what the
    request could have been: no more completion than it asked for, no more
    prompt tokens than it had bytes. Unclamped, 10^15 spent a day's quota, a
    negative count refunded it, and 2^63 failed the write (input review,
    2026-11-09).
    """
    def count(key: str, most: int) -> int:
        try:
            return max(0, min(int(event.get(key) or 0), most))
        except (TypeError, ValueError, OverflowError):
            return 0

    asked = ask.payload.get("max_tokens")
    most = asked if isinstance(asked, int) and asked > 0 else 8192
    prompt = len(json.dumps(ask.payload, default=str).encode())
    _keys.spend(ask.person, count("prompt_tokens", prompt), count("tokens", most), ask.hold)


_serving = Serving(answered=_count_usage)
# Which pool this is (D36). Not rebuilt by `reset_state`: a pool outlives its
# jobs, and whoever serves this router says where its key is kept.
_pool: pools.Pool | None = None
# The pool's signature over who is in it, kept until that changes (`_word`).
_roster_word: dict[str, Any] | None = None


def configure_pool(pool: pools.Pool | None) -> None:
    global _pool, _roster_word
    handed_back.clear()
    _pool = pool
    # A word about who is in the pool was the last pool's.
    _roster_word = None


def get_pool() -> pools.Pool:
    """This pool. One that lasts as long as the process if nobody configured
    one, which is what an orchestrator started without a key file is."""
    global _pool
    if _pool is None:
        _pool = pools.Pool.ephemeral()
    return _pool


def reset_state(
    db_path: str | None = None, max_overdraft: float = MAX_OVERDRAFT_CREDITS,
) -> None:
    """Rebuild every piece of orchestrator state.

    With a path, jobs and credits are restored from it; without one, everything
    starts empty. Tests call it with no path, which is also what makes each test
    independent of the last.
    """
    global _registry, _jobs, _store, _dispatcher, _serving, _keys
    _dispatcher.stop()
    if _store is not None:
        _store.close()
    _registry = WorkerRegistry()
    # Every token was minted for workers this orchestrator no longer knows.
    auth.reset()
    # And every subscriber was watching a pool that no longer exists.
    events.reset()
    # A caller's attempts were against that pool too. Without this a test that
    # exhausts a limit leaves the next file a minute of 429s.
    for limit in (_challenge_limit, _claim_limit, _invite_limit, _prove_limit):
        limit.reset()
    with _handover_asked_lock:
        _handover_asked.clear()
    global _corpus_pending, _replica
    with _corpus_lock:
        _corpus_claims.clear()
        _corpus_pending = 0
    # A copy on offer was of the database being closed.
    with _replica_lock:
        _replica = None
    _store = Store(db_path) if db_path else None
    if _store is not None:
        now = time.time()
        for row in _store.links(since=now - LINK_KEPT_S):
            _registry.restore_link(
                row["src"], row["dst"], row["mb_s"], via_addr=row["addr"],
                via_kind=row["kind"], port=row["port"], age_s=now - row["at"],
            )
    _jobs = JobQueue(_registry, _store, max_overdraft=max_overdraft)
    _dispatcher = Dispatcher(_registry, _jobs)
    _serving = Serving(answered=_count_usage)
    _keys = Keys(_store)


def pool_version() -> str:
    """The version every machine in this pool runs, or empty when unknown.

    The binary's coordinator is told its own version when it is started
    (`worker/src/coordinator.rs`), which is the pool's: the worker and the
    trainer it carries are that binary. A coordinator run from a checkout has
    no release to name and enforces nothing.
    """
    return os.environ.get("DSCP_POOL_VERSION", "").strip()


def get_registry() -> WorkerRegistry:
    return _registry


def get_queue() -> JobQueue:
    return _jobs


def get_serving() -> Serving:
    return _serving


def get_keys() -> Keys:
    return _keys


def get_store() -> Store | None:
    """The store, or None on an orchestrator that was given no database."""
    return _store


def get_dispatcher() -> Dispatcher:
    return _dispatcher


def start(db_path: str | None = None) -> Dispatcher:
    """Bring the orchestrator up: restore what was stored, start watching.

    Called by whatever process serves this router, and by nothing else.
    Deliberately not run at import or inside `create_app`: the test suite builds
    an app per test, and a background thread per test is a way to make a suite
    flaky rather than a way to test a loop. Tests call `Dispatcher.tick()`.
    """
    reset_state(db_path)
    # Anything the loop did, told to whoever is watching - from the dispatcher's
    # own thread, after `tick` returned and released the lock.
    _dispatcher.on_tick = _after_tick
    _dispatcher.start()
    log.info("orchestrator started", db=db_path or ":memory:")
    return _dispatcher


def term() -> int:
    """The term this coordinator serves at."""
    return _store.replica_state()[0] if _store is not None else 1


def last_roster() -> list[dict[str, Any]]:
    """The machines that were in the pool at the last copy of its state."""
    return _store.roster() if _store is not None else []


def took_over(pool: pools.Pool) -> None:
    """This machine coordinates in place of the one that made the pool (D37):
    the state it started on is the copy it kept, and its term is the claim's.
    Said in the audit trail, because it is who answers for the pool from here."""
    claim = pool.claim or {}
    if _store is not None:
        _store.raise_term(int(claim["term"]))
    _jobs.started_from_copy()
    audit().info("pool taken over", term=claim.get("term"),
                 ballots=len(claim.get("ballots", [])),
                 roster=len(claim.get("roster", {}).get("ids", [])))


def reclaimed() -> None:
    """This machine took the pool back from a stand-in (D37):
    the state it started on is the copy the stand-in handed back, which
    can be behind its machines: `_sync_store` may catch a job up."""
    _jobs.started_from_copy()


def stop() -> None:
    _dispatcher.stop()
    if _store is not None:
        _store.close()
    log.info("orchestrator stopped")


# ───────────────────────── request bodies ─────────────────────────
# Module level: FastAPI cannot resolve body models defined inside a function.


def _said(text: str) -> str:
    """A string a worker reports about itself, without control characters."""
    return printable(text, len(text))


class RegisterBody(BaseModel):
    node_id: str
    tier: int = Field(ge=1, le=2)
    vram_free_gb: float = Field(ge=0)
    vram_total_gb: float = 0.0
    tflops: float = 0.0
    # Each the worker's word, so bounded, and kept printable (`_said`): they
    # are stored with every registration and shown to anyone (UI review,
    # 2026-11-08).
    gpu_name: Annotated[str, Field(max_length=128), AfterValidator(_said)] = ""
    runtime: Annotated[str, Field(max_length=128), AfterValidator(_said)] = ""
    # The worker's own version. Checked against the pool's below; a worker
    # from before this field says nothing, which is itself an answer.
    version: str = Field(default="", max_length=40)
    # Reported, not taken from the HTTP connection: a worker behind NAT sees a
    # different source address than the one its peers must dial.
    host: Annotated[str, Field(max_length=255), AfterValidator(_said)] = ""
    port: int = 47600
    compute_capability: Annotated[str, Field(max_length=16), AfterValidator(_said)] = ""
    # D24. Which enrolled device this worker is. Optional, and checked rather
    # than believed: a pool with no keys leaves it empty and behaves exactly as
    # it did, which is what makes turning identity on unable to break a running
    # deployment.
    device_id: str = ""
    # Every interface that could carry the data plane: `{addr, kind, iface,
    # mbps}`. Empty from a worker too old to send it, which then gets exactly
    # the single-address link it always had.
    endpoints: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_ENDPOINTS)


class HeartbeatBody(BaseModel):
    node_id: str
    vram_free_gb: float | None = None
    # PAUSE_YIELD and its release (D18). Told to us, never inferred from timing.
    yielded: bool | None = None
    # Which guards fired: "battery", "thermal", "fullscreen", "gpu-busy", or
    # several joined by commas (#35). Free text on purpose - it is displayed,
    # never branched on, and a worker one release ahead must be able to name a
    # guard this orchestrator has not heard of rather than be rejected for it.
    yield_reason: str = Field(default="", max_length=120)
    # What `dscp storage` prints on that machine: free space and each folder's
    # size. Displayed, never branched on; `WorkerRegistry.set_storage` keeps
    # only the fields it knows.
    storage: dict[str, Any] | None = None
    # What is wrong on that machine now, by code (`daemon/problems.py`). A
    # worker from before this sends none, and what is kept is left as it was.
    problems: list[dict[str, Any]] | None = None
    # What ranks this machine as a coordinator (D37): `battery`, `boot_at`.
    standby: dict[str, Any] | None = None


class UnreachedBody(BaseModel):
    src: str
    dst: str


class LinkBody(BaseModel):
    src: str
    dst: str
    mb_s: float = Field(gt=0, description="measured throughput in MB/s, directional")
    port: int | None = Field(
        default=None, gt=0, lt=65536,
        description="the port the measurement went over, if it was one port (#34)",
    )
    # Which of `dst`'s advertised addresses the measurement reached, and what
    # kind of interface that is. Optional: a measurement without them is still a
    # throughput, it just cannot say it was the cable.
    via_addr: str = Field(default="", max_length=64)
    via_kind: str = Field(default="", max_length=16)


class CommitmentBody(BaseModel):
    """One stage's claim about one boundary activation (#33)."""

    step: int
    microbatch: int
    layers: list[int]
    dtype: str
    count: int
    norm: float
    indices: list[int]
    values: list[float]
    # What the micro-batch was made of (D20); checked by `Commitment.validate`.
    windows: list[int] = []
    corpus: str = ""
    width: int = 0


class VerdictBody(BaseModel):
    """What a verifier computed for a challenged microbatch.

    The evidence rather than the tensor. A real boundary activation is around a
    million floats, so posting it would be ~20 MB per spot-check and would turn
    a 1% sampling scheme into a bandwidth problem on the network this project
    exists to work around.
    """

    node_id: str = Field(description="whose claim was recomputed")
    step: int
    microbatch: int
    count: int
    norm: float
    at_indices: list[float]
    top_magnitudes: list[float]


class PortBody(BaseModel):
    """One probe: could `src` open a socket to `dst` on this port?

    Separate from a throughput measurement because the interesting answer is
    usually **no**, and there is no throughput to report for a port that refused
    the connection. A blocked result is also the only kind that constrains the
    solver - "open on 47600" alone says nothing about 47601.
    """

    src: str
    dst: str
    port: int = Field(gt=0, lt=65536)
    ok: bool


# What a worker forwards from its trainer. The events are the trainer's own JSON
# lines, passed through verbatim rather than reshaped by the supervisor: the
# supervisor would have to understand them to reshape them, and it does not need
# to. Bounded so one POST cannot hand the orchestrator an unbounded list.
class KeyBody(BaseModel):
    # Who the key is for. A label for the person who made it, shown in the list.
    name: str = Field(min_length=1, max_length=80)
    # Prompt and answer tokens a day, UTC; zero is no limit.
    daily_tokens: int = Field(0, ge=0)


class ProgressBody(BaseModel):
    node_id: str
    events: list[dict[str, Any]] = Field(default_factory=list, max_length=512)


class JobEvalBody(BaseModel):
    node_id: str = Field(min_length=1, max_length=80)
    eval_loss: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    perplexity: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    diverged: bool = False
    micro_eval: MicroEvalReport | None = None
    eval_duration_s: float = Field(default=0.0, ge=0.0, le=86400.0)


class JobEvalFailBody(BaseModel):
    node_id: str = Field(min_length=1, max_length=80)
    reason: str = Field(default="", max_length=1000)


class SubmitBody(BaseModel):
    model_name: str
    # The HuggingFace config.json verbatim. A few kilobytes of JSON is enough to
    # plan a job, so nothing is downloaded to decide whether it can run at all.
    config: dict[str, Any]
    dtype: str = "nf4"
    seq_len: int = 2048
    submitter_id: str | None = None
    pinned_first_k: int = 0
    steps: int = 24
    # More than one micro-batch is what makes a pipeline a pipeline: with one,
    # every stage waits for the one before it and P GPUs do the work of one.
    # It belongs to the job because `stage_schedule` is built from it, and two
    # stages that disagree deadlock.
    microbatches: int = 1
    batch: int = 2
    # Trades about 50% more compute for roughly a thirtieth of the activation
    # memory, which is what makes a long sequence fit a 6 GB card at all.
    gradient_checkpointing: bool = False
    # D12, revised 2026-08-30. The pool is declared public-data-only, so this
    # defaults to `public` and anything else is planned on lab machines alone -
    # labels travel forward with the activation, so every stage after the first
    # sees the submitter's text, and pinning the first k layers does not cover
    # that. Rejected here rather than silently downgraded: a job that says its
    # data is private and gets planned onto volunteer laptops is the failure
    # this exists to prevent.
    dataset_privacy: Literal["public", "private"] = "public"
    # Available to a public job too: an operator may want a run kept on the lab
    # machines for reasons that have nothing to do with the data.
    tier1_only: bool = False
    # A `daemon.data.source.DatasetSpec` as JSON, or absent for the
    # three-sentence smoke corpus. Validated here so a job that names an
    # unreadable dataset is refused at submission rather than discovered by
    # three machines that have already loaded a model.
    dataset: dict[str, Any] | None = None
    # Score the held-out set every N steps, and at the end. On the job because
    # every stage runs the pass in lockstep: one that disagreed about when would
    # block the pipeline on a frame nobody sends.
    eval_every: int = Field(0, ge=0)
    eval_batches: int = Field(4, ge=1, le=64)
    # What to recompute in backward. Neither mode is free; the measured
    # trade-offs are beside `profiler.RECOMPUTE_MLP_KEPT`.
    recompute: Literal["none", "mlp", "block"] = "none"
    # Run the head over this many positions at a time. The best trade in the
    # run: 13.2% of a stage's peak for 1.9% more time.
    loss_chunk: int = Field(0, ge=0)
    # What a training boundary sends (D32). `int8` is half the bytes of bf16 and
    # a quarter of float32 for an activation and its gradient; measured on this
    # project's models before it was offered. Inference ignores it: a generated
    # answer is exact, which is what makes it checkable. The default since O14
    # timed it over Wi-Fi on node-a and node-c: 38.6% less time a step, and
    # held-out loss inside the noise floor. `none` is the control arm.
    boundary_codec: Literal["none", "int8"] = "int8"
    # O4. Whether a stage keeps Adam's moments across an ordinary outer sync
    # (D33's default) or drops them every time, as it did before. Re-seeding
    # drops them either way. A knob because O4 cannot run against a constant.
    inner_moments: Literal["keep", "reset"] = "keep"
    # What an outer sync sends each way (D34): `int8` is the boundary codec's
    # layout, 0.53 of bf16's bytes. The global weights stay at full precision.
    # The default since a timed Wi-Fi run on node-a and node-c: a 135M
    # pre-train 24% shorter, held-out loss inside the noise floor (D34).
    sync_codec: Literal["none", "int8"] = "int8"
    # `auto` lets a wired island sync among itself (`docs/design/PEER_SYNC.md`).
    sync_path: Literal["hub", "auto"] = "hub"
    # D35. Whether a faster group takes more updates a step so it reaches the
    # barrier with the slowest. Off is the control arm Sprint I is measured
    # against, which is the only reason it is a knob.
    adapt_rates: bool = True
    # D21's two workloads. `lora` adapts a frozen base (D2); `pretrain` trains
    # the stage's own blocks and the artefact is the weights themselves.
    mode: Literal["lora", "pretrain", "generate"] = "lora"
    # `generate` serves the model rather than training it: each prompt is
    # answered by the pipeline, stage by stage, with a KV cache per stage, and
    # the text comes back in the job's `progress.outputs`. Prompts are shared
    # among data-parallel groups by index.
    prompts: list[str] = Field(default_factory=list, max_length=256)
    # Keep the model loaded and answer `/v1/chat/completions` until cancelled,
    # instead of answering `prompts` and ending (Q2). `max_new_tokens` and
    # `temperature` are then each request's to say.
    serve: bool = False
    max_new_tokens: int = Field(64, ge=1, le=4096)
    # 0 is greedy, which is what makes an answer reproducible and checkable.
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    # `random` is what makes `pretrain` a from-scratch run rather than continued
    # pre-training. Checked here, against `mode` and `dtype`, rather than left to
    # the trainer: the trainer discovers it after three machines have each
    # loaded a model, and the answer is the same either way.
    init: Literal["pretrained", "random"] = "pretrained"
    optimizer: Literal["adamw", "adamw8bit"] = "adamw"
    # Steps between DiLoCo outer syncs. Zero means "let the planner decide", which
    # is `DEFAULT_SYNC_EVERY` once there is a second group to average against.
    #
    # Submittable because 20 is only right for a small model. An outer step moves
    # one shard per group each way, so at 360M in bfloat16 and two groups it is
    # 2.9 GB, and a 2000-step run at 20 costs **290 GB** over the wire against 43
    # minutes of compute - network-bound by a factor of four. DiLoCo's whole claim
    # is that the sync is rare; the reference work uses hundreds of steps, not
    # twenty. Left at 20 by default because that is right for the models the
    # default was measured on, and wrong silently is what this field prevents.
    sync_every: int = Field(0, ge=0)
    max_missed_syncs: int = Field(2, ge=1)
    # Sprint E. `wsd` by default because cosine has to be told where the run
    # ends and, under D23, nothing knows: a job hibernates nightly and resumes
    # into whatever pool turns up. `decay_steps` is how an operator says where
    # the end is once there is one; 0 means the run holds at its peak.
    lr_schedule: Literal["wsd", "cosine"] = "wsd"
    decay_steps: int = Field(0, ge=0)
    # O1. Plain averaging at 0, which is D6's default and what Spike 10
    # measured better - on one synthetic problem. Bounded below 1: at 1 the
    # momentum never decays and the outer step integrates its own history
    # without bound.
    outer_momentum: float = Field(0.0, ge=0.0, lt=1.0)
    # Linear warmup. Zero keeps every existing job exactly as it was; a
    # from-scratch pre-training job wants it, and until now could not ask.
    warmup_steps: int = Field(0, ge=0)
    # The inner optimiser and the adapter (T9), at the trainer's own defaults:
    # every run was these, because no job could say otherwise. The adapter's
    # three are a LoRA's alone; a pre-train has no adapter to shape.
    lr: float = Field(1e-3, gt=0.0, le=1.0)
    weight_decay: float = Field(0.0, ge=0.0, le=1.0)
    lora_rank: int = Field(8, ge=1, le=1024)
    lora_alpha: int = Field(16, ge=1, le=4096)
    lora_dropout: float = Field(0.0, ge=0.0, lt=1.0)


# ───────────────────────── workers ─────────────────────────


def _turned_away(request: Request, name: str, code: str, **fields: str) -> None:
    """Keep a refusal at the door where the pool's owner will see it.

    The name is whatever the request said, from a machine that proved nothing:
    cut to what a name can be before it is put in a sentence on a page.
    """
    name = "".join(c for c in name[:64] if c.isprintable()) or "(no name)"
    address = _caller(request)
    _registry.note_refused(
        name, address, problems.say(code, name=name, address=address, **fields),
    )


def _named(request: Request, name: str) -> None:
    """Refuse a name that is not a machine's (D4), where both owners see it."""
    try:
        auth.check_name(name)
    except HTTPException:
        _turned_away(request, name, "machine-name")
        raise


def _not_refused(row: dict[str, Any] | None, name: str = "") -> None:
    """Stop a machine the pool's owner has refused, in the catalogue's words.

    Asked wherever a key or a name buys a token - enrolling, resuming,
    registering - since a refusal that held at only one of them would be an
    eviction again: the token goes and the key buys another.
    """
    if row is None or not row.get("refused_at"):
        return
    said = problems.say("device-refused", name=name or str(row["node_id"] or row["device_id"]))
    log.info("refused device turned away", device_id=row["device_id"], node_id=row["node_id"])
    raise HTTPException(
        status_code=403, detail=said["sentence"], headers={"x-dscp-refused": "1"},
    )


def _owner(request: Request) -> bool:
    try:
        auth.require_operator(request)
    except HTTPException:
        return False
    return True


@router.post("/workers/register")
def register_worker(body: RegisterBody, request: Request) -> dict[str, Any]:
    """Join the pool, and be given the token every other route wants.

    The one place the enrolment secret is accepted. Without this a host on the
    LAN could register as a Tier 1 anchor and be planned into pipelines, which
    means receiving other students' activations - the reconstruction risk D12
    exists to bound - or re-register a known `node_id` to overwrite the `host`
    and `port` peers are told to dial, which is a MITM on the activation stream.
    """
    _named(request, body.node_id)
    # A machine that joined with an invitation holds no shared secret. It
    # proved its key at `/devices/enrol` or `/devices/resume` and was given a
    # token bound to its name, and that token is what it registers with (D36).
    # Its tier is then the one on its device record - the invitation's, or what
    # the pool's owner set since - and not whatever the request says: D16 sizes
    # a job against Tier 1 alone, so a laptop does not get to promote itself.
    # One version per pool (4.7). The frame header carries no version, so a
    # stage talking to one from another release fails as `FrameTooLarge`, in
    # the middle of a job and far from the cause. Said here instead, before the
    # machine is in the pool, with the command that fixes it.
    if _store is not None:
        # By its key when it says which, and by its name either way: a
        # refused machine that leaves its key out is still that machine.
        if body.device_id:
            _not_refused(_store.device(body.device_id), body.node_id)
        _not_refused(_store.device_by_node(body.node_id), body.node_id)
    pool = pool_version()
    if pool and body.version != pool:
        mine = body.version or "a version from before it said"
        said = problems.say("version-differs", pool=pool, mine=mine)
        _turned_away(request, body.node_id, "joiner-version", pool=pool, mine=mine)
        raise HTTPException(
            status_code=409,
            detail=f"{said['sentence']} On this machine: {said['remedy']}",
            headers={"x-dscp-pool-version": pool},
        )
    tier = body.tier
    if auth.token_node(auth.presented(request)) == body.node_id:
        row = _store.device_by_node(body.node_id) if _store is not None else None
        if row is not None:
            tier = int(row["tier"] or 2)
    else:
        try:
            auth.require_enrolment(request)
        except HTTPException:
            _turned_away(request, body.node_id, "joiner-refused")
            raise
    try:
        report = WorkerReport(
            node_id=body.node_id, tier=tier, vram_free_gb=body.vram_free_gb,
            vram_total_gb=body.vram_total_gb, tflops=body.tflops,
            gpu_name=body.gpu_name, runtime=body.runtime, version=body.version,
            host=body.host, port=body.port,
            compute_capability=body.compute_capability,
            endpoints=parse_endpoints(body.endpoints),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _registry.register(report)
    # A session opens here because this is the only moment a machine says "I am
    # here" rather than "I am still here". An already-open session for the same
    # node is closed as `rejoined`: a worker re-registers after every job, and
    # without that a laptop would accumulate one open session per job and count
    # a single afternoon several times over.
    if _store is not None:
        session_id = _store.open_session(
            report.node_id, time.time(), tier=report.tier, gpu_name=report.gpu_name,
        )
        # D24. A session belongs to a laptop, not to a label, and this is the
        # moment the two are known together: the worker sends the `device_id` it
        # enrolled, and without it the session is attributable to nobody.
        #
        # The claim is **checked, not believed**: a body that names a device is
        # a body anyone can write, and a session credited to somebody else's
        # device is credit taken from them. An unknown device, or one whose
        # `node_id` is not this one, leaves the session unbound - which is what
        # a pool with no enrolled keys looks like anyway.
        #
        # **What this check is worth, exactly**: it binds a session to a device
        # only when the caller already registered as that device's own
        # `node_id`, so it stops the naive claim and nothing stronger. Anyone
        # holding the enrolment secret can still register under another node's
        # label, which is the pre-existing fact that `node_id` is not a
        # credential and is the whole reason this layer exists. A device that
        # wants the strong guarantee proves its key at `/devices/resume`;
        # tightening registration itself is a separate change to a route every
        # deployed worker already calls.
        if body.device_id:
            row = _store.device(body.device_id)
            if row is not None and str(row["node_id"] or "") == report.node_id:
                _store.bind_session(session_id, body.device_id)
            else:
                log.warning(
                    "a worker claimed a device that is not its own",
                    node_id=report.node_id, device_id=body.device_id,
                )
    _publish_cluster(f"{report.node_id} joined")
    return {
        # The credential for every other route, bound to this node. Minted here
        # rather than stored, so there is no table to keep, restore or expire.
        "token": auth.mint(body.node_id),
        # What this worker's probe listener checks and its prober presents. At
        # registration so both ends of any probe already hold it.
        "probe_token": auth.probe_secret(),
        "node_id": report.node_id, "tier": report.tier, "registered": True,
        # What every machine here runs; empty when this coordinator was not
        # told (run from a checkout), and nothing is then enforced.
        "pool_version": pool,
    }


@router.post("/workers/heartbeat")
def worker_heartbeat(body: HeartbeatBody, request: Request) -> dict[str, Any]:
    auth.verify_worker(request, body.node_id)
    before = _face(body.node_id)
    try:
        if body.yielded is not None:
            _registry.set_yielded(body.node_id, body.yielded, body.yield_reason)
        _registry.heartbeat(body.node_id, vram_free_gb=body.vram_free_gb)
        if body.storage is not None:
            _registry.set_storage(body.node_id, body.storage)
        if body.problems is not None:
            _registry.set_problems(body.node_id, problems.reported(body.problems))
        if body.standby is not None:
            _registry.set_standby(body.node_id, body.standby)
    except KeyError as exc:
        # 409, not 404: the worker exists, it just has not told us what it is.
        # The correct response is to register, which a 404 would not suggest.
        raise HTTPException(
            status_code=409, detail=f"{body.node_id} must register before heartbeating"
        ) from exc
    # Said when it changes, not on every beat: a pause, a battery, a problem.
    # With the stream open a page asks only every 30 s (U4).
    if _face(body.node_id) != before:
        _publish_cluster(f"{body.node_id} changed")
    health, why = _registry.health_of(body.node_id)
    return {"node_id": body.node_id, "health": health.value, "yield_reason": why}


def _known_peer(node_id: str) -> None:
    """A link or a port is to a machine that is here.

    Any name was taken, at a worker's request rate, and nothing took one
    away: about 100 entries a second into the registry and the store (D15).
    A probe that finished as its peer left is told so and records nothing.
    """
    if _registry.report(node_id) is None:
        raise HTTPException(status_code=404, detail=f"no worker {node_id}")


@router.post("/workers/link")
def record_link(body: LinkBody, request: Request) -> dict[str, Any]:
    # Bound to `src`: a fabricated measurement feeds `_order_by_link` and
    # `_link_owners` directly, so a node that could report links it is not an
    # end of could steer the solver's whole topology.
    auth.verify_worker(request, body.src)
    if body.via_kind and body.via_kind not in LINK_KINDS:
        raise HTTPException(status_code=422, detail=f"via_kind must be one of {LINK_KINDS}")
    _known_peer(body.dst)
    _registry.record_link(
        body.src, body.dst, body.mb_s, body.port,
        via_addr=body.via_addr, via_kind=body.via_kind,
    )
    # What the registry kept, which is not always this report: a lower reading
    # over the same path keeps the recent best.
    if _store is not None and (kept := _registry.path(body.src, body.dst)) is not None:
        _store.save_link(
            body.src, body.dst, kept.mb_s, addr=kept.addr, kind=kept.kind, port=body.port,
            at=time.time() - (time.monotonic() - kept.at),
        )
    return {"src": body.src, "dst": body.dst, "mb_s": body.mb_s, "port": body.port,
            "via_addr": body.via_addr, "via_kind": body.via_kind}


@router.post("/workers/unreached")
def record_unreached(body: UnreachedBody, request: Request) -> dict[str, Any]:
    """`src` probed `dst` and no path answered as it (S11): closed, until measured.

    Bound to `src` as `/workers/link` is: a node that could report pairs it is
    not an end of could close every path but its own.
    """
    auth.verify_worker(request, body.src)
    _known_peer(body.dst)
    _registry.record_unreached(body.src, body.dst)
    return {"src": body.src, "dst": body.dst, "reached": False}


@router.get("/workers/{node_id}/probe-targets")
def probe_targets(node_id: str, request: Request) -> dict[str, Any]:
    """Peers this worker should measure its link to, and every address of each.

    Asked for by an idle worker. Never a peer holding a stage, and never a pair
    measured in the last ten minutes, so probing settles rather than competing
    with training for the air. The worker probes each address it can reach,
    fastest first, and reports the best through `/workers/link`.
    """
    auth.verify_worker(request, node_id)
    if _registry.report(node_id) is None:
        raise HTTPException(status_code=409, detail=f"{node_id} must register first")
    targets = _registry.probe_targets(node_id, busy=_jobs.busy_nodes())
    return {
        "node_id": node_id,
        "targets": [
            {
                "node_id": r.node_id,
                "host": r.host,
                # The probe listener sits one below the data plane's base port,
                # so it never collides with a stage's `base + j`.
                "probe_port": r.port - 1,
                "candidates": [
                    c.as_dict()
                    for c in dial_candidates(r.endpoints, r.host, r.port - 1)
                ],
            }
            for r in targets
        ],
    }


# One per process. A worker that reaches this orchestrator over a second path
# compares it, so a different orchestrator answering on the same wire is never
# mistaken for this one.
_INSTANCE = uuid.uuid4().hex


@router.get("/endpoints")
def orchestrator_endpoints() -> dict[str, Any]:
    """Every address this orchestrator answers on.

    For the heavy transfers: an outer step moves a whole model per group, and a
    worker whose only route here is Wi-Fi sends it through the air even when a
    cable joins the two machines. A worker keeps whichever of these it reaches
    *through its own wired interface* and sends shards and checkpoints there,
    falling back to its ordinary URL on any error. Which addresses are wired is
    the worker's to decide - it knows its interfaces and this process does not -
    so the list is unfiltered apart from loopback.

    Open, like `/workers`, which already names every worker's address.
    """
    import psutil

    addrs: list[str] = []
    for nics in psutil.net_if_addrs().values():
        for a in nics:
            if a.family.name not in ("AF_INET", "AF_INET6"):
                continue
            addr = a.address.split("%", 1)[0]
            if addr in ("127.0.0.1", "::1") or addr in addrs:
                continue
            addrs.append(addr)
    return {"instance": _INSTANCE, "addrs": addrs}


@router.get("/workers/links")
def list_links() -> dict[str, Any]:
    """Every measured link, what carried it, and the wired islands they form.

    An island is a set of machines joined to each other by measured wired
    links. A pipeline kept inside one runs at cable speed; one that straddles
    two runs at the speed of the air between them.
    """
    now = time.monotonic()
    paths = _registry.paths()
    return {
        "links": [
            {
                "src": src, "dst": dst, "mb_s": round(p.mb_s, 2),
                "via_addr": p.addr, "kind": p.kind,
                "age_s": round(now - p.at, 1),
            }
            for (src, dst), p in sorted(paths.items())
        ],
        "islands": wired_islands(paths),
    }


class ReachBody(BaseModel):
    """The ports a machine is listening on and wants dialled back."""

    ports: list[int] = Field(min_length=1, max_length=4)
    # False from a machine asking again from another of its addresses: what
    # was learned about the earlier ones in this round is kept.
    first: bool = True


# What a machine may ask to have dialled: the probe port and the data plane's.
# A card k above the first has the same block 30 * k higher (O15), so the
# window follows the port the machine registered, not a constant.
REACH_PORTS = range(47599, 47621)
REACH_TIMEOUT_S = 2.0


def _dials(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=REACH_TIMEOUT_S):
            return True
    except OSError:
        return False


@router.post("/workers/{node_id}/reachable")
def dial_back(node_id: str, body: ReachBody, request: Request) -> dict[str, Any]:
    """Dial the machine that asks, on the ports it names, and say what answered.

    A machine cannot see its own firewall from inside. It listens, asks this,
    and is told whether a connection from outside arrived (Sprint O): if not it
    says so in its own words, and the planner makes it the end of each link
    that dials (`WorkerRegistry.set_dialable`).

    **Only the address the request came from, and only DSCP's own ports.** A
    route that dialled an address or a port the caller chose would be a port
    scanner lent to anyone with a worker's token.
    """
    node = auth.verify_worker(request, node_id)
    host = request.client.host if request.client else ""
    if not host:
        raise HTTPException(status_code=422, detail="cannot tell where this request came from")
    registered = _registry.report(node)
    allowed = range(registered.port - 1, registered.port + 21) if registered is not None else REACH_PORTS
    if any(p not in allowed for p in body.ports):
        raise HTTPException(
            status_code=422,
            detail=f"only ports {allowed.start} to {allowed.stop - 1} are dialled back",
        )
    seen = {p: _dials(host, p) for p in dict.fromkeys(body.ports)}
    try:
        _registry.set_dialable(node, seen, host, body.first)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"address": host, "ports": {str(p): ok for p, ok in seen.items()}}


@router.post("/workers/port")
def record_port(body: PortBody, request: Request) -> dict[str, Any]:
    """Whether one machine can reach another on one port (#34).

    Reachability was modelled per pair, and the three-machine pool showed why
    that is not enough: `node-b -> node-a` works on 47600 and nowhere else.
    Recorded as a plain pair, the solver could place that pair at boundary 1,
    which binds 47601, and the stage would hang on connect - so the link was
    deliberately not recorded at all, which threw away a link that works.
    """
    # Bound to `src` for the same reason `/workers/link` is, and a little more
    # sharply: a node able to report ports it is not an end of could mark every
    # other pair blocked and have the solver route every boundary through
    # itself.
    auth.verify_worker(request, body.src)
    _known_peer(body.dst)
    _registry.record_port(body.src, body.dst, body.port, body.ok)
    return {"src": body.src, "dst": body.dst, "port": body.port, "ok": body.ok}


@router.get("/workers")
def list_workers(request: Request) -> dict[str, Any]:
    views = _registry.snapshot()
    now = time.time()
    idle = _jobs.idle_reasons(views)
    return {
        "count": len(views),
        # Machines turned away at the door in the last hour. The owner's alone:
        # a name and an address a stranger typed are not for every reader of an
        # open route, and only the owner can do anything about them.
        "refused": _registry.refused() if _owner(request) else [],
        "dispatchable": sum(1 for v in views if v.dispatchable),
        "unmeasured_links": len(_registry.unmeasured_pairs()),
        "workers": [
            {
                "node_id": v.report.node_id,
                "tier": v.report.tier,
                "anchor_suggestion": roles.suggests_anchor(
                    has_battery=(facts := _registry.standby_of(v.report.node_id)).get("battery"),
                    wired=any(e.kind == "wired" for e in v.report.endpoints),
                    uptime_s=(now - facts["boot_at"]) if facts.get("boot_at") else None,
                ),
                "vram_free_gb": v.report.vram_free_gb,
                # Free alone cannot say whether a machine is busy or small. A
                # lab GPU with 3 GB free of 6 is somebody using it; a laptop
                # with 3 GB free of 4 is a laptop.
                "vram_total_gb": v.report.vram_total_gb,
                "gpu_name": v.report.gpu_name,
                "compute_capability": v.report.compute_capability,
                "version": v.report.version,
                # What that machine says is wrong with it now, from the one
                # catalogue (`daemon/problems.py`). Empty when nothing is.
                "problems": _registry.problems_of(v.report.node_id),
                # Whether the coordinator could dial it back: null until it asks.
                "dialable": _registry.dialable_of(v.report.node_id),
                # Its disk, as `dscp storage` shows it there; null until the
                # machine has measured.
                "storage": _registry.storage_of(v.report.node_id),
                # Its link to the coordinator in MB/s, from its sync uploads;
                # null until one big enough to time (O16).
                "uplink_mb_s": (
                    round(up, 3) if (up := _registry.uplink_of(v.report.node_id)) is not None
                    else None
                ),
                # Where peers dial, which is not where the HTTP request came
                # from. Shown because an unreachable address is the failure that
                # looks most like a network fault and is not one.
                "host": v.report.host,
                "port": v.report.port,
                # Every interface it advertised, so "is the cable seen at all"
                # is answerable from the API before any job runs.
                "endpoints": [
                    {"addr": e.addr, "kind": e.kind, "iface": e.iface, "mbps": e.mbps}
                    for e in v.report.endpoints
                ],
                "health": v.health.value,
                # Why it stepped aside, when it did. The issue this closes asks
                # for a machine that yielded to read differently from one that
                # died, and "yielded" alone does not manage that on its own.
                "yield_reason": v.yield_reason,
                "dispatchable": v.dispatchable,
                # Why it has no work, or null while it holds a stage (F20):
                # one of `jobs.IDLE_REASONS`.
                "idle_reason": idle.get(v.report.node_id),
                "phi": round(v.phi, 2),
                "seconds_since_heartbeat": round(v.seconds_since_heartbeat, 1),
            }
            for v in views
        ],
    }


@router.get("/workers/{node_id}/assignment")
def worker_assignment(node_id: str, request: Request) -> dict[str, Any]:
    auth.verify_worker(request, node_id)
    """What this worker should run, if anything.

    Polled rather than pushed: a worker knows when it is ready to ask, and the
    orchestrator does not have to hold a connection open to every laptop on
    campus. `assigned: false` is the normal answer and is not an error.
    """
    if _registry.report(node_id) is None:
        raise HTTPException(
            status_code=409, detail=f"{node_id} must register before asking for work"
        )
    eval_job = _jobs.eval_assignment_for(node_id)
    if eval_job is not None:
        try:
            lora_cfg = _jobs.adapter_config(eval_job)
            lora_rank = int(lora_cfg["r"])
            lora_alpha = int(lora_cfg["lora_alpha"])
            targets = set(lora_cfg.get("target_modules", []))
            attn_targets = {"q_proj", "v_proj", "qkv_proj"}
            lora_mode = "attention" if (targets and targets.issubset(attn_targets)) else "all-linear"
        except Exception as exc:
            log.warning("cannot read adapter config for eval", job_id=eval_job.job_id, error=str(exc))
            _jobs.eval_unavailable(eval_job, f"cannot read adapter config: {exc}")
            eval_job = None

        if eval_job is not None:
            log.info(
                "eval assignment handed out",
                node_id=node_id, job_id=eval_job.job_id, model=eval_job.model_name,
            )
            return {
                "assigned": True,
                "kind": "eval",
                "node_id": node_id,
                "job_id": eval_job.job_id,
                "model_name": eval_job.model_name,
                "dtype": eval_job.dtype,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "lora_mode": lora_mode,
                "batch": eval_job.batch,
                "seq": eval_job.seq_len,
                "eval_batches": eval_job.eval_batches,
                "dataset": json.loads(eval_job.dataset) if eval_job.dataset else None,
                "loss_chunk": eval_job.loss_chunk,
                "adapter_url": f"/api/v1/jobs/{eval_job.job_id}/eval/adapter",
            }

    a = _jobs.assignment_for(node_id, _registry)
    if a is None:
        log.debug("no assignment", node_id=node_id)
        return {"assigned": False, "node_id": node_id}
    log.info(
        "assignment handed out",
        node_id=node_id, job_id=a.job_id, model=a.model_name,
        group_id=a.group_id, stage_index=a.stage_index, total_stages=a.total_stages,
        layers=f"{a.layer_start}-{a.layer_end}", bytes_required=a.bytes_required,
        resume_step=a.resume_step,
    )
    # A participant is a session that touched the job, and this is where a stage
    # learns it has one. Nothing wrote `session_jobs` before, so every device's
    # "runs joined" and every job's participants were empty on real machines.
    # Idempotent, so the re-read after every restart and wake adds no row.
    if _store is not None:
        session_id = _store.open_session_id(node_id)
        if session_id is not None:
            _store.join_session_job(session_id, a.job_id, a.group_id, time.time())

    def link(x: Link | None) -> dict[str, Any] | None:
        if x is None:
            return None
        return {
            "listen_port": x.listen_port, "dial": x.dial,
            "candidates": [c.as_dict() for c in x.candidates],
        }

    return {
        "assigned": True,
        "kind": "stage",
        "node_id": node_id,
        "job_id": a.job_id,
        "model_name": a.model_name,
        "dtype": a.dtype,
        "group_id": a.group_id,
        "stage_index": a.stage_index,
        "total_stages": a.total_stages,
        "layer_start": a.layer_start,
        "layer_end": a.layer_end,
        "holds_embedding": a.holds_embedding,
        "holds_head": a.holds_head,
        "upstream": link(a.upstream),
        "downstream": link(a.downstream),
        "bytes_required": a.bytes_required,
        "steps": a.steps,
        # The corpus and this stage's share of it. `groups` is the plan's, not
        # the stage's: a stage cannot know how many other groups exist.
        "dataset": json.loads(a.dataset) if a.dataset else None,
        # The prompts and how to answer them, for `mode=generate`; null otherwise.
        "generate": json.loads(a.generate) if a.generate else None,
        "groups": a.groups,
        "eval_every": a.eval_every,
        "eval_batches": a.eval_batches,
        "recompute": a.recompute,
        "loss_chunk": a.loss_chunk,
        "boundary_codec": a.boundary_codec,
        "inner_moments": a.inner_moments,
        "sync_codec": a.sync_codec,
        # DiLoCo's outer sync interval (#31). It was on the Assignment and on
        # the worker's own struct and on the trainer's command line, and never
        # here - so every worker read the serde default of 0, never passed
        # `--sync-every`, and no multi-group job has ever actually synced. The
        # orchestrator meanwhile reported an outer schedule and a `waiting_for`
        # set, which is what made it look wired.
        "sync_every": a.sync_every,
        # D35. Optimizer updates per step for this stage's group; 1 until the
        # first outer close has measured it.
        "rate": a.rate,
        # Sprint E. Here as well as on the Assignment and the worker's struct
        # and the trainer's command line, because missing exactly this line is
        # how `sync_every` sat on both sides of the wire while DiLoCo had never
        # once run: the Rust struct's serde default supplies a plausible wrong
        # answer and nothing says so.
        "lr_schedule": a.lr_schedule,
        "decay_steps": a.decay_steps,
        "warmup_steps": a.warmup_steps,
        # T9, past the same five boundaries: an old worker reads its serde
        # default, which is the trainer's own and what every job ran at.
        "lr": a.lr,
        "weight_decay": a.weight_decay,
        "lora_rank": a.lora_rank,
        "lora_alpha": a.lora_alpha,
        "lora_dropout": a.lora_dropout,
        # D21. `lora` and the pretrained init are what every job did before this
        # existed, so a worker reading an older orchestrator's reply gets the
        # behaviour it always had.
        "mode": a.mode,
        "init": a.init,
        "optimizer": a.optimizer,
        "microbatches": a.microbatches,
        # The planner sized the job at this sequence length; the trainer used to
        # run at its own default of 256 regardless, so the plan and the run
        # disagreed about the one number activation memory scales with.
        "batch": a.batch,
        "seq_len": a.seq_len,
        "gradient_checkpointing": a.gradient_checkpointing,
        # Windows to step past after resuming, in steps' worth (D21 step 3).
        # Non-zero only after a loss-spike rollback: PaLM rewound ~100 steps and
        # skipped the batches around the spike, having found the same batches
        # from an earlier checkpoint did not spike.
        "skip_steps": a.skip_steps,
        # D25. The positions this group is leased, and which epoch's permutation
        # they are positions in. -1 means no lease and the trainer derives its
        # span from `groups`, which is what every job does until a stage-0
        # worker has reported the corpus size - the count depends on the
        # tokeniser and only a worker has one.
        "span_start": a.span_start,
        "span_end": a.span_end,
        "span_epoch": a.span_epoch,
        # T14b. Here too, or a worker reads its serde default and every
        # launch checkpoints every 20 steps whatever the job was sized at.
        "checkpoint_every": a.checkpoint_every,
        # -1 unless this job is resuming. The worker fetches the merged adapter
        # and starts the trainer from this step rather than from zero.
        "resume_step": a.resume_step,
        # D79. The token each of this stage's two boundaries handshakes with,
        # and nothing a third machine could derive one from. Sent only to a
        # worker that has proved which node it is, for a stage it holds. Empty
        # on an open pool, and for the end a stage does not have.
        **dict(zip(("link_up", "link_down"), _link_keys(a), strict=True)),
    }


def _link_keys(a: Any) -> tuple[str, str]:
    """The keys of the boundaries before and after `a`'s stage (D79)."""
    pool_key = auth.data_plane_secret()
    job = _jobs.get(a.job_id)
    group = next((g for g in job.plan.groups if g.group_id == a.group_id), None) \
        if pool_key and job is not None and job.plan is not None else None
    if group is None:
        return "", ""
    nodes = [s.node_id for s in group.stages]

    def key(b: int) -> str:
        if not 0 <= b < len(nodes) - 1:
            return ""
        return link_key(pool_key, a.job_id, a.group_id, b, nodes[b], nodes[b + 1])

    return key(a.stage_index - 1), key(a.stage_index)


class DetachBody(BaseModel):
    node_id: str
    # Free text, displayed and never branched on, for the same reason
    # `yield_reason` is: a worker one release ahead must be able to name a
    # reason this orchestrator has not heard of rather than be refused for it.
    reason: str = Field(default="shutdown", max_length=120)


@router.post("/workers/{node_id}/detach")
def detach_worker(node_id: str, body: DetachBody, request: Request) -> dict[str, Any]:
    """"I am going." The message that was missing (D23).

    Until this existed the only departure signal was D18's `yielded: true`,
    which means "pausing, expect me back". Closing a laptop, `systemctl stop`, a
    power cut and a crash were one event to the orchestrator: silence, aged by
    the failure detector, which takes a couple of missed heartbeats and then a
    stall clock to act on. An explicit goodbye is a second, and it is the
    difference between a job hibernating at five o'clock and hibernating at five
    past.

    Idempotent, and never an error to detach twice: a machine saying goodbye
    once too often is the good failure mode.
    """
    auth.verify_worker(request, node_id)
    if body.node_id != node_id:
        raise HTTPException(status_code=400, detail="node_id in path and body differ")
    _registry.drop(node_id)
    _publish_cluster(f"{node_id} left")
    closed = 0
    if _store is not None:
        closed = _store.close_session(node_id, time.time(), body.reason or "detached")
    audit().info(
        "worker detached", node_id=node_id, reason=body.reason, sessions_closed=closed,
    )
    log.info("worker detached", node_id=node_id, reason=body.reason)
    return {"node_id": node_id, "detached": True, "sessions_closed": closed}


@router.delete("/workers/{node_id}")
def drop_worker(node_id: str, request: Request) -> dict[str, Any]:
    auth.require_operator(request)
    _registry.drop(node_id)
    if _store is not None:
        _store.close_session(node_id, time.time(), "evicted")
    # And its credentials with it. Dropping a node that keeps a working token
    # is an eviction it can undo by carrying on as if nothing happened.
    auth.revoke(node_id)
    _publish_cluster(f"{node_id} was dropped")
    return {"node_id": node_id, "dropped": True}


# ───────────────────────── attendance ─────────────────────────

# How far back the duty cycle looks by default.
#
# A week, because the thing being measured is a timetable: a pool attended hard
# on Tuesdays and not at all on Fridays has a weekly shape and a daily average
# is the only honest summary of it. Shorter windows read yesterday as the
# future.
DUTY_WINDOW_S = 7 * 24 * 3600.0


@router.get("/sessions")
def list_sessions(
    node_id: str | None = None, window_h: float = 168.0, limit: int = 200,
) -> dict[str, Any]:
    """When machines were attached, and what that works out to per day.

    **The number this exists for is `hours_per_day`.** Every arithmetic claim in
    `design/ELASTIC_PARTICIPATION.md` rests on a duty cycle of about five hours,
    which was an estimate somebody made once: a 21% duty cycle stretches a
    three-day model to fifteen calendar days, and at two hours a day it is
    thirty-six. Until this endpoint the honest thing the dashboard could do was
    label the five as an assumption on screen.

    `attended` is null rather than 0.0 when nothing has been recorded yet. A
    pool with no sessions has an unknown duty cycle, not a duty cycle of zero,
    and a caller that cannot tell those apart will draw a chart of a pool that
    never turns up.

    The share is of the time the pool has been watched inside the window, from
    its first session, and `observed_h` says how long that is. Divided by the
    whole window, a machine attached for every minute of a new pool's first
    hour was attended 0.14 hours a day. An hour's share is still a share of an
    hour: whether it says anything about a day is the caller's to judge.
    """
    if _store is None:
        return {"sessions": [], "attended": None, "window_h": window_h, "observed_h": 0.0}
    now = time.time()
    window = max(3600.0, min(float(window_h) * 3600.0, 365 * 24 * 3600.0))
    attached = _store.attached_seconds(now - window, now)
    first = _store.first_session_at()
    observed = 0.0 if first is None else min(window, max(0.0, now - first))
    per_node = {
        node: round(seconds / observed * 24.0, 3)
        for node, seconds in sorted(attached.items())
    } if observed > 0 else {}
    return {
        "sessions": _store.sessions(node_id, limit=max(1, min(limit, 1000))),
        "window_h": round(window / 3600.0, 2),
        "observed_h": round(observed / 3600.0, 2),
        # Per machine, not per pool: "how long is a machine here on a given day"
        # is what sizes a run, and summing across machines would answer a
        # different question with the same word.
        "attended": (
            {
                "hours_per_day": round(sum(per_node.values()) / len(per_node), 3),
                "machines": len(per_node),
                "by_node": per_node,
            }
            if per_node else None
        ),
    }


# ───────────────────────── jobs ─────────────────────────


def _job_json(job: Job) -> dict[str, Any]:
    """Render a job for the wire, holding the orchestrator lock.

    Rendering reaches past the guarded methods into the `Job` itself and
    iterates `job.progress.stages`, which the dispatcher thread replaces
    wholesale when it re-plans. A dict that changes size mid-iteration raises,
    and it would raise inside a request handler, on a read.
    """
    with _registry.lock:
        return _job_json_locked(job)


# Points of each curve a listed job carries: what a row's sparkline draws.
LIST_CURVE_POINTS = 48


def _sketch(curve: dict[str, Any]) -> dict[str, Any]:
    """A curve thinned to `LIST_CURVE_POINTS`, its first and last points kept."""
    points = curve["points"]
    if len(points) <= LIST_CURVE_POINTS:
        return curve
    every = -(-(len(points) - 1) // (LIST_CURVE_POINTS - 1))
    kept = points[:-1:every] + [points[-1]]
    return {**curve, "stride": curve["stride"] * every, "points": kept}


def _listed_json_locked(job: Job) -> dict[str, Any]:
    """A job as `GET /jobs` lists it: everything but the detail.

    The list is every job ever, read whole by every viewer at every job's
    change of state. With each job's full curves and up to 256 answers of
    32,000 characters in it, one page cost megabytes a refresh (D12). A row
    draws a sketch of each curve; the curve and the answers are on the job.
    """
    out = _job_json_locked(job)
    progress = out["progress"]
    progress.pop("outputs", None)
    for key in ("losses", "eval_losses"):
        progress[key] = {g: _sketch(c) for g, c in progress.get(key, {}).items()}
    out["listed"] = True
    return out


def _served_shape(job: Job) -> dict[str, int] | None:
    """`{slots, context, answering, waiting}` for a served model, None for any
    other job. The queue's lock is its own and takes no other, so this is safe
    under the registry's."""
    if not job.serves or job.generate is None:
        return None
    blob = json.loads(job.generate)
    return {"slots": int(blob["slots"]), "context": int(blob["context"]), **_serving.load(job.job_id)}


def _job_json_locked(job: Job) -> dict[str, Any]:
    out: dict[str, Any] = {
        "job_id": job.job_id,
        "model_name": job.model_name,
        "state": job.state.value,
        "reason": job.reason,
        # When it was said: it is the latest word, not necessarily a current one.
        "reason_at": job.reason_at,
        # The same thing as the catalogue says it, while it is still the reason.
        "problem": problem_now(job),
        "warnings": list(job.warnings),
        "layers": job.profile.num_layers,
        # When it was asked for, and the credit account it was asked for by:
        # None for an anonymous job, which nobody is charged for (F10).
        "submitted_at": job.submitted_at,
        "submitter": job.submitter_id,
        "restarts": job.restarts,
        "resume_step": job.resume_step,
        # Said as a fact on the page (4.8): asleep since when, resuming from
        # `resume_step`. Zero unless it is hibernating now.
        "asleep_since": job.asleep_since if job.state is JobState.HIBERNATING else 0.0,
        # How long the run is meant to be. `stages[].steps` carries the same
        # number, but only once a trainer has reported it, so a job that has
        # been planned and not yet started could not say how far it had to go -
        # and a progress display with no denominator either shows nothing or
        # shows a full bar, which is worse.
        "steps": job.steps,
        # Visible because it changes who can hold the job. A submitter who asked
        # for private data and sees `tier1_only: false` is looking at a bug.
        "dataset_privacy": job.dataset_privacy,
        "tier1_only": job.tier1_only,
        "dataset": json.loads(job.dataset) if job.dataset else None,
        "eval_every": job.eval_every,
        "recompute": job.recompute,
        "loss_chunk": job.loss_chunk,
        "boundary_codec": job.boundary_codec,
        "inner_moments": job.inner_moments,
        "sync_codec": job.sync_codec,
        "sync_path": job.sync_path,
        "adapt_rates": job.adapt_rates,
        # D21's workload, and the precision it was planned at. Visible for the
        # reason `dataset_privacy` is: a submitter who asked to pre-train from
        # scratch and sees `mode: lora` is looking at a bug, and that bug existed
        # - `mode` reached the Job and the trainer's command line and nothing in
        # between, so no submitted job could pre-train while every report about
        # it looked ordinary.
        "mode": job.mode,
        "init": job.init,
        "optimizer": job.optimizer,
        "dtype": job.dtype,
        # The same argument as `mode`, and the same defect: a from-scratch run
        # trained at peak learning rate from step 0 for months while nothing
        # reported the warmup it had or had not been given.
        "lr_schedule": job.lr_schedule,
        "warmup_steps": job.warmup_steps,
        "decay_steps": job.decay_steps,
        "lr": job.lr,
        "weight_decay": job.weight_decay,
        "lora_rank": job.lora_rank,
        "lora_alpha": job.lora_alpha,
        "lora_dropout": job.lora_dropout,
        # Submitted configuration, so it is here and not in the `sync` block:
        # `sync_status` reports `enabled: false` with no store to read the outer
        # step from, and the momentum a job was submitted at is true whether or
        # not it has begun averaging. O1 varies exactly this and holds the rest,
        # and answering "which momentum is this run at" meant opening sqlite.
        "outer_momentum": job.outer_momentum,
        # A served model, and how many conversations of what length it holds.
        # Only the assignment carried it, so the page could not tell a served
        # model from a batch of prompts with no answers yet (U38).
        "serve": _served_shape(job),
        # Whether the operator can put it back to sleep at its frozen resume
        # point (D24's way back), so the page offers that only when it works.
        "revivable": _jobs.revivable(job),
        "progress": job.progress.as_json(job.seq_len),
        # Cheap, and it saves the dashboard a second request to find out whether
        # there is anything to download.
        "adapter": {
            k: v for k, v in _jobs.adapter_status(job).items() if k != "shards"
        },
        # Whether the groups are averaging, how far apart they had drifted at
        # the last outer step, and who is holding the next one up. Without this
        # a G>1 job looks identical to one whose groups are quietly diverging.
        "sync": _jobs.sync_status(job),
        # Which groups have been replaced under a job that never stopped (#32).
        # A run that quietly lost and rebuilt half its groups reads exactly like
        # an uneventful one otherwise, and the difference is what the pool spent.
        "group_restarts": {str(g): n for g, n in sorted(job.group_restarts.items())},
        "excused_groups": sorted(job.excused_groups),
        "group_missed_syncs": {str(g): n for g, n in sorted(job.group_missed_syncs.items())},
        # How many in a row a group may miss before it is let go, so the page
        # can say when an excused group rejoins and when it would not (D33).
        "max_missed_syncs": job.max_missed_syncs,
        # Post-training evaluation metrics (docs/design/EVALS.md).
        "eval_loss": job.eval_loss,
        "eval_perplexity": job.eval_perplexity,
        "eval_accuracy": job.eval_accuracy,
        "eval_benchmarks": job.eval_benchmarks,
        "eval_unavailable": job.eval_unavailable,
        "evaluator": job.evaluator,
        "eval_candidates": list(job.eval_candidates),
    }
    if job.plan is not None:
        out["plan"] = _plan_json(job, job.plan)
    return out


def _plan_json(job: Job, plan: Plan) -> dict[str, Any]:
    """A plan as a job carries it, and as a dry run shows it (F8)."""
    boundary = plan.slowest_boundary_seconds()
    # The plan sizes a boundary at two bytes a value. An int8 boundary
    # sends one (D32; the scales are 0.1% at h=2048), and a figure that
    # ignored it would show a job the network cost it chose not to pay.
    if job.boundary_codec == "int8" and job.mode != "generate":
        boundary /= 2
    return {
        "groups": plan.num_groups,
        "stages_per_group": plan.stages_per_group,
        "activation_bytes": plan.activation_bytes
        // (2 if job.boundary_codec == "int8" and job.mode != "generate" else 1),
        # None rather than a number when links are unmeasured. Reporting a
        # figure here would imply the communication cost is known.
        "slowest_boundary_seconds": None if boundary == float("inf") else round(boundary, 3),
        "assignments": [
            {
                "group": g.group_id,
                "stages": [
                    {
                        "node_id": s.node_id,
                        "layers": [s.layer_start, s.layer_end],
                        "holds_embedding": s.holds_embedding,
                        "holds_head": s.holds_head,
                        "bytes_required": s.bytes_required,
                    }
                    for s in g.stages
                ],
            }
            for g in plan.groups
        ],
    }


def _submission(body: SubmitBody) -> tuple[ModelProfile, dict[str, Any]]:
    """A submission's profile and everything else `JobQueue.submit` takes, or
    the 422 that refuses it. One for `POST /jobs` and its dry run, so the dry
    run refuses exactly what a submission does (F8)."""
    try:
        profile = profile_config(
            body.config, name=body.model_name, dtype=body.dtype, seq_len=body.seq_len
        )
    except ProfileError as exc:
        # The profiler refuses rather than guesses, and so do we: a wrong profile
        # produces a wrong split, which produces wrong gradients.
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # The same two refusals the trainer makes, made before anything is planned.
    # Both are unrecoverable and both are cheap to see from here, and the
    # alternative is finding out from a stage that has already loaded a model.
    if body.init == "random" and body.mode != "pretrain":
        raise HTTPException(
            status_code=422,
            detail="init=random only makes sense with mode=pretrain: a LoRA run "
                   "adapts a frozen base, and a randomly initialised base is not one.",
        )
    if body.mode == "pretrain" and body.dtype in QUANTISED_DTYPES:
        raise HTTPException(
            status_code=422,
            detail=f"mode=pretrain cannot train a {body.dtype} base: a quantised "
                   f"weight has no gradient to take. nf4 exists so a frozen base "
                   f"fits (D2); full-weight training needs bfloat16 or float32.",
        )

    # The largest frame a boundary sends, raw: a served model's prefill is one
    # conversation's whole prompt, a training micro-batch is `batch` windows
    # (int8 falls back to raw on a value it cannot scale), and labels ride
    # along at 8 bytes a token. Over the wire's limit a stage raised
    # `FrameTooLarge` on its first long prompt or first step, after every stage
    # had loaded a model (I8). Chunked prefill is what lifts this for serving.
    rows = 1 if body.mode == "generate" else body.batch
    width = 4 if body.dtype == "float32" else 2
    frame = rows * body.seq_len * (profile.hidden_size * width + 8)
    if frame > MAX_FRAME:
        raise HTTPException(
            status_code=422,
            detail=f"seq_len {body.seq_len} x {rows} row(s) at hidden size "
                   f"{profile.hidden_size} sends {frame / 2**20:.0f} MB between "
                   f"stages in one frame, and the wire carries at most "
                   f"{MAX_FRAME // 2**20} MB: lower seq_len"
                   + ("" if rows == 1 else " or batch"),
        )

    spec = None
    if body.dataset:
        try:
            spec = DatasetSpec.from_json(body.dataset)
        except (DatasetError, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"dataset: {exc}") from exc

    generate = ""
    if body.mode == "generate":
        if body.serve and body.prompts:
            raise HTTPException(
                status_code=422,
                detail="serve=true answers requests, not prompts: send one or the other",
            )
        if not body.prompts and not body.serve:
            raise HTTPException(status_code=422, detail="mode=generate needs prompts")
        if any(len(p) > 16_000 for p in body.prompts):
            raise HTTPException(status_code=422, detail="a prompt is over 16,000 characters")
        # The third refusal the trainer makes (I18), from the file it was sent:
        # found out otherwise from a stage that has loaded its share (G6).
        try:
            check_config_json(body.config, body.model_name)
        except GenerateError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        generate = json.dumps({
            "prompts": body.prompts, "max_new_tokens": body.max_new_tokens,
            "temperature": body.temperature,
            # A served model holds `batch` conversations at once, each up to
            # `seq_len` long: every stage sizes its key-value cache from these.
            **({"serve": True, "slots": body.batch, "context": body.seq_len}
               if body.serve else {}),
        })
    elif body.prompts or body.serve:
        raise HTTPException(
            status_code=422, detail="prompts and serve are only for mode=generate")

    return profile, dict(
        dtype=body.dtype,
        seq_len=body.seq_len,
        submitter_id=body.submitter_id,
        pinned_first_k=body.pinned_first_k,
        steps=body.steps,
        microbatches=body.microbatches,
        batch=body.batch,
        gradient_checkpointing=body.gradient_checkpointing,
        dataset_privacy=body.dataset_privacy,
        tier1_only=body.tier1_only,
        dataset=json.dumps(spec.as_json()) if spec else "",
        generate=generate,
        eval_every=body.eval_every,
        eval_batches=body.eval_batches,
        recompute=body.recompute,
        loss_chunk=body.loss_chunk,
        boundary_codec=body.boundary_codec,
        inner_moments=body.inner_moments,
        sync_codec=body.sync_codec,
        sync_path=body.sync_path,
        adapt_rates=body.adapt_rates,
        model_config=json.dumps(body.config),
        mode=body.mode,
        init=body.init,
        optimizer=body.optimizer,
        sync_every=body.sync_every,
        lr_schedule=body.lr_schedule,
        decay_steps=body.decay_steps,
        outer_momentum=body.outer_momentum,
        warmup_steps=body.warmup_steps,
        lr=body.lr,
        weight_decay=body.weight_decay,
        lora_rank=body.lora_rank,
        lora_alpha=body.lora_alpha,
        lora_dropout=body.lora_dropout,
        max_missed_syncs=body.max_missed_syncs,
    )


@router.post("/jobs")
def submit_job(body: SubmitBody, request: Request) -> dict[str, Any]:
    auth.require_operator(request)
    profile, kwargs = _submission(body)
    job = _jobs.submit(body.model_name, profile, **kwargs)
    try:
        _jobs.plan(job)
    except TopologyError as exc:  # pragma: no cover - plan() handles its own
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    _publish_state(job)

    if job.state is JobState.REJECTED:
        # 402 when the pool *could* run it and the submitter cannot pay for it,
        # 409 when the pool could not run it at all. Different problems with
        # different remedies: one is answered by earning or being granted credit,
        # the other by waiting for machines. The prefix is a constant both sides
        # import - a status code keyed off a prose string only one of them owns
        # is the drift this project keeps paying for.
        if job.reason.startswith(INSUFFICIENT_CREDIT):
            raise HTTPException(status_code=402, detail={"job": _job_json(job)})
        # 409: the request is valid, the pool cannot honour it right now.
        raise HTTPException(status_code=409, detail={"job": _job_json(job)})
    # Before any worker has its assignment: the corpus is built here when this
    # machine can, and machines that ask in the meantime are told to wait.
    _build_corpus_here(job)
    return _job_json(job)


@router.post("/jobs/plan")
def preview_job(body: SubmitBody, request: Request) -> dict[str, Any]:
    """What `POST /jobs` would do with this body now, doing none of it (F8).

    `{fits, reason, problem, plan, warnings, credits}`. `plan` is the split
    the job would get, as a job carries it (`groups`, `stages_per_group`,
    `activation_bytes`, `slowest_boundary_seconds`, and per stage its node,
    layers and `bytes_required`), or null; `reason` and `problem` are what a
    refusal would say, word for word, and `fits` false; `credits` D22's
    estimate, null when there is no Tier 1 plan to estimate on. 200 either
    way, since the answer to the question asked may be no; 422 for what a
    submission refuses before planning. No job is made and nothing audited,
    so a refusal leaves no rejected job behind. The operator token, as for
    submitting.
    """
    auth.require_operator(request)
    profile, kwargs = _submission(body)
    job = _jobs.submit(body.model_name, profile, draft=True, **kwargs)
    told = _jobs.preview(job)
    with _registry.lock:
        plan = _plan_json(job, told["plan"]) if told["plan"] is not None else None
    return {**told, "plan": plan}


@router.delete("/jobs/{job_id}")
def cancel_job(job_id: str, request: Request, reason: str = "") -> dict[str, Any]:
    """Stop a job. Idempotent, and it settles what was already earned.

    The workers are not told directly. A stage that is training is not polling
    for assignments - its supervisor is blocked reading the trainer's stdout -
    so there is nowhere to push a cancel to. What it *is* doing is posting
    progress every couple of seconds, and that response carries the job state,
    so the stop travels back along the channel the work is already reporting on.
    Nothing new has to be reachable, which matters on a pool where half the
    machines cannot be dialled at all.
    """
    auth.require_operator(request)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    was = job.state
    _jobs.cancel(job, why=reason or "cancelled by request")
    _serving.forget(job_id)
    if job.state is not was:
        _publish_state(job)
    return {
        "job_id": job_id,
        "state": str(job.state),
        # False when it had already finished, which is not an error: the
        # dashboard cannot know whether an earlier press landed.
        "cancelled": was is not job.state,
        "was": str(was),
    }


@router.post("/jobs/{job_id}/revive")
def revive_job(job_id: str, request: Request, reason: str = "") -> dict[str, Any]:
    """Put a job rejected for an empty pool back to sleep at its frozen resume
    point, to wake when the pool can hold it. The operator's act, for a
    rejection found to be the pool's absence and not the job's fault (D24)."""
    auth.require_operator(request)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    refused = _jobs.revive(job, why=reason or "revived by the operator")
    if refused is not None:
        raise HTTPException(status_code=409, detail=refused)
    _publish_state(job)
    return {"job_id": job_id, "state": str(job.state), "resume_step": job.resume_step}


@router.post("/jobs/{job_id}/progress")
def report_progress(job_id: str, body: ProgressBody, request: Request) -> dict[str, Any]:
    # Bound, because a `ready` event's `tokens_per_step` multiplies straight
    # into D14 credit: forging progress for another node is forging its pay.
    auth.verify_worker(request, body.node_id)
    """A worker forwards what its trainer said.

    The reporter is identified by `node_id` and checked against the plan, not
    trusted from the events. A job with several data-parallel groups has several
    stages numbered 0 on different machines, so the stage index in an event
    cannot say who sent it.
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    was = job.state
    # A machine re-placed in the job and not yet handed its new stage is the
    # old launch's trainer (D102): nothing it says is this launch's.
    if body.node_id in job.progress.relaunched and job.state not in TERMINAL:
        # Said apart from "holds no stage": only a coordinator that holds the
        # new plan says it, so the supervisor stops the old trainer on the
        # first answer rather than the second (D104).
        raise HTTPException(status_code=409, detail=(
            f"{body.node_id} holds no stage of job {job_id}: it was placed again; "
            "ask for the new one"))
    # What a first stage says about a request it is answering goes to the
    # client that asked and nowhere else: it is not the job's progress, and a
    # token a second is not something to write to the audit trail.
    spoken = [e for e in body.events if e.get("event") in SERVING_EVENTS]
    dropped: list[str] = []
    if spoken:
        if body.node_id not in job.progress.stages:
            raise HTTPException(
                status_code=409, detail=f"{body.node_id} holds no stage of job {job_id}")
        body.events = [e for e in body.events if e.get("event") not in SERVING_EVENTS]
        dropped = _serving.deliver(body.node_id, spoken)
        _jobs.heard(job)
    # A keepalive is told too. A trainer hung in the driver says nothing, so its
    # supervisor sends only these, and answered 200 it never heard that the pool
    # went on without it, and never stopped the trainer (BACKLOG D28). A finished
    # job is left to say what it is, which stops a trainer just the same.
    if not body.events and job.state not in TERMINAL and body.node_id not in job.progress.stages:
        raise HTTPException(
            status_code=409, detail=f"{body.node_id} holds no stage of job {job_id}")
    try:
        applied = _jobs.record_progress(job, body.node_id, body.events)
    except KeyError as exc:
        log.warning(
            "progress from a node that holds no stage",
            job_id=job_id, node_id=body.node_id, stages=sorted(job.progress.stages),
        )
        raise HTTPException(
            status_code=409, detail=f"{body.node_id} holds no stage of job {job_id}"
        ) from exc
    if applied != len(body.events):
        log.warning(
            "progress events were not all applied",
            job_id=job_id, node_id=body.node_id,
            received=len(body.events), applied=applied,
        )
    else:
        log.debug(
            "progress", job_id=job_id, node_id=body.node_id,
            applied=applied, state=job.state.value,
        )
    # **After `record_progress` returns, and never inside it.** That method takes
    # the one shared RLock; a fan-out held inside it would put every subscriber's
    # queue between a heartbeat and the lock, and one phone on a stalled
    # connection would read to the detector as the whole pool dying.
    # An empty batch is a supervisor's keepalive, asking only for the state.
    if body.events:
        _publish_progress(job, body.node_id)
    # A job ends here more often than anywhere: the last stage's `done`, or a
    # stage's `error`. The dispatcher's tick publishes only its own transitions,
    # so without this a watcher never heard that a job finished or failed.
    if job.state is not was:
        _publish_state(job)
    if job.state in TERMINAL:
        _serving.forget(job_id)
    return {
        "job_id": job_id,
        "node_id": body.node_id,
        "received": len(body.events) + len(spoken),
        # Not always equal to `received`: a resent batch and an event kind this
        # orchestrator does not know are both counted out here rather than
        # silently absorbed.
        "applied": applied + len(spoken),
        "state": job.state.value,
        # Requests this stage is still answering that nobody is reading: the
        # client hung up. Told here for the reason a cancel is.
        "dropped": dropped,
        # -1 unless this node's group has been rewound after a loss spike (D21).
        # It travels here rather than on the assignment because a training stage
        # is not polling for assignments - the same reason `cancel` rides this
        # response. The supervisor stops the trainer and the agent loop then asks
        # for an assignment carrying the rewound resume step and the skip.
        "restart_at": _jobs.restart_at(job, body.node_id),
    }


@router.post("/keys")
def make_key(body: KeyBody, request: Request) -> dict[str, Any]:
    """A key for one person to use the served models with (Q4).

    The key is in this answer and nowhere else: only its digest is kept.
    """
    auth.require_operator(request)
    person, key = _keys.mint(body.name, body.daily_tokens)
    audit().info("api key made", key_id=person.key_id, name=person.name,
                 daily_tokens=person.daily_tokens)
    return {"key_id": person.key_id, "name": person.name, "key": key,
            "daily_tokens": person.daily_tokens}


@router.get("/keys")
def list_keys(request: Request) -> dict[str, Any]:
    auth.require_operator(request)
    return {"keys": _keys.listing()}


@router.delete("/keys/{key_id}")
def revoke_key(key_id: str, request: Request) -> dict[str, Any]:
    """Take a key back. The next request with it is refused, and what it had
    waiting or in progress ends."""
    auth.require_operator(request)
    if not _keys.revoke(key_id):
        raise HTTPException(status_code=404, detail=f"no key {key_id} to revoke")
    _serving.forget_person(key_id)
    audit().info("api key revoked", key_id=key_id)
    return {"key_id": key_id, "revoked": True}


# How long a first stage's supervisor is held when nothing is waiting, and how
# often the queue is looked at meanwhile. On the event loop rather than a
# thread: a held request costs nothing, and a coordinator being stopped is not
# kept up by it.
REQUEST_WAIT_S = 20.0
REQUEST_POLL_S = 0.02
# Where a served model takes requests: placed, or answering.
SERVING = (JobState.PLANNED, JobState.RUNNING, JobState.DRAINING)


@router.get("/jobs/{job_id}/requests")
async def next_request(
    job_id: str, node_id: str, request: Request, wait: float = REQUEST_WAIT_S,
) -> dict[str, Any]:
    """The next request for a served model, held open until there is one.

    Asked by the supervisor of a first stage whose trainer is idle. Asking is
    also how an idle placement says it is alive: nothing else reports while
    nobody is talking to the model, and a silent job is a stalled one.
    """
    auth.verify_worker(request, node_id)
    job = await run_in_threadpool(_jobs.get, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    # A group's first stage, and no other: any stage of the job was let take
    # requests, read every user's prompt and answer in the model's name
    # (review, 2026-11-08).
    plan = job.plan
    held = await run_in_threadpool(_jobs.held_by, job, node_id)
    # Nor the old launch's first stage on a machine re-placed in the job (D102).
    if held is None or held[0] != 0 or node_id in job.progress.relaunched:
        raise HTTPException(
            status_code=409, detail=f"{node_id} is not a first stage of job {job_id}")
    if job.state not in SERVING:
        # Asleep or not yet placed: not taken, and not counted as alive.
        return {"request": None, "state": job.state.value}
    until = time.monotonic() + max(0.0, min(wait, REQUEST_WAIT_S))
    await run_in_threadpool(_jobs.heard, job)
    _serving.asked(job_id)
    while True:
        # Looked at again on every pass: a poll held open across a re-placement
        # or a sleep took the next request for a stage no longer there, and
        # its client waited out the pickup timeout (review, 2026-11-08).
        if job.state not in SERVING or job.plan is not plan:
            return {"request": None, "state": job.state.value}
        taken = _serving.take(job_id, node_id)
        if taken is not None or time.monotonic() >= until:
            return {"request": taken, "state": job.state.value}
        await asyncio.sleep(REQUEST_POLL_S)


@router.get("/jobs/{job_id}/credits")
def job_credits(job_id: str) -> dict[str, Any]:
    if _jobs.get(job_id) is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    entries = _jobs.credit_entries(job_id)
    return {
        "job_id": job_id,
        "settled": bool(entries),
        "entries": [e.as_json() for e in entries],
    }


@router.get("/jobs")
def list_jobs() -> dict[str, Any]:
    jobs = _jobs.all()
    listed = []
    for j in jobs:
        # A job at a time, as `_job_json`: the dispatcher waits on one, not all.
        with _registry.lock:
            listed.append(_listed_json_locked(j))
    return {"count": len(jobs), "jobs": listed}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, outputs: bool = True) -> dict[str, Any]:
    """The job, whole. `outputs=false` leaves out its answers, which a page
    watching it asked for again at every event: up to 256 of 32,000
    characters, 1.2 MB a second for 40 (D12b). `progress.output_count` says
    how many there are either way, and `/jobs/{id}/outputs` has them."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    out = _job_json(job)
    if not outputs:
        out["progress"].pop("outputs", None)
    return out


@router.get("/jobs/{job_id}/outputs")
def job_outputs(job_id: str) -> dict[str, Any]:
    """A generation job's answers, oldest prompt first: what `GET /jobs/{id}`
    carries in `progress.outputs`, for a page that asks for them only when
    `progress.output_count` changes (D12b). Open, as the job is."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    with _registry.lock:
        return {"job_id": job_id, "outputs": list(job.progress.outputs)}


@router.get("/jobs/{job_id}/timeline")
def job_timeline(job_id: str) -> dict[str, Any]:
    """What happened to a job, and who made it happen (F2).

    `{job_id, events: [{at, was, kind, by, why}]}`, oldest first: one per
    change of state. `kind` is the state entered (`queued`, `admitted`,
    `planned`, `running`, `draining`, `hibernating`, `done`, `failed`,
    `cancelled`, `rejected`) and `was` the state left, `new` for the first; a
    wake reads as `was: hibernating`, a recovery as `was: running, kind:
    admitted`. `by` is `operator`, `dispatcher` or the node whose report made
    the change, and `why` the job's reason as it stood. Open, as the job is:
    every word in it is already on the job's page as it happens.
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return {"job_id": job_id, "events": _jobs.timeline(job)}


@router.post("/jobs/{job_id}/eval")
def submit_job_eval(
    job_id: str,
    body: JobEvalBody,
    request: Request,
) -> dict[str, Any]:
    """A worker reports post-training evaluation metrics for a finished job."""
    auth.verify_worker(request, body.node_id)
    report = body.micro_eval
    benchmarks_dict: dict[str, Any] = {}
    if report is not None:
        acc = round(report.correct / report.total, 4) if report.total > 0 else 0.0
        by_bm = {
            k: {
                "accuracy": round(v.correct / v.total, 4) if v.total > 0 else 0.0,
                "correct": v.correct,
                "total": v.total,
            }
            for k, v in report.by_benchmark.items()
        }
        benchmarks_dict = {
            "micro_eval": {
                "accuracy": acc,
                "correct": report.correct,
                "total": report.total,
                "by_benchmark": by_bm,
            }
        }

    try:
        job = _jobs.record_eval(
            job_id,
            body.node_id,
            eval_loss=body.eval_loss,
            perplexity=body.perplexity,
            benchmarks=benchmarks_dict,
            micro_eval=report,
            diverged=body.diverged,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no job {job_id}") from None
    except NotJobMemberError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    except JobNotDoneError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    _publish_state(job)

    return {
        "job_id": job.job_id,
        "eval_loss": job.eval_loss,
        "perplexity": job.eval_perplexity,
        "accuracy": job.eval_accuracy,
        "benchmarks": job.eval_benchmarks,
        "problem": job.problem,
    }


@router.get("/jobs/{job_id}/eval")
def get_job_eval(job_id: str) -> dict[str, Any]:
    """Read post-training evaluation metrics for a job."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return {
        "job_id": job.job_id,
        "eval_loss": job.eval_loss,
        "perplexity": job.eval_perplexity,
        "accuracy": job.eval_accuracy,
        "benchmarks": job.eval_benchmarks,
        "problem": job.problem,
    }


@router.post("/jobs/{job_id}/eval/failed")
def report_job_eval_failure(
    job_id: str,
    body: JobEvalFailBody,
    request: Request,
) -> dict[str, Any]:
    """A worker reports that it failed to run post-training evaluation."""
    auth.verify_worker(request, body.node_id)
    try:
        job = _jobs.report_eval_failure(job_id, body.node_id, body.reason)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no job {job_id}") from None
    except NotJobMemberError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    except JobNotDoneError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    _publish_state(job)
    return {
        "job_id": job.job_id,
        "evaluator": job.evaluator,
        "eval_unavailable": job.eval_unavailable,
    }


# ───────────────────────── credits (D14) ─────────────────────────


@router.get("/credits")
def credits() -> dict[str, Any]:
    """Net credit per node, with the verified share reported separately.

    Separately because they answer different questions. The balance is what the
    pool owes; the verified share is how much of it another machine corroborated.
    Summing them would hide the one number that matters in a dispute.
    """
    rows = _jobs.balances()
    entries = _jobs.credit_entries()
    # A job nobody submitted pays the pool and bills no one (`settle` writes a
    # `spent` entry only against a submitter), so its credit has no counterpart
    # by design. Counted apart: in the net it read as a lost entry, in red, on
    # every pool whose jobs were all anonymous, the pilot's among them. A job
    # the queue no longer holds counts as billed, so its entries still have to
    # balance.
    unbilled = {
        job_id for job_id in {e.job_id for e in entries}
        if (job := _jobs.get(job_id)) is not None and not job.submitter_id
    }
    return {
        # Stated because the process serves a second, older credit system at
        # `/credits` in GPU-seconds. Two quantities in two units, and a client
        # holding one should be able to tell which.
        "unit": "flops",
        "surface": "training",
        "nodes": len(rows),
        # Summed from the entries, not from the rows above: those are rounded for
        # reading, and summing them produced a net of 1e-06 on a ledger that
        # balanced exactly. The claim this number makes is that every job debited
        # its submitter what it credited the pool, so it has to be the real sum.
        "net": round(sum(e.credits for e in entries if e.job_id not in unbilled), 9),
        "unbilled": round(sum(e.credits for e in entries if e.job_id in unbilled), 9),
        "balances": rows,
    }


@router.get("/credits/{node_id}")
def credits_for(node_id: str) -> dict[str, Any]:
    entries = [e for e in _jobs.credit_entries() if e.node_id == node_id]
    row = next((r for r in _jobs.balances() if r["node_id"] == node_id), None)
    return {
        "node_id": node_id,
        "balance": row["balance"] if row else 0.0,
        "verified_credits": row["verified_credits"] if row else 0.0,
        "entries": [e.as_json() for e in entries],
    }


# ───────────────────────── the dispatcher ─────────────────────────


@router.get("/dispatcher")
def dispatcher_status() -> dict[str, Any]:
    """What the watching loop is doing, so a stuck one is visible."""
    r = _dispatcher.last_report
    return {
        "running": _dispatcher.is_running(),
        "interval_s": _dispatcher.interval_s,
        "stall_after_s": _dispatcher.stall_after_s,
        "start_within_s": _dispatcher.start_within_s,
        "ticks": _dispatcher.ticks,
        "max_restarts": _dispatcher.max_restarts,
        "last": {
            "planned": r.planned,
            "replanned": r.replanned,
            "recovered": [{"job_id": j, "reason": why} for j, why in r.recovered],
            "failed": [{"job_id": j, "reason": why} for j, why in r.failed],
            # D23, and reported apart from the two above for the reason the
            # states exist: a room emptying at five o'clock is neither a
            # recovery nor a failure, and a status page that called it three
            # failures every evening would teach whoever reads it to stop
            # believing the page.
            "hibernated": [{"job_id": j, "reason": why} for j, why in r.hibernated],
            "woke": [{"job_id": j, "reason": why} for j, why in r.woke],
            "draining": [{"job_id": j, "reason": why} for j, why in r.draining],
        },
        "evacuation_window_s": EVACUATION_WINDOW_S,
        "gateway": _dispatcher.gateway,
    }


@router.post("/dispatcher/tick")
def dispatcher_tick(request: Request) -> dict[str, Any]:
    """Run one pass now. For operators and for tests; the loop runs anyway."""
    auth.require_operator(request)
    r = _dispatcher.tick()
    _after_tick(r)
    return {
        "planned": r.planned,
        "replanned": r.replanned,
        "recovered": [{"job_id": j, "reason": why} for j, why in r.recovered],
        "failed": [{"job_id": j, "reason": why} for j, why in r.failed],
    }


# ───────────────────────── the artefact ─────────────────────────
#
# What a fine-tuning job exists to produce. Per D2's Petals split, workers hold
# frozen base layers and never update them; the submitter owns these weights.
# Each stage trains adapters only for its own layers and uploads that shard, and
# the finished file is the shards put back in layer order.


class _TooLarge(Exception):
    def __init__(self, read: int):
        super().__init__(f"body exceeded the limit after {read} bytes")
        self.read = read


def _shard_dir(job_id: str) -> Path:
    """Where a job's uploaded shards live: beside the store, like a corpus.

    **Not in the database.** SQLite holds a BLOB in memory to hand it back, so a
    full-weight shard was paid for twice - once buffering the upload and again
    on every read - and five aborted jobs left 1.65 GB in a file the
    orchestrator opens on startup. The bytes here are never interpreted by
    SQLite; the row is a pointer and a size.
    """
    if _store is None or _store.path == ":memory:":
        base = Path(tempfile.gettempdir()) / "dscp-shards"
    else:
        base = Path(_store.path).resolve().parent / "shards"
    return base / job_id


async def _stream_to_file(request: Request, dest: Path, limit: int) -> int:
    """Write a request body to `dest`, refusing as soon as it passes `limit`.

    The same shape as the corpus upload, and for the same reason: the cap has to
    apply *while* reading. `_read_capped` accumulates a `list[bytes]` and joins
    it, so a 500 MB shard was 500 MB of orchestrator memory before anything
    looked at it - on a machine with 7 GB, with three groups uploading at once.

    Renamed into place only once it is whole, so a merge can never read a
    half-written shard. A truncated safetensors file does not fail to parse in
    any obvious way: the header declares offsets the body does not reach.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    claimed = request.headers.get("content-length")
    if claimed is not None and claimed.isdigit() and int(claimed) > limit:
        raise _TooLarge(int(claimed))
    want = _upload_digest(request)
    if want is not None:
        return await _stream_verified(request, dest, limit, want)
    # A sender that declares no digest is one from before there was one.
    size = 0
    fd, temp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise _TooLarge(size)
                handle.write(chunk)
        os.replace(temp, dest)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)
    return size


_SHA256 = re.compile(r"[0-9a-f]{64}")
_CONTENT_RANGE = re.compile(r"bytes (\d+)-\d+/\d+")
# Which request is writing each part. A connection that was cut can outlive the
# retry that replaces it, and two handlers appending to one file is a damaged
# file. Only while it writes: a probe or an upload that ended left its entry
# behind for good (D14).
_part_owner: dict[str, int] = {}
_part_seq = itertools.count(1)
# A part nobody has written to for this long is one its sender gave up on. A
# cut sender asks again within minutes, and gives up after a few tries.
PART_TTL_S = 3600.0


def _upload_digest(request: Request) -> str | None:
    """The SHA-256 a sender declares for its body, or None when it declares none."""
    want = request.headers.get("x-dscp-sha256")
    if want is None:
        return None
    if not _SHA256.fullmatch(want):
        # It becomes part of a file name, so it is a digest or it is refused.
        raise HTTPException(status_code=422, detail="x-dscp-sha256 is not a SHA-256")
    return want


def _part_of(dest: Path, want: str) -> Path:
    return dest.with_name(f"{dest.name}.{want[:32]}.part")


def _held(request: Request, dest: Path) -> int | None:
    """How much of an upload was kept, when that is what the request asks.

    A sender whose upload was cut asks with `content-range: bytes */<total>` and
    no body, then sends from there. Asking takes the part away from whichever
    request was writing it, so the answer cannot grow after it is given.
    """
    if not request.headers.get("content-range", "").startswith("bytes */"):
        return None
    want = _upload_digest(request)
    if want is None:
        raise HTTPException(
            status_code=422, detail="a resumed upload names its file by x-dscp-sha256"
        )
    part = _part_of(dest, want)
    _part_owner.pop(str(part), None)
    return part.stat().st_size if part.exists() else 0


_digests: dict[tuple[str, int, int], str] = {}
_digests_lock = threading.Lock()


def _file_digest(path: Path) -> str:
    """`_sha256_of`, once per version of a file (T12).

    Keyed by path, size and change time rather than written beside the file:
    the store rotates checkpoints and would leave a note behind, and a file
    replaced in place has a new change time. A whole checkpoint is the model,
    and it was read once for every stage that asked and again for every range.
    """
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    with _digests_lock:
        if key in _digests:
            return _digests[key]
    digest = _sha256_of(path)
    with _digests_lock:
        if len(_digests) >= 64:
            _digests.clear()
        _digests[key] = digest
    return digest


def _sha256_of(path: Path, digest: Any = None) -> str:
    digest = digest or hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return str(digest.hexdigest())


def _resumed_from(request: Request) -> int:
    """Where in its file a resumed upload's body starts: 0 for a whole one.

    Only a sender that names its file by digest can resume; any other's
    `content-range` is read by nothing.
    """
    header = request.headers.get("content-range")
    if header is None or _upload_digest(request) is None:
        return 0
    match = _CONTENT_RANGE.fullmatch(header)
    if match is None:
        raise HTTPException(status_code=422, detail=f"cannot read content-range {header!r}")
    return int(match.group(1))


async def _stream_verified(request: Request, dest: Path, limit: int, want: str) -> int:
    """`_stream_to_file` for a sender that declares its body's SHA-256.

    Two things the plain path cannot do. A body that does not hash to what was
    declared is refused before `dest` exists, so nothing downstream reads it.
    And a body that stops arriving is kept, under a name made from the digest,
    so the sender continues from where it stopped (`content-range`) and the
    digest is still checked over the whole file. On Wi-Fi a transfer is rarely
    wrong and often cut.
    """
    part = _part_of(dest, want)
    mine = _part_owner[str(part)] = next(_part_seq)
    now = time.time()
    for other in dest.parent.iterdir():
        if other == part or other.suffix != ".part":
            continue
        # One part per destination: a part for other bytes is a file nobody
        # will finish. And names carry the step, so a part its sender gave up
        # on was never replaced by the next step's upload: up to 4 GB each (D14).
        with contextlib.suppress(FileNotFoundError):
            if (other.name.startswith(dest.name + ".")
                    or now - other.stat().st_mtime > PART_TTL_S):
                other.unlink(missing_ok=True)
    try:
        return await _receive_part(request, dest, part, mine, limit, want)
    finally:
        if _part_owner.get(str(part)) == mine:
            del _part_owner[str(part)]


async def _receive_part(
    request: Request, dest: Path, part: Path, mine: int, limit: int, want: str,
) -> int:
    start = _resumed_from(request)
    held = part.stat().st_size if part.exists() else 0
    if start and start != held:
        raise HTTPException(status_code=409, detail={"held": held})
    digest = hashlib.sha256()
    if start:
        await asyncio.to_thread(_sha256_of, part, digest)
    size = start
    try:
        # Unbuffered, so the file's length is what was kept at any moment.
        with part.open("ab" if start else "wb", buffering=0) as handle:
            async for chunk in request.stream():
                if _part_owner.get(str(part)) != mine:
                    raise HTTPException(
                        status_code=409, detail="a newer request took this upload over"
                    )
                size += len(chunk)
                if size > limit:
                    raise _TooLarge(size)
                handle.write(chunk)
                digest.update(chunk)
    except _TooLarge:
        part.unlink(missing_ok=True)
        raise
    except ClientDisconnect as exc:
        # The ordinary way a transfer ends on Wi-Fi, so it is said in one line
        # and not as a traceback. Nobody is left to read the answer.
        log.info("upload cut", file=dest.name, kept=size, resumed_from=start)
        raise HTTPException(status_code=400, detail="the connection went away") from exc
    if digest.hexdigest() != want:
        # Removed, or the next try would continue from bytes known to be wrong.
        part.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail=f"the body's SHA-256 is not the one declared ({size} bytes); nothing was kept",
        )
    os.replace(part, dest)
    log.info("upload checked", file=dest.name, bytes=size, resumed_from=start)
    return size


async def _read_capped(request: Request, limit: int) -> bytes:
    """Read a request body, refusing as soon as it passes `limit`.

    `await request.body()` buffers the whole thing and only then hands it over
    to be measured, and uvicorn imposes no default body cap - so a 4 GB POST to
    this endpoint was 4 GB of orchestrator memory before the 413 that rejected
    it. The check has to happen while reading, not after.

    The `content-length` header is not trusted to do this. It is the client's
    claim about the client's own body, so believing it would let a machine send
    a small number and a large body, which is exactly the shape of request this
    is meant to stop. It is used only to refuse early, before a byte is read,
    when the claim is *already* over the limit and honest.
    """
    claimed = request.headers.get("content-length")
    if claimed is not None and claimed.isdigit() and int(claimed) > limit:
        raise _TooLarge(int(claimed))
    chunks: list[bytes] = []
    read = 0
    async for chunk in request.stream():
        read += len(chunk)
        if read > limit:
            # Stop reading. Whatever the peer still has queued is discarded when
            # the connection closes under the 413.
            raise _TooLarge(read)
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("/jobs/{job_id}/adapter")
async def upload_adapter(
    job_id: str,
    request: Request,
    node_id: str,
    rank: int = 8,
    alpha: int = 16,
    targets: str = "q_proj,v_proj",
    # -1 is the run's final shard; below it, each step left a file no row
    # names (input review, 2026-11-09).
    step: int = Query(-1, ge=-1),
    kind: Literal["adapter", "optimizer"] = "adapter",
) -> dict[str, Any]:
    """One stage's LoRA weights, as raw safetensors bytes.

    Raw rather than multipart because the client is a small Rust supervisor and
    a file upload here is one file with no fields around it.
    """
    # Bound to the `node_id` in the query: uploading over another stage's shard
    # is how a merged adapter comes out as somebody else's weights.
    auth.verify_worker(request, node_id)
    job = await run_in_threadpool(_jobs.get, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    # Asked before the body is read as well as after: a group excused while its
    # checkpoint was on the way sent 36 MB over the relay to be refused
    # (2026-11-03). After, too, because the group can be excused mid-stream.
    if node_id not in job.progress.stages:
        raise HTTPException(status_code=409, detail=f"{node_id} holds no stage of job {job_id}")
    # Streamed straight to disk. A full-weight shard is hundreds of megabytes and
    # three groups upload at once, so buffering it here was the orchestrator's
    # memory ceiling on a machine with 7 GB of RAM.
    # Named by step, so the previous checkpoint survives the next one: the
    # store keeps it as `<kind>-prev` for a rollback, and deletes the one
    # before it (`Store._rotate`).
    # `@` is in no node name: with `-`, `a` at step -1 and `a-` at step 1 were
    # one file.
    dest = _shard_dir(job_id) / f"{kind}-{node_id}@{step}.safetensors"
    if (held := _held(request, dest)) is not None:
        return {"held": held}
    began = time.monotonic()
    try:
        size = await _stream_to_file(request, dest, MAX_ADAPTER_BYTES)
    except _TooLarge as exc:
        raise HTTPException(
            status_code=413,
            detail=f"over the {MAX_ADAPTER_BYTES} byte limit; stopped reading at {exc.read}",
        ) from exc
    if not size:
        with contextlib.suppress(OSError):
            dest.unlink()
        raise HTTPException(status_code=422, detail="empty body")
    # A checkpoint times the link as a sync does (T14b): a job with no sync
    # sent nothing else, and its next launch sizes its checkpoints by this.
    await run_in_threadpool(
        _registry.record_upload, node_id, size - _resumed_from(request), time.monotonic() - began,
    )
    was_complete = (await run_in_threadpool(_jobs.adapter_status, job))["complete"]
    try:
        await run_in_threadpool(
            _jobs.record_adapter,
            job, node_id, rank=rank, alpha=alpha, targets=targets, step=step,
            kind=kind, path=str(dest), size=size,
        )
    except KeyError as exc:
        # Refused after it landed, so nothing will ever point at the file: on
        # the pilot each such checkpoint stayed, 36 MB a time, and the job's
        # shard directory grew with every group excused mid-upload.
        if _store is not None:
            await run_in_threadpool(_store.discard_unrecorded, str(dest))
        raise HTTPException(
            status_code=409, detail=f"{node_id} holds no stage of job {job_id}"
        ) from exc
    except AdapterError as exc:
        # Its tensors say another rank or other modules than the upload did.
        if _store is not None:
            await run_in_threadpool(_store.discard_unrecorded, str(dest))
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        # No store. Refusing beats accepting an upload that vanishes and leaving
        # someone waiting for a download that will never work.
        with contextlib.suppress(OSError):
            dest.unlink()
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    status = await run_in_threadpool(_jobs.adapter_status, job)
    if status["complete"] and not was_complete:
        # The adapter is ready to download: what *Try it* waits for (U4).
        _publish_state(job)
    return {
        "job_id": job_id, "node_id": node_id, "bytes": size,
        "complete": status["complete"], "missing": status["missing"],
    }


def _stream_adapter(job: Job) -> Response:
    headers = {
        "content-disposition": 'attachment; filename="adapter_model.safetensors"',
        "x-dscp-job": job.job_id,
    }
    # Merged into a fresh file per request and deleted once it has been sent.
    # Not cached: the shards are the durable thing, and a stored copy could
    # disagree with them after a re-upload. Not held in memory either - a
    # full-weight artefact is a whole model, on an orchestrator with 7 GB.
    out = _shard_dir(job.job_id) / f"merged-{uuid.uuid4().hex[:8]}.safetensors"
    try:
        warnings = merge_artefact_to(_jobs, job, out)
    except MergeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except _NotOnDisk:
        # Every shard of this job predates the move to files, so there is
        # nothing to stream from. The in-memory merge is what it was built with.
        try:
            blob, warnings = _jobs.merged_adapter(job)
        except AdapterError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if warnings:
            headers["x-dscp-warnings"] = "; ".join(w for w in warnings if w)
        headers["x-dscp-sha256"] = hashlib.sha256(blob).hexdigest()
        return Response(
            content=blob, media_type="application/octet-stream", headers=headers
        )
    except AdapterError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if warnings:
        headers["x-dscp-warnings"] = "; ".join(w for w in warnings if w)
    headers["x-dscp-sha256"] = _sha256_of(out)
    return FileResponse(
        out, media_type="application/octet-stream", headers=headers,
        background=BackgroundTask(lambda: out.unlink(missing_ok=True)),
    )


@router.get("/jobs/{job_id}/adapter")
def download_adapter(job_id: str, request: Request) -> Response:
    # The artefact. D2 says the submitter owns these weights, and until now
    # anyone who could reach the port could take them.
    """The finished adapter, or a refusal that says what is missing.

    409 rather than a partial file. A merged adapter with a hole in it loads
    perfectly and behaves as the untouched base for the missing layers, so
    handing one over would be handing over a different model without saying so.
    """
    auth.require_operator(request, ticket=True)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return _stream_adapter(job)


class TicketBody(BaseModel):
    path: str = Field(min_length=1, max_length=512)


@router.post("/tickets")
def mint_ticket(body: TicketBody, request: Request) -> dict[str, Any]:
    """A ticket for one operator-only file, so a browser can save it through a
    plain link and stream it to disk rather than hold it whole in a tab (U39).
    Only the artefact's routes take one; for any other path it opens nothing."""
    auth.require_operator(request)
    return {"ticket": auth.ticket(body.path), "expires_in_s": auth.TICKET_TTL_S}


@router.get("/jobs/{job_id}/eval/adapter")
def download_eval_adapter(job_id: str, request: Request, node_id: str = "") -> Response:
    """The assembled adapter for post-training evaluation.

    Accessible only to the designated evaluator worker for a DONE LoRA job.
    """
    auth.verify_worker(request, node_id)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    if job.state is not JobState.DONE:
        raise HTTPException(
            status_code=409,
            detail=f"job {job_id} is in state {job.state}, must be done to download eval adapter",
        )
    if not node_id or job.evaluator != node_id:
        raise HTTPException(
            status_code=403,
            detail=f"{node_id} is not the designated evaluator for job {job_id}",
        )
    return _stream_adapter(job)


# ─────────────────────────── outer sync (#31) ───────────────────────────
#
# Two calls, in the order a stage makes them: put my weights in for outer step
# n, then give me the result. Polling rather than a push, per D9 - half this
# pool cannot be dialled, and the stage is already talking to this orchestrator
# every couple of seconds to report progress.
#
# The barrier is here rather than between peers because the orchestrator is the
# only thing every group already talks to. A peer-to-peer all-reduce across
# groups would need every group to reach every other, which is exactly the
# reachability problem D8's relay exists for and #34 says is unbuilt.


def attachable(base: str, adapter_id: str | None = None) -> list[tuple[Job, float]]:
    """Finished adapters over `base` that a served model can attach, with their alpha.

    A LoRA job that is done, trained over a model of this name, whose shards
    are all here. With `adapter_id`, that one or nothing.
    """
    out: list[tuple[Job, float]] = []
    for j in _jobs.all():
        if j.mode != "lora" or j.state is not JobState.DONE or j.model_name != base:
            continue
        if adapter_id is not None and j.job_id != adapter_id:
            continue
        try:
            alpha = float(_jobs.adapter_config(j)["lora_alpha"])
        except (AdapterError, KeyError, TypeError, ValueError):
            continue
        out.append((j, alpha))
    return out


@router.get("/jobs/{job_id}/adapters/{adapter_id}")
def served_adapter(job_id: str, adapter_id: str, node_id: str, request: Request) -> Response:
    """An adapter for a stage of a serving job to attach (Q5).

    Asked by a stage's supervisor the first time a request names the adapter.
    The whole model's adapter, as `/resume` hands out: a stage takes the keys
    for its own layers. For workers, and only those holding a stage of the
    serving job - `/adapter` is the submitter's door and takes the operator
    token, which a worker does not have.
    """
    auth.verify_worker(request, node_id)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    if node_id not in job.progress.stages:
        raise HTTPException(
            status_code=409, detail=f"{node_id} holds no stage of job {job_id}")
    found = attachable(job.model_name, adapter_id)
    if not found:
        raise HTTPException(
            status_code=404,
            detail=f"{adapter_id} is not a finished adapter over {job.model_name}")
    adapter = found[0][0]
    # Any finished adapter over the model may be named, a private job's too.
    if _private(adapter):
        _lab_only(node_id, PRIVATE_TIER_1)
    out = _shard_dir(adapter.job_id) / f"merged-{uuid.uuid4().hex[:8]}.safetensors"
    try:
        merge_artefact_to(_jobs, adapter, out)
    except (MergeError, AdapterError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except _NotOnDisk:
        try:
            blob, _ = _jobs.merged_adapter(adapter)
        except AdapterError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return Response(content=blob, media_type="application/octet-stream",
                        headers={"x-dscp-sha256": hashlib.sha256(blob).hexdigest()})
    return FileResponse(
        out, media_type="application/octet-stream",
        headers={"x-dscp-sha256": _sha256_of(out)},
        background=BackgroundTask(out.unlink, missing_ok=True),
    )


@router.post("/jobs/{job_id}/sync/{outer_step}")
async def upload_sync(
    job_id: str, outer_step: int, request: Request, node_id: str,
) -> dict[str, Any]:
    """This stage's adapter weights, as its group's contribution to one outer step.

    The reply says whether the step closed. A stage that sees `closed: false`
    polls the GET below; one that sees `true` can fetch immediately.
    """
    # Bound to the `node_id` in the query, like the adapter upload and for a
    # sharper reason: these weights are averaged into what every other group
    # then trains from, so a node able to upload as another node steers the
    # whole job rather than only its own artefact.
    auth.verify_worker(request, node_id)
    job = await run_in_threadpool(_jobs.get, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    if outer_step < 0:
        raise HTTPException(status_code=422, detail="outer_step cannot be negative")
    # Before a byte is read: a group let go in the evening uploads anyway, and
    # the refusal used to leave the file where it landed (D14, as `464e9ad`).
    if node_id not in job.progress.stages:
        raise HTTPException(status_code=409, detail=f"{node_id} is not a stage of job {job_id}")
    # Streamed to disk, exactly as the adapter upload is, and it matters more
    # here: a sync shard is the same size and *three arrive at once*, and the
    # streamed outer step can only be used if there are files to stream. Leaving
    # this on `_read_capped` put the bytes in SQLite, and `_stream_outer_step`
    # then found no paths and fell back to averaging in memory - the 9.1x-the-
    # model path the streaming exists to replace, entered silently.
    dest = _shard_dir(job_id) / f"sync-{node_id}.safetensors"
    if (held := _held(request, dest)) is not None:
        return {"held": held}
    began = time.monotonic()
    try:
        size = await _stream_to_file(request, dest, MAX_ADAPTER_BYTES)
    except _TooLarge as exc:
        raise HTTPException(
            status_code=413,
            detail=f"over the {MAX_ADAPTER_BYTES} byte limit; stopped reading at {exc.read}",
        ) from exc
    if not size:
        with contextlib.suppress(OSError):
            dest.unlink()
        raise HTTPException(status_code=422, detail="empty body")
    # The body arrives as the machine sends it, so reading it is its uplink.
    # Only what this request carried: a resumed upload's size is the file's.
    await run_in_threadpool(
        _registry.record_upload, node_id, size - _resumed_from(request), time.monotonic() - began,
    )
    # Before the close: it may drop this machine's group for being slow, and
    # the reply still says why (`uplink-slow`).
    stage = await run_in_threadpool(_jobs.stage_held, job, node_id)
    try:
        # On a worker thread, because this is where the outer step happens.
        # `accept_sync` is module-level so the averaging runs outside the shared
        # lock; that keeps the *lock* free, and nothing kept the **event loop**
        # free. Averaging two 724 MB shards and writing a slice per stage takes
        # one to two minutes, and for all of it uvicorn served nothing: every
        # worker saw `error sending request`, the dashboard stopped answering,
        # and the detector dropped machines that were fine. Four separate
        # timeouts had to be widened to tolerate a freeze that did not need to
        # exist.
        #
        # `download_sync` needs no such thing: it is a plain `def`, so FastAPI
        # already runs it in a threadpool. Only the `async def` handlers can
        # block the loop, and this is the one that does real work in one.
        result = await asyncio.to_thread(
            accept_sync,
            _jobs, job, node_id, b"", outer_step, path=str(dest), size=size,
        )
    except AdapterError as exc:
        if node_id not in job.progress.stages:
            # Let go while it was sending: nothing will read the file.
            with contextlib.suppress(OSError):
                dest.unlink()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    uplink = await run_in_threadpool(_jobs.sync_reading, job, stage)
    return {
        "job_id": job_id, "node_id": node_id, "bytes": size, **result,
        **({"uplink": uplink} if uplink is not None else {}),
    }


@router.get("/jobs/{job_id}/sync/{outer_step}")
def download_sync(
    job_id: str, outer_step: int, request: Request, node_id: str,
) -> Response:
    """The averaged global weights for this stage's layers, once the step closes.

    **202 while the step is still open**, which is the normal answer for however
    long the slowest group takes. A 404 would say the job or the stage is wrong
    and send a worker looking in the wrong place; an empty 200 would let it
    carry on with its own diverged weights believing it had synced.
    """
    # Any enrolled worker, and bound to the node whose layers are being asked
    # for: the slice returned says which layers this stage holds, which is not
    # secret, but the weights in it are the job's.
    auth.verify_worker(request, node_id)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    # Sliced on disk when the global weights are a file. `for_layers` parses
    # them to slice them, so serving one stage its share read the whole model -
    # 269 MB per fetch at 135M, with three stages fetching at once.
    # Before asking for the result: the stages still waiting are the only thing
    # that can close a step whose stragglers are gone. Nothing else looks at the
    # barrier's deadline once the last upload has landed, and an open step is
    # what forbids condemning the machine that owes it - see `close_stalled_sync`.
    close_stalled_sync(_jobs, job, outer_step)
    # One file a request, as `_stream_adapter`'s: each response removes its own
    # when it ends, and a fetch of the same slice resuming by range while the
    # cut one was still being sent lost its file to it (D17).
    slice_path = (_shard_dir(job_id)
                  / f"slice-{node_id}-{outer_step}-{uuid.uuid4().hex[:8]}.safetensors")
    try:
        streamed, served = sync_fetch_to(_jobs, job, node_id, outer_step, slice_path)
    except (SyncError, MergeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except AdapterError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    # The step the weights are *from*: later than asked for when the group fell
    # behind, and its trainer labels its next upload by it (D33).
    headers = {"x-dscp-job": job_id, "x-dscp-outer-step": str(served)}
    gid = _jobs.group_of(job, node_id)
    if gid is not None:
        if gid in job.reseeded_groups:
            headers["x-dscp-reseed"] = "1"
        # D35. Set at the close these weights came from, for the interval they start.
        headers["x-dscp-rate"] = str(_jobs.rate_of(job, gid))
        lease = _jobs.lease_for(job, gid, node_id)
        if lease is not None:
            headers["x-dscp-span-start"] = str(lease.read_from)
            headers["x-dscp-span-end"] = str(lease.end)
            headers["x-dscp-span-epoch"] = str(lease.epoch)

    if streamed is not None and streamed >= 0:
        # Of the whole slice, whatever range is asked for: a stage that was cut
        # continues by range and checks the file it ends up with.
        headers["x-dscp-sha256"] = _sha256_of(slice_path)
        return FileResponse(
            slice_path,
            media_type="application/octet-stream",
            headers=headers,
            background=BackgroundTask(lambda: slice_path.unlink(missing_ok=True)),
        )

    # `sync_fetch_to` says None for "the step is still open" and -1 for "this
    # job's weights are still a database blob". They are different answers and
    # only the second is a reason to try the in-memory path.
    #
    # Falling through on None meant that every poll of an open barrier - which
    # is the normal state for as long as the slowest group takes, and the
    # trainer polls throughout - went on to `sync_fetch`, which reads the global
    # weights to work out that it has nothing to return. On the 7 GB
    # orchestrator, during a live 360M run, that is a model read and discarded
    # per poll while the machine is already swapping.
    if streamed is None:
        return _sync_pending(job, job_id, outer_step)

    try:
        blob = _jobs.sync_fetch(job, node_id, outer_step)
    except AdapterError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if blob is None:
        return _sync_pending(job, job_id, outer_step)
    headers["x-dscp-sha256"] = hashlib.sha256(blob).hexdigest()
    return Response(
        content=blob,
        media_type="application/octet-stream",
        headers=headers,
    )


def _sync_pending(job: Job, job_id: str, outer_step: int) -> Response:
    """202: the barrier is open, and who it is waiting for.

    Not a 404, which would say the job or the stage is wrong and send a worker
    looking in the wrong place, and not an empty 200, which would let it carry
    on with its own diverged weights believing it had synced.
    """
    waiting = _jobs.sync_waiting_for(job, outer_step)
    return Response(
        content=json.dumps({
            "job_id": job_id, "outer_step": outer_step, "ready": False,
            "waiting_for": {str(g): n for g, n in waiting.items()},
        }),
        status_code=202,
        media_type="application/json",
    )


# ── Peer outer sync (docs/design/PEER_SYNC.md) ──
#
# The same barrier, with a manifest standing in for the weights. Every answer
# that is not "peer" is "hub", and a member told "hub" uploads to the ordinary
# endpoint above. `sync_path` on the job is what turns any of this on.


class ManifestBody(BaseModel):
    # Each tensor's name and byte count in the member's sync file.
    tensors: dict[str, int]


class FallbackBody(BaseModel):
    # Sent on to every member, so bounded and printable as a worker's word is.
    reason: Annotated[str, Field(max_length=500), AfterValidator(_said)] = ""


def _sync_job(job_id: str, outer_step: int, node_id: str) -> Job:
    """The job of a peer-exchange route, asked by one of its members.

    A machine in no job ended any job's exchange, and `share` read its body
    before anything asked whose it was (input review, 2026-11-09).
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    if outer_step < 0:
        raise HTTPException(status_code=422, detail="outer_step cannot be negative")
    if not job.is_member(node_id):
        raise HTTPException(status_code=403, detail=f"{node_id} holds no stage of job {job_id}")
    return job


@router.post("/jobs/{job_id}/sync/{outer_step}/manifest")
def peer_manifest(
    job_id: str, outer_step: int, body: ManifestBody, request: Request, node_id: str,
) -> dict[str, Any]:
    """A member's tensors in place of its weights. Answers `peer` or `hub`."""
    auth.verify_worker(request, node_id)
    job = _sync_job(job_id, outer_step, node_id)
    return _jobs.peer_manifest(job, node_id, outer_step, body.tensors, _registry)


@router.get("/jobs/{job_id}/sync/{outer_step}/plan")
def peer_plan(job_id: str, outer_step: int, request: Request, node_id: str) -> Response:
    """202 while members are arriving; then this member's peers and owners, or `hub`."""
    auth.verify_worker(request, node_id)
    job = _sync_job(job_id, outer_step, node_id)
    status, view = _jobs.peer_plan(job, node_id, outer_step, _registry)
    return Response(content=json.dumps(view), status_code=status,
                    media_type="application/json")


@router.post("/jobs/{job_id}/sync/{outer_step}/fallback")
def peer_fallback(
    job_id: str, outer_step: int, body: FallbackBody, request: Request, node_id: str,
) -> dict[str, Any]:
    """A member's exchange failed; the step goes to the hub for every member."""
    auth.verify_worker(request, node_id)
    job = _sync_job(job_id, outer_step, node_id)
    return _jobs.peer_fallback(job, node_id, outer_step, body.reason or "exchange failed")


@router.post("/jobs/{job_id}/sync/{outer_step}/share")
async def peer_share(
    job_id: str, outer_step: int, request: Request, node_id: str,
) -> dict[str, Any]:
    """An owner's averaged tensors: the step's record, a share at a time.

    The last share closes the step, stitching on a worker thread for the reason
    `upload_sync` averages on one.
    """
    auth.verify_worker(request, node_id)
    job = await run_in_threadpool(_sync_job, job_id, outer_step, node_id)
    dest = _shard_dir(job_id) / f"share-{node_id}-{outer_step}.safetensors"
    if (held := _held(request, dest)) is not None:
        return {"held": held}
    # A share sent again (a cut, a reply that outlived the client's timeout)
    # is the one already taken. Written over and then removed as refused, it
    # was the file the closer was stitching, and the step went to the hub
    # (review, 2026-11-08).
    taken = _jobs.peer_share_taken(job, node_id, outer_step)
    if taken is not None:
        return {"accepted": True, "outer_step": outer_step, "closed": taken, "path": "peer"}
    try:
        size = await _stream_to_file(request, dest, MAX_ADAPTER_BYTES)
    except _TooLarge as exc:
        raise HTTPException(
            status_code=413,
            detail=f"over the {MAX_ADAPTER_BYTES} byte limit; stopped reading at {exc.read}",
        ) from exc
    if not size:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="empty body")
    try:
        return await asyncio.to_thread(close_peer_step, _jobs, job, node_id, outer_step, dest)
    except AdapterError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/sync/{outer_step}/served")
def peer_served(job_id: str, outer_step: int, request: Request, node_id: str) -> Response:
    """What a member that assembled the step itself still needs: that it closed,
    and what `download_sync`'s headers would have said. 202 while it is open;
    `{"path": "hub"}` if it fell back, and then the member uploads."""
    auth.verify_worker(request, node_id)
    job = _sync_job(job_id, outer_step, node_id)
    served = _jobs.peer_served(job, outer_step)
    if served is None:
        return Response(content=json.dumps({"path": "peer", "ready": False}),
                        status_code=202, media_type="application/json")
    if served["path"] == "peer":
        gid = _jobs.group_of(job, node_id)
        if gid is not None:
            served["reseed"] = gid in job.reseeded_groups
            served["rate"] = _jobs.rate_of(job, gid)
            lease = _jobs.lease_for(job, gid, node_id)
            if lease is not None:
                served["span"] = [lease.read_from, lease.end, lease.epoch]
    return Response(content=json.dumps(served), media_type="application/json")


@router.get("/jobs/{job_id}/resume")
def download_resume(
    job_id: str, request: Request,
    kind: Literal["adapter", "optimizer"] = "adapter",
    step: int | None = None,
    node_id: str = "",
) -> Response:
    caller = auth.verify_worker(request, node_id)
    """The checkpoint a recovering job continues from.

    Separate from `/adapter`, which is the finished artefact. They answer
    different questions and have different completeness rules: this one is
    frozen at recovery time and is complete by construction, while that one is
    assembled from the shards of whichever stages are running now.
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    # The submitter's weights (D2), so not any enrolled worker's: a stage of
    # the job, whichever machine the solver just chose, and a Tier 1 verifier
    # recomputing a claim (D16). A private job's go to lab machines only (D12).
    if _private(job):
        _lab_only(caller, PRIVATE_TIER_1)
    elif _jobs.held_by(job, caller) is None:
        _lab_only(caller, (
            f"{caller} holds no stage of job {job_id}: its checkpoint goes to "
            f"the job's stages and to Tier 1 verifiers (D2, D16)"
        ))
    # Streamed from disk when it is there. A full-weight resume file is the
    # whole model, and `Response(content=...)` holds all of it while the socket
    # drains - on an orchestrator that has already merged it once.
    # `step` is where the asking worker resumes (its assignment's
    # `resume_step`): nothing newer is served, because after a rollback newer is
    # the weights that spiked. An older worker does not send it.
    # A freeze the dispatcher's pass made is merged here if its own settle has
    # not got to it, so what is served is never the point before it.
    settle_freezes(_jobs, job_id)
    # The asker's own moments where the weights are the sync's: they carry
    # none, and a stage keeps its own across a sync. `node_id` is the token's.
    on_disk = (_jobs.own_moments_path(job, node_id, step) if kind == "optimizer" else None) \
        or _jobs.resume_checkpoint_path(job, kind, step)
    # Not the step it resumes at: its own shard from the step before is.
    if step is not None and node_id and (on_disk is None or on_disk[1] != step):
        on_disk = _jobs.own_checkpoint_path(job, node_id, kind, step) or on_disk
    if on_disk is not None and on_disk[0].exists():
        headers = {
            "content-disposition": f'attachment; filename="resume.{kind}.safetensors"',
            "x-dscp-step": str(on_disk[1]),
        }
        # T12: a stage is sent its own blocks and the tensors of none, not the
        # whole model and its moments - at 1-2B and P=3, 2 GB of weights and
        # as much again of moments to every stage, over a relay an hour. One
        # file a request, as the sync slice's, and the same bytes each time
        # for the same point, so a cut fetch continues by range.
        held = _jobs.held_by(job, node_id) if node_id else None
        if held is not None:
            part = _shard_dir(job_id) / f"resume-{node_id}-{kind}-{uuid.uuid4().hex[:8]}.safetensors"
            try:
                cut = stage_part_to(on_disk[0], part, held[0], held[1])
            except (OSError, MergeError, SyncError) as exc:
                # The store rotated it while it was read: the whole file, as before.
                log.warning("resume part not cut", job_id=job_id, node_id=node_id, error=str(exc))
                cut = None
            if cut is not None:
                headers["x-dscp-sha256"] = _sha256_of(part)
                return FileResponse(
                    part, media_type="application/octet-stream", headers=headers,
                    background=BackgroundTask(lambda: part.unlink(missing_ok=True)),
                )
            part.unlink(missing_ok=True)
        headers["x-dscp-sha256"] = _file_digest(on_disk[0])
        return FileResponse(on_disk[0], media_type="application/octet-stream", headers=headers)
    try:
        blob, at = _jobs.resume_checkpoint(job, kind, step)
    except AdapterError as exc:
        # 404 for the optimiser rather than 409: its absence is ordinary - a job
        # checkpointed before moments were kept, or a stage that crashed between
        # the two writes - and the worker treats it as "start Adam at zero",
        # which is what every resume did until now.
        code = 404 if kind == "optimizer" else 409
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return Response(
        content=blob,
        media_type="application/octet-stream",
        headers={
            "content-disposition": f'attachment; filename="resume.{kind}.safetensors"',
            "x-dscp-step": str(at),
            "x-dscp-sha256": hashlib.sha256(blob).hexdigest(),
        },
    )


# ───────────────── arithmetic spot-checks (#33, D14) ─────────────────
#
# D14 meters *verified* work, and until now "verified" meant a stage's step
# count matched its group's median. These are what let it mean the arithmetic:
# a stage commits to what it computed, the orchestrator samples a few claims,
# somebody recomputes them, and the answer reaches the ledger.


@router.post("/jobs/{job_id}/commitments")
def upload_commitment(
    job_id: str, body: CommitmentBody, request: Request, node_id: str,
) -> dict[str, Any]:
    """What this stage claims it computed for one microbatch."""
    # Bound to the `node_id` in the query. A stage committing as another stage
    # is a way to have somebody else's credit marked unverified, which is a
    # cheaper attack than doing the work badly.
    auth.verify_worker(request, node_id)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    try:
        claim = _jobs.record_commitment(job, node_id, body.model_dump())
    except CommitError as exc:
        # 422 rather than 409: the claim is malformed, not in conflict with
        # anything, and those send a worker author to different places. Caught
        # before `AdapterError` because it is not one - `CommitError` is a
        # `ValueError`, and without this it left here as a 500.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AdapterError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"job_id": job_id, "node_id": node_id, "step": claim.step,
            "microbatch": claim.microbatch, "k": claim.k}


@router.get("/jobs/{job_id}/challenges")
def job_challenges(
    job_id: str, request: Request, limit: int = 4, seed: int = 0,
) -> dict[str, Any]:
    """Which of this job's claims are worth recomputing, and what that needs.

    Any enrolled worker may ask: a verifier is whichever machine has capacity,
    not a named one. What it may *not* do is choose which claim to check - the
    sampling is the orchestrator's, because a verifier that picked its own
    targets could agree to check only its friends.

    Tier 1 only, as `/verify/work` is (D16): a stage that sees which of its
    claims are queued for checking can replace them before the verdict, and a
    private job's dataset spec is in the answer (accounting review, 2026-11-08).
    """
    _lab_only(auth.verify_worker(request), VERIFY_TIER_1)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return {"job_id": job_id, "challenges": _jobs.challenges(job, limit, seed)}


# Who may rule on a claim (D16).
VERIFY_TIER_1 = (
    "verification is Tier 1 work (D16): a verdict decides whether "
    "somebody is paid, so it comes from a machine an administrator controls"
)
# What a private job holds (D12).
PRIVATE_TIER_1 = (
    "this belongs to a job that runs on Tier 1 machines only (D12): its "
    "data and its weights go to lab machines and to no others"
)


def _is_lab(node_id: str) -> bool:
    """Whether the registry has `node_id` as a Tier 1 machine.

    The registry's tier, never the caller's word: a machine that joined by
    invitation is held to the tier its device row was given (`register`).
    """
    report = _registry.report(node_id) if node_id else None
    return report is not None and report.tier == TIER_LAB


def _corpora_in_use() -> set[str]:
    """The corpora of jobs that have not finished, which `trim` must leave."""
    return {j.corpus_name for j in _jobs.all() if j.state not in TERMINAL and j.corpus_name}


def _lab_only(node_id: str, detail: str) -> None:
    """403 unless `node_id` is a Tier 1 machine. An open pool has no
    identities to tell apart, so nothing is refused there."""
    if auth.enabled() and not _is_lab(node_id):
        raise HTTPException(status_code=403, detail=detail)


def _private(job: Job) -> bool:
    """A job whose data and weights stay on lab machines (D12), the rule the
    evaluator is chosen by too."""
    return job.tier1_only or job.dataset_privacy != "public"


def _uploaded_name(job: Job) -> str:
    """The uploaded dataset (`file:<id>`) a job reads, or ''."""
    with contextlib.suppress(ValueError, AttributeError, TypeError):
        source = str(json.loads(job.dataset).get("source", ""))
        if source.startswith("file:"):
            return source.removeprefix("file:")
    return ""


def _private_dataset(dataset_id: str) -> bool:
    return any(_private(j) and _uploaded_name(j) == dataset_id for j in _jobs.all() if j.dataset)


def _private_corpus(name: str) -> bool:
    return any(_private(j) and j.corpus_name == name for j in _jobs.all())


@router.get("/verify/work")
def verification_work(request: Request, limit: int = 1, seed: int = 0) -> dict[str, Any]:
    """A spot-check for an idle machine to run (#33, D14).

    Pool-wide, because a verifier does not know which jobs exist. Tier 1 only,
    and that is D16 rather than convenience: a verifier's answer decides whether
    somebody gets paid, so it has to come from a machine an administrator
    controls rather than from a volunteer laptop that could be the very node
    being checked.
    """
    node_id = auth.verify_worker(request)
    _lab_only(node_id, VERIFY_TIER_1)
    return {"work": _jobs.verification_work(limit, seed)}


@router.post("/jobs/{job_id}/verdict")
def submit_verdict(
    job_id: str, body: VerdictBody, request: Request,
) -> dict[str, Any]:
    """A recomputation of a challenged microbatch. The orchestrator judges it.

    The verifier sends the tensor it computed and nothing else - it does not get
    to say whether the claim held. The comparison and the calibrated tolerance
    live here, so a dishonest verifier can decline to answer but cannot condemn
    a stage that did its work.
    """
    # Any enrolled worker, and deliberately *not* bound to `body.node_id`: the
    # whole point is that somebody other than the claimant recomputed this.
    # `verify_worker` returns whoever the token belongs to.
    verifier = auth.verify_worker(request)
    # The same rule as the work it answers: a verdict zeroes a stage's pay
    # (`meter`), and the last one recorded stands.
    _lab_only(verifier, VERIFY_TIER_1)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    # Marking your own homework. Only reachable on a pool with a secret set -
    # an open pool has no identities to compare, and that is one more reason an
    # open pool's "verified" is worth less.
    if verifier and body.node_id == verifier:
        raise HTTPException(
            status_code=403,
            detail="a stage cannot rule on its own commitment",
        )
    try:
        verdict = _jobs.record_verdict(
            job, body.node_id, body.step, body.microbatch,
            Evidence.from_json(body.model_dump()), by=verifier,
        )
    except AdapterError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CommitError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"job_id": job_id, **verdict.as_json()}


@router.get("/jobs/{job_id}/adapter/config")
def adapter_config(job_id: str, request: Request) -> Response:
    """The config that loads beside the artefact, so the pair loads anywhere.

    `adapter_config.json` in PEFT's schema for an adapter; the model's own
    `config.json` for a pre-training job, whose artefact is the whole model.
    """
    auth.require_operator(request, ticket=True)
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    try:
        cfg = _jobs.adapter_config(job)
    except AdapterError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    name = "config.json" if job.mode == "pretrain" else "adapter_config.json"
    return Response(
        content=json.dumps(cfg, indent=2),
        media_type="application/json",
        headers={"content-disposition": f'attachment; filename="{name}"'},
    )


# ───────────────────────── datasets ─────────────────────────
#
# The upload half of #19's decision. The other half - a streamed Hugging Face
# dataset - needs nothing here: the worker fetches it, and the orchestrator only
# ever carries the name.
#
# Files land on disk beside the store rather than in it. A corpus is bytes
# nothing here parses, it can be far larger than a row should be, and SQLite
# would hold the whole thing in memory to hand it back. The id is derived from
# the content, so the same corpus uploaded twice is stored once and a job that
# names one gets exactly the bytes that were uploaded under that name.

# Large enough for a real fine-tuning corpus, small enough that a mistake is not
# a disk. Anything bigger belongs on the Hub, which is what the streaming path
# is for.
MAX_DATASET_BYTES = 2 * 1024 * 1024 * 1024


_scratch_datasets: Path | None = None
_scratch_lock = threading.Lock()


def _dataset_dir() -> Path:
    """Beside the store, so one path configures both. `:memory:` gets a temp
    directory of this process's own, removed when it exits: a run that is
    deliberately keeping nothing. One shared path kept a corpus one run wrote,
    and the next run's test of an absent corpus found it."""
    global _scratch_datasets
    if _store is None or _store.path == ":memory:":
        # Requests run on threads: two making one each would lose an upload.
        with _scratch_lock:
            if _scratch_datasets is None:
                _scratch_datasets = Path(tempfile.mkdtemp(prefix="dscp-datasets-"))
                atexit.register(shutil.rmtree, _scratch_datasets, ignore_errors=True)
            return _scratch_datasets
    return Path(_store.path).resolve().parent / "datasets"


@router.post("/datasets")
async def upload_dataset(request: Request) -> dict[str, Any]:
    """Store a corpus and return the id a job names it by.

    Streamed to disk with a running hash, so the cap applies while reading and a
    corpus larger than memory is fine. The id is the content hash: uploading the
    same corpus twice is idempotent, and a job's `file:<id>` cannot silently
    come to mean different bytes.
    """
    auth.require_operator(request)
    directory = _dataset_dir()
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.blake2b(digest_size=16)
    size = 0
    fd, temp = tempfile.mkstemp(dir=directory, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_DATASET_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"over the {MAX_DATASET_BYTES} byte limit; stopped "
                               f"reading at {size}. A corpus this large belongs on "
                               f"the Hub - name it with `hf:` instead.",
                    )
                digest.update(chunk)
                handle.write(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="empty body")
        dataset_id = f"{digest.hexdigest()}.jsonl"
        # Renamed into place only once it is complete, so a job can never read a
        # half-uploaded corpus - the failure would be a truncated last document
        # and a loss curve that looks fine.
        os.replace(temp, directory / dataset_id)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)

    log.info("dataset uploaded", dataset_id=dataset_id, bytes=size)
    return {"dataset_id": dataset_id, "bytes": size, "source": f"file:{dataset_id}"}


@router.get("/datasets/{dataset_id}")
def download_dataset(dataset_id: str, request: Request) -> Response:
    node = auth.verify_worker(request)
    """The corpus itself, for a worker that was assigned a job naming it."""
    if _private_dataset(dataset_id):
        _lab_only(node, PRIVATE_TIER_1)
    directory = _dataset_dir()
    try:
        path = (directory / dataset_id).resolve()
        found = path.is_relative_to(directory.resolve()) and path.exists()
    except (ValueError, OSError):  # a NUL, or a name too long to be a file
        found = False
    if not found:
        raise HTTPException(status_code=404, detail=f"no dataset {dataset_id}")
    # From the file, with its digest, so a worker streams it to disk, continues
    # a transfer that was cut, and checks the whole before a trainer reads it.
    return FileResponse(
        path,
        media_type="application/x-ndjson",
        headers={
            "content-disposition": f'attachment; filename="{dataset_id}"',
            "x-dscp-sha256": _sha256_beside(path),
        },
    )


def _sha256_beside(path: Path) -> str:
    """A file's SHA-256, worked out once and kept beside it."""
    beside = path.with_name(path.name + ".sha256")
    if beside.exists():
        return beside.read_text().strip()
    digest = _sha256_of(path)
    beside.write_text(digest)
    return digest


@router.get("/datasets")
def list_datasets(request: Request) -> dict[str, Any]:
    auth.require_operator(request)
    directory = _dataset_dir()
    if not directory.exists():
        return {"count": 0, "datasets": []}
    rows = [
        {"dataset_id": f.name, "bytes": f.stat().st_size}
        for f in sorted(directory.iterdir())
        if f.is_file() and f.suffix == ".jsonl"
    ]
    return {"count": len(rows), "datasets": rows}


# ───────────────────────── built corpora, shared (D37) ─────────────────────────
#
# A dataset becomes a corpus on a machine that has the tokeniser, and it used to
# become one on *every* machine that reads data: each downloaded the dataset,
# tokenised it and wrote the same file. Now one builds it and the rest fetch it,
# so only one machine in a pool needs the internet and the minutes.
#
# The name is the one `daemon/data/prepare.py::cache_key` computes - a hash of
# the spec, the tokeniser's vocabulary and the window width - so the asker has
# already decided exactly which bytes it wants and nothing here has to. What
# this adds is who builds: the first machine to ask for a corpus nobody has is
# told to build it, and every later one is told to wait.
#
# **A corpus is trusted as far as the machine that built it.** Any enrolled
# worker may be the builder, which is the trust an averaged gradient from that
# machine already gets. The digest protects the transfer, not the contents.

# How long a machine told to build is waited for. Its trainer dying takes the
# claim with it only through this, so it bounds how long a job waits on a
# builder that is gone; the next asker inherits the build.
CORPUS_CLAIM_S = 1800.0
# How long a build here may take to say which corpus it builds, and to build
# it; past either it is stopped. With no deadline, one hung before it said its
# name had every corpus nobody held answered "wait", and one hung after held a
# claim that never lapses (D22). Six hours is past any corpus a coordinator
# builds from one dataset.
CORPUS_NAME_S = 300.0
CORPUS_BUILD_S = 6 * 3600.0

_CORPUS_NAME = re.compile(r"[0-9a-f]{32}\.bin")
_corpus_claims: dict[str, tuple[str, float]] = {}
_corpus_lock = threading.Lock()
# Who holds a claim when the builder is this process. Not a name a machine can
# register under, so no worker is ever taken for it.
COORDINATOR = "the coordinator"
# Builds started here whose corpus has no name yet: the few seconds it takes a
# process to load a tokeniser. A machine that asks in them is told to wait.
_corpus_pending = 0


def _corpus_path(name: str) -> Path:
    """Where a shared corpus lives. 404 for any name `cache_key` cannot produce,
    which is also what keeps a name from being a path."""
    if not _CORPUS_NAME.fullmatch(name):
        raise HTTPException(status_code=404, detail=f"no corpus {name}")
    return _dataset_dir() / "corpora" / name


# How often a copy of the database is made at most. Training writes a row a
# step, so without this every machine that asks would be handed a new copy.
REPLICA_MIN_S = 10.0
_replica_lock = threading.Lock()
# The copy on offer: its file, term, sequence, digest, and when it was made.
_replica: tuple[Path, int, int, str, float] | None = None


@router.get("/replica")
def replica(request: Request, node_id: str = "", have: str = "") -> Response:
    """The pool's state as a file, for a machine that may have to stand in (D37).

    Any machine of the pool may ask, with the copy it holds as `have`
    (`<term>.<seq>`). 202 `current` when that is the one on offer; otherwise a
    consistent copy of the database with its term, sequence and digest. A
    machine asks at every heartbeat, so what it holds is at most that old.

    It is the database and not the files it names: the weights of an
    unfinished job are fetched by digest, separately (U2).

    Over the sealed port only, where the pool has one. Everything a
    coordinator knows is in this file.
    """
    global _replica
    node = auth.verify_worker(request, node_id)
    store = _standby(request)
    with _replica_lock:
        now = time.monotonic()
        stale = _replica is None or (now - _replica[4] >= REPLICA_MIN_S and store.changed())
        if stale:
            folder = Path(store.path).parent / "replica-out"
            scratch = folder / "next.db"
            term, seq, digest = store.snapshot(scratch, roster=_roster())
            # Named by what it is, so one being read is never the one replaced.
            path = folder / f"{term}-{seq}.db"
            scratch.replace(path)
            for old in folder.glob("*.db"):
                if old != path and (_replica is None or old != _replica[0]):
                    old.unlink(missing_ok=True)
            _replica = (path, term, seq, digest, now)
            log.info("replica made", term=term, seq=seq, bytes=path.stat().st_size)
        path, term, seq, digest, _ = _replica  # type: ignore[misc]
    # What it says it holds is what the succession order ranks it by, and it
    # can hold no copy newer than the one on offer: a number past that put any
    # machine first, and one past 64 bits made every machine's roster
    # unreadable (`Entry.replica` is two u64s), so nobody could stand in.
    held = have.split(".")
    if len(held) == 2 and all(part.isascii() and part.isdigit() and len(part) <= 20 for part in held):
        _registry.set_replica_held(node, *min((int(held[0]), int(held[1])), (term, seq)))
    if have == f"{term}.{seq}":
        return JSONResponse(status_code=202, content={"state": "current", "term": term, "seq": seq})
    return FileResponse(
        path,
        media_type="application/octet-stream",
        headers={"x-dscp-sha256": digest, "x-dscp-term": str(term), "x-dscp-seq": str(seq)},
    )


# What a standby holds of one job's files at most. A LoRA job's are megabytes;
# a full-weight job's global weights are the model, rewritten at every outer
# close, and sending that to every machine every close would cost the pool
# more than the sync it protects.
REPLICA_JOB_MAX_BYTES = int(float(os.environ.get("DSCP_REPLICA_MAX_GB", "2")) * 1e9)
_file_digests: dict[tuple[str, int, int], str] = {}


def _digest_of(path: Path) -> str:
    """A file's SHA-256, worked out once for each version of it."""
    info = path.stat()
    key = (str(path), info.st_size, info.st_mtime_ns)
    if key not in _file_digests:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        for old in [k for k in _file_digests if k[0] == key[0]]:
            del _file_digests[old]
        _file_digests[key] = h.hexdigest()
    return _file_digests[key]


def _standby(request: Request) -> Store:
    """What a machine of the pool would stand in with, once it has shown its token."""
    if _store is None or _store.path == ":memory:":
        raise HTTPException(
            status_code=404,
            detail="this coordinator keeps no database, so there is nothing to stand in with",
        )
    if get_pool().sealed_port and request.url.scheme != "https":
        raise HTTPException(
            status_code=403,
            detail=f"the pool's state is given over the sealed port only ({get_pool().sealed_port})",
        )
    return _store


def _size_and_digest(path: Path) -> tuple[int, str] | None:
    """A listed file's size and digest, or None when it went since it was
    listed: the store keeps two shards a stage and deletes the older as a
    newer lands, at any moment between a folder read and its files'."""
    try:
        return path.stat().st_size, _digest_of(path)
    except FileNotFoundError:
        return None


def _job_files(store: Store, job_id: str) -> list[Path]:
    """The files the database names for one job: everything whole in its folder."""
    folder = Path(store.path).resolve().parent / "shards" / job_id
    if not folder.is_dir():
        return []
    return sorted(
        f for f in folder.iterdir()
        if f.is_file() and not f.name.endswith((".partial", ".part"))
    )


def _roster() -> list[dict[str, Any]]:
    """Every machine that is here now and has a key, with what ranks it (D37).

    Here now, because a ballot comes from a machine that is running. With a
    key, because a ballot is a signature and a machine enrolled by the shared
    secret alone has nothing to sign with.
    """
    out: list[dict[str, Any]] = []
    for view in _registry.snapshot():
        report = view.report
        if view.health in (NodeHealth.DRAINING, NodeHealth.UNKNOWN) or _store is None:
            continue
        device = _store.device_by_node(report.node_id)
        if device is None or device.get("refused_at"):
            continue
        facts = _registry.standby_of(report.node_id)
        free = (_registry.storage_of(report.node_id) or {}).get("free_bytes")
        out.append({
            "id": device["device_id"],
            "node_id": report.node_id,
            "public_key": bytes(device["public_key"]).hex(),
            "tier": report.tier,
            "wired": any(e.kind == "wired" for e in report.endpoints),
            "battery": bool(facts.get("battery")),
            "dialable": _registry.dialable_of(report.node_id),
            "free_gb": round(free / 1e9, 1) if isinstance(free, int) else 0.0,
            "replica": list(facts.get("replica", (0, 0))),
            "boot_at": int(facts.get("boot_at", 0)),
            # Where the others would find it, if it were the one.
            "host": report.host,
            "addrs": [e.addr for e in report.endpoints],
        })
    for entry in out:
        # The pool's word that it may, given while the pool can still speak,
        # and only to a machine that could. Anything else in a row is a claim;
        # this is the part a machine cannot make for itself.
        # A machine that took the pool over repeats the pool's word where it
        # holds one that is still good, and gives none of its own.
        if succession.able(entry):
            with contextlib.suppress(pools.PoolError):
                entry["may_coordinate"] = get_pool().may_coordinate(
                    entry["id"], bytes.fromhex(entry["public_key"]),
                )
    return sorted(out, key=lambda e: e["id"])


def _word(roster: list[dict[str, Any]]) -> dict[str, Any]:
    """The pool's signature over who is in it, made again only when that
    changes.

    Every machine asks at its own heartbeat, and each has to hold the same
    word: a machine refuses a claim counted against an older list than its
    own, so a word signed afresh for each asker would have every machine
    refusing every other's.
    """
    global _roster_word
    ids = sorted(e["id"] for e in roster)
    if _roster_word is None or _roster_word["ids"] != ids:
        _roster_word = get_pool().roster_word(ids)
    return _roster_word


@router.get("/replica/roster")
def replica_roster(request: Request, node_id: str = "") -> dict[str, Any]:
    """Who is in the pool now, and the order they would coordinate in (D37).

    The same rows are in the copy of the database (`roster`), for the machine
    that takes over; this is them for the machines that would vote, which
    compute the same order themselves (`daemon/succession.json`).
    """
    auth.verify_worker(request, node_id)
    _standby(request)
    roster = _roster()
    return {
        "roster": roster,
        # What a majority is a majority of (`models/election.py`).
        "word": _word(roster),
        "order": succession.rank(roster),
        "unable": succession.unable(roster),
    }


@router.get("/replica/files")
def replica_files(request: Request, node_id: str = "") -> dict[str, Any]:
    """What the database's rows point at, for every job that is not over (D37).

    A copy of the database knows every job and holds none of their weights:
    the rows name files on this machine's disk. These are those files, each
    with its size and digest, so a standby fetches the ones it lacks and
    nothing twice. A finished job's are not listed: its artefact is fetched by
    whoever wants it, and a successor has nothing to resume.

    A job whose files pass `DSCP_REPLICA_MAX_GB` (2) is in `left_out` with
    its size, not in `files`: a standby knows it does not hold that job.
    """
    node = auth.verify_worker(request, node_id)
    store = _standby(request)
    # A laptop may stand in (D37), and holds no private job's files (D12): it
    # is told it does not hold that job, as for one too large to copy.
    lab = not auth.enabled() or _is_lab(node)
    files: list[dict[str, Any]] = []
    left_out: list[dict[str, Any]] = []
    for job in _jobs.all():
        if job.state in TERMINAL:
            continue
        found = [(f, held) for f in _job_files(store, job.job_id) if (held := _size_and_digest(f))]
        total = sum(size for _, (size, _) in found)
        if total > REPLICA_JOB_MAX_BYTES or (_private(job) and not lab):
            left_out.append({"job_id": job.job_id, "bytes": total})
            continue
        files.extend(
            {"path": f"shards/{job.job_id}/{f.name}", "bytes": size, "sha256": digest}
            for f, (size, digest) in found
        )
    for f in _uploaded_datasets(private=lab):
        if held := _size_and_digest(f):
            files.append({"path": f"datasets/{f.name}", "bytes": held[0], "sha256": held[1]})
    return {"files": files, "left_out": left_out}


def _uploaded_datasets(private: bool = True) -> list[Path]:
    """The uploaded datasets (`file:<id>`) of every job that is not over,
    which a stand-in could not lease new windows of without (U2). Each is
    capped at `MAX_DATASET_BYTES` when it is uploaded. `private=False` leaves
    out any a private job reads (D12)."""
    out: dict[str, Path] = {}
    directory = _dataset_dir()
    for job in _jobs.all():
        if job.state in TERMINAL or not job.dataset:
            continue
        name = _uploaded_name(job)
        if name and (private or not _private_dataset(name)):
            # Found by listing the folder and never by joining the name to it.
            match = [f for f in directory.glob("*.jsonl") if f.name == name and f.is_file()]
            if match:
                out[name] = match[0]
    return [out[n] for n in sorted(out)]


@router.get("/replica/datasets/{dataset_id}")
def replica_dataset(dataset_id: str, request: Request, node_id: str = "") -> Response:
    """One of the uploaded datasets `/replica/files` lists, with its digest."""
    node = auth.verify_worker(request, node_id)
    _standby(request)
    lab = not auth.enabled() or _is_lab(node)
    match = [f for f in _uploaded_datasets(private=lab) if f.name == dataset_id]
    if not match:
        raise HTTPException(status_code=404, detail=f"no dataset {dataset_id} of an unfinished job")
    return FileResponse(match[0], media_type="application/x-ndjson",
                        headers={"x-dscp-sha256": _digest_of(match[0])})


@router.get("/replica/files/{job_id}/{name}")
def replica_file(job_id: str, name: str, request: Request, node_id: str = "") -> Response:
    """One of the files `/replica/files` lists, with its digest."""
    node = auth.verify_worker(request, node_id)
    store = _standby(request)
    job = _jobs.get(job_id)
    if job is not None and _private(job):
        _lab_only(node, PRIVATE_TIER_1)
    # Found by listing the folder and never by joining the name to it, which
    # is what keeps a name from being a path.
    match = [f for f in _job_files(store, job_id) if f.name == name] if job else []
    held = _size_and_digest(match[0]) if match else None
    if held is None or job is None or job.state in TERMINAL:
        raise HTTPException(status_code=404, detail=f"no file {name} of an unfinished job {job_id}")
    return FileResponse(
        match[0], media_type="application/octet-stream",
        headers={"x-dscp-sha256": held[1]},
    )


# What a release is made of, beside the assets its SHA256SUMS names.
RELEASE_FILES = ("SHA256SUMS", "SHA256SUMS.sig")
# The largest asset fetched on a machine's behalf: a worker is about 20 MB.
RELEASE_ASSET_MAX = 200 * 1024 * 1024
_release_fetch = threading.Lock()


def _fetch_release_asset(folder: Path, name: str, want: str) -> bool:
    """Another platform's asset of this release, fetched once from where the
    release is published (`DSCP_RELEASE_UPSTREAM`) and kept beside the rest.

    The binary holds only its own build, so a Windows laptop or a Mac in a
    pool coordinated from Linux was told there was no release to align to
    (D40). Kept only when it hashes to what the signed list says, which the
    asking binary checks again against its own key.
    """
    upstream = os.environ.get("DSCP_RELEASE_UPSTREAM", "").strip().rstrip("/")
    if not upstream.startswith("https://"):
        return False
    path = folder / name
    with _release_fetch:
        if path.is_file() and _digest_of(path) == want:
            return True
        part = folder / f".{name}.{os.getpid()}.part"
        try:
            import urllib.request

            req = urllib.request.Request(f"{upstream}/{name}",
                                         headers={"User-Agent": "dscp-coordinator"})
            digest, size = hashlib.sha256(), 0
            with urllib.request.urlopen(req, timeout=60) as r, part.open("wb") as out:  # noqa: S310
                while chunk := r.read(1 << 20):
                    size += len(chunk)
                    if size > RELEASE_ASSET_MAX:
                        raise ValueError(f"over {RELEASE_ASSET_MAX} bytes")
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != want:
                raise ValueError(f"hashes to {digest.hexdigest()}, not {want}")
            os.replace(part, path)
            return True
        except (OSError, ValueError) as exc:
            log.warning("release asset not fetched", asset=name, error=str(exc)[:200])
            part.unlink(missing_ok=True)
            return False


@router.get("/release/{name}")
def release_file(name: str) -> Response:
    """The pool's own release, for a machine on another version to align to.

    The binary's coordinator holds the signed release it is (`DSCP_RELEASE_DIR`,
    `worker/src/release.rs`, `mirror`), so a pool on a closed network needs no
    internet to keep one version (4.7). Open to anyone, as GitHub's copy is:
    the bytes are trusted for their signature, checked against the key the
    asking binary carries, and never for where they came from.
    """
    held = os.environ.get("DSCP_RELEASE_DIR", "").strip()
    folder = Path(held) if held else None
    sums = folder / "SHA256SUMS" if folder else None
    if folder is None or sums is None or not sums.is_file():
        raise HTTPException(status_code=404, detail="this coordinator holds no release")
    # Only what SHA256SUMS names, matched by name and never joined as a path.
    named = {parts[1]: parts[0] for line in sums.read_text().splitlines()
             if len(parts := line.split()) == 2}
    path = folder / name
    if name not in (*RELEASE_FILES, *named) or "/" in name or "\\" in name:
        raise HTTPException(status_code=404, detail=f"no {name} in this coordinator's release")
    if not path.is_file() and not (name in named and _fetch_release_asset(folder, name, named[name])):
        raise HTTPException(status_code=404, detail=f"no {name} in this coordinator's release")
    return FileResponse(path, media_type="application/octet-stream")


# The interpreter a runtime is built on (`worker/src/main.rs`, `CPYTHON`), as
# python-build-standalone names its builds.
STANDALONE = re.compile(r"cpython-[0-9.]+\+[0-9]+-[a-z0-9_]+(-[a-z0-9_]+)*-install_only\.tar\.gz")


@router.get("/runtime/{name}")
def runtime_file(name: str) -> Response:
    """The Python the coordinator's runtime was built on, for a machine to
    build its own from the room rather than the internet (4.4).

    Open to anyone: the asker checks it against the digest it carries, so it
    is trusted for that and never for where it came from. Only a file named as
    such a build is served from the folder (`DSCP_RUNTIME_DIR`, the
    coordinator's `pip-cache/`).
    """
    held = os.environ.get("DSCP_RUNTIME_DIR", "").strip()
    path = Path(held) / name if held else None
    if path is None or not STANDALONE.fullmatch(name) or not path.is_file():
        raise HTTPException(status_code=404, detail=f"this coordinator holds no {name}")
    return FileResponse(path, media_type="application/gzip")


@router.get("/corpora/{name}")
def fetch_corpus(
    name: str, request: Request, node_id: str = "", probe: bool = False,
) -> Response:
    """The corpus, or what the asker should do about there not being one.

    202 with `state: build` makes the asker the builder; `state: wait` means
    somebody else is and it should ask again. The same machine asking twice
    keeps its claim, so a supervisor that restarts is not told to wait for
    itself.

    `probe` asks only whether it is here - no bytes and no claim - which is what
    a machine that already holds the corpus asks before sending it.
    """
    node = auth.verify_worker(request, node_id)
    path = _corpus_path(name)
    if _private_corpus(name):
        _lab_only(node, PRIVATE_TIER_1)
    if probe:
        return JSONResponse(
            status_code=200 if path.exists() else 202,
            content={"state": "ready" if path.exists() else "absent"},
        )
    if path.exists():
        corpora.used(path)
        return FileResponse(
            path,
            media_type="application/octet-stream",
            headers={"x-dscp-sha256": path.with_suffix(".sha256").read_text().strip()},
        )
    now = time.monotonic()
    # A Tier 2 machine is told to build and holds no claim: what it builds it
    # keeps (`share_corpus`), so nobody waits on it.
    claims = not auth.enabled() or _is_lab(node)
    with _corpus_lock:
        # A lapsed claim is one nobody holds; kept, there was one per name
        # ever asked for (D15). The coordinator's own build never lapses.
        for other, (_, at) in list(_corpus_claims.items()):
            if now - at > CORPUS_CLAIM_S:
                del _corpus_claims[other]
        holder, since = _corpus_claims.get(name, ("", 0.0))
        if not holder and _corpus_pending:
            # A build started here may be this corpus; it says within seconds.
            holder = COORDINATOR
        elif not holder or holder == node or now - since > CORPUS_CLAIM_S:
            if claims:
                _corpus_claims[name] = (node, now)
            holder = node
    state = "build" if holder == node else "wait"
    log.info("corpus asked for", corpus=name, node_id=node, state=state, builder=holder)
    return JSONResponse(status_code=202, content={"state": state, "builder": holder})


def _job_windows(job: Job) -> tuple[int, int]:
    """The window width and seed a job's trainers read its corpus at."""
    try:
        seed = DatasetSpec.from_json(json.loads(job.dataset)).seed if job.dataset else -1
    except (ValueError, TypeError, KeyError):
        seed = -1
    return job.seq_len + 1, seed



@router.get("/corpora/{name}/span")
def fetch_span(
    name: str, request: Request, node_id: str = "", job_id: str = "",
    width: int = Query(ge=2, le=1 << 20), seed: int = 0,
    start: int = -1, end: int = -1, epoch: int = Query(0, ge=0),
    wrap: int = Query(0, ge=0), held: int = Query(0, ge=0),
    holdout: float = Query(0.0, ge=0.0, lt=1.0), windows: str = "",
) -> Response:
    """The windows a machine is about to train on, cut out of a corpus (D25).

    Three askings. `held` is the held-out set every group evaluates on.
    `start` and `end` are positions of `epoch`, with the first `wrap` of the
    next pass after them. Neither, and it is the lease this machine's group
    holds in `job_id`, issued now if it has none - which is how a stage that
    started before the corpus was built gets a span and not the corpus.

    202 where there is no span to send, saying why: `absent` when the corpus is
    not here, `whole` when the corpus is what to fetch - no lease to cut, or
    one so large that a span of it would be most of the file.

    A fourth, `windows`: those ids, in that order, which a verifier recomputes
    a claim from (D20).
    """
    node = auth.verify_worker(request, node_id)
    path = _corpus_path(name)
    if _private_corpus(name):
        _lab_only(node, PRIVATE_TIER_1)

    def told(state: str) -> Response:
        return JSONResponse(status_code=202, content={"state": state})

    if not path.exists():
        return told("absent")
    try:
        with Corpus(path) as corpus:
            if windows:
                try:
                    wids = [int(w) for w in windows.split(",")]
                except ValueError:
                    raise HTTPException(status_code=422, detail="windows are ids") from None
                total = corpus.windows(width)
                if len(wids) > MAX_CLAIM_WINDOWS or any(not 0 <= w < total for w in wids):
                    raise HTTPException(
                        status_code=422,
                        detail=f"at most {MAX_CLAIM_WINDOWS} windows, each below {total}")
                blob = spans.chosen(corpus, wids, width)
            elif held:
                blob = spans.held(corpus, width, seed, holdout, held)
            else:
                if start < 0:
                    job = _jobs.get(job_id) if job_id else None
                    gid = _jobs.group_of(job, node) if job is not None else None
                    if job is None or gid is None:
                        return told("whole")
                    if job.corpus_windows <= 0 and (width, seed) == _job_windows(job):
                        # Built here, so no stage has reported its size yet.
                        # At the job's own width and seed only: the query is
                        # the asker's, and the first count is the ledger's.
                        _jobs.note_corpus(job, {"windows": corpus.windows(width), "seed": seed})
                    lease = _jobs.lease_for(job, gid, node)
                    if lease is None:
                        return told("whole")
                    start, end, epoch = lease.read_from, lease.end, lease.epoch
                # A span that is most of the corpus saves nothing and is built in memory.
                if (end - start) * 2 > corpus.windows(width):
                    return told("whole")
                blob = spans.leased(corpus, width, seed, start, end, epoch, wrap)
    except spans.TooLarge:
        return told("whole")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    corpora.used(path)
    return Response(
        content=blob, media_type="application/octet-stream",
        headers={"x-dscp-sha256": hashlib.sha256(blob).hexdigest()},
    )


def _python_with_transformers(home: Path) -> str | None:
    """A Python on this machine that can tokenise: this one, or the training
    runtime's. The interpreter the binary builds for the coordinator cannot."""
    if importlib.util.find_spec("transformers") is not None:
        return sys.executable
    runtime = home / "runtime"
    if not runtime.is_dir():
        return None
    # The worker's rule (`python_path_in`): never a dot-prefixed one, which is
    # a runtime still being staged.
    for candidate in sorted(runtime.iterdir()):
        python = candidate / "bin" / "python3"
        if not candidate.name.startswith(".") and python.exists():
            return str(python)
    return None


def _corpus_builder(job: Job, scratch: Path) -> list[str] | None:
    """The command that builds this job's corpus on this machine, or None.

    It can be built here when the dataset is an upload, so the file is already
    here; the model's tokeniser is in this machine's `models/`; and some Python
    here has `transformers`. Anything else is built by a worker, as before.
    """
    if not job.dataset or not str(json.loads(job.dataset).get("source", "")).startswith("file:"):
        return None
    # A name, or a Hub id `org/name`; anything else is not looked up.
    parts = Path(job.model_name).parts
    if not 1 <= len(parts) <= 2 or Path(job.model_name).is_absolute() or ".." in parts:
        return None
    home = Path(os.environ.get("DSCP_HOME") or Path.home() / ".dscp")
    # Where a worker on this machine keeps its models, said the way it says it,
    # and looked up as it looks: a Hub id's own folder, or the copy kept under
    # its basename (U19, `local_model_dir` in worker/src/main.rs).
    models = Path(os.environ.get("DSCP_MODEL_DIR") or home / "models").expanduser()
    exact = models / job.model_name
    model_dir = exact if exact.exists() else models / parts[-1]
    if not any((model_dir / f).exists() for f in ("tokenizer.json", "tokenizer_config.json")):
        return None
    python = _python_with_transformers(home)
    if python is None:
        return None
    return [
        python, "-m", "daemon.data.build",
        "--spec", job.dataset, "--model-dir", str(model_dir),
        "--uploads", str(_dataset_dir()), "--into", str(scratch),
        "--width", str(job.seq_len + 1),
    ]


def _build_corpus_here(job: Job) -> bool:
    """Start building this job's corpus on this machine, if it can be built here."""
    global _corpus_pending
    # Beside `corpora/`, so the finished file is renamed into it on one filesystem.
    scratch = _dataset_dir() / "corpora-building" / job.job_id
    try:
        command = _corpus_builder(job, scratch)
    except (OSError, ValueError):
        command = None
    if command is None:
        return False
    with _corpus_lock:
        _corpus_pending += 1
    threading.Thread(
        target=_run_corpus_build, args=(job.job_id, command, scratch),
        name=f"corpus-{job.job_id}", daemon=True,
    ).start()
    return True


def _run_corpus_build(job_id: str, command: list[str], scratch: Path) -> None:
    """Run the builder, hold the claim while it runs, and place what it built.

    The claim does not lapse while this process is alive to release it: a build
    that takes an hour is still a build, and a second one beside it helps nobody.
    Whatever happens the claim goes at the end, so a build that fails here hands
    the work to the next machine that asks, at once.
    """
    global _corpus_pending
    name, pending, error = "", True, ""
    stops: list[threading.Timer] = []
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            # `daemon` is imported from where this process got it.
            cwd=str(Path(__file__).resolve().parents[2]),
        )
        stops = [
            threading.Timer(CORPUS_NAME_S, lambda: None if name else proc.kill()),
            threading.Timer(CORPUS_BUILD_S, proc.kill),
        ]
        for stop in stops:
            stop.daemon = True
            stop.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                said = json.loads(line)
            except ValueError:
                continue
            if not isinstance(said, dict):
                continue
            error = str(said.get("error", error))
            candidate = f"{said.get('key', '')}.bin"
            if name or not _CORPUS_NAME.fullmatch(candidate):
                continue
            with _corpus_lock:
                holder, since = _corpus_claims.get(candidate, ("", 0.0))
                taken = _corpus_path(candidate).exists() or (
                    bool(holder) and time.monotonic() - since <= CORPUS_CLAIM_S
                )
                if not taken:
                    _corpus_claims[candidate] = (COORDINATOR, float("inf"))
                _corpus_pending -= 1
                pending = False
            # Named before the file is there to be asked for (D12).
            _jobs.name_corpus(job_id, candidate)
            if taken:
                # It is here already, or a machine is building it: one is enough.
                proc.terminate()
                break
            name = candidate
        code = proc.wait()
        built = scratch / name
        if not name:
            log.info("corpus not built here", job_id=job_id, why=error or "already had or claimed")
        elif code != 0 or not built.exists():
            log.warning("corpus build here failed", job_id=job_id, corpus=name, code=code, why=error)
        else:
            dest = _corpus_path(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            size = built.stat().st_size
            # The digest first, as when a machine sends one: a corpus is served
            # the moment it has its name, and it is served with its digest.
            dest.with_suffix(".sha256").write_text(_sha256_of(built))
            os.replace(built, dest)
            corpora.trim(dest.parent, keep=dest, in_use=_corpora_in_use())
            log.info("corpus built here", job_id=job_id, corpus=name, bytes=size)
    except OSError as exc:
        log.warning("corpus build here failed", job_id=job_id, corpus=name, why=str(exc))
    finally:
        for stop in stops:
            stop.cancel()
        with _corpus_lock:
            if pending:
                _corpus_pending -= 1
            if name and _corpus_claims.get(name, ("", 0.0))[0] == COORDINATOR:
                del _corpus_claims[name]
        shutil.rmtree(scratch, ignore_errors=True)


@router.put("/corpora/{name}")
async def share_corpus(
    name: str, request: Request, node_id: str = "", job_id: str = "",
) -> dict[str, Any]:
    """Take a built corpus from the machine that built it.

    The first one stored stays: the name already fixes the bytes, so a second
    upload could only be the same file or a wrong one.

    From a Tier 1 machine only. Nothing here can tell the right bytes from
    wrong ones, the name being a hash of the inputs and not of the file, and
    every group of every job on the dataset trains on what is stored: one
    laptop's upload would choose all of their data. A Tier 2 machine builds
    its own and keeps it. `job_id` is the job it was built for, named before
    the file is, so a private job's corpus is never served unmarked (D12).
    """
    node = auth.verify_worker(request, node_id)
    path = _corpus_path(name)
    _lab_only(node, (
        "a corpus every group trains on is taken from a Tier 1 machine only: "
        "its bytes cannot be checked against its name, so a Tier 2 machine "
        "builds its own and keeps it"
    ))
    if job_id:
        _jobs.name_corpus(job_id, name)
    if path.exists():
        return {"stored": False, "bytes": path.stat().st_size}
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_DATASET_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"over the {MAX_DATASET_BYTES} byte limit; a corpus "
                               f"this large is built by each machine that reads it",
                    )
                digest.update(chunk)
                handle.write(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="empty body")
        # The digest first: a corpus with no digest beside it cannot be served,
        # and one renamed into place is served the moment it exists.
        path.with_suffix(".sha256").write_text(digest.hexdigest())
        os.replace(temp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)
    with _corpus_lock:
        _corpus_claims.pop(name, None)
    # A corpus that goes is not lost: the next machine to ask is told to build.
    corpora.trim(path.parent, keep=path, in_use=_corpora_in_use())
    log.info("corpus shared", corpus=name, bytes=size, node_id=node)
    return {"stored": True, "bytes": size}


@router.delete("/corpora/{name}")
def release_corpus(name: str, request: Request, node_id: str = "") -> dict[str, bool]:
    """A builder that cannot build says so, and the next asker inherits at once.

    Without this a trainer that died building held its claim for
    `CORPUS_CLAIM_S`, and every other machine in the job waited that long.
    Only the holder's own claim: a name is not enough to take another's.
    """
    node = auth.verify_worker(request, node_id)
    _corpus_path(name)
    with _corpus_lock:
        held = _corpus_claims.get(name, ("", 0.0))[0] == node
        if held:
            del _corpus_claims[name]
    if held:
        log.info("corpus claim given up", corpus=name, node_id=node)
    return {"released": held}


# ───────────────────────── live state, pushed (F.4) ─────────────────────────
#
# The dashboard polls nine endpoints every few seconds. Twenty students watching
# is about a hundred requests a second against one coordinator, contending with
# the outer averaging that already makes it unreachable for a minute a boundary.
#
# **Every publish below is at a call site, after the locked work returned.**
# Nothing publishes from inside a `@guarded` method - see `daemon/api/events.py`
# for why that rule is the whole design.


def _job_event(job: Job) -> dict[str, Any]:
    """The small shape a watcher needs, and not the whole job.

    `_job_json_locked` is a page's worth of plan and progress; sending it on
    every step would make the stream more expensive than the polling it
    replaces.
    """
    done = [s.step for s in job.progress.stages.values() if s.step >= 0]
    return {
        "job_id": job.job_id,
        "state": job.state.value,
        "model": job.model_name,
        "step": max(done) if done else -1,
        "steps": job.steps,
        "groups": job.plan.num_groups if job.plan else 0,
        "restarts": job.restarts,
    }


def _publish_progress(job: Job, node_id: str) -> None:
    """One stage reported. The loss is the thing anybody is actually watching."""
    with _registry.lock:
        stage = job.progress.stages.get(node_id)
        series = job.progress.losses.get(stage.group_id) if stage else None
        payload = {
            **_job_event(job),
            "node_id": node_id,
            "group_id": stage.group_id if stage else -1,
            "stage_step": stage.step if stage else -1,
            # The last point of this group's curve, which is what a watcher is
            # actually watching. None until a step reports one, and None for a
            # non-finite loss - which crosses the wire as null on purpose (D21).
            "loss": series.points[-1][1] if series and series.points else None,
            "throughput": (
                job.progress.group_throughput(job.seq_len).get(str(stage.group_id))
                if stage else None
            ),
        }
    events.hub().publish("job_progress", payload)


def _publish_state(job: Job) -> None:
    """A transition. Rare, and the one a participant surface reacts to.

    Read under the lock, as `_publish_progress` reads: its callers hold none,
    and the stages it walks are the map a report adds to (D19).
    """
    with _registry.lock:
        payload = {**_job_event(job), "reason": job.reason}
    events.hub().publish("job_state", payload)


def _publish_cluster(why: str) -> None:
    """Who is in the pool. Published on the events that change it, not on a timer."""
    peers = _registry.snapshot()
    events.hub().publish("cluster", {
        "why": why,
        "registered": len(peers),
        "dispatchable": len(_registry.dispatchable_peers()),
        "nodes": [
            {"node_id": v.report.node_id, "health": v.health.value,
             "tier": v.report.tier}
            for v in peers
        ],
    })


# The pool's health as `_after_tick` last published it.
_health_said: dict[str, str] = {}


def _after_tick(report: Any) -> None:
    """What the dispatcher's thread does once a pass has released the lock.

    A served model the pass placed again, put to sleep or failed, has clients
    waiting on it here and nowhere else: without this, an answer the old
    placement was giving waited out its two-minute token timeout, and every
    request for a failed model its five-minute pickup timeout (I3, I16).
    """
    global _health_said
    for job_id, _ in report.recovered:
        _serving.replaced(job_id)
    for job_id, _ in report.hibernated:
        _serving.replaced(job_id, "the machines serving the model went quiet mid-answer; ask again")
    for job_id, _ in report.failed:
        _serving.forget(job_id)
    _publish_tick(report)
    # A machine gone quiet with no job to act on is a pass that did nothing,
    # and `_publish_tick` says nothing for those (U4, D11).
    health = {v.report.node_id: v.health.value for v in _registry.snapshot()}
    if health != _health_said and not report.acted:
        _publish_cluster("a machine's health changed")
    _health_said = health


def _face(node_id: str) -> tuple[str, str, list[dict[str, str]]]:
    """What the pool's pages show of one machine, to say when it changes."""
    health, why = _registry.health_of(node_id)
    return health.value, why, _registry.problems_of(node_id)


def _publish_tick(report: Any) -> None:
    """What the loop did, if it did anything.

    A quiet tick publishes nothing. The loop runs every ten seconds whether or
    not anything happened, and a stream that says "still nothing" six times a
    minute is the polling this replaces, wearing a different hat.
    """
    if not report.acted:
        return
    for job_id in {
        *report.planned, *report.replanned,
        *(j for j, _ in report.recovered), *(j for j, _ in report.failed),
        *(j for j, _ in report.hibernated), *(j for j, _ in report.woke),
        *(j for j, _ in report.draining), *(j for j, _ in report.rolled_back),
    }:
        job = _jobs.get(job_id)
        if job is not None:
            _publish_state(job)
    _publish_cluster("the dispatcher acted")


@router.get("/events")
async def stream_events(request: Request) -> StreamingResponse:
    """Live state, as server-sent events.

    Open, like `GET /workers` and every other read projection: this carries the
    same facts those already publish, and gating it would mean a projector
    screen needs a credential to show a progress bar.

    The headers are not decoration. `X-Accel-Buffering: no` is what stops nginx
    holding the stream in a buffer until it has enough to be worth forwarding,
    which turns a live feed into a batch delivered minutes late - and the
    keepalive comment in the body is what stops a campus NAT dropping an idle
    connection that is working perfectly.
    """
    return StreamingResponse(
        events.hub().stream(),
        media_type="text/event-stream",
        headers={
            "cache-control": "no-cache",
            "connection": "keep-alive",
            "x-accel-buffering": "no",
        },
    )


# ───────────────────────── devices, sessions, pairing (D24) ─────────────────────────
#
# `node_id` is `DSCP_NODE_ID`, an environment variable somebody typed, and until
# these routes it was the whole of identity: two machines can claim one, one
# machine can claim two, and every credit and every hour attached hangs off it.
#
# **The key is the identity and the fingerprint is metadata bound to it**, never
# the reverse. Everything below follows from that one ordering, and it is the
# thing to be strict about: a fingerprint is a claim a machine makes about
# itself, and anything a worker computes a worker can fabricate.
#
# Additive, all of it. `GET /workers` does not change shape - the operator view
# keeps working and the participant view is a second projection of the same
# facts.

_challenges = identity.Challenges()

# The two open routes, and the only two places a stranger can spend the
# orchestrator's time without a credential. `/pair/claim`'s limit is what stops
# a code being guessed: 32^4 is about a million, which is nothing to a machine,
# so the entropy is not what makes a four-character code safe - the rate limit,
# the five-minute TTL and single use are.
_challenge_limit = identity.RateLimit(limit=30, window_s=60.0)
_claim_limit = identity.RateLimit(limit=10, window_s=60.0)
# Its own, so a room typing invitation codes does not use up the attempts of
# somebody pairing a browser, and the other way round.
_invite_limit = identity.RateLimit(limit=10, window_s=60.0)
# Every agent asks for a proof at every start, and a room of laptops behind one
# address starts together. A signature costs microseconds and gives away
# nothing, so this bounds a flood and not a classroom.
_prove_limit = identity.RateLimit(limit=240, window_s=60.0)


def _caller(request: Request) -> str:
    """Who to rate-limit. The peer address, and nothing a caller controls.

    Deliberately not `X-Forwarded-For`: this orchestrator is reached directly on
    a campus LAN, and honouring a header a caller writes would let one turn its
    own limit off by varying it.
    """
    return request.client.host if request.client else "unknown"


class EnrolBody(BaseModel):
    public_key: str                     # hex, 32 bytes
    fingerprint: str = ""
    node_id: str = ""
    tier: int = 2
    gpu_name: Annotated[str, Field(max_length=128), AfterValidator(_said)] = ""
    vram_total_mb: int = 0


# `identity.device_id`: 16 bytes of blake2b, hex. Pinned, because the open
# challenge route stored whatever it was sent for a minute (input review,
# 2026-11-09).
DeviceId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class ChallengeBody(BaseModel):
    device_id: DeviceId


class ResumeBody(BaseModel):
    device_id: DeviceId
    nonce: Annotated[str, Field(max_length=64)]
    signature: Annotated[str, Field(max_length=128)]  # hex, 64 bytes


class ClaimBody(BaseModel):
    code: str


class RenameBody(BaseModel):
    display_name: str


class TierBody(BaseModel):
    tier: int = Field(ge=1, le=2)


class ProveBody(BaseModel):
    nonce: str


class InviteBody(BaseModel):
    tier: int = Field(2, ge=1, le=2)
    ttl_s: float = Field(pools.INVITE_TTL_S, ge=60, le=pools.INVITE_MAX_TTL_S)


class InviteClaimBody(BaseModel):
    code: str


def _hex(raw: str, want: int, what: str) -> bytes:
    try:
        got = bytes.fromhex(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"{what} is not hex") from exc
    if len(got) != want:
        raise HTTPException(
            status_code=422, detail=f"{what} is {len(got)} bytes, not {want}"
        )
    return got


# ───────────────────────── the pool, and joining it (D36) ─────────────────────────


def _link_addresses(request: Request) -> tuple[list[str], int]:
    """Where a joining machine should try, and on which port.

    The address this request arrived on goes first when it is not loopback: it
    is the one address known to work from somewhere other than this machine.
    """
    pool = get_pool()
    host = request.url.hostname or ""
    return pool.addresses(first=host), pool.port or request.url.port or 80


@router.get("/pool")
def pool_info() -> dict[str, Any]:
    """Which pool this is. Open: it is what a machine reads before it has
    anything to present, and a public key is public."""
    pool = get_pool()
    return {
        "pool_id": pool.pool_id,
        "name": pool.name,
        "words": pools.pool_words(pool.pool_id),
        "public_key": pool.public_key.hex(),
        "secured": auth.enabled(),
        # Where the same API answers over TLS on this pool's own key, or 0.
        "sealed_port": pool.sealed_port,
        # Whose turn at coordinating this is (D37). 1 is the machine that
        # made the pool; later is one that took over, which shows `/pool/claim`.
        "term": _store.replica_state()[0] if _store is not None else 1,
    }


@router.get("/pool/claim")
def pool_claim() -> dict[str, Any]:
    """What this machine shows to be believed, when it is not the one that
    made the pool (D37): the pool's word that it may coordinate, the roster
    the pool signed, and the ballots.

    Open, as the pool's key is: every part is a signature over public facts,
    checked by whoever reads it against the pool id it already holds. None
    from the machine that made the pool, which proves itself with the pool's
    key and needs nobody's word.
    """
    return {"claim": get_pool().claim}


class HandoverBody(BaseModel):
    at: int
    ephemeral: str
    signature: str


# Set from the moment this machine starts handing the pool back to the one that
# made it. From then it answers only what keeps the pool's machines waiting
# for the pool and what the maker fetches, and it stops serving when the maker
# says it has everything or after HANDOVER_WAIT_S (`daemon/coordinator.py`).
handed_back: dict[str, Any] = {}
HANDOVER_WAIT_S = 600.0


def _link_or_copy(src: Path, dest: Path) -> None:
    """`dest` as `src` is now; FileNotFoundError when `src` is gone."""
    try:
        os.link(src, dest)
    except FileNotFoundError:
        raise
    except OSError:
        shutil.copy2(src, dest)


def _hand_files(store: Store, into: Path) -> tuple[list[str], dict[tuple[str, str], Path]]:
    """Every job's files, linked into `into` as they are now: whatever the pool
    goes on to write replaces a file and leaves the linked one as it was.
    Returns the jobs that are not over and the files by (job, name)."""
    shutil.rmtree(into, ignore_errors=True)
    files: dict[tuple[str, str], Path] = {}
    running: list[str] = []
    for job in _jobs.all():
        if job.state not in TERMINAL:
            running.append(job.job_id)
        for f in _job_files(store, job.job_id):
            dest = into / job.job_id / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                _link_or_copy(f, dest)
            except FileNotFoundError:
                # Replaced since the folder was read (`_size_and_digest`): its newer
                # shard is in the same folder.
                continue
            files[(job.job_id, f.name)] = dest
    return sorted(running), files


# The requests already answered, by their half of the key exchange, while they
# are recent enough to be answered at all. A request the maker sent is
# readable by whoever is on the path, and answered again it handed over again
# under a new token: the maker's own fetch then failed, and the stand-in was
# kept from coordinating for as long as anybody repeated it (review, 2026-11-08).
_handover_asked: dict[str, float] = {}
_handover_asked_lock = threading.Lock()


@router.post("/pool/handover")
def pool_handover(body: HandoverBody, request: Request) -> dict[str, Any]:
    """Give the pool back to the machine that made it (D37).

    Only a machine in the pool's place answers, and only a request the pool's
    own key signed in the last two minutes: that key is the owner, and a
    machine that has it is the machine that made the pool. The answer is this
    machine's state, sealed to that machine alone, and from the moment it is
    asked this machine coordinates nothing: two coordinators of one pool is
    what the whole of D37 is there to prevent.

    The state names every job file this machine holds, with its size and
    digest, and a token the maker fetches them with (`/pool/handover/files`):
    inside the sealed state, so nobody can change the list or use the token.
    Asked again, it hands over again, with a new token: the first maker's
    fetch may have failed half way.
    """
    if not _prove_limit.allow(_caller(request)):
        raise HTTPException(status_code=429, detail="too many requests; slow down")
    pool = get_pool()
    if not isinstance(pool, election.Regent) or _store is None or _store.path == ":memory:":
        raise HTTPException(status_code=409, detail="this machine made the pool; there is nothing to give back")
    try:
        # The request is checked before anything is copied.
        ephemeral = election.check_asked(pool, body.model_dump())
    except pools.PoolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    now = time.time()
    with _handover_asked_lock:
        for seen, at in list(_handover_asked.items()):
            if now - at > 2 * election.HANDOVER_SKEW_S:
                del _handover_asked[seen]
        if ephemeral in _handover_asked:
            raise HTTPException(
                status_code=403,
                detail="that request for the pool was answered already; the maker asks again with a new one",
            )
        _handover_asked[ephemeral] = now
    # Nothing is taken in from here: what the copy below misses would be lost.
    handed_back.update(at=time.time(), done=False)
    folder = Path(_store.path).resolve().parent / "handover"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.db"
            term, seq, _ = _store.snapshot(state)
            running, files = _hand_files(_store, folder)
            token = secrets.token_hex(32)
            listed: list[dict[str, Any]] = [
                {"job_id": j, "name": n, "bytes": p.stat().st_size, "sha256": _digest_of(p)}
                for (j, n), p in sorted(files.items())
            ]
            manifest = {"token": token, "running": running, "files": listed}
            # A table of the copy's own, which the maker reads and drops.
            with contextlib.closing(sqlite3.connect(state)) as copy:
                copy.execute("CREATE TABLE handover (manifest TEXT NOT NULL)")
                copy.execute("INSERT INTO handover (manifest) VALUES (?)", (json.dumps(manifest),))
                copy.commit()
            answer, key = election.hand_over(pool, body.model_dump(), state.read_bytes())
    except BaseException:
        handed_back.clear()
        raise
    handed_back.update(term=term, seq=seq, at=time.time(), token=token, key=key, files=files,
                       folder=folder)
    audit().info("pool handed back", term=term, seq=seq, files=len(files),
                 bytes=sum(f["bytes"] for f in listed))
    return answer


def _handing(request: Request) -> dict[str, Any]:
    """The handover a request names by its token, or 404."""
    token = request.headers.get("authorization", "").removeprefix("Bearer ")
    held = str(handed_back.get("token", ""))
    if not held or not hmac.compare_digest(token.encode(), held.encode()):
        raise HTTPException(status_code=404, detail="nothing is being handed over to that")
    return handed_back


@router.get("/pool/handover/files/{job_id}/{name}")
def pool_handover_file(job_id: str, name: str, request: Request) -> StreamingResponse:
    """One of the files a handover's state lists, sealed under the key that
    handover shares with the maker alone (`election.seal_file`)."""
    held = _handing(request)
    # Looked up in what was linked, never joined to a folder: a name is not a path.
    path = held["files"].get((job_id, name))
    if path is None:
        raise HTTPException(status_code=404, detail=f"no file {name} of {job_id} was handed over")
    return StreamingResponse(election.seal_file(held["key"], job_id, name, path),
                             media_type="application/octet-stream")


@router.post("/pool/handover/done")
def pool_handover_done(request: Request) -> dict[str, Any]:
    """The maker has every file: this machine stops serving.

    Said under the handover's key (`election.done_proof`), not by the token
    alone: the token is readable by whoever is on the path, and a `done` from
    them stopped this machine before the maker had what it needs."""
    held = _handing(request)
    proof = request.headers.get("x-dscp-done", "")
    if not hmac.compare_digest(proof.encode(), election.done_proof(held["key"], held["token"]).encode()):
        raise HTTPException(status_code=403, detail="that is not the maker saying it has every file")
    held["done"] = True
    return {"ok": True}


@router.post("/pool/prove")
def pool_prove(body: ProveBody, request: Request) -> dict[str, Any]:
    """Sign a caller's nonce, so it can check this is the pool its link named.

    Open and rate limited. The signed bytes carry a
    prefix nothing else this key signs has, and the nonce must be plain hex, so
    a caller cannot have this key sign a message of its choosing.
    """
    if not _prove_limit.allow(_caller(request)):
        raise HTTPException(status_code=429, detail="too many requests; slow down")
    pool = get_pool()
    try:
        signature = pool.prove(body.nonce)
    except pools.PoolError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "pool_id": pool.pool_id,
        "public_key": pool.public_key.hex(),
        "signature": signature.hex(),
    }


def _invitation(token: str, request: Request) -> dict[str, Any]:
    addrs, port = _link_addresses(request)
    if not addrs:
        raise HTTPException(
            status_code=503,
            detail="this machine has no address another machine could reach",
        )
    return {"link": get_pool().link(token, addrs, port), "addresses": addrs, "port": port}


@router.post("/invites")
def mint_invite(body: InviteBody, request: Request) -> dict[str, Any]:
    """A link, and a short code, that let a machine join at the tier chosen here.

    The operator token, because this is the pool's owner deciding who may join
    and as what. The tier is inside the invitation's MAC: a contributor's link
    cannot be edited into an anchor's.
    """
    auth.require_operator(request)
    pool = get_pool()
    try:
        token, expires = pool.mint_invite(body.tier, body.ttl_s)
    except pools.PoolError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    code = pool.put_code(token, expires)
    if _store is not None:
        # The first group of the code, which tells two apart on a list and
        # leaves the rest to guess at ten tries a minute.
        _store.add_invite(
            pools.invite_id(token), body.tier, code.rsplit("-", 1)[0], time.time(), expires,
        )
    audit().info(
        "invitation minted", id=pools.invite_id(token), tier=body.tier, expires_at=expires,
    )
    return {
        **_invitation(token, request),
        "code": code,
        "words": pools.pool_words(pool.pool_id),
        "tier": body.tier,
        "expires_at": expires,
        "pool_id": pool.pool_id,
        "name": pool.name,
    }


@router.post("/invites/claim")
def claim_invite(body: InviteClaimBody, request: Request) -> dict[str, Any]:
    """The link a code stands for. Open, rate limited, one answer for every
    way a code can be wrong."""
    if not _invite_limit.allow(_caller(request)):
        raise HTTPException(status_code=429, detail="too many attempts; slow down")
    token = get_pool().claim_code(body.code)
    if token is None or _revoked(token):
        raise HTTPException(status_code=404, detail="that code is not usable")
    return _invitation(token, request)


def _revoked(token: str) -> bool:
    """Whether the owner took this invitation back (F6). An invitation minted
    before they were recorded cannot have been."""
    if _store is None:
        return False
    row = _store.invite(pools.invite_id(token))
    return row is not None and row["revoked_at"] > 0


def _invite_state(row: dict[str, Any], now: float) -> str:
    if row["revoked_at"] > 0:
        return "revoked"
    return "expired" if now >= row["expires_at"] else "open"


@router.get("/invites")
def list_invites(request: Request) -> dict[str, Any]:
    """The invitations handed out, newest first (F6).

    `{invites: [{id, tier, code_hint, created_at, expires_at, uses,
    revoked_at, state}]}`, where `state` is `open`, `expired` or `revoked`
    and `uses` the machines that enrolled by it. Never the token or the whole
    code: `id` is a digest of the token and `code_hint` the code's first
    group. The operator token, as for making one.
    """
    auth.require_operator(request)
    if _store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    now = time.time()
    return {"invites": [
        {
            "id": r["id"], "tier": r["tier"], "code_hint": r["code_hint"],
            "created_at": r["created_at"], "expires_at": r["expires_at"],
            "uses": r["uses"], "revoked_at": r["revoked_at"], "state": _invite_state(r, now),
        }
        for r in _store.invites()
    ]}


@router.delete("/invites/{invite_id}")
def revoke_invite(invite_id: str, request: Request) -> dict[str, Any]:
    """Take an invitation back (F6): nobody new enrols by its link or its code.

    A machine already in by it stays in; `DELETE /workers/{id}` and
    `POST /devices/{id}/refuse` are for that. Idempotent: `revoked` is false
    when it already was. 404 for an id that names no invitation.
    """
    auth.require_operator(request)
    if _store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    if _store.invite(invite_id) is None:
        raise HTTPException(status_code=404, detail=f"no invitation {invite_id}")
    changed = _store.revoke_invite(invite_id, time.time())
    if changed:
        audit().info("invitation revoked", id=invite_id)
    return {"id": invite_id, "revoked": changed, "state": "revoked"}


@router.post("/devices/enrol")
def enrol_device(body: EnrolBody, request: Request) -> dict[str, Any]:
    """First contact: a public key, and what the machine says about itself.

    The enrolment secret, like `/workers/register`, and for the same reason: it
    buys the right to be known and nothing else.

    **`device_id` is derived, not chosen.** A caller cannot ask to be a
    particular device; it can only present a key, and the id is what that key
    hashes to. Enrolling twice with the same key is the ordinary case - a worker
    reinstalled, an orchestrator restarted - and updates what has changed rather
    than making a second machine.
    """
    if body.node_id:
        _named(request, body.node_id)
    presented = auth.presented(request)
    invited = get_pool().invite_tier(presented)
    if invited is not None and _revoked(presented):
        invited = None      # the owner took it back: as if it were never valid
    if invited is None:
        try:
            auth.require_enrolment(request)
        except HTTPException:
            # Where a machine joining by link is stopped: before it registers.
            _turned_away(request, body.node_id, "joiner-refused")
            raise
    key = _hex(body.public_key, 32, "public_key")
    if _store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    device = identity.device_id(key)
    _not_refused(_store.device(device), body.node_id)
    tier = body.tier
    if invited is not None:
        # An invitation is handed to people the shared secret never was, so it
        # buys less: the tier its issuer chose, and a name nobody else holds.
        # The token below is bound to that name, and a name taken from another
        # machine would be that machine's `host` and `port` to overwrite.
        tier = invited
        if not body.node_id:
            raise HTTPException(status_code=422, detail="a joining machine needs a name")
        holder = _store.device_by_node(body.node_id)
        taken = (
            holder["device_id"] != device if holder is not None
            else _registry.report(body.node_id) is not None
        )
        if taken:
            raise HTTPException(
                status_code=409,
                detail=f"another machine in this pool is already called {body.node_id}",
            )
    fresh = _store.upsert_device(
        device, key, fingerprint=body.fingerprint, node_id=body.node_id,
        tier=tier, gpu_name=body.gpu_name, vram_total_mb=body.vram_total_mb,
        at=time.time(),
    )
    if invited is not None:
        _store.invite_used(pools.invite_id(presented), time.time())
    log.info(
        "device enrolled" if fresh else "device seen again",
        device_id=device, node_id=body.node_id, tier=tier,
        by="invitation" if invited is not None else "secret",
    )
    return {
        "device_id": device,
        "new": fresh,
        "tier": tier,
        # Bound to the `node_id`, because every existing worker route checks
        # that binding. The device is what is durable; the token is what the
        # rest of the surface already understands.
        "token": auth.mint(body.node_id) if body.node_id else "",
    }


@router.post("/devices/challenge")
def device_challenge(body: ChallengeBody, request: Request) -> dict[str, Any]:
    """A single-use nonce, for a device about to prove it still holds its key.

    Open, because a device that has moved to a different network has no token to
    present - being unable to present one is the situation this exists for. Rate
    limited instead, and it answers the same way for a device that exists and
    one that does not: whether a given `device_id` is enrolled is not something
    an unauthenticated caller gets to learn by asking.
    """
    if not _challenge_limit.allow(_caller(request)):
        raise HTTPException(status_code=429, detail="too many challenges; slow down")
    got = _challenges.issue(body.device_id)
    return {"nonce": got.nonce, "expires_in": int(identity.NONCE_TTL_S)}


@router.post("/devices/resume")
def device_resume(body: ResumeBody) -> dict[str, Any]:
    """Prove the key, get a token and whatever this machine was doing.

    This is what makes a laptop that wakes on a different subnet still itself.
    Before it, a worker that restarted re-registered with the enrolment secret
    and was issued a fresh token with nothing to tell it apart from a machine
    nobody had ever seen.

    **The nonce is spent whatever happens next.** A signature that does not
    verify must not leave the nonce usable for a second attempt, or the single
    use it is named for is only single-success.
    """
    if _store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    signature = _hex(body.signature, 64, "signature")
    spent = _challenges.take(body.nonce, body.device_id)
    row = _store.device(body.device_id)
    # One refusal for every way this can fail - an unknown device, a stale
    # nonce, a nonce issued to somebody else, a signature that does not verify.
    # Distinguishing them tells a caller which half of a guess was right.
    if not spent or row is None or not identity.verify(
        bytes(row["public_key"]), signature,
        identity.resume_message(body.nonce, body.device_id),
    ):
        log.warning("device resume refused", device_id=body.device_id)
        raise HTTPException(status_code=401, detail="that signature does not check out")

    node_id = str(row["node_id"] or "")
    # After the signature: only the machine itself is told it was refused.
    _not_refused(row, node_id)
    _store.upsert_device(
        body.device_id, bytes(row["public_key"]),
        fingerprint=str(row["fingerprint"] or ""), node_id=node_id,
        tier=int(row["tier"] or 2), gpu_name=str(row["gpu_name"] or ""),
        vram_total_mb=int(row["vram_total_mb"] or 0), at=time.time(),
    )
    live = _store.open_session_for(body.device_id)
    log.info("device resumed", device_id=body.device_id, node_id=node_id)
    return {
        "device_id": body.device_id,
        "node_id": node_id,
        "token": auth.mint(node_id) if node_id else "",
        "session_id": live["session_id"] if live else None,
    }


@router.post("/devices/{device_id}/pair")
def mint_pairing(device_id: str, request: Request) -> dict[str, Any]:
    """A code the holder of this machine can type into a browser.

    The worker token, because minting a code for a device is something only that
    device may do: an open route here would let anyone mint a code for a machine
    they do not hold and then claim it themselves.
    """
    # A token at all before anything is looked up, so that somebody with none
    # is told that and not whether the device exists; then that it is this
    # device's, once the record says which machine that is.
    auth.verify_worker(request)
    if _store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    row = _store.device(device_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    auth.verify_worker(request, str(row["node_id"] or ""))
    now = time.time()
    _store.sweep_pairings(now, identity.PAIRING_TTL_S)
    code = identity.pairing_code()
    _store.put_pairing(code, device_id, now)
    log.info("pairing code minted", device_id=device_id)
    return {"code": code, "expires_in": int(identity.PAIRING_TTL_S)}


@router.post("/pair/claim")
def claim_pairing(body: ClaimBody, request: Request) -> dict[str, Any]:
    """A browser redeems `GPU-7X2K`.

    Open, because the browser has no credential yet - that is what it is here to
    get. What bounds it is the rate limit, the five-minute TTL and single use,
    not the four characters: 32^4 is about a million and a machine does not find
    that difficult.

    The code carries no authority of its own. Claiming one associates a browser
    with a device that has **already enrolled**, and grants no ability to act as
    it - the worker token is still the only thing that can heartbeat or upload.
    """
    if not _claim_limit.allow(_caller(request)):
        raise HTTPException(status_code=429, detail="too many attempts; slow down")
    if _store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    try:
        code = identity.normalise_code(body.code)
    except identity.IdentityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    device = _store.claim_pairing(code, time.time(), identity.PAIRING_TTL_S)
    if device is None:
        # One answer for expired, already claimed and never existed.
        raise HTTPException(status_code=404, detail="that code is not usable")
    log.info("pairing claimed", device_id=device)
    return {"device_id": device}


@router.get("/devices")
def list_devices() -> dict[str, Any]:
    """The fleet, keyed by the thing that is durable rather than by a label."""
    if _store is None:
        return {"count": 0, "devices": []}
    rows = _store.devices()
    return {
        "count": len(rows),
        "devices": [
            identity.device_json(r, session=_store.open_session_for(r["device_id"]))
            for r in rows
        ],
    }


@router.get("/devices/{device_id}")
def get_device(device_id: str) -> dict[str, Any]:
    """One device: what it is, what it is doing, and what it has ever done."""
    if _store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    row = _store.device(device_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    sessions, attached = _store.session_totals(device_id, time.time())
    earned = [
        e for e in _store.credits_for_device(device_id) if e["kind"] == "earned"
    ]
    out = identity.device_json(
        row,
        session=_store.open_session_for(device_id),
        totals={
            "sessions": sessions,
            "attached_seconds": round(attached, 1),
            "credits": round(sum(e["credits"] for e in earned), 9),
            "verified_credits": round(
                sum(e["credits"] for e in earned if e["verified"]), 9
            ),
            # From the sessions, not the ledger: a run this machine joined and
            # was not paid for is still a run it joined, and counting credit
            # entries reports a smaller number under a label promising a larger.
            "jobs": len(_store.jobs_for_device(device_id)),
        },
    )
    # What it is doing now, which the store cannot say: attached is not working.
    # The portal's chip read an open session as "Working", so an idle machine
    # and one its owner had paused both said Working (found walking the portal
    # for Sprint G). Null when this orchestrator has not heard from it.
    node = str(row["node_id"] or "")
    live = None
    if node and _registry.report(node) is not None:
        holding = next((
            j for j in _jobs.all()
            if j.state in (JobState.RUNNING, JobState.DRAINING) and node in j.progress.stages
        ), None)
        health, why = _registry.health_of(node)
        live = {
            "health": health.value,
            "yield_reason": why,
            "job_id": holding.job_id if holding else None,
        }
    out["live"] = live
    return out


@router.post("/devices/{device_id}/name")
def rename_device(device_id: str, body: RenameBody, request: Request) -> dict[str, Any]:
    """"Alice's laptop". A label for a person, and not a credential.

    The operator token, because a display name is shown to everyone who can read
    the fleet and the browser that paired holds no credential of its own yet.
    """
    auth.require_operator(request)
    if _store is None or not _store.rename_device(device_id, body.display_name.strip()):
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    return {"device_id": device_id, "display_name": body.display_name.strip()}


@router.post("/devices/{device_id}/tier")
def set_device_tier(device_id: str, body: TierBody, request: Request) -> dict[str, Any]:
    """Make a machine an anchor, or stop it being one. The pool's decision
    (D16), so the operator token.

    Its token is revoked so that it registers again, and registration is where
    the record's tier is read: the change holds from that machine's next
    heartbeat rather than from its next restart.
    """
    auth.require_operator(request)
    row = _store.device(device_id) if _store is not None else None
    if _store is None or row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    _store.set_device_tier(device_id, body.tier)
    node = str(row["node_id"] or "")
    if node:
        _registry.set_tier(node, body.tier)
        auth.revoke(node)
    audit().info("device tier set", device_id=device_id, node_id=node, tier=body.tier)
    return {"device_id": device_id, "tier": body.tier}


class RefuseBody(BaseModel):
    reason: str = Field(default="", max_length=200)


@router.post("/devices/{device_id}/refuse")
def refuse_device(device_id: str, body: RefuseBody, request: Request) -> dict[str, Any]:
    """Put a machine out of the pool and keep it out (4.15).

    Evicting revokes a token, and the machine's key buys another at its next
    start. This is kept on the device: its key and its name are refused
    wherever either would buy a token, until `DELETE` on the same path.

    **What it holds against is the key.** A machine that makes a new key is a
    machine nobody has seen, and gets in if it still holds an invitation that
    has not run out or the shared secret - which is the reason to hand out
    invitations that expire, and to change a secret a refused person knew.
    """
    auth.require_operator(request)
    row = _store.device(device_id) if _store is not None else None
    if _store is None or row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    now = time.time()
    _store.refuse_device(device_id, now, body.reason.strip())
    node = str(row["node_id"] or "")
    if node:
        _registry.drop(node)
        _publish_cluster(f"{node} refused")
        _store.close_session(node, now, "refused")
        auth.revoke(node)
    audit().info("device refused", device_id=device_id, node_id=node, reason=body.reason.strip())
    return {"device_id": device_id, "node_id": node, "refused": True}


@router.delete("/devices/{device_id}/refuse")
def admit_device(device_id: str, request: Request) -> dict[str, Any]:
    """Let a refused machine back. It joins again at its next start."""
    auth.require_operator(request)
    row = _store.device(device_id) if _store is not None else None
    if _store is None or row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    _store.refuse_device(device_id, 0.0)
    node = str(row["node_id"] or "")
    audit().info("device admitted", device_id=device_id, node_id=node)
    return {"device_id": device_id, "node_id": node, "refused": False}


@router.get("/devices/{device_id}/sessions")
def device_sessions(device_id: str, limit: int = Query(200, ge=1, le=100_000)) -> dict[str, Any]:
    """Every time this machine was attached, and what it worked on.

    The unit the requirement actually names: "I was here from 10 to 3" is a
    session, and "I left on day 2 and came back on day 4" is two of them on one
    device across one job.
    """
    if _store is None:
        return {"device_id": device_id, "count": 0, "sessions": []}
    rows = _store.sessions_for_device(device_id, limit=limit)
    out = []
    for r in rows:
        jobs = _store.session_jobs(r["session_id"])
        out.append({
            **{k: r[k] for k in ("session_id", "node_id", "started_at",
                                 "ended_at", "end_reason", "tier", "gpu_name")},
            "seconds": round((r["ended_at"] or time.time()) - r["started_at"], 1),
            "jobs": [
                {"job_id": j["job_id"], "group_id": j["group_id"],
                 "joined_at": j["joined_at"], "left_at": j["left_at"]}
                for j in jobs
            ],
        })
    return {"device_id": device_id, "count": len(out), "sessions": out}


@router.get("/devices/{device_id}/credits")
def device_credits(device_id: str) -> dict[str, Any]:
    """Earned, verified and spent, by job."""
    if _store is None:
        return {"device_id": device_id, "count": 0, "entries": []}
    rows = _store.credits_for_device(device_id)
    earned = [e for e in rows if e["kind"] == "earned"]
    return {
        "device_id": device_id,
        "count": len(rows),
        "credits": round(sum(e["credits"] for e in earned), 9),
        "verified_credits": round(
            sum(e["credits"] for e in earned if e["verified"]), 9
        ),
        "microbatches": sum(e["microbatches"] for e in earned),
        "entries": [
            {k: e[k] for k in ("entry_id", "job_id", "kind", "credits",
                               "microbatches", "verified", "at")}
            for e in rows
        ],
    }


@router.get("/jobs/{job_id}/participants")
def job_participants(job_id: str) -> dict[str, Any]:
    """Which devices are in this job now, and which were.

    Both, in one answer, because "who is working on this" and "who has worked on
    this" are the same question asked at two moments, and a job under this
    requirement is mostly made of machines that have left.
    """
    if _store is None:
        return {"job_id": job_id, "count": 0, "participants": []}
    rows = _store.job_participants(job_id)
    out = []
    for r in rows:
        device = _store.device(r["device_id"]) if r["device_id"] else None
        out.append({
            "device_id": r["device_id"],
            "display_name": (device["display_name"] or device["node_id"])
            if device else r["node_id"],
            "node_id": r["node_id"],
            "group_id": r["group_id"],
            "joined_at": r["joined_at"],
            "left_at": r["left_at"],
            "here": r["left_at"] is None and r["ended_at"] is None,
        })
    return {
        "job_id": job_id,
        "count": len(out),
        "here": sum(1 for r in out if r["here"]),
        "participants": out,
    }


# ───────────────────────── health and metrics ─────────────────────────
#
# The inference-era `/health` on `daemon/api/server.py` answers 200 whatever is
# happening: it reports a GPU and a peer count and never checks that the thing
# behind this router works at all. Under `scripts/ops/orchestrator.py` - the
# process the pool actually runs - it was one hardcoded dict. Either way a
# wedged dispatcher and a healthy one were indistinguishable, and the wedged one
# is precisely the failure worth alerting on: nothing gets planned, nothing gets
# recovered, and every job sits at `planned` looking like it is about to start.
#
# So these check the two things that can be broken while the process still
# answers: the store's file, and whether the loop is getting round.


def health_snapshot() -> dict[str, Any]:
    """What `/health` reports. A function so other surfaces can mount it too."""
    checks: dict[str, Any] = {}

    since = _dispatcher.seconds_since_tick()
    wedged = _dispatcher.is_wedged()
    checks["dispatcher"] = {
        # A dispatcher that was never started is not a fault. Tests drive
        # `tick()` by hand and so does `POST /dispatcher/tick`, and calling that
        # unhealthy would make every test run red for a design decision.
        "ok": not wedged,
        "running": _dispatcher.is_running(),
        "ticks": _dispatcher.ticks,
        "interval_s": _dispatcher.interval_s,
        "seconds_since_tick": round(since, 1) if since is not None else None,
        "detail": (
            f"no pass completed in {since:.0f}s, over three intervals"
            if wedged and since is not None else ""
        ),
    }

    if _store is None:
        # Legitimate: the router works entirely in memory without one, which is
        # what the suite and a deliberately ephemeral run use.
        checks["store"] = {"ok": True, "path": None, "detail": "no store; nothing persists"}
    else:
        try:
            _store.ping()
        except sqlite3.Error as exc:
            checks["store"] = {"ok": False, "path": _store.path, "detail": str(exc)}
        else:
            checks["store"] = {"ok": True, "path": _store.path, "detail": ""}

    ok = all(c["ok"] for c in checks.values())
    return {
        "status": "ok" if ok else "degraded",
        "surface": "orchestrator",
        # Not a check, because an open pool is a legitimate way to run this on a
        # laptop. It is reported so nobody has to guess which mode they are in.
        "security": auth.status(),
        "checks": checks,
        "jobs": _job_counts(),
        "workers": {
            "registered": len(_registry.snapshot()),
            "dispatchable": len(_registry.dispatchable_peers()),
        },
    }


def _job_counts() -> dict[str, int]:
    counts = {state.value: 0 for state in JobState}
    for job in _jobs.all():
        counts[job.state.value] += 1
    return counts


@router.get("/health")
def health(response: Response) -> dict[str, Any]:
    """200 when the orchestrator can do its job, 503 when it cannot.

    503 rather than a 200 carrying `status: degraded`, so that `curl -f`, a
    systemd `ExecStartPost`, a compose healthcheck and a load balancer all agree
    with the body without any of them having to parse it.
    """
    snap = health_snapshot()
    if snap["status"] != "ok":
        response.status_code = 503
        log.warning("health degraded", checks=snap["checks"])
    return snap


@router.get("/metrics")
def metrics() -> dict[str, Any]:
    """Training-side counters. The 28 gauges on `/metrics` cover inference only.

    Everything here is derived on read from state the orchestrator already
    holds, so there is no counter to keep in step with reality and nothing to
    reset. The cost is that counts are current rather than cumulative: `done` is
    how many finished jobs this orchestrator remembers, which after a restart is
    how many are in the store.
    """
    counts = _job_counts()
    views = _registry.snapshot()
    entries = _jobs.credit_entries()
    since = _dispatcher.seconds_since_tick()
    return {
        "jobs": counts,
        # What is waiting on the pool rather than running on it. The number to
        # watch: it growing while `running` stays flat is a pool too small for
        # what is being asked of it.
        "queue_depth": counts[JobState.QUEUED] + counts[JobState.ADMITTED]
        + counts[JobState.PLANNED],
        "restarts": sum(j.restarts for j in _jobs.all()),
        "workers": {
            "registered": len(views),
            "dispatchable": sum(1 for v in views if v.dispatchable),
            "tier1": sum(1 for v in views if v.report.tier == 1),
            "tier2": sum(1 for v in views if v.report.tier == 2),
            "by_health": {
                h.value: sum(1 for v in views if v.health is h) for h in NodeHealth
            },
        },
        "dispatcher": {
            "running": _dispatcher.is_running(),
            "wedged": _dispatcher.is_wedged(),
            "ticks": _dispatcher.ticks,
            "seconds_since_tick": round(since, 1) if since is not None else None,
        },
        "credits": {
            "entries": len(entries),
            "total": round(sum(e.credits for e in entries), 9),
            "verified": round(sum(e.credits for e in entries if e.verified), 9),
            "by_node": _jobs.balances(),
        },
    }


def _label(value: str) -> str:
    """A label value as the text format quotes it. Sent as it was, one quote or
    newline in a node's name made the whole scrape unparseable (D21)."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


@router.get("/metrics/prometheus")
def metrics_prometheus() -> Response:
    """The same numbers in the text exposition format, for a scrape."""
    m = metrics()
    lines: list[str] = []

    def gauge(name: str, help_text: str, value: float, **labels: str) -> None:
        if not any(line.startswith(f"# HELP {name} ") for line in lines):
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
        tags = ",".join(f'{k}="{_label(v)}"' for k, v in labels.items())
        lines.append(f"{name}{{{tags}}} {value}" if tags else f"{name} {value}")

    for state, count in m["jobs"].items():
        gauge("dscp_jobs", "Jobs the orchestrator remembers, by state", count, state=state)
    gauge("dscp_queue_depth", "Jobs waiting on the pool rather than running", m["queue_depth"])
    gauge("dscp_job_restarts", "D13 recoveries across every job", m["restarts"])
    gauge("dscp_workers_registered", "Workers that have registered", m["workers"]["registered"])
    gauge(
        "dscp_workers_dispatchable", "Workers the solver may place work on",
        m["workers"]["dispatchable"],
    )
    for health_name, count in m["workers"]["by_health"].items():
        gauge("dscp_workers_health", "Workers by D13 health", count, health=health_name)
    gauge(
        "dscp_dispatcher_running", "1 when the watching loop is up",
        int(m["dispatcher"]["running"]),
    )
    gauge(
        "dscp_dispatcher_wedged", "1 when the loop is up but not completing passes",
        int(m["dispatcher"]["wedged"]),
    )
    gauge("dscp_dispatcher_ticks", "Passes the loop has completed", m["dispatcher"]["ticks"])
    if m["dispatcher"]["seconds_since_tick"] is not None:
        gauge(
            "dscp_dispatcher_seconds_since_tick", "Seconds since a pass finished",
            m["dispatcher"]["seconds_since_tick"],
        )
    gauge("dscp_credits_total", "D14 credits settled, all nodes", m["credits"]["total"])
    gauge(
        "dscp_credits_verified", "Settled credit another stage corroborated",
        m["credits"]["verified"],
    )
    for row in m["credits"]["by_node"]:
        gauge(
            "dscp_credits_node", "Net settled credit per node",
            row["balance"], node_id=str(row["node_id"]),
        )
    return Response(content="\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
