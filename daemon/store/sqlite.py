"""Jobs, progress and credits that survive a restart.

What is persisted, and what deliberately is not.

**Jobs are.** A job carries a plan, a loss curve and, once credits exist, a debt.
Losing that on restart loses the record of work that really happened.

**Workers are not.** A worker is recoverable in one heartbeat interval, and a
resurrected row is worse than an absent one: it would claim a machine is present
when nothing has heard from it since before the restart. Liveness is the one
thing a database cannot remember on a node's behalf.

Plain `sqlite3` rather than the SQLModel used by `daemon/accounting/ledger.py`.
That module keeps a module-level engine and a session per call, which is a lot of
lifecycle to get right for four tables of flat rows. Explicit SQL is also the
honest choice for something whose whole job is to be inspectable after a crash.

Threading: FastAPI runs sync endpoints in a threadpool and the dispatcher runs on
a thread of its own, so the connection is opened with `check_same_thread=False`
and every statement goes through one lock. SQLite serialises writers anyway; the
lock just makes that explicit instead of surfacing as a sporadic error.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from daemon import problems
from daemon.scheduler.topology import Group, ModelProfile, Plan, Stage
from daemon.utils.logging import get_logger

# The shard kinds a stage keeps its previous checkpoint of, as `<kind>-prev`.
HISTORY_KINDS = ("adapter", "optimizer")
# A machine's newest moments, kept when its shards are cleared (D31): a sync
# job resumes from the global weights, which carry none. No merge reads it.
KEPT_MOMENTS = "moments"
PREV = "-prev"
# How long a half-written file in an ended job's folder is taken to belong to a
# request still writing it (`reclaim`).
IN_FLIGHT_S = 3600.0

log = get_logger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    model_name      TEXT NOT NULL,
    dtype           TEXT NOT NULL,
    seq_len         INTEGER NOT NULL,
    submitter_id    TEXT,
    pinned_first_k  INTEGER NOT NULL DEFAULT 0,
    steps           INTEGER NOT NULL DEFAULT 24,
    microbatches    INTEGER NOT NULL DEFAULT 1,
    batch           INTEGER NOT NULL DEFAULT 2,
    gradient_checkpointing INTEGER NOT NULL DEFAULT 0,
    dataset_privacy TEXT NOT NULL DEFAULT 'public',
    tier1_only INTEGER NOT NULL DEFAULT 0,
    dataset TEXT NOT NULL DEFAULT '',
    generate TEXT NOT NULL DEFAULT '',
    eval_every INTEGER NOT NULL DEFAULT 0,
    eval_batches INTEGER NOT NULL DEFAULT 4,
    recompute TEXT NOT NULL DEFAULT 'none',
    loss_chunk INTEGER NOT NULL DEFAULT 0,
    boundary_codec TEXT NOT NULL DEFAULT 'none',
    inner_moments TEXT NOT NULL DEFAULT 'keep',
    sync_codec TEXT NOT NULL DEFAULT 'none',
    sync_path TEXT NOT NULL DEFAULT 'hub',
    adapt_rates INTEGER NOT NULL DEFAULT 1,
    model_config TEXT NOT NULL DEFAULT '',
    -- D21's two workloads. The defaults are what every job did before this
    -- column existed, so a restored older job runs exactly as it did.
    mode TEXT NOT NULL DEFAULT 'lora',
    init TEXT NOT NULL DEFAULT 'pretrained',
    optimizer TEXT NOT NULL DEFAULT 'adamw',
    -- How many inner steps between DiLoCo outer syncs (#31). 0 is off, and
    -- is the default: a job planned before this existed must keep running
    -- exactly as it did rather than acquiring a barrier nothing will meet.
    sync_every INTEGER NOT NULL DEFAULT 0,
    -- Steps between checkpoints, sized at each launch (T14b).
    checkpoint_every INTEGER NOT NULL DEFAULT 20,
    lr_schedule TEXT NOT NULL DEFAULT 'wsd',
    decay_steps INTEGER NOT NULL DEFAULT 0,
    outer_momentum REAL NOT NULL DEFAULT 0.0,
    warmup_steps INTEGER NOT NULL DEFAULT 0,
    -- The inner optimiser and the adapter a job names (T9).
    lr REAL NOT NULL DEFAULT 0.001,
    weight_decay REAL NOT NULL DEFAULT 0.0,
    lora_rank INTEGER NOT NULL DEFAULT 8,
    lora_alpha INTEGER NOT NULL DEFAULT 16,
    lora_dropout REAL NOT NULL DEFAULT 0.0,
    -- Per-group recovery state (#32), as JSON objects keyed by group id.
    --
    -- `group_resume` is the step a recovered group restarts at, which is the
    -- last outer sync boundary rather than the job's own resume point: the
    -- global weights are what that group is about to load, and they are the
    -- state at that boundary. `group_restarts` is how many times each group has
    -- been replaced, capped per group rather than per job - one flaky machine
    -- in one group must not spend the whole job's budget.
    group_resume    TEXT NOT NULL DEFAULT '{}',
    group_restarts  TEXT NOT NULL DEFAULT '{}',
    -- Loss-spike rollback (D21 step 3), same shape and the same reasoning.
    --
    -- `group_skip` is how many steps' worth of windows a resuming group steps
    -- past, and `group_spiked_at` is the highest spike step already acted on -
    -- which is not `group_resume`, because rewinding to step 20 does not make a
    -- spike at step 44 history and using the resume point as the watermark
    -- makes a restored job rewind to the same place forever. `group_rollbacks`
    -- caps it: a run that keeps rewinding is diverging, and without persisting
    -- the count an orchestrator restart hands it a fresh budget every time.
    group_skip       TEXT NOT NULL DEFAULT '{}',
    group_rollbacks  TEXT NOT NULL DEFAULT '{}',
    group_spiked_at  TEXT NOT NULL DEFAULT '{}',
    -- What a stage-0 worker reported about the corpus. Kept so a restored job
    -- can still say which windows a rollback retired; the window count depends
    -- on the tokeniser and only a worker can report it.
    corpus_windows  INTEGER NOT NULL DEFAULT 0,
    corpus_seed     INTEGER NOT NULL DEFAULT 0,
    -- Its file name (`<key>.bin`): what a private job's corpus is refused to a
    -- Tier 2 machine by (D12). Persisted, because a stage reports it once.
    corpus_name     TEXT NOT NULL DEFAULT '',
    -- Recovery state (D13), and it has to be here rather than in memory for the
    -- same reason the DiLoCo momentum is. `restarts` is the budget a job has
    -- already spent against `MAX_RESTARTS`; unpersisted, an orchestrator
    -- restart hands a flaky job a fresh one, forever. `resume_step` is the
    -- checkpoint a recovering job was told to resume from; unpersisted, it
    -- returns as -1, which reads as "start from the beginning". A multi-day run
    -- makes both likely: an orchestrator restart overnight is exactly the case
    -- these exist for.
    restarts        INTEGER NOT NULL DEFAULT 0,
    resume_step     INTEGER NOT NULL DEFAULT -1,
    -- When a hibernating job went to sleep, on the wall clock (D23).
    asleep_since    REAL NOT NULL DEFAULT 0,
    -- D25's lease ledger, as JSON: which positions of the corpus are spoken
    -- for, by whom, and how far the cursor has got. Here for the same reason
    -- `restarts` is - a ledger that forgets re-issues `[0, ...)` to the first
    -- asker after a restart and retrains the corpus from the beginning, which
    -- is worse than the derivation from `G` it replaces.
    ledger          TEXT NOT NULL DEFAULT '',
    -- Sprint D: Shrink without restarting (Phase 3).
    group_missed_syncs TEXT NOT NULL DEFAULT '{}',
    max_missed_syncs   INTEGER NOT NULL DEFAULT 2,
    excused_groups     TEXT NOT NULL DEFAULT '[]',
    -- D35: optimizer updates per step, per group, set at each outer close.
    group_rates        TEXT NOT NULL DEFAULT '{}',
    -- Post-training evaluation metrics (docs/design/EVALS.md).
    eval_loss          REAL DEFAULT NULL,
    eval_perplexity    REAL DEFAULT NULL,
    eval_accuracy      REAL DEFAULT NULL,
    eval_benchmarks    TEXT NOT NULL DEFAULT '{}',
    eval_unavailable   TEXT DEFAULT NULL,
    evaluator          TEXT DEFAULT NULL,
    evaluator_assigned_at REAL DEFAULT 0.0,
    eval_deadline      REAL DEFAULT 0.0,
    eval_candidates    TEXT NOT NULL DEFAULT '[]',
    state           TEXT NOT NULL,
    reason          TEXT NOT NULL DEFAULT '',
    -- When the reason last changed, on the wall clock.
    reason_at       REAL NOT NULL DEFAULT 0,
    -- Why it cannot be placed, as the catalogue says it (`daemon/problems.py`).
    problem         TEXT NOT NULL DEFAULT '{}',
    warnings        TEXT NOT NULL DEFAULT '[]',
    profile         TEXT NOT NULL,
    plan            TEXT,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS stages (
    job_id          TEXT NOT NULL,
    node_id         TEXT NOT NULL,
    group_id        INTEGER NOT NULL,
    stage_index     INTEGER NOT NULL,
    state           TEXT NOT NULL,
    step            INTEGER NOT NULL DEFAULT -1,
    steps           INTEGER,
    ms              REAL NOT NULL DEFAULT 0,
    vram_mb         REAL NOT NULL DEFAULT 0,
    peak_vram_mb    REAL NOT NULL DEFAULT 0,
    wall_s          REAL NOT NULL DEFAULT 0,
    bytes_sent      INTEGER NOT NULL DEFAULT 0,
    bytes_received  INTEGER NOT NULL DEFAULT 0,
    error           TEXT NOT NULL DEFAULT '',
    -- "machine" when the error was the machine's, not the job's.
    fault           TEXT NOT NULL DEFAULT '',
    microbatches    INTEGER NOT NULL DEFAULT 1,
    tokens_per_step INTEGER NOT NULL DEFAULT 0,
    adapter_tensors INTEGER NOT NULL DEFAULT 0,
    adapter_bytes   INTEGER NOT NULL DEFAULT 0,
    adapter_error   TEXT NOT NULL DEFAULT '',
    links           TEXT NOT NULL DEFAULT '{}',
    -- D35: optimizer updates beyond one per step, from applied step events.
    updates_extra   INTEGER NOT NULL DEFAULT 0,
    sync_wait_s     REAL NOT NULL DEFAULT 0,
    -- D38: where the stage's wall clock went, as JSON, from its done event.
    account         TEXT NOT NULL DEFAULT '{}',
    -- The first step this stage reported: what it ran is the difference, and
    -- a stage resumed at step R did not run the first R (credits, D22).
    first_step      INTEGER NOT NULL DEFAULT -1,
    PRIMARY KEY (job_id, node_id)
);

-- A generation job's answers, one row per prompt. Kept apart from the job row
-- because they arrive one at a time over the life of the job, and rewriting a
-- growing JSON blob on every answer is the pattern `losses` exists to avoid.
CREATE TABLE IF NOT EXISTS outputs (
    job_id    TEXT NOT NULL,
    idx       INTEGER NOT NULL,
    body      TEXT NOT NULL,
    PRIMARY KEY (job_id, idx)
);

-- One row per drawn point, not per step. The in-memory series thins itself as a
-- run grows, and writing every step would make the table the one place that
-- disagrees with the curve everyone is looking at.
CREATE TABLE IF NOT EXISTS losses (
    job_id    TEXT NOT NULL,
    group_id  INTEGER NOT NULL,
    step      INTEGER NOT NULL,
    loss      REAL NOT NULL,
    -- Which curve. Held-out loss is a separate series from training loss: they
    -- are measured on different data at different frequencies, and the only
    -- reason to keep both is to compare them - a training curve falling while
    -- the held-out one flattens is memorisation. One column rather than a second
    -- table, because they are the same shape and every query wants both.
    kind      TEXT NOT NULL DEFAULT 'train',
    PRIMARY KEY (job_id, group_id, step, kind)
);

CREATE TABLE IF NOT EXISTS credits (
    entry_id    TEXT PRIMARY KEY,
    job_id      TEXT NOT NULL,
    node_id     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    flops       REAL NOT NULL DEFAULT 0,
    microbatches INTEGER NOT NULL DEFAULT 0,
    credits     REAL NOT NULL,
    verified    INTEGER NOT NULL DEFAULT 0,
    at          REAL NOT NULL,
    -- D24. NULL for every row written before device identity existed, and for
    -- any written by a worker that has not enrolled a key.
    device_id   TEXT
);

-- One stage's LoRA weights, as uploaded. Kept whole rather than unpacked: the
-- merge is byte-slicing and re-deriving it on every download is cheaper than
-- keeping a second, parsed copy that can disagree with this one.
CREATE TABLE IF NOT EXISTS adapters (
    job_id    TEXT NOT NULL,
    node_id   TEXT NOT NULL,
    -- Empty for every shard written since the bytes moved to disk. Kept, and
    -- kept NOT NULL, because a row written before that still holds its shard
    -- here and must go on being readable - `_migrate` only ever adds columns.
    blob      BLOB NOT NULL,
    -- Where the shard actually is. A full-weight shard is hundreds of megabytes
    -- and SQLite materialises a BLOB in memory to hand it back, so the bytes
    -- were paid for on every read as well as on arrival.
    path      TEXT NOT NULL DEFAULT '',
    tensors   INTEGER NOT NULL DEFAULT 0,
    bytes     INTEGER NOT NULL DEFAULT 0,
    rank      INTEGER NOT NULL DEFAULT 0,
    alpha     INTEGER NOT NULL DEFAULT 0,
    targets   TEXT NOT NULL DEFAULT '',
    -- The step this shard was taken at. A job resumes from the lowest step any
    -- stage reached, because that is the last point every stage agrees on.
    step      INTEGER NOT NULL DEFAULT -1,
    -- `adapter` or `optimizer`. Adam's moments are keyed off the same tensors
    -- and assembled by the same `merge()`, so they are the same shape of row;
    -- they are kept apart because only one of them is the artefact a student
    -- downloads.
    kind      TEXT NOT NULL DEFAULT 'adapter',
    at        REAL NOT NULL,
    PRIMARY KEY (job_id, node_id, kind)
);

-- The checkpoint a job resumes from, frozen at the moment it was recovered.
--
-- Kept separately from the shards, and this is the whole point: the shards
-- belong to the stage set that is running now, and a recovery replaces that
-- set. Assembling a resume point out of the current shards therefore cannot
-- work, because the machine that just took over has not uploaded anything yet,
-- and the shards of the machine that went away may not even line up with the
-- new split. Freeze one merged file at recovery time and the question does not
-- arise.
CREATE TABLE IF NOT EXISTS resume (
    job_id TEXT NOT NULL,
    -- Empty since the bytes moved to disk; kept NOT NULL for the rows that
    -- predate that. A resume file is the whole model for a full-weight job.
    blob   BLOB NOT NULL,
    path   TEXT NOT NULL DEFAULT '',
    step   INTEGER NOT NULL,
    -- `adapter` or `optimizer`, as in `adapters`. A resume needs both: the
    -- weights say where the run got to, the moments say how fast it was moving.
    kind   TEXT NOT NULL DEFAULT 'adapter',
    at     REAL NOT NULL,
    PRIMARY KEY (job_id, kind)
);

-- The DiLoCo global weights, and the outer optimiser's momentum (#31).
--
-- One row per job: this is the *current* state, not a history. The weights are
-- what every group is pulled back toward at each outer step, and the momentum
-- is what makes the outer optimiser Nesterov SGD rather than plain averaging.
--
-- Both are here rather than in memory because an orchestrator restart mid-job
-- is something v0.2.0 made survivable, and losing the momentum silently
-- downgrades the outer optimiser for the rest of the run - a run that still
-- converges, slightly worse, with nothing anywhere saying why.
CREATE TABLE IF NOT EXISTS sync (
    job_id     TEXT PRIMARY KEY,
    -- How many outer steps have been applied. A stage waits for this to pass
    -- the step it uploaded for.
    outer_step INTEGER NOT NULL DEFAULT 0,
    -- Empty since the bytes moved to disk, and kept NOT NULL because a row
    -- written before that still holds them here.
    weights    BLOB NOT NULL,
    momentum   BLOB NOT NULL,
    -- Where they actually are. One outer step of a 33.4M run is 67 MB of
    -- weights and 134 MB of float32 momentum, and `INSERT OR REPLACE` grows the
    -- file rather than reusing the pages: the database reached 200 MB in three
    -- outer steps of a model this size. At D21's 1-2B it is gigabytes per step,
    -- in one row.
    weights_path  TEXT NOT NULL DEFAULT '',
    momentum_path TEXT NOT NULL DEFAULT '',
    -- RMS of the last pseudo-gradient: how far the groups had drifted apart.
    drift      REAL NOT NULL DEFAULT 0,
    -- Which groups were in the last step, as JSON. A group that missed the
    -- deadline is absent, and that is worth being able to see after the fact.
    groups     TEXT NOT NULL DEFAULT '[]',
    at         REAL NOT NULL
);

-- What a stage claimed about one boundary activation (#33, D14).
--
-- Small: 32 values, 32 indices, a norm and a count, against the ~2.6 MB
-- activation they summarise. That is the point - the commitment is cheap enough
-- to make on every sampled step, and only the *checking* costs anything.
--
-- `checked` is NULL until somebody recomputes it, then 1 or 0. Three states, so
-- "nobody looked" is distinguishable from "looked and it was fine" - a credit
-- ledger that cannot tell those apart is the one D14 already has.
CREATE TABLE IF NOT EXISTS commitments (
    job_id     TEXT NOT NULL,
    node_id    TEXT NOT NULL,
    step       INTEGER NOT NULL,
    microbatch INTEGER NOT NULL,
    claim      TEXT NOT NULL,
    checked    INTEGER,
    verdict    TEXT NOT NULL DEFAULT '',
    at         REAL NOT NULL,
    PRIMARY KEY (job_id, node_id, step, microbatch)
);

CREATE INDEX IF NOT EXISTS commitments_by_job ON commitments (job_id);

CREATE INDEX IF NOT EXISTS credits_by_node ON credits (node_id);
CREATE INDEX IF NOT EXISTS credits_by_job ON credits (job_id);

-- When each machine was attached, and why it stopped being.
--
-- **Workers are not persisted and sessions are.** A worker row is a claim that
-- a machine is present, which is the one thing a database cannot check on its
-- behalf, and one heartbeat re-establishes it. A session is a claim about the
-- past, which is exactly what a database is for.
--
-- This is the table that turns "about five hours a day" from an assumption into
-- a measurement. Every arithmetic claim in `design/ELASTIC_PARTICIPATION.md`
-- rests on a duty cycle nothing measures, and until this existed the honest
-- thing the dashboard could do was label the number as an assumption on screen.
--
-- Keyed by `node_id` for now, which is an operator-set label rather than an
-- identity (D24 makes the keypair the identity and this table gains a
-- `device_id` then). That is enough to measure attendance and not enough to
-- attribute it to a person, which is the right order to build them in.
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    node_id    TEXT NOT NULL,
    tier       INTEGER NOT NULL DEFAULT 2,
    gpu_name   TEXT NOT NULL DEFAULT '',
    started_at REAL NOT NULL,
    -- NULL while attached. A session left open by a crashed orchestrator is
    -- closed on the next restart rather than counted forever: see `_seal_open`.
    ended_at   REAL,
    -- `detached` (it said so), `evicted` (an operator), `timed_out` (the
    -- detector), `restart` (we lost track over an orchestrator restart), or
    -- `rejoined` (it registered again while a session was still open).
    end_reason TEXT NOT NULL DEFAULT '',
    -- D24. NULL until the attaching worker holds a key, which is what makes a
    -- session attributable to a laptop rather than to a label.
    device_id  TEXT
);

CREATE INDEX IF NOT EXISTS sessions_by_node ON sessions (node_id, started_at);
CREATE INDEX IF NOT EXISTS sessions_open ON sessions (ended_at);

-- D24. The key is the identity; everything below hangs off `device_id`, which
-- is `blake2b(public_key)` and is therefore derived rather than assigned - two
-- orchestrators reach the same id for the same key, and a device can say who it
-- is before anybody has heard of it.
--
-- `node_id` stays, as a display label. It is what an operator reads in the
-- fleet view and it is no longer a credential.
--
-- **`fingerprint` authorises nothing.** It is here so an operator can see that
-- two records are probably one laptop, and because Sybil heuristics will want
-- it. It is a stable cross-context identifier for somebody's personal machine,
-- so it is stored as a hash and is not in what `GET /devices` returns.
CREATE TABLE IF NOT EXISTS devices (
    device_id     TEXT PRIMARY KEY,
    public_key    BLOB NOT NULL,
    fingerprint   TEXT NOT NULL DEFAULT '',
    node_id       TEXT NOT NULL DEFAULT '',
    display_name  TEXT NOT NULL DEFAULT '',
    tier          INTEGER NOT NULL DEFAULT 2,
    gpu_name      TEXT NOT NULL DEFAULT '',
    vram_total_mb INTEGER NOT NULL DEFAULT 0,
    first_seen    REAL NOT NULL,
    last_seen     REAL NOT NULL,
    refused_at    REAL NOT NULL DEFAULT 0,
    refused_why   TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS devices_by_node ON devices (node_id);
CREATE INDEX IF NOT EXISTS devices_by_fingerprint ON devices (fingerprint);

-- A session spans jobs and a job spans sessions, so neither owns the other and
-- the relation is its own table. "I was here from 10 to 3" is a session; "I
-- worked on the 30B run on Tuesday and the 7B one on Thursday" is two rows in
-- here against two sessions.
CREATE TABLE IF NOT EXISTS session_jobs (
    session_id TEXT NOT NULL,
    job_id     TEXT NOT NULL,
    group_id   INTEGER NOT NULL DEFAULT 0,
    joined_at  REAL NOT NULL,
    left_at    REAL,
    PRIMARY KEY (session_id, job_id, group_id)
);

CREATE INDEX IF NOT EXISTS session_jobs_by_job ON session_jobs (job_id);

-- Short-lived, single-use, swept. A code carries no authority of its own: it
-- associates a browser with a device that has already enrolled, and grants no
-- ability to act as it.
CREATE TABLE IF NOT EXISTS pairings (
    code       TEXT PRIMARY KEY,
    device_id  TEXT NOT NULL,
    created_at REAL NOT NULL,
    claimed_at REAL
);

-- Where this state is in the pool's history (D37): the term of whoever
-- coordinates, and how many copies of it have been handed out. Kept in the
-- file so that a copy says of itself which copy it is.
CREATE TABLE IF NOT EXISTS pool_state (
    key    TEXT PRIMARY KEY,
    value  INTEGER NOT NULL
);

-- Who was in the pool when a copy of this was made, and what ranks each as a
-- coordinator (D37). Rewritten at every copy; a row is a machine as JSON.
CREATE TABLE IF NOT EXISTS roster (
    device_id  TEXT PRIMARY KEY,
    entry      TEXT NOT NULL
);

-- A key per person for the served models (Q4). Only the digest is kept: the
-- key is shown once, when it is made, and a copy of this file opens nothing.
CREATE TABLE IF NOT EXISTS api_keys (
    key_id       TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    digest       TEXT NOT NULL UNIQUE,
    daily_tokens INTEGER NOT NULL DEFAULT 0,
    created_at   REAL NOT NULL,
    revoked_at   REAL
);

-- What each key used, a row a day. A day and not a running total, because the
-- quota is a day's and a total would need resetting.
CREATE TABLE IF NOT EXISTS api_usage (
    key_id            TEXT NOT NULL,
    day               TEXT NOT NULL,
    requests          INTEGER NOT NULL DEFAULT 0,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (key_id, day)
);

-- Measured links between machines (D28), so that a coordinator restarted while
-- the pool trains still knows them: machines probe only while idle, and a busy
-- pool otherwise read every link unmeasured until its run ended (2026-11-03).
-- `at` is wall time; the registry keeps its own clock and is told the age.
CREATE TABLE IF NOT EXISTS links (
    src   TEXT NOT NULL,
    dst   TEXT NOT NULL,
    mb_s  REAL NOT NULL,
    addr  TEXT NOT NULL DEFAULT '',
    kind  TEXT NOT NULL DEFAULT 'unknown',
    port  INTEGER,
    at    REAL NOT NULL,
    PRIMARY KEY (src, dst)
);

-- Each machine's measured compute per layer and token, for one model, dtype
-- and mode (D100): a finished stage's account over its layers, steps and
-- tokens. What the planner splits a pipeline by, kept as a restart outlasts it.
CREATE TABLE IF NOT EXISTS speeds (
    node_id TEXT NOT NULL,
    model   TEXT NOT NULL,
    dtype   TEXT NOT NULL,
    mode    TEXT NOT NULL,
    s_per_layer_token REAL NOT NULL,
    at      REAL NOT NULL,
    PRIMARY KEY (node_id, model, dtype, mode)
);

-- Each change of a job's state, and who made it (F2). The audit channel says
-- the same, but it is a log file, rotated, that nothing can ask a question
-- of: a run that slept, woke, was recovered and revived read on every page
-- like one that never stopped. `was` is 'new' for a job's first; `actor` is
-- 'operator', 'dispatcher' or the node whose report made the change.
CREATE TABLE IF NOT EXISTS job_events (
    job_id  TEXT NOT NULL,
    at      REAL NOT NULL,
    was     TEXT NOT NULL,
    kind    TEXT NOT NULL,
    actor   TEXT NOT NULL DEFAULT '',
    why     TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS job_events_by_job ON job_events (job_id, at);

-- The invitations the owner has handed out (F6), so they can be listed and
-- revoked: an invitation is a signed token and nothing kept a record of one.
-- `id` is a digest of the token (`pool.invite_id`), never the token, and
-- `code_hint` the short code's first group, never the code: either whole would
-- let whoever reads a copy of this file in. `uses` counts the machines that
-- enrolled by it, since one code on a projector is how a room joins.
CREATE TABLE IF NOT EXISTS invites (
    id            TEXT PRIMARY KEY,
    tier          INTEGER NOT NULL,
    code_hint     TEXT NOT NULL DEFAULT '',
    created_at    REAL NOT NULL,
    expires_at    REAL NOT NULL,
    revoked_at    REAL NOT NULL DEFAULT 0,
    uses          INTEGER NOT NULL DEFAULT 0,
    last_used_at  REAL NOT NULL DEFAULT 0
);
"""


# ───────────────────── dataclass <-> JSON ─────────────────────
# Kept here rather than on the dataclasses. The solver has no reason to know
# about storage, and a `to_json` on a frozen dataclass invites someone to treat
# the wire shape and the storage shape as the same thing, which they are not.


def profile_to_json(p: ModelProfile) -> str:
    return json.dumps({
        "name": p.name,
        "hidden_size": p.hidden_size,
        "per_layer_bytes": list(p.per_layer_bytes),
        "per_layer_kv_bytes": list(p.per_layer_kv_bytes),
        "embedding_bytes": p.embedding_bytes,
        "lm_head_bytes": p.lm_head_bytes,
        "tie_word_embeddings": p.tie_word_embeddings,
        "moe_layer_indices": sorted(p.moe_layer_indices),
        # Persisted because a job re-planned after a restart must be sized the
        # way it was the first time. Only this one was, and the activation and
        # logit coefficients came back as zero: every recovery or admission
        # after an orchestrator restart planned as though a stage stored no
        # activations and computed no logits, which is the direction that
        # admits a plan and then runs out of memory (2026-09-29).
        "weight_bytes_per_param": p.weight_bytes_per_param,
        "activation_bytes_per_token": p.activation_bytes_per_token,
        "logit_bytes_per_token": p.logit_bytes_per_token,
        "logit_inference_bytes_per_token": p.logit_inference_bytes_per_token,
        "recompute_bytes_per_token": p.recompute_bytes_per_token,
        "recompute_mlp_bytes_per_token": p.recompute_mlp_bytes_per_token,
    })


def profile_from_json(s: str) -> ModelProfile:
    d = json.loads(s)
    return ModelProfile(
        name=d["name"],
        hidden_size=d["hidden_size"],
        per_layer_bytes=tuple(d["per_layer_bytes"]),
        per_layer_kv_bytes=tuple(d["per_layer_kv_bytes"]),
        embedding_bytes=d["embedding_bytes"],
        lm_head_bytes=d["lm_head_bytes"],
        tie_word_embeddings=d["tie_word_embeddings"],
        moe_layer_indices=frozenset(d["moe_layer_indices"]),
        # `.get`: a profile written before the column existed has none, and 0.0
        # is the "not modelled" value the field already means.
        weight_bytes_per_param=float(d.get("weight_bytes_per_param") or 0.0),
        activation_bytes_per_token=int(d.get("activation_bytes_per_token") or 0),
        logit_bytes_per_token=int(d.get("logit_bytes_per_token") or 0),
        logit_inference_bytes_per_token=int(d.get("logit_inference_bytes_per_token") or 0),
        recompute_bytes_per_token=int(d.get("recompute_bytes_per_token") or 0),
        recompute_mlp_bytes_per_token=int(d.get("recompute_mlp_bytes_per_token") or 0),
    )


def plan_to_json(p: Plan | None) -> str | None:
    if p is None:
        return None
    return json.dumps({
        "stages_per_group": p.stages_per_group,
        "unassigned": list(p.unassigned),
        "activation_bytes": p.activation_bytes,
        "warnings": list(p.warnings),
        "tier1_group_limit_warning": p.tier1_group_limit_warning,
        "groups": [
            {
                "group_id": g.group_id,
                "slowest_link_mb_s": g.slowest_link_mb_s,
                "stages": [
                    {
                        "node_id": s.node_id,
                        "layer_start": s.layer_start,
                        "layer_end": s.layer_end,
                        "holds_embedding": s.holds_embedding,
                        "holds_head": s.holds_head,
                        "bytes_required": s.bytes_required,
                    }
                    for s in g.stages
                ],
            }
            for g in p.groups
        ],
    })


def plan_from_json(s: str | None) -> Plan | None:
    if not s:
        return None
    d = json.loads(s)
    return Plan(
        groups=tuple(
            Group(
                group_id=g["group_id"],
                slowest_link_mb_s=g["slowest_link_mb_s"],
                stages=tuple(Stage(**st) for st in g["stages"]),
            )
            for g in d["groups"]
        ),
        stages_per_group=d["stages_per_group"],
        unassigned=tuple(d["unassigned"]),
        activation_bytes=d["activation_bytes"],
        warnings=tuple(d["warnings"]),
        tier1_group_limit_warning=d.get("tier1_group_limit_warning"),
    )


class StoreDamaged(RuntimeError):
    """The database file fails SQLite's own check; `said` is what to do."""

    def __init__(self, said: dict[str, str]) -> None:
        super().__init__(f"{said['sentence']} {said['remedy']}")
        self.said = said


def _checked(db: sqlite3.Connection, path: str) -> None:
    """Refuse a damaged file at open, saying what to restore.

    A malformed file (a volume dirty after a crash) raised wherever it was
    first read, which is inside the coordinator's start, and its unit
    restarted on a traceback forever (D16).
    """
    try:
        verdict = str(db.execute("PRAGMA quick_check").fetchone()[0])
    except sqlite3.DatabaseError as exc:
        verdict = str(exc)
    if verdict == "ok":
        return
    db.close()
    copies = sorted(Path(path).parent.glob("replica-out/*.db"), key=lambda f: f.stat().st_mtime)
    copy = str(copies[-1]) if copies else (
        "a copy made by scripts/ops/backup_db.py, or the newest data/replica copy "
        "on another machine of the pool")
    raise StoreDamaged(problems.say(
        "store-damaged", path=path, error=verdict.splitlines()[0][:200], copy=copy))


class _Held:
    """The store's lock, and a rollback of what a block that raised left.

    Every writer is a block under this lock that ends in `commit`. One that
    raised part of the way left its rows in an open transaction on the one
    shared connection, and the next writer's `commit`, about something else
    entirely, committed them (D16).
    """

    def __init__(self, store: Store) -> None:
        self._store = store
        self._lock = threading.Lock()

    def __enter__(self) -> _Held:
        self._lock.acquire()
        return self

    def __exit__(self, kind: object, exc: object, tb: object) -> None:
        try:
            try:
                open_ = self._store._db.in_transaction
            except sqlite3.ProgrammingError:
                open_ = False          # `close` was the block
            # Every block commits what it wrote (checked over the whole suite
            # once), so what is open here is only what the raising one left.
            if kind is not None and open_:
                self._store._db.rollback()
        finally:
            self._lock.release()


class Store:
    """Everything the orchestrator must not forget."""

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = _Held(self)
        # What `save_progress` has written, so that it writes only what is new:
        # each curve's last step and stride, and each job's answers.
        self._curves: dict[tuple[str, str, int], tuple[int, int]] = {}
        self._outputs: dict[str, set[int]] = {}
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        if self.path != ":memory:":
            _checked(self._db, self.path)
        self._db.row_factory = sqlite3.Row
        # WAL so a reader (the API) never blocks behind a writer (the
        # dispatcher). Harmless on :memory:, where it is simply ignored.
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(SCHEMA)
            added = self._migrate()
            rekeyed = self._rekey()
            rebased = self._rebase()
            self._db.commit()
        # Before anything reads them. A session left open by an orchestrator
        # that stopped mid-afternoon would otherwise run to the present forever
        # and report a duty cycle of 100%, which is the one number this table
        # exists to get right.
        sealed = self.seal_open_sessions(time.time())
        log.info(
            "store opened", path=self.path, columns_added=added,
            tables_rekeyed=rekeyed, sessions_sealed=sealed, files_rebased=rebased,
        )

    # Every column that names a file beside the database.
    FILE_COLUMNS = (
        ("adapters", "path"), ("resume", "path"),
        ("sync", "weights_path"), ("sync", "momentum_path"),
    )

    def _rebase(self) -> int:
        """Point rows at this database's own files, where theirs are not there.

        A row names its file by the whole path it was written to, and that path
        is another machine's when this database is a copy a standby kept (D37),
        or another folder's when the home was moved. A file of the same name
        under this database's `shards/<job>/` is that file.

        Every row ends up naming a file under `shards/`, there or not: the
        routes serve a row's file as it stands, and a copy a standby was given
        by a coordinator that is not to be trusted could name any file on this
        machine (trust review, 2026-11-08). One whose file is not there fails
        where it is read and says so; one that cannot be placed there is
        cleared.
        """
        if self.path == ":memory:":
            return 0
        here = (Path(self.path).resolve().parent / "shards").resolve()
        moved = 0
        for table, column in self.FILE_COLUMNS:
            rows = self._db.execute(
                f"SELECT rowid, job_id, {column} AS path FROM {table} WHERE {column} != ''"
            ).fetchall()
            for row in rows:
                if Path(row["path"]).resolve().is_relative_to(here):
                    continue
                mine = (here / row["job_id"] / Path(row["path"]).name).resolve()
                placed = mine.is_relative_to(here) and len(mine.relative_to(here).parts) == 2
                self._db.execute(
                    f"UPDATE {table} SET {column} = ? WHERE rowid = ?",
                    (str(mine) if placed else "", row["rowid"]),
                )
                moved += 1
        return moved

    # Columns added after a database may already exist in the wild. `CREATE
    # TABLE IF NOT EXISTS` does nothing to a table that is already there, so a
    # new column in SCHEMA reaches a fresh database and never an existing one,
    # and the restore then fails on a KeyError for a column that is right there
    # in the schema text. Adding `steps` and `microbatches` did exactly that to
    # a database one day old.
    ADDED_COLUMNS = (
        ("jobs", "steps", "INTEGER NOT NULL DEFAULT 24"),
        ("jobs", "microbatches", "INTEGER NOT NULL DEFAULT 1"),
        ("jobs", "batch", "INTEGER NOT NULL DEFAULT 2"),
        ("jobs", "gradient_checkpointing", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "dataset_privacy", "TEXT NOT NULL DEFAULT 'public'"),
        ("jobs", "tier1_only", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "dataset", "TEXT NOT NULL DEFAULT ''"),
        ("jobs", "generate", "TEXT NOT NULL DEFAULT ''"),
        ("jobs", "eval_every", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "eval_batches", "INTEGER NOT NULL DEFAULT 4"),
        ("jobs", "recompute", "TEXT NOT NULL DEFAULT 'none'"),
        ("jobs", "loss_chunk", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "boundary_codec", "TEXT NOT NULL DEFAULT 'none'"),
        ("jobs", "inner_moments", "TEXT NOT NULL DEFAULT 'keep'"),
        ("jobs", "sync_codec", "TEXT NOT NULL DEFAULT 'none'"),
        ("jobs", "sync_path", "TEXT NOT NULL DEFAULT 'hub'"),
        ("jobs", "adapt_rates", "INTEGER NOT NULL DEFAULT 1"),
        ("jobs", "model_config", "TEXT NOT NULL DEFAULT ''"),
        ("jobs", "mode", "TEXT NOT NULL DEFAULT 'lora'"),
        ("jobs", "init", "TEXT NOT NULL DEFAULT 'pretrained'"),
        ("jobs", "optimizer", "TEXT NOT NULL DEFAULT 'adamw'"),
        ("jobs", "sync_every", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "checkpoint_every", "INTEGER NOT NULL DEFAULT 20"),
        ("jobs", "lr_schedule", "TEXT NOT NULL DEFAULT 'wsd'"),
        ("jobs", "decay_steps", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "outer_momentum", "REAL NOT NULL DEFAULT 0.0"),
        ("jobs", "warmup_steps", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "lr", "REAL NOT NULL DEFAULT 0.001"),
        ("jobs", "weight_decay", "REAL NOT NULL DEFAULT 0.0"),
        ("jobs", "lora_rank", "INTEGER NOT NULL DEFAULT 8"),
        ("jobs", "lora_alpha", "INTEGER NOT NULL DEFAULT 16"),
        ("jobs", "lora_dropout", "REAL NOT NULL DEFAULT 0.0"),
        ("jobs", "group_resume", "TEXT NOT NULL DEFAULT '{}'"),
        ("jobs", "group_restarts", "TEXT NOT NULL DEFAULT '{}'"),
        ("jobs", "group_skip", "TEXT NOT NULL DEFAULT '{}'"),
        ("jobs", "group_rollbacks", "TEXT NOT NULL DEFAULT '{}'"),
        ("jobs", "group_spiked_at", "TEXT NOT NULL DEFAULT '{}'"),
        ("jobs", "corpus_windows", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "corpus_seed", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "corpus_name", "TEXT NOT NULL DEFAULT ''"),
        ("jobs", "restarts", "INTEGER NOT NULL DEFAULT 0"),
        ("jobs", "resume_step", "INTEGER NOT NULL DEFAULT -1"),
        ("jobs", "asleep_since", "REAL NOT NULL DEFAULT 0"),
        ("jobs", "ledger", "TEXT NOT NULL DEFAULT ''"),
        ("jobs", "group_missed_syncs", "TEXT NOT NULL DEFAULT '{}'"),
        ("jobs", "max_missed_syncs", "INTEGER NOT NULL DEFAULT 2"),
        ("jobs", "excused_groups", "TEXT NOT NULL DEFAULT '[]'"),
        ("jobs", "group_rates", "TEXT NOT NULL DEFAULT '{}'"),
        ("jobs", "problem", "TEXT NOT NULL DEFAULT '{}'"),
        ("jobs", "reason_at", "REAL NOT NULL DEFAULT 0"),
        ("devices", "refused_at", "REAL NOT NULL DEFAULT 0"),
        ("devices", "refused_why", "TEXT NOT NULL DEFAULT ''"),
        ("stages", "links", "TEXT NOT NULL DEFAULT '{}'"),
        ("stages", "updates_extra", "INTEGER NOT NULL DEFAULT 0"),
        ("stages", "sync_wait_s", "REAL NOT NULL DEFAULT 0"),
        ("stages", "account", "TEXT NOT NULL DEFAULT '{}'"),
        ("stages", "first_step", "INTEGER NOT NULL DEFAULT -1"),
        ("losses", "kind", "TEXT NOT NULL DEFAULT 'train'"),
        ("adapters", "kind", "TEXT NOT NULL DEFAULT 'adapter'"),
        ("adapters", "path", "TEXT NOT NULL DEFAULT ''"),
        ("sync", "weights_path", "TEXT NOT NULL DEFAULT ''"),
        ("sync", "momentum_path", "TEXT NOT NULL DEFAULT ''"),
        ("resume", "kind", "TEXT NOT NULL DEFAULT 'adapter'"),
        ("resume", "path", "TEXT NOT NULL DEFAULT ''"),
        # D24: both were keyed by `node_id`, which is a label somebody typed.
        # Nullable rather than defaulted to anything, because "this row predates
        # device identity" and "this row belongs to no device" are the same fact
        # and an empty string would make them look like a device called "".
        ("sessions", "device_id", "TEXT"),
        ("credits", "device_id", "TEXT"),
        ("jobs", "eval_loss", "REAL DEFAULT NULL"),
        ("jobs", "eval_perplexity", "REAL DEFAULT NULL"),
        ("jobs", "eval_accuracy", "REAL DEFAULT NULL"),
        ("jobs", "eval_benchmarks", "TEXT NOT NULL DEFAULT '{}'"),
        ("jobs", "eval_unavailable", "TEXT DEFAULT NULL"),
        ("jobs", "evaluator", "TEXT DEFAULT NULL"),
        ("jobs", "evaluator_assigned_at", "REAL DEFAULT 0.0"),
        ("jobs", "eval_deadline", "REAL DEFAULT 0.0"),
        ("jobs", "eval_candidates", "TEXT NOT NULL DEFAULT '[]'"),
        ("stages", "fault", "TEXT NOT NULL DEFAULT ''"),
    )

    def _migrate(self) -> list[str]:
        """Add columns an older database predates. Idempotent, and never drops.

        Returns what it added, which is the only evidence a migration ran: the
        result is a table that looks exactly like a fresh one.
        """
        added: list[str] = []
        for table, column, decl in self.ADDED_COLUMNS:
            have = {r["name"] for r in self._db.execute(f"PRAGMA table_info({table})")}
            if not have:
                continue    # the table itself is new, so SCHEMA already built it
            if column not in have:
                self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
                added.append(f"{table}.{column}")
        return added

    def _rekey(self) -> list[str]:
        """Rebuild a table whose primary key is older than SCHEMA's. Never drops a row.

        `_migrate` can add a column and cannot change a key, so a column that
        also joined a key - `kind` on `adapters`, `losses` and `resume` - left
        every database older than it keyed the old way. There every upload of a
        machine replaced its last whatever the kind: a job's weights were lost
        to its optimiser state and reported never uploaded, a checkpoint never
        found the one it rotated out and left it on disk (1.5 GB a sync on
        node-c, 2026-09-29), and a frozen resume point was its own moments.

        The new key is the old one widened, so no two rows it keeps collide.
        """
        want = sqlite3.connect(":memory:")
        want.executescript(SCHEMA)

        def key(db: sqlite3.Connection, table: str) -> list[str]:
            cols = sorted(
                (r[5], r[1]) for r in db.execute(f"PRAGMA table_info({table})") if r[5]
            )
            return [c for _, c in cols]

        rebuilt: list[str] = []
        for table, sql in want.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table'"
        ).fetchall():
            have = [r[1] for r in self._db.execute(f"PRAGMA table_info({table})")]
            if not have or key(self._db, table) == key(want, table):
                continue
            cols = ", ".join(
                c for c in (r[1] for r in want.execute(f"PRAGMA table_info({table})"))
                if c in have
            )
            self._db.execute(f"ALTER TABLE {table} RENAME TO {table}_rekey")
            self._db.execute(sql)
            self._db.execute(
                f"INSERT INTO {table} ({cols}) SELECT {cols} FROM {table}_rekey"
            )
            self._db.execute(f"DROP TABLE {table}_rekey")
            rebuilt.append(table)
        want.close()
        if rebuilt:
            # The indexes went with the old tables.
            self._db.executescript(SCHEMA)
        return rebuilt

    def ping(self) -> None:
        """Prove the file is still readable. Raises `sqlite3.Error` if it is not.

        `/health` needs to tell a working orchestrator from one whose database
        has gone away underneath it - an unmounted volume, a deleted file, a
        disk that filled. Holding the handle open is not evidence of any of
        those, so this actually asks.
        """
        with self._lock:
            self._db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ───────────────────────── the replica (D37) ─────────────────────────

    def replica_state(self) -> tuple[int, int]:
        """`(term, seq)`: whose turn at coordinating this is, and which copy was last made."""
        with self._lock:
            return self._replica_state()

    def _replica_state(self) -> tuple[int, int]:
        rows = dict(self._db.execute("SELECT key, value FROM pool_state").fetchall())
        return int(rows.get("term", 1)), int(rows.get("seq", 0))

    def raise_term(self, term: int) -> None:
        """A machine that took the pool over coordinates at a later term than
        the copy it started on. Never lowered: a term is how an old
        coordinator that returns knows it is the old one."""
        with self._lock:
            if term > self._replica_state()[0]:
                self._db.execute(
                    "INSERT INTO pool_state (key, value) VALUES ('term', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (term,),
                )
                self._db.commit()

    def changed(self) -> bool:
        """Whether anything was written since the last copy was made."""
        with self._lock:
            return self._db.total_changes != getattr(self, "_copied_at", -1)

    def save_link(
        self, src: str, dst: str, mb_s: float, *, addr: str, kind: str,
        port: int | None, at: float,
    ) -> None:
        """The link the registry now holds for `src` to `dst`, one row a pair."""
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO links (src, dst, mb_s, addr, kind, port, at) "
                "VALUES (?,?,?,?,?,?,?)",
                (src, dst, mb_s, addr, kind, port, at),
            )
            self._db.commit()

    def save_speed(
        self, node_id: str, model: str, dtype: str, mode: str, rate: float, at: float,
    ) -> None:
        """A machine's latest measured seconds per layer and token (D100)."""
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO speeds (node_id, model, dtype, mode, "
                "s_per_layer_token, at) VALUES (?,?,?,?,?,?)",
                (node_id, model, dtype, mode, rate, at),
            )
            self._db.commit()

    def speeds(self) -> dict[tuple[str, str, str, str], float]:
        """Every measured speed, by (node, model, dtype, mode)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT node_id, model, dtype, mode, s_per_layer_token FROM speeds"
            ).fetchall()
        return {(r["node_id"], r["model"], r["dtype"], r["mode"]): float(r["s_per_layer_token"])
                for r in rows}

    def links(self, since: float) -> list[dict[str, Any]]:
        """Links measured at or after `since`, wall time."""
        with self._lock:
            rows = self._db.execute(
                "SELECT src, dst, mb_s, addr, kind, port, at FROM links WHERE at >= ?",
                (since,),
            ).fetchall()
        return [dict(r) for r in rows]

    def roster(self) -> list[dict[str, Any]]:
        """The machines that were in the pool when this copy was made."""
        with self._lock:
            rows = self._db.execute("SELECT entry FROM roster ORDER BY device_id").fetchall()
        return [json.loads(r["entry"]) for r in rows]

    def snapshot(
        self, dest: Path, roster: list[dict[str, Any]] | None = None,
    ) -> tuple[int, int, str]:
        """A consistent copy of this database at `dest`, numbered. Returns
        `(term, seq, sha256)`.

        SQLite's backup API, as `scripts/ops/backup_db.py` uses: the file is in
        WAL mode, and a plain copy can miss what is still in the log. The copy
        is what another machine would start a coordinator on if this one were
        gone, so it is checked before it is handed to anybody.

        Join codes are left out. One is good for minutes and buys a place in
        the pool; a machine holding a copy has no use for it and could have one.
        """
        from hashlib import sha256

        dest.parent.mkdir(parents=True, exist_ok=True)
        staging = dest.with_suffix(".part")
        staging.unlink(missing_ok=True)
        with self._lock:
            term, seq = self._replica_state()
            seq += 1
            self._db.executemany(
                "INSERT INTO pool_state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [("term", term), ("seq", seq)],
            )
            if roster is not None:
                # Who is here now, written with the copy: an election counts a
                # majority of these, and it has to be the same list everywhere.
                self._db.execute("DELETE FROM roster")
                self._db.executemany(
                    "INSERT INTO roster (device_id, entry) VALUES (?, ?)",
                    [(e["id"], json.dumps(e, sort_keys=True)) for e in roster],
                )
            self._db.commit()
            out = sqlite3.connect(staging)
            try:
                self._db.backup(out)
            except BaseException:
                out.close()
                raise
            self._copied_at = self._db.total_changes
        # The rest is on the copy alone, so every write here goes on meanwhile.
        try:
            out.execute("DELETE FROM pairings")
            out.commit()
            # The pages those rows were on, too.
            out.execute("VACUUM")
            verdict = out.execute("PRAGMA quick_check").fetchone()[0]
        finally:
            out.close()
        if verdict != "ok":
            staging.unlink(missing_ok=True)
            raise RuntimeError(f"a copy of {self.path} failed quick_check: {verdict}")
        digest = sha256(staging.read_bytes()).hexdigest()
        staging.replace(dest)
        return term, seq, digest

    # ───────────────────────── jobs ─────────────────────────

    def save_job(self, job: Any) -> None:
        """Insert or update one job. Called on every state change.

        Whole-row upsert rather than a diff: a job is a few kilobytes and the
        alternative is a set of narrow updates that can disagree with each other
        after a crash between two of them.
        """
        now = time.time()
        with self._lock:
            self._db.execute(
                """
                INSERT INTO jobs (job_id, model_name, dtype, seq_len, submitter_id,
                                  pinned_first_k, steps, microbatches, batch,
                                  gradient_checkpointing, dataset_privacy, tier1_only,
                                  dataset, generate, eval_every, eval_batches,
                                  recompute, loss_chunk, boundary_codec, inner_moments, sync_codec,
                                  sync_path, adapt_rates, model_config,
                                  mode, init, optimizer, sync_every, checkpoint_every,
                                  lr_schedule, decay_steps, outer_momentum,
                                  warmup_steps, lr, weight_decay, lora_rank, lora_alpha, lora_dropout,
                                  group_resume, group_restarts,
                                  group_skip, group_rollbacks, group_spiked_at,
                                  corpus_windows, corpus_seed, corpus_name,
                                  restarts, resume_step, asleep_since, ledger,
                                  group_missed_syncs, max_missed_syncs, excused_groups,
                                  group_rates,
                                  eval_loss, eval_perplexity, eval_accuracy, eval_benchmarks,
                                  eval_unavailable,
                                  evaluator, evaluator_assigned_at, eval_deadline, eval_candidates,
                                  state, reason, reason_at, problem, warnings, profile, plan,
                                  created_at, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(job_id) DO UPDATE SET
                    state=excluded.state, reason=excluded.reason, reason_at=excluded.reason_at,
                    problem=excluded.problem,
                    warnings=excluded.warnings, plan=excluded.plan,
                    -- The planner's, set after the row is first written.
                    sync_every=excluded.sync_every,
                    checkpoint_every=excluded.checkpoint_every,
                    group_resume=excluded.group_resume,
                    group_restarts=excluded.group_restarts,
                    group_skip=excluded.group_skip,
                    group_rollbacks=excluded.group_rollbacks,
                    group_spiked_at=excluded.group_spiked_at,
                    corpus_windows=excluded.corpus_windows,
                    corpus_seed=excluded.corpus_seed,
                    corpus_name=excluded.corpus_name,
                    restarts=excluded.restarts,
                    resume_step=excluded.resume_step,
                    asleep_since=excluded.asleep_since,
                    ledger=excluded.ledger,
                    group_missed_syncs=excluded.group_missed_syncs,
                    max_missed_syncs=excluded.max_missed_syncs,
                    excused_groups=excluded.excused_groups,
                    group_rates=excluded.group_rates,
                    eval_loss=excluded.eval_loss,
                    eval_perplexity=excluded.eval_perplexity,
                    eval_accuracy=excluded.eval_accuracy,
                    eval_benchmarks=excluded.eval_benchmarks,
                    eval_unavailable=excluded.eval_unavailable,
                    evaluator=excluded.evaluator,
                    evaluator_assigned_at=excluded.evaluator_assigned_at,
                    eval_deadline=excluded.eval_deadline,
                    eval_candidates=excluded.eval_candidates,
                    updated_at=excluded.updated_at
                """,
                (
                    job.job_id, job.model_name, job.dtype, job.seq_len,
                    job.submitter_id, job.pinned_first_k, job.steps, job.microbatches,
                    job.batch, int(job.gradient_checkpointing),
                    job.dataset_privacy, int(job.tier1_only), job.dataset,
                    getattr(job, "generate", ""),
                    job.eval_every, job.eval_batches,
                    job.recompute, job.loss_chunk, getattr(job, "boundary_codec", "none"),
                    getattr(job, "inner_moments", "keep"),
                    getattr(job, "sync_codec", "none"),
                    getattr(job, "sync_path", "hub"),
                    int(getattr(job, "adapt_rates", True)),
                    getattr(job, "model_config", ""),
                    job.mode, job.init, job.optimizer, job.sync_every,
                    int(getattr(job, "checkpoint_every", 20)),
                    job.lr_schedule, job.decay_steps, job.outer_momentum,
                    job.warmup_steps, job.lr, job.weight_decay, job.lora_rank, job.lora_alpha,
                    job.lora_dropout,
                    json.dumps({str(k): v for k, v in job.group_resume.items()}),
                    json.dumps({str(k): v for k, v in job.group_restarts.items()}),
                    json.dumps({str(k): v for k, v in job.group_skip.items()}),
                    json.dumps({str(k): v for k, v in job.group_rollbacks.items()}),
                    json.dumps({str(k): v for k, v in job.group_spiked_at.items()}),
                    job.corpus_windows, job.corpus_seed, getattr(job, "corpus_name", ""),
                    job.restarts, job.resume_step, float(getattr(job, "asleep_since", 0.0)), job.ledger,
                    json.dumps({str(k): v for k, v in getattr(job, "group_missed_syncs", {}).items()}),
                    int(getattr(job, "max_missed_syncs", 2)),
                    json.dumps(sorted(getattr(job, "excused_groups", set()))),
                    json.dumps({str(k): v for k, v in getattr(job, "group_rates", {}).items()}),
                    job.eval_loss,
                    job.eval_perplexity,
                    job.eval_accuracy,
                    json.dumps(job.eval_benchmarks),
                    getattr(job, "eval_unavailable", None),
                    getattr(job, "evaluator", None),
                    float(getattr(job, "evaluator_assigned_at", 0.0)),
                    float(getattr(job, "eval_deadline", 0.0)),
                    json.dumps(getattr(job, "eval_candidates", [])),
                    str(job.state),
                    job.reason, float(getattr(job, "reason_at", 0.0)),
                    json.dumps(getattr(job, "problem", {})),
                    json.dumps(list(job.warnings)),
                    # Created when it was submitted, which the job says (F10).
                    profile_to_json(job.profile), plan_to_json(job.plan),
                    getattr(job, "submitted_at", 0.0) or now, now,
                ),
            )
            self._db.commit()

    def save_progress(self, job: Any, nodes: tuple[str, ...] | None = None) -> None:
        """Persist one job's stage rows, and what is new of its curves and answers.

        `nodes` are the stages that changed, every stage without it. Writing
        everything was what every progress POST did, keepalives included: at
        300 steps a keepalive was more than 300 rows and a commit (D13). The
        first save after a start writes everything once, which is the same.
        """
        with self._lock:
            stages = [s for s in job.progress.stages.values()
                      if nodes is None or s.node_id in nodes]
            for s in stages:
                self._db.execute(
                    """
                    INSERT INTO stages (job_id, node_id, group_id, stage_index, state,
                                        step, steps, ms, vram_mb, peak_vram_mb, wall_s,
                                        bytes_sent, bytes_received, error,
                                        microbatches, tokens_per_step,
                                        adapter_tensors, adapter_bytes, adapter_error,
                                        links, updates_extra, sync_wait_s, first_step,
                                        account, fault)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(job_id, node_id) DO UPDATE SET
                        state=excluded.state, step=excluded.step, steps=excluded.steps,
                        ms=excluded.ms, vram_mb=excluded.vram_mb,
                        peak_vram_mb=excluded.peak_vram_mb, wall_s=excluded.wall_s,
                        bytes_sent=excluded.bytes_sent,
                        bytes_received=excluded.bytes_received, error=excluded.error,
                        microbatches=excluded.microbatches,
                        tokens_per_step=excluded.tokens_per_step,
                        adapter_tensors=excluded.adapter_tensors,
                        adapter_bytes=excluded.adapter_bytes,
                        adapter_error=excluded.adapter_error,
                        links=excluded.links,
                        updates_extra=excluded.updates_extra,
                        sync_wait_s=excluded.sync_wait_s,
                        first_step=excluded.first_step,
                        account=excluded.account,
                        fault=excluded.fault
                    """,
                    (
                        job.job_id, s.node_id, s.group_id, s.stage_index, s.state,
                        s.step, s.steps, s.ms, s.vram_mb, s.peak_vram_mb, s.wall_s,
                        s.bytes_sent, s.bytes_received, s.error,
                        s.microbatches, s.tokens_per_step,
                        s.adapter_tensors, s.adapter_bytes, s.adapter_error,
                        json.dumps(s.links), s.updates_extra, s.sync_wait_s,
                        getattr(s, "first_step", -1),
                        json.dumps(s.account),
                        getattr(s, "fault", ""),
                    ),
                )
            kept = self._outputs.setdefault(job.job_id, set())
            fresh = [o for o in getattr(job.progress, "outputs", [])
                     if int(o["index"]) not in kept]
            self._db.executemany(
                "INSERT OR IGNORE INTO outputs (job_id, idx, body) VALUES (?,?,?)",
                [(job.job_id, int(o["index"]), json.dumps(o)) for o in fresh],
            )
            kept.update(int(o["index"]) for o in fresh)
            curves = [("train", job.progress.losses), ("eval", job.progress.eval_losses)]
            for kind, series_by_group in curves:
                for gid, series in series_by_group.items():
                    key = (job.job_id, kind, gid)
                    # A curve only grows at its end, or thins, or is rewound
                    # (T18), when what it trains again is deleted first.
                    last, stride = self._curves.get(key, (-1, 0))
                    cut = getattr(series, "cut_from", None)
                    if cut is not None:
                        self._db.execute(
                            "DELETE FROM losses WHERE job_id = ? AND group_id = ? "
                            "AND kind = ? AND step >= ?",
                            (job.job_id, gid, kind, cut),
                        )
                        last = min(last, cut - 1)
                        series.cut_from = None
                    self._db.executemany(
                        "INSERT OR REPLACE INTO losses "
                        "(job_id, group_id, step, loss, kind) VALUES (?,?,?,?,?)",
                        [(job.job_id, gid, step, loss, kind)
                         for step, loss in series.points if step > last],
                    )
                    # Drop what the live series has since thinned away. Without
                    # this the table grows past the curve and becomes the one
                    # place that disagrees with the chart everyone is reading: a
                    # 4000-step run stored 1250 rows for a curve of 500.
                    if series.stride > 1 and series.stride != stride:
                        self._db.execute(
                            "DELETE FROM losses WHERE job_id = ? AND group_id = ? "
                            "AND kind = ? AND step % ? != 0",
                            (job.job_id, gid, kind, series.stride),
                        )
                    if series.points:
                        self._curves[key] = (max(last, series.points[-1][0]), series.stride)
            self._db.commit()

    def load_jobs(self) -> list[dict[str, Any]]:
        """Every stored job with its stages and curve, oldest first."""
        with self._lock:
            jobs = self._db.execute("SELECT * FROM jobs ORDER BY created_at").fetchall()
            stages = self._db.execute("SELECT * FROM stages").fetchall()
            losses = self._db.execute(
                "SELECT * FROM losses ORDER BY step"
            ).fetchall()
            outputs = self._db.execute("SELECT * FROM outputs ORDER BY idx").fetchall()

        by_job_stages: dict[str, list[sqlite3.Row]] = {}
        for r in stages:
            by_job_stages.setdefault(r["job_id"], []).append(r)
        by_job_losses: dict[str, dict[int, list[tuple[int, float]]]] = {}
        by_job_evals: dict[str, dict[int, list[tuple[int, float]]]] = {}
        for r in losses:
            target = by_job_evals if r["kind"] == "eval" else by_job_losses
            target.setdefault(r["job_id"], {}).setdefault(
                r["group_id"], []
            ).append((r["step"], r["loss"]))

        by_job_outputs: dict[str, list[dict[str, Any]]] = {}
        for r in outputs:
            by_job_outputs.setdefault(r["job_id"], []).append(json.loads(r["body"]))

        return [
            {
                "row": dict(j),
                "outputs": by_job_outputs.get(j["job_id"], []),
                "profile": profile_from_json(j["profile"]),
                "plan": plan_from_json(j["plan"]),
                "warnings": tuple(json.loads(j["warnings"])),
                "stages": [dict(s) for s in by_job_stages.get(j["job_id"], [])],
                "losses": by_job_losses.get(j["job_id"], {}),
                "eval_losses": by_job_evals.get(j["job_id"], {}),
            }
            for j in jobs
        ]

    # ───────────────────────── credits ─────────────────────────

    # ───────────────────────── sessions ─────────────────────────

    def open_session(
        self, node_id: str, at: float, *, tier: int = 2, gpu_name: str = "",
    ) -> str:
        """A machine attached. Returns the session id.

        An already-open session for this node is closed as `rejoined` first. A
        worker re-registers after every job and after any orchestrator restart
        it notices, so without that a laptop would accumulate an open session
        per job and the attendance figure would count one afternoon several
        times over.
        """
        session_id = uuid.uuid4().hex[:16]
        with self._lock:
            self._db.execute(
                "UPDATE sessions SET ended_at = ?, end_reason = 'rejoined' "
                "WHERE node_id = ? AND ended_at IS NULL",
                (at, node_id),
            )
            self._db.execute(
                "INSERT INTO sessions (session_id, node_id, tier, gpu_name, started_at) "
                "VALUES (?,?,?,?,?)",
                (session_id, node_id, tier, gpu_name, at),
            )
            self._db.commit()
        return session_id

    def close_session(self, node_id: str, at: float, reason: str) -> int:
        """This machine is gone. Returns how many sessions that closed.

        Zero is ordinary and not an error: a node the detector condemns twice,
        or one evicted after it already said goodbye, has nothing left to close.
        """
        with self._lock:
            cur = self._db.execute(
                "UPDATE sessions SET ended_at = ?, end_reason = ? "
                "WHERE node_id = ? AND ended_at IS NULL",
                (at, reason, node_id),
            )
            self._db.commit()
            return cur.rowcount

    def seal_open_sessions(self, at: float) -> int:
        """Close everything left open, at start-up. Returns how many.

        An orchestrator that stops mid-afternoon leaves a session per attached
        machine with no end. Left alone they would run to the present forever
        and report a duty cycle of 100%, which is the one number this table
        exists to get right. Closed at start-up rather than at the crash,
        because the crash is not a moment anything gets to write in.

        The end time is now, not the last heartbeat: the machines may well have
        gone on training through the restart, which `JobQueue._restore` says in
        as many words, so ending the session at the restart understates
        attendance rather than inventing it.
        """
        with self._lock:
            cur = self._db.execute(
                "UPDATE sessions SET ended_at = ?, end_reason = 'restart' "
                "WHERE ended_at IS NULL",
                (at,),
            )
            self._db.commit()
            return cur.rowcount

    def sessions(self, node_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        """Newest first. One node's, or the pool's."""
        sql = "SELECT * FROM sessions"
        args: tuple[Any, ...] = ()
        if node_id:
            sql += " WHERE node_id = ?"
            args = (node_id,)
        sql += " ORDER BY started_at DESC LIMIT ?"
        with self._lock:
            rows = self._db.execute(sql, (*args, limit)).fetchall()
        return [dict(r) for r in rows]

    def first_session_at(self) -> float | None:
        """When a machine first attached to this pool, if one ever has."""
        with self._lock:
            row = self._db.execute("SELECT MIN(started_at) AS first FROM sessions").fetchone()
        return None if row["first"] is None else float(row["first"])

    def attached_seconds(self, since: float, until: float) -> dict[str, float]:
        """How long each machine was attached inside a window.

        Clamped to the window at both ends, so a session that started last week
        contributes only the part of it that falls inside. An open session
        counts to `until`, which is the present: a machine that is attached now
        is attached now.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT node_id, started_at, ended_at FROM sessions "
                "WHERE started_at < ? AND (ended_at IS NULL OR ended_at > ?)",
                (until, since),
            ).fetchall()
        out: dict[str, float] = {}
        for row in rows:
            start = max(float(row["started_at"]), since)
            end = min(
                until if row["ended_at"] is None else float(row["ended_at"]), until
            )
            if end > start:
                out[row["node_id"]] = out.get(row["node_id"], 0.0) + (end - start)
        return out

    # ───────────────────────── devices (D24) ─────────────────────────

    def upsert_device(
        self, device_id: str, public_key: bytes, *, fingerprint: str = "",
        node_id: str = "", tier: int = 2, gpu_name: str = "",
        vram_total_mb: int = 0, at: float,
    ) -> bool:
        """Record a device, or update what has changed about it. New if it is new.

        **The public key is written once and never updated.** `device_id` is
        derived from it, so a row whose key changed would be a row that is no
        longer named by its own id - and an UPDATE that touched it would let a
        second caller replace the key that authorises the first. Everything else
        here is a fact about the machine and may change freely: a laptop that
        gets a new GPU is the same laptop.
        """
        with self._lock:
            row = self._db.execute(
                "SELECT device_id FROM devices WHERE device_id = ?", (device_id,)
            ).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO devices (device_id, public_key, fingerprint, "
                    "node_id, display_name, tier, gpu_name, vram_total_mb, "
                    "first_seen, last_seen) VALUES (?,?,?,?,'',?,?,?,?,?)",
                    (device_id, public_key, fingerprint, node_id, tier, gpu_name,
                     vram_total_mb, at, at),
                )
                self._db.commit()
                return True
            self._db.execute(
                "UPDATE devices SET fingerprint = ?, node_id = ?, tier = ?, "
                "gpu_name = ?, vram_total_mb = ?, last_seen = ? WHERE device_id = ?",
                (fingerprint, node_id, tier, gpu_name, vram_total_mb, at, device_id),
            )
            self._db.commit()
            return False

    def device(self, device_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM devices WHERE device_id = ?", (device_id,)
            ).fetchone()
        return dict(row) if row else None

    def device_by_node(self, node_id: str) -> dict[str, Any] | None:
        """The device that holds this name, most recently seen if history left
        more than one."""
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM devices WHERE node_id = ? ORDER BY last_seen DESC LIMIT 1",
                (node_id,),
            ).fetchone()
        return dict(row) if row else None

    def set_device_tier(self, device_id: str, tier: int) -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE devices SET tier = ? WHERE device_id = ?", (tier, device_id)
            )
            self._db.commit()
            return cur.rowcount > 0

    def refuse_device(self, device_id: str, at: float, why: str = "") -> bool:
        """Refuse this key for good, or with `at` of 0 let it back.

        On the device and not on a session or a token: those are what a
        refused machine gets a new one of.
        """
        with self._lock:
            cur = self._db.execute(
                "UPDATE devices SET refused_at = ?, refused_why = ? WHERE device_id = ?",
                (at, why, device_id),
            )
            self._db.commit()
            return cur.rowcount > 0

    def devices(self, limit: int = 500) -> list[dict[str, Any]]:
        """Most recently seen first, which is the order a fleet is read in."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM devices ORDER BY last_seen DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def rename_device(self, device_id: str, display_name: str) -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE devices SET display_name = ? WHERE device_id = ?",
                (display_name, device_id),
            )
            self._db.commit()
            return cur.rowcount > 0

    def bind_session(self, session_id: str, device_id: str) -> None:
        """Attach a session to the device that opened it."""
        with self._lock:
            self._db.execute(
                "UPDATE sessions SET device_id = ? WHERE session_id = ?",
                (device_id, session_id),
            )
            self._db.commit()

    def sessions_for_device(self, device_id: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM sessions WHERE device_id = ? "
                "ORDER BY started_at DESC LIMIT ?", (device_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def session_totals(self, device_id: str, now: float) -> tuple[int, float]:
        """Every session this device has had, counted and summed by the database.

        Not from `sessions_for_device`, which is the latest 200 for a history to
        draw: summed over that, a machine's "all time" shrank as its old sessions
        fell out of the window (node-a, 154 hours to 129 in half an hour on the
        pilot, 2026-11-03). An open session counts up to `now`.

        A session closed as `rejoined` is not counted as one: the machine never
        left, it registered again (after every job, and after every trainer
        restart), and the next session carries on from the same second. node-a
        read "200 sessions" for one week of attendance.
        """
        with self._lock:
            row = self._db.execute(
                "SELECT COALESCE(SUM(CASE WHEN end_reason = 'rejoined' THEN 0 ELSE 1 END), 0), "
                "COALESCE(SUM(COALESCE(ended_at, ?) - started_at), 0) "
                "FROM sessions WHERE device_id = ?", (now, device_id),
            ).fetchone()
        return int(row[0]), float(row[1])

    def open_session_for(self, device_id: str) -> dict[str, Any] | None:
        """This device's live session, if it is attached right now."""
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM sessions WHERE device_id = ? AND ended_at IS NULL "
                "ORDER BY started_at DESC LIMIT 1", (device_id,),
            ).fetchone()
        return dict(row) if row else None

    def jobs_for_device(self, device_id: str) -> list[str]:
        """Every run this device has worked on, however that went.

        **Not derived from credit entries.** A run this machine joined and was
        not paid for - it was excused, or the job was cancelled before anything
        settled - is still a run it joined, and counting the ledger instead
        would report a smaller number under a label that promises a larger one.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT sj.job_id FROM session_jobs sj "
                "JOIN sessions s USING (session_id) WHERE s.device_id = ?",
                (device_id,),
            ).fetchall()
        return [str(r["job_id"]) for r in rows]

    def credits_for_device(self, device_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM credits WHERE device_id = ? ORDER BY at DESC",
                (device_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ───────────────────────── a session's jobs ─────────────────────────

    def join_session_job(
        self, session_id: str, job_id: str, group_id: int, at: float
    ) -> None:
        """This session started working on this job. Idempotent per (session, job, group).

        A stage that re-reads its assignment - which it does after every restart
        and every wake - must not open a second row for work it never left.
        """
        with self._lock:
            self._db.execute(
                "INSERT INTO session_jobs (session_id, job_id, group_id, joined_at) "
                "VALUES (?,?,?,?) ON CONFLICT(session_id, job_id, group_id) DO NOTHING",
                (session_id, job_id, group_id, at),
            )
            self._db.commit()

    def open_session_id(self, node_id: str) -> str | None:
        """This node's open session, if it has one."""
        with self._lock:
            row = self._db.execute(
                "SELECT session_id FROM sessions WHERE node_id = ? AND ended_at IS NULL "
                "ORDER BY started_at DESC LIMIT 1", (node_id,),
            ).fetchone()
        return str(row["session_id"]) if row else None

    def add_job_event(
        self, job_id: str, at: float, was: str, kind: str, actor: str, why: str,
    ) -> None:
        """One change of a job's state, as `job_events` keeps it."""
        with self._lock:
            self._db.execute(
                "INSERT INTO job_events (job_id, at, was, kind, actor, why) "
                "VALUES (?, ?, ?, ?, ?, ?)", (job_id, at, was, kind, actor, why),
            )
            self._db.commit()

    def job_events(self, job_id: str) -> list[dict[str, Any]]:
        """A job's changes of state, oldest first, as `GET .../timeline` says them."""
        with self._lock:
            rows = self._db.execute(
                "SELECT at, was, kind, actor, why FROM job_events WHERE job_id = ? "
                "ORDER BY at, rowid", (job_id,),
            ).fetchall()
        return [
            {"at": r["at"], "was": r["was"], "kind": r["kind"], "by": r["actor"], "why": r["why"]}
            for r in rows
        ]

    def add_invite(
        self, invite_id: str, tier: int, code_hint: str, created_at: float, expires_at: float,
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO invites (id, tier, code_hint, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)", (invite_id, tier, code_hint, created_at, expires_at),
            )
            self._db.commit()

    def invite(self, invite_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM invites WHERE id = ?", (invite_id,)).fetchone()
        return dict(row) if row else None

    def invites(self, limit: int = 200) -> list[dict[str, Any]]:
        """The invitations handed out, newest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM invites ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def revoke_invite(self, invite_id: str, at: float) -> bool:
        """Revoke it. False when it already was, or is not one."""
        with self._lock:
            cur = self._db.execute(
                "UPDATE invites SET revoked_at = ? WHERE id = ? AND revoked_at = 0",
                (at, invite_id),
            )
            self._db.commit()
            return cur.rowcount > 0

    def invite_used(self, invite_id: str, at: float) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE invites SET uses = uses + 1, last_used_at = ? WHERE id = ?",
                (at, invite_id),
            )
            self._db.commit()

    def leave_job(self, job_id: str, at: float) -> int:
        """The job is over, so nobody is in it any more. Returns rows closed."""
        with self._lock:
            cur = self._db.execute(
                "UPDATE session_jobs SET left_at = ? WHERE job_id = ? AND left_at IS NULL",
                (at, job_id),
            )
            self._db.commit()
            return cur.rowcount

    def leave_session_job(self, session_id: str, job_id: str, at: float) -> int:
        with self._lock:
            cur = self._db.execute(
                "UPDATE session_jobs SET left_at = ? WHERE session_id = ? "
                "AND job_id = ? AND left_at IS NULL", (at, session_id, job_id),
            )
            self._db.commit()
            return cur.rowcount

    def session_jobs(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM session_jobs WHERE session_id = ? ORDER BY joined_at",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def job_participants(self, job_id: str) -> list[dict[str, Any]]:
        """Which devices are in this job now, and which were.

        Joined to `sessions` rather than kept twice: a participant is a session
        that touched the job, and the session is where attach and detach live.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT sj.job_id, sj.group_id, sj.joined_at, sj.left_at, "
                "       s.session_id, s.device_id, s.node_id, s.ended_at "
                "FROM session_jobs sj JOIN sessions s USING (session_id) "
                "WHERE sj.job_id = ? ORDER BY sj.joined_at", (job_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ───────────────────────── pairing ─────────────────────────

    def put_pairing(self, code: str, device_id: str, at: float) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO pairings (code, device_id, created_at) "
                "VALUES (?,?,?)", (code, device_id, at),
            )
            self._db.commit()

    def claim_pairing(self, code: str, at: float, ttl: float) -> str | None:
        """Redeem a code once. Returns the device it names, or None.

        **The claim and the check are one statement.** Reading the row and then
        marking it claimed would let two browsers that asked at the same moment
        both be told yes, which is the whole of what single-use has to prevent.
        The `WHERE` carries the TTL for the same reason: an expired code must
        not be claimable by a caller that read it a moment before it expired.
        """
        with self._lock:
            cur = self._db.execute(
                "UPDATE pairings SET claimed_at = ? WHERE code = ? "
                "AND claimed_at IS NULL AND ? - created_at <= ?",
                (at, code, at, ttl),
            )
            self._db.commit()
            if cur.rowcount == 0:
                return None
            row = self._db.execute(
                "SELECT device_id FROM pairings WHERE code = ?", (code,)
            ).fetchone()
        return str(row["device_id"]) if row else None

    # ── keys for the served models (Q4) ──

    def put_api_key(
        self, key_id: str, name: str, digest: str, daily_tokens: int, at: float,
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO api_keys (key_id, name, digest, daily_tokens, created_at) "
                "VALUES (?,?,?,?,?)", (key_id, name, digest, daily_tokens, at),
            )
            self._db.commit()

    def revoke_api_key(self, key_id: str, at: float) -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE api_keys SET revoked_at = ? WHERE key_id = ? AND revoked_at IS NULL",
                (at, key_id),
            )
            self._db.commit()
            return cur.rowcount > 0

    def api_keys(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM api_keys ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]

    def add_api_usage(self, key_id: str, day: str, prompt: int, completion: int) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO api_usage (key_id, day, requests, prompt_tokens, completion_tokens) "
                "VALUES (?,?,1,?,?) ON CONFLICT (key_id, day) DO UPDATE SET "
                "requests = requests + 1, prompt_tokens = prompt_tokens + excluded.prompt_tokens, "
                "completion_tokens = completion_tokens + excluded.completion_tokens",
                (key_id, day, prompt, completion),
            )
            self._db.commit()

    def api_usage(self, day: str | None = None) -> list[dict[str, Any]]:
        """Usage by key: one day's, or every day summed."""
        with self._lock:
            if day is None:
                rows = self._db.execute(
                    "SELECT key_id, SUM(requests) AS requests, SUM(prompt_tokens) AS "
                    "prompt_tokens, SUM(completion_tokens) AS completion_tokens "
                    "FROM api_usage GROUP BY key_id").fetchall()
            else:
                rows = self._db.execute(
                    "SELECT key_id, requests, prompt_tokens, completion_tokens "
                    "FROM api_usage WHERE day = ?", (day,)).fetchall()
        return [dict(r) for r in rows]

    def sweep_pairings(self, at: float, ttl: float) -> int:
        """Drop codes nobody claimed. Claimed ones go too: they are spent, and a
        spent code kept around is a row that says a device was paired without
        saying to whom."""
        with self._lock:
            cur = self._db.execute(
                "DELETE FROM pairings WHERE ? - created_at > ?", (at, ttl)
            )
            self._db.commit()
            return cur.rowcount

    def add_credit_entry(self, entry: Any) -> None:
        """Write one credit entry, attributed to a device where one can be.

        **The device is resolved from the session that was open when the work
        happened**, not from whatever holds that `node_id` now. `CreditEntry`
        has no `device_id` and does not need one: credit is earned while
        attached, the session is the record of being attached, and a settlement
        that runs hours after the machine went home would otherwise be attributed
        to whoever is answering to that label by then.

        NULL when no session covers it - a pool where nothing has enrolled a key,
        or an entry for the submitter rather than a worker. That is the honest
        answer and the column is nullable for it.
        """
        self.add_credit_entries([entry])

    def add_credit_entries(self, entries: list[Any]) -> None:
        """Write a settlement's entries in one transaction (`add_credit_entry`).

        One at a time, a crash between them left a node's earned entry without
        the submitter's spent one, and a ledger that never balanced.
        """
        with self._lock:
            for entry in entries:
                self._insert_credit(entry)
            self._db.commit()

    def _insert_credit(self, entry: Any) -> None:
        """One entry, under the lock and uncommitted."""
        row = self._db.execute(
            "SELECT device_id FROM sessions WHERE node_id = ? "
            "AND device_id IS NOT NULL AND started_at <= ? "
            "AND (ended_at IS NULL OR ended_at >= ?) "
            "ORDER BY started_at DESC LIMIT 1",
            (entry.node_id, entry.at, entry.at),
        ).fetchone()
        self._db.execute(
            "INSERT OR REPLACE INTO credits (entry_id, job_id, node_id, kind, "
            "flops, microbatches, credits, verified, at, device_id) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                entry.entry_id, entry.job_id, entry.node_id, entry.kind,
                entry.flops, entry.microbatches, entry.credits,
                int(entry.verified), entry.at,
                row["device_id"] if row else None,
            ),
        )

    def credit_entries(self, job_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM credits"
        args: tuple[Any, ...] = ()
        if job_id is not None:
            sql += " WHERE job_id = ?"
            args = (job_id,)
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY at", args).fetchall()
        return [dict(r) for r in rows]

    def balances(self) -> list[dict[str, Any]]:
        """Net credits per node, and how much of it is verified work."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT node_id,
                       SUM(credits)                                AS balance,
                       SUM(CASE WHEN verified THEN credits ELSE 0 END) AS verified_credits,
                       SUM(flops)                                  AS flops,
                       SUM(microbatches)                           AS microbatches,
                       COUNT(*)                                    AS entries,
                       SUM(CASE WHEN kind = 'rejected' THEN 1 ELSE 0 END) AS refused
                FROM credits GROUP BY node_id ORDER BY balance DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    # ───────────────────────── adapters ─────────────────────────

    def put_adapter(
        self, job_id: str, node_id: str, blob: bytes = b"", *,
        tensors: int, rank: int, alpha: int, targets: str, at: float, step: int = -1,
        kind: str = "adapter", path: str = "", size: int = -1,
    ) -> None:
        """Record one stage's shard. Pass `path` for one already on disk.

        `blob` remains for a caller that genuinely has the bytes - the tests, and
        anything small. The upload endpoints stream to a file and pass `path`,
        so nothing the size of a model ever enters the database.
        """
        n = size if size >= 0 else len(blob)
        log.info(
            "shard stored", job_id=job_id, node_id=node_id, kind=kind,
            bytes=n, tensors=tensors, rank=rank, step=step, on_disk=bool(path),
        )
        with self._lock:
            if kind in HISTORY_KINDS and step >= 0:
                self._rotate(job_id, node_id, kind, step, path)
            self._db.execute(
                "INSERT OR REPLACE INTO adapters (job_id, node_id, blob, path, tensors, "
                "bytes, rank, alpha, targets, step, kind, at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (job_id, node_id, b"" if path else blob, path, tensors, n, rank,
                 alpha, targets, step, kind, at),
            )
            if kind == "optimizer":
                self._retire_moments(job_id, node_id)
            self._db.commit()

    def _rotate(self, job_id: str, node_id: str, kind: str, step: int, path: str) -> None:
        """Keep the checkpoint a new one replaces, as `<kind>-prev`. Under the lock.

        A loss-spike rollback has to rewind to a checkpoint from **before** the
        spike, and checkpoints land on their own schedule, so the newest is
        routinely after it. With one row per stage each checkpoint destroyed the
        last and there was nowhere earlier to go (`test_rollback.py`). Two is
        enough: a spike is detected within one checkpoint interval.

        A shard at or below the current one comes from a stage that was rewound,
        so what it replaces is the future that was abandoned, and a previous one
        at or past it is too.
        """
        prev_kind = kind + PREV
        cur = self._db.execute(
            "SELECT step, path FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
            (job_id, node_id, kind),
        ).fetchone()
        if cur is None:
            return
        prev = self._db.execute(
            "SELECT step, path FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
            (job_id, node_id, prev_kind),
        ).fetchone()
        if int(cur["step"]) < step:
            if prev is not None:
                self._unlink_unless(prev["path"], path, cur["path"])
            self._db.execute(
                "INSERT OR REPLACE INTO adapters (job_id, node_id, blob, path, tensors, "
                "bytes, rank, alpha, targets, step, kind, at) "
                "SELECT job_id, node_id, blob, path, tensors, bytes, rank, alpha, targets, "
                "step, ?, at FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
                (prev_kind, job_id, node_id, kind),
            )
            return
        self._unlink_unless(cur["path"], path, prev["path"] if prev is not None else "")
        if prev is not None and int(prev["step"]) >= step:
            self._unlink_unless(prev["path"], path)
            self._db.execute(
                "DELETE FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
                (job_id, node_id, prev_kind),
            )

    def drop_shards_from(self, job_id: str, node_id: str, step: int) -> None:
        """Forget one machine's shards at or after `step`, of every kind.

        For a rollback: they are the future it abandons. A previous shard left
        without its current one becomes the current.
        """
        kinds = [*HISTORY_KINDS, *(k + PREV for k in HISTORY_KINDS), KEPT_MOMENTS]
        marks = ",".join("?" * len(kinds))
        with self._lock:
            gone = [r["path"] for r in self._db.execute(
                f"SELECT path FROM adapters WHERE job_id = ? AND node_id = ? "  # noqa: S608
                f"AND step >= ? AND kind IN ({marks})", (job_id, node_id, step, *kinds)).fetchall()]
            if not gone:
                return
            self._db.execute(
                f"DELETE FROM adapters WHERE job_id = ? AND node_id = ? "  # noqa: S608
                f"AND step >= ? AND kind IN ({marks})", (job_id, node_id, step, *kinds))
            for kind in HISTORY_KINDS:
                if self._db.execute(
                    "SELECT 1 FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
                    (job_id, node_id, kind)).fetchone() is None:
                    self._db.execute(
                        "UPDATE adapters SET kind = ? WHERE job_id = ? AND node_id = ? AND kind = ?",
                        (kind, job_id, node_id, kind + PREV))
            kept = {r["path"] for r in self._db.execute(
                "SELECT path FROM adapters WHERE job_id = ?", (job_id,)).fetchall()}
            self._db.commit()
        for path in gone:
            self._unlink_unless(path, *kept)

    def discard_unrecorded(self, path: str) -> None:
        """Delete an uploaded file no shard row points at: one refused after it
        landed. A re-upload of a recorded step lands on the recorded file's own
        name, so that one is kept."""
        with self._lock:
            held = self._db.execute(
                "SELECT 1 FROM adapters WHERE path = ? LIMIT 1", (path,)
            ).fetchone()
        if held is None:
            self._unlink_unless(path)

    @staticmethod
    def _unlink_unless(path: str, *keep: str) -> None:
        """Delete a shard file nothing still points at."""
        if path and path not in keep:
            with contextlib.suppress(OSError):
                Path(path).unlink()

    def adapter_history(
        self, job_id: str, kind: str = "adapter"
    ) -> dict[str, list[dict[str, Any]]]:
        """Every checkpoint each stage still has, newest first: `step`, `path`,
        `blob`, `kind` (the row's, so a caller can tell current from previous)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT node_id, step, path, blob, kind FROM adapters "
                "WHERE job_id = ? AND kind IN (?, ?) ORDER BY node_id, step DESC",
                (job_id, kind, kind + PREV),
            ).fetchall()
        out: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            out.setdefault(r["node_id"], []).append(dict(r))
        return out

    @staticmethod
    def read_shard(row: dict[str, Any]) -> bytes:
        """One `adapter_history` row's bytes, from wherever they are."""
        return Path(row["path"]).read_bytes() if row["path"] else bytes(row["blob"])

    def adapter_paths(self, job_id: str, kind: str = "adapter") -> dict[str, str]:
        """Where each stage's shard is, for the shards that are on disk."""
        with self._lock:
            rows = self._db.execute(
                "SELECT node_id, path FROM adapters WHERE job_id = ? AND kind = ? "
                "AND path != ''",
                (job_id, kind),
            ).fetchall()
        return {r["node_id"]: r["path"] for r in rows}

    def adapter_shards(self, job_id: str, kind: str = "adapter") -> dict[str, bytes]:
        """The shard bytes, read from wherever they are.

        Still returns bytes: the merge and the DiLoCo average both parse whole
        files today, so handing them paths would only move the same allocation.
        What this does buy is that the database is no longer the place the bytes
        live, which is what made it grow to 1.65 GB over five aborted jobs and
        what made every read a second copy.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT node_id, blob, path FROM adapters WHERE job_id = ? AND kind = ?",
                (job_id, kind),
            ).fetchall()
        out: dict[str, bytes] = {}
        for r in rows:
            if r["path"]:
                try:
                    out[r["node_id"]] = Path(r["path"]).read_bytes()
                except OSError as exc:
                    # The row says a shard is there and it is not. Skipping it
                    # rather than raising keeps the other stages' work usable,
                    # and `merge` refuses a set with a hole in it anyway - with
                    # a message about the missing layers, which is the useful one.
                    log.warning(
                        "shard missing on disk", job_id=job_id,
                        node_id=r["node_id"], path=r["path"], why=str(exc),
                    )
                continue
            out[r["node_id"]] = bytes(r["blob"])
        return out

    def adapter_meta(self, job_id: str, kind: str = "adapter") -> list[dict[str, Any]]:
        """Everything about the shards except the bytes, which are large."""
        with self._lock:
            rows = self._db.execute(
                "SELECT node_id, tensors, bytes, rank, alpha, targets, step, at "
                "FROM adapters WHERE job_id = ? AND kind = ? ORDER BY node_id",
                (job_id, kind),
            ).fetchall()
        return [dict(r) for r in rows]

    def put_resume(
        self, job_id: str, blob: bytes, step: int, at: float, kind: str = "adapter",
        path: str = "",
    ) -> None:
        """Freeze the point this job resumes from, as bytes or as a file.

        `path` is what `freeze_checkpoint` passes once it has streamed the merge:
        a resume file for a full-weight job is the whole model, and putting it in
        a row costs it twice - once to build and once on every read.
        """
        log.info("resume point frozen", job_id=job_id, step=step,
                 bytes=len(blob) if blob else -1, kind=kind, on_disk=bool(path))
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO resume (job_id, blob, path, step, kind, at) "
                "VALUES (?,?,?,?,?,?)",
                (job_id, b"" if path else blob, path, step, kind, at),
            )
            self._db.commit()

    def resume_path(self, job_id: str, kind: str = "adapter") -> tuple[Path, int] | None:
        """Where the frozen checkpoint is, when it is a file."""
        with self._lock:
            row = self._db.execute(
                "SELECT path, step FROM resume WHERE job_id = ? AND kind = ?",
                (job_id, kind),
            ).fetchone()
        if row is None or not row["path"]:
            return None
        return Path(row["path"]), int(row["step"])

    def resume_step(self, job_id: str, kind: str = "adapter") -> int | None:
        """The step of the frozen checkpoint, without reading it."""
        with self._lock:
            row = self._db.execute(
                "SELECT path, step FROM resume WHERE job_id = ? AND kind = ?",
                (job_id, kind),
            ).fetchone()
        if row is None or (row["path"] and not Path(row["path"]).exists()):
            return None
        return int(row["step"])

    def get_resume(
        self, job_id: str, kind: str = "adapter"
    ) -> tuple[bytes, int] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT blob, path, step FROM resume WHERE job_id = ? AND kind = ?",
                (job_id, kind),
            ).fetchone()
        if row is None:
            return None
        return self._read_blob(row, "blob", "path"), int(row["step"])

    # ───────────────────────── outer sync (#31) ─────────────────────────

    def put_sync(
        self, job_id: str, *, outer_step: int, weights: bytes, momentum: bytes,
        drift: float, groups: list[int], at: float,
    ) -> None:
        """Replace a job's global weights. One row, overwritten each outer step.

        No history. A DiLoCo run's intermediate global weights are not something
        anybody resumes from or audits - `resume` already holds the checkpoint a
        recovery uses - and keeping every step would put hundreds of megabytes
        in the database for a job that produces one artefact. The one exception
        is `keep_step_weights`, for a step a group missed.
        """
        log.info(
            "outer step stored", job_id=job_id, outer_step=outer_step,
            groups=groups, drift=round(drift, 6), bytes=len(weights),
        )
        w_path = self._write_blob(job_id, "global-weights.safetensors", weights)
        m_path = self._write_blob(job_id, "global-momentum.bin", momentum)
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO sync (job_id, outer_step, weights, momentum, "
                "weights_path, momentum_path, drift, groups, at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (job_id, outer_step, b"" if w_path else weights,
                 b"" if m_path else momentum, w_path, m_path, drift,
                 json.dumps(sorted(groups)), at),
            )
            self._db.commit()

    def sync_meta(self, job_id: str) -> dict[str, Any] | None:
        """The outer step and its shape. **Reads no weights.**

        `get_sync` below reads both blobs unconditionally, and once the bytes
        moved to disk that means `Path.read_bytes()` on the global weights *and*
        the float32 momentum - at 360M in bfloat16, 1.45 GB per call. Six of its
        nine callers wanted `outer_step` and nothing else, and one of those is
        `sync_status`, which answers `GET /jobs/{id}`. So a dashboard poll read
        two models into the orchestrator's memory to report three numbers, on
        the 7 GB machine, while a run was training.

        That is the same mistake `adapter_shards` made and the same fix: ask for
        facts about the state, not for the state. `get_sync` is now for the two
        callers that genuinely need the bytes - both of them the in-memory
        fallback for a job whose weights predate being files.

        Columns are named rather than `SELECT *` so adding a blob column cannot
        quietly put it back.
        """
        with self._lock:
            row = self._db.execute(
                "SELECT job_id, outer_step, drift, groups, at, "
                "weights_path, momentum_path, "
                # Whether it still holds the weights: an ended job's row stays
                # as its record once they are gone (`reclaim`).
                "(weights_path != '' OR length(weights) > 0) AS held "
                "FROM sync WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        got = dict(row)
        got["groups"] = json.loads(row["groups"])
        got["held"] = bool(row["held"])
        return got

    def get_sync(self, job_id: str) -> dict[str, Any] | None:
        """Everything about the outer step, **including both blobs in memory**.

        Call it only where the weights themselves are the answer. Everywhere
        else wants `sync_meta`.
        """
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM sync WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        got = dict(row)
        got["weights"] = self._read_blob(row, "weights")
        got["momentum"] = self._read_blob(row, "momentum")
        got["groups"] = json.loads(row["groups"])
        return got

    def put_sync_paths(
        self, job_id: str, *, outer_step: int, weights: Path, momentum: Path,
        drift: float, groups: list[int], at: float,
    ) -> None:
        """Record global weights the caller has already written to disk.

        The streamed outer step produces files; handing them back as bytes only
        to write them again is the copy this whole path exists to remove. They
        are renamed onto the canonical names rather than pointed at in place,
        so the next step reads a stable path and a crash between the two renames
        leaves the previous step's weights whole.
        """
        directory = self._blob_dir(job_id)
        if directory is None:
            # An in-memory store has nowhere of its own; keep the bytes.
            self.put_sync(
                job_id, outer_step=outer_step, weights=weights.read_bytes(),
                momentum=momentum.read_bytes(), drift=drift, groups=groups, at=at,
            )
            return
        directory.mkdir(parents=True, exist_ok=True)
        w_dest = directory / "global-weights.safetensors"
        m_dest = directory / "global-momentum.bin"
        weights.replace(w_dest)
        momentum.replace(m_dest)
        log.info(
            "outer step stored", job_id=job_id, outer_step=outer_step,
            groups=groups, drift=round(drift, 6),
            bytes=w_dest.stat().st_size, streamed=True,
        )
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO sync (job_id, outer_step, weights, momentum, "
                "weights_path, momentum_path, drift, groups, at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (job_id, outer_step, b"", b"", str(w_dest), str(m_dest), drift,
                 json.dumps(sorted(groups)), at),
            )
            self._db.commit()

    def sync_paths(self, job_id: str) -> tuple[Path, Path] | None:
        """Where this job's global weights and momentum are, if on disk."""
        with self._lock:
            row = self._db.execute(
                "SELECT weights_path, momentum_path FROM sync WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None or not row["weights_path"]:
            return None
        return Path(row["weights_path"]), Path(row["momentum_path"])

    def advance_outer_step(self, job_id: str, outer_step: int) -> bool:
        """Move a job's outer step on to `outer_step` without new weights, for
        steps another coordinator closed (`JobQueue._sync_store`). False when
        the job has no outer step yet, or one at least as far."""
        with self._lock:
            moved = self._db.execute(
                "UPDATE sync SET outer_step = ? WHERE job_id = ? AND outer_step < ?",
                (outer_step, job_id, outer_step),
            ).rowcount
            self._db.commit()
        return moved > 0

    def keep_step_weights(self, job_id: str, step: int) -> None:
        """Keep the current global weights as outer step `step`'s, beside them.

        A group that misses a step is merged at a later close against the
        weights it started from (D33), and by then those have been replaced.
        Kept only for a step some group missed - the caller decides - because at
        1-2B each one is gigabytes. A hard link: the next step renames a new
        file over the canonical name, so this one keeps the old bytes for free.
        """
        got = self.sync_paths(job_id)
        if got is None or not got[0].exists():
            return
        dest = got[0].with_name(f"global-weights-step{step}.safetensors")
        dest.unlink(missing_ok=True)
        try:
            dest.hardlink_to(got[0])
        except OSError:
            shutil.copyfile(got[0], dest)

    def step_weights(self, job_id: str, step: int) -> Path | None:
        """The global weights outer step `step` started from, if kept."""
        directory = self._blob_dir(job_id)
        if directory is None:
            return None
        p = directory / f"global-weights-step{step}.safetensors"
        return p if p.exists() else None

    def prune_step_weights(self, job_id: str, before: int) -> None:
        """Delete kept step weights older than `before`."""
        directory = self._blob_dir(job_id)
        if directory is None or not directory.exists():
            return
        for p in directory.glob("global-weights-step*.safetensors"):
            step = p.name.removeprefix("global-weights-step").removesuffix(".safetensors")
            if step.isdigit() and int(step) < before:
                p.unlink(missing_ok=True)

    def reclaim(self, job_id: str, *, keep_artefact: bool, now: float | None = None) -> int:
        """Delete an ended job's files and the rows that name them (D119). Returns
        the bytes freed.

        `keep_artefact` keeps the `adapter` rows and their files, which a finished
        job's model is merged from on every download (`JobQueue.artefact_sources`).
        Everything else is for a run that goes on: previous checkpoints, moments,
        the outer sync's weights and momentum, kept step weights, peer shares and
        the resume point. Without it, all of it goes and the folder with it. The
        outer sync's row stays, emptied: its step and drift are the job's record.

        A file a request is still writing (`.part`, `.partial`) or an artefact
        merged for a download in progress (`merged-`) is left to that request,
        for an hour; one older than that was left by a request that died.
        """
        with self._lock:
            kept = {
                str(Path(r["path"]).resolve()) for r in self._db.execute(
                    "SELECT path FROM adapters WHERE job_id = ? AND kind = 'adapter' "
                    "AND path != ''", (job_id,)).fetchall()
            } if keep_artefact else set()
            self._db.execute(
                "DELETE FROM adapters WHERE job_id = ?"
                + (" AND kind != 'adapter'" if keep_artefact else ""), (job_id,))
            # The outer step's facts stay, for the job's page; its bytes go.
            self._db.execute(
                "UPDATE sync SET weights = x'', momentum = x'', weights_path = '', "
                "momentum_path = '' WHERE job_id = ?", (job_id,))
            self._db.execute("DELETE FROM resume WHERE job_id = ?", (job_id,))
            self._db.commit()
        directory = self._blob_dir(job_id)
        if directory is None or not directory.is_dir():
            return 0
        recent = (time.time() if now is None else now) - IN_FLIGHT_S
        freed = 0
        # Deepest first, so a folder is reached after the files in it.
        for p in sorted(directory.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            try:
                st = p.lstat()
                if p.is_dir() and not p.is_symlink():
                    p.rmdir()       # only an empty one: what it still holds is kept
                    continue
                if str(p.resolve()) in kept:
                    continue
                if st.st_mtime > recent and (
                        p.name.endswith((".part", ".partial")) or p.name.startswith("merged-")):
                    continue
                p.unlink()
                freed += st.st_size
            except OSError:
                continue
        with contextlib.suppress(OSError):
            directory.rmdir()
        if freed:
            log.info("ended job's files deleted", job_id=job_id, bytes=freed,
                     kept_artefact=keep_artefact)
        return freed

    def job_bytes(self, job_id: str) -> int:
        """What this job's files hold on the coordinator's disk."""
        directory = self._blob_dir(job_id)
        if directory is None or not directory.is_dir():
            return 0
        held = 0
        for p in directory.rglob("*"):
            with contextlib.suppress(OSError):
                if p.is_file() and not p.is_symlink():
                    held += p.stat().st_size
        return held

    def scratch(self, job_id: str, name: str) -> Path | None:
        """A path beside this job's blobs for a caller to write into."""
        directory = self._blob_dir(job_id)
        if directory is None:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        return directory / name

    def freezing(self, job_id: str) -> Path | None:
        """Where a freeze holds the shards it chose until they are merged, or None
        for an in-memory store. Not created here."""
        directory = self._blob_dir(job_id)
        return None if directory is None else directory / "freezing"

    def _blob_dir(self, job_id: str) -> Path | None:
        """Where this job's large blobs live, or None for an in-memory store.

        Beside the database, like the uploaded shards and the corpus, so one
        path configures all of them. `:memory:` is a store that is deliberately
        keeping nothing, and a temp directory would outlive it.
        """
        if self.path == ":memory:":
            return None
        return Path(self.path).resolve().parent / "shards" / job_id

    def _write_blob(self, job_id: str, name: str, data: bytes) -> str:
        """Put `data` beside the database and return its path, or "" if there is
        nowhere to put it.

        Written to a temporary name and renamed, so a reader never sees a
        half-written model - the failure would be a safetensors header declaring
        offsets the body does not reach, which is not an obvious parse error.
        """
        directory = self._blob_dir(job_id)
        if directory is None:
            return ""
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / name
        tmp = dest.with_suffix(dest.suffix + ".partial")
        tmp.write_bytes(data)
        tmp.replace(dest)
        return str(dest)

    @staticmethod
    def _read_blob(row: Any, field: str, path_field: str = "") -> bytes:
        """The bytes for `field`, from disk when the row points there.

        The column list is bound first because `in` on a `sqlite3.Row` searches
        its *values*, not its keys - the tempting `f"{field}_path" in row` asks a
        different question and answers it wrongly.
        """
        columns = row.keys()
        # `resume` names its column `path`; `sync` has one per blob, so they are
        # `weights_path` and `momentum_path`. Named explicitly rather than
        # derived, because deriving it silently returned the empty blob for the
        # table whose column did not match the pattern.
        key = path_field or f"{field}_path"
        path = row[key] if key in columns else ""
        if path:
            try:
                return Path(path).read_bytes()
            except OSError as exc:
                log.warning("sync blob missing on disk", field=field,
                            path=path, why=str(exc))
                return b""
        return bytes(row[field])

    def clear_sync(self, job_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM sync WHERE job_id = ?", (job_id,))
            self._db.commit()

    def drop_adapter(self, job_id: str, node_id: str, kind: str | None = None) -> None:
        """Drop one machine's shards, of every kind or of `kind`, leaving the rest alone.

        For a group replaced on its own (#32). `clear_adapters` takes the whole
        job, which would throw away the surviving groups' shards - and those are
        exactly what lets an outer sync still happen while one group is being
        put back together.
        """
        where = "job_id = ? AND node_id = ? AND kind " + ("= ?" if kind is not None else "!= ?")
        args = (job_id, node_id, KEPT_MOMENTS if kind is None else kind)
        with self._lock:
            if kind is None:
                self._keep_moments(job_id, [node_id])
            paths = [r["path"] for r in self._db.execute(
                f"SELECT path FROM adapters WHERE {where}", args).fetchall()]  # noqa: S608
            self._db.execute(f"DELETE FROM adapters WHERE {where}", args)  # noqa: S608
            self._db.commit()
        # The files too: deleting only the rows left them on disk for good, and
        # a week of nights grew a job's shard directory without bound (the
        # 2026-09-30 pilot rehearsal).
        for path in paths:
            self._unlink_unless(path)

    # ─────────────────── commitments (#33) ───────────────────

    def put_commitment(
        self, job_id: str, node_id: str, step: int, microbatch: int,
        claim: str, at: float,
    ) -> None:
        """Store one claim. Re-sending the same one replaces it.

        `INSERT OR REPLACE` rather than `IGNORE`: a worker that retries a failed
        POST resends what it already sent, and the two are the same claim. What
        it must not do is change a claim after seeing a challenge, which is why
        `checked` is cleared here - a commitment that has already been ruled on
        keeps its verdict through `record_verdict`, not through this.
        """
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO commitments "
                "(job_id, node_id, step, microbatch, claim, checked, verdict, at) "
                "VALUES (?,?,?,?,?,"
                "  (SELECT checked FROM commitments WHERE job_id=? AND node_id=? "
                "   AND step=? AND microbatch=?),"
                "  COALESCE((SELECT verdict FROM commitments WHERE job_id=? AND node_id=? "
                "   AND step=? AND microbatch=?), ''), ?)",
                (job_id, node_id, step, microbatch, claim,
                 job_id, node_id, step, microbatch,
                 job_id, node_id, step, microbatch, at),
            )
            self._db.commit()

    def commitments(
        self, job_id: str, node_id: str = "", unchecked_only: bool = False
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM commitments WHERE job_id = ?"
        args: list[Any] = [job_id]
        if node_id:
            sql += " AND node_id = ?"
            args.append(node_id)
        if unchecked_only:
            sql += " AND checked IS NULL"
        sql += " ORDER BY node_id, step, microbatch"
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def record_verdict(
        self, job_id: str, node_id: str, step: int, microbatch: int,
        ok: bool, why: str,
    ) -> bool:
        """Rule on one commitment. Returns whether there was one to rule on."""
        log.info(
            "commitment checked", job_id=job_id, node_id=node_id, step=step,
            microbatch=microbatch, ok=ok, why=why[:160],
        )
        with self._lock:
            cur = self._db.execute(
                "UPDATE commitments SET checked = ?, verdict = ? "
                "WHERE job_id = ? AND node_id = ? AND step = ? AND microbatch = ?",
                (1 if ok else 0, why, job_id, node_id, step, microbatch),
            )
            self._db.commit()
            return cur.rowcount > 0

    def clear_adapters(self, job_id: str) -> None:
        """Drop the shards. Called once their contents are safely frozen.

        The new stage set will upload its own, and keeping the old ones risks a
        merge where two shards claim the same layer because the split moved.
        """
        with self._lock:
            nodes = [r["node_id"] for r in self._db.execute(
                "SELECT DISTINCT node_id FROM adapters WHERE job_id = ? AND kind = 'optimizer'",
                (job_id,)).fetchall()]
            self._keep_moments(job_id, nodes)
            paths = [r["path"] for r in self._db.execute(
                "SELECT path FROM adapters WHERE job_id = ? AND kind != ?",
                (job_id, KEPT_MOMENTS)).fetchall()]
            self._db.execute("DELETE FROM adapters WHERE job_id = ? AND kind != ?",
                             (job_id, KEPT_MOMENTS))
            self._db.commit()
        for path in paths:
            self._unlink_unless(path)

    def _keep_moments(self, job_id: str, nodes: list[str]) -> None:
        """Each machine's newest moments become its kept ones, replacing the
        last it had. Under the lock, before a clear deletes the rest.

        Under a name of their own: an upload is named for its stage and step,
        and a machine rewound to that step sends it again, so a kept file left
        under the shard's name was overwritten by it and later deleted by its
        rotation while the kept row still named it (review, 2026-11-08).
        """
        for node in nodes:
            cur = self._db.execute(
                "SELECT path FROM adapters WHERE job_id = ? AND node_id = ? AND kind = 'optimizer'",
                (job_id, node)).fetchone()
            if cur is None or not cur["path"]:
                continue
            src = Path(cur["path"])
            dest = src.with_name(f"{KEPT_MOMENTS}-{src.name}")
            try:
                os.replace(src, dest)
            except OSError:
                continue
            old = self._db.execute(
                "SELECT path FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
                (job_id, node, KEPT_MOMENTS)).fetchone()
            if old is not None:
                self._unlink_unless(old["path"], str(dest))
            self._db.execute(
                "DELETE FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
                (job_id, node, KEPT_MOMENTS))
            self._db.execute(
                "UPDATE adapters SET kind = ?, path = ? "
                "WHERE job_id = ? AND node_id = ? AND kind = 'optimizer'",
                (KEPT_MOMENTS, str(dest), job_id, node))

    def _retire_moments(self, job_id: str, node_id: str) -> None:
        """Drop a machine's kept moments once both its shards are at or past
        them: a rollback reaches the older of the two at most, so nothing
        reads kept ones from before it. Under the lock."""
        kept = self._db.execute(
            "SELECT step, path FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
            (job_id, node_id, KEPT_MOMENTS)).fetchone()
        prev = self._db.execute(
            "SELECT step FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
            (job_id, node_id, "optimizer" + PREV)).fetchone()
        if kept is None or prev is None or int(prev["step"]) < int(kept["step"]):
            return
        self._db.execute(
            "DELETE FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
            (job_id, node_id, KEPT_MOMENTS))
        self._unlink_unless(kept["path"])

    def kept_moments(self, job_id: str, node_id: str) -> dict[str, Any] | None:
        """The moments a machine's last clear kept (`_keep_moments`): `step`, `path`."""
        with self._lock:
            row = self._db.execute(
                "SELECT step, path FROM adapters WHERE job_id = ? AND node_id = ? AND kind = ?",
                (job_id, node_id, KEPT_MOMENTS)).fetchone()
        return dict(row) if row is not None else None

    def delete_stages(self, job_id: str, nodes: list[str]) -> None:
        """Forget stages that left the job. A row kept after its stage was
        paid and removed comes back on the next restart, and is paid again."""
        if not nodes:
            return
        with self._lock:
            self._db.executemany(
                "DELETE FROM stages WHERE job_id = ? AND node_id = ?",
                [(job_id, n) for n in nodes],
            )
            self._db.commit()
