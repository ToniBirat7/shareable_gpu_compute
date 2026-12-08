"""Job submission, admission and planning.

Implements steps 1 to 3 of the lifecycle in `docs/design/ARCHITECTURE.md` §4: submit,
admit, plan. Staging, running, outer sync and settlement are not here.

The rule that shapes everything is D16. **A job is admitted against Tier 1
capacity alone.** Lab machines are always on; student laptops come and go. If a
job is only feasible when eight volunteers happen to be online, it is a gang
scheduling problem under churn, and it will fail at the worst moment. Sizing
against the anchor set and treating Tier 2 as acceleration turns that into an
ordinary queue.

So admission and planning ask different questions, and both are recorded:

    admit   can this run on the lab machines alone?      -> yes or rejected
    plan    what should it use given who is online now?  -> the actual plan

A job that passes admission and then plans onto more peers is the normal case.
A job that cannot be admitted is rejected with the solver's own reason, never
queued in the hope that enough volunteers appear.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import random
import re
import secrets
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from daemon import problems
from daemon.accounting.commit import (
    CommitError,
    Commitment,
    Evidence,
    Verdict,
    check_against,
)
from daemon.accounting.credits import (
    INSUFFICIENT_CREDIT,
    MAX_OVERDRAFT_CREDITS,
    CreditEntry,
    estimate_credits,
    meter,
)
from daemon.data.leases import DEFAULT_LEASE_TIMEOUT_S, Lease, LeaseError, Ledger
from daemon.data.schedule import Schedule, Span
from daemon.evals.evaluator import MicroEvalReport, evaluate_problem
from daemon.models import diloco, manifest
from daemon.models.adapter import AdapterError, merge, peft_config
from daemon.models.diloco import OUTER_MOMENTUM
from daemon.models.merger import MergeError, merge_to, plan, read_header
from daemon.net.endpoints import DialCandidate, dial_candidates, dial_spec
from daemon.node.workers import LinkPath, WorkerRegistry, WorkerReport
from daemon.scheduler import peer_sync, rates
from daemon.scheduler.failure import NodeHealth
from daemon.scheduler.progress import JobProgress, StageProgress, clean_event
from daemon.scheduler.topology import (
    TIER_LAB,
    ModelProfile,
    Peer,
    Plan,
    Stage,
    TopologyError,
    carries,
    fixed_bytes,
    solve,
)
from daemon.utils.locking import guarded
from daemon.utils.logging import audit, get_logger
from daemon.utils.plural import counted, listed

if TYPE_CHECKING:  # a store is optional, and importing it here would not be
    from daemon.node.workers import WorkerView
    from daemon.store.sqlite import Store

log = get_logger(__name__)


class JobNotDoneError(Exception):
    """Raised when an operation requires the job to be in DONE state."""


class NotJobMemberError(Exception):
    """Raised when a node attempting an operation was not a member of the job."""


# The adapter-row kind of a stage's upload for an outer step it missed (D33).
_LATE = "late_sync"


def _tightest(plan: Plan) -> dict[str, Any]:
    """The stage with the least room left, and how much that is.

    Reported at plan time because it is the number that decided the topology and
    the only one an operator can act on: lowering `batch` frees activation memory
    on every stage, and freeing enough turns a pipeline back into another group.
    """
    stages = [(s.bytes_required, s.node_id) for g in plan.groups for s in g.stages]
    if not stages:
        return {}
    need, node = max(stages)
    return {"tightest_stage": node, "tightest_stage_gb": round(need / 1e9, 3)}


def _said(exc: TopologyError) -> dict[str, str] | None:
    """What the planner found, as the catalogue says it, where it has a code."""
    return problems.say(exc.code, **exc.fields) if exc.code else None


def problem_now(job: Job) -> dict[str, str] | None:
    """The job's problem, while the reason it was said beside is still its reason.

    `reason` is rewritten on every change of state and `problem` only where a
    job is turned away, so one that was refused and then placed must not go on
    showing why it once could not be.
    """
    said = dict(job.problem)
    return said or None if said.pop("reason", None) == job.reason else None


def _plan_nodes(plan: Plan) -> list[str]:
    return [st.node_id for g in plan.groups for st in g.stages]


def _plan_layers(plan: Plan) -> list[str]:
    return [f"{st.layer_start}-{st.layer_end}" for g in plan.groups for st in g.stages]


def _steps_done(job: Job) -> int:
    """The furthest any stage got. Stages of one group run in lockstep, so this
    is the job's progress rather than one machine's."""
    return max(0, max((sp.step for sp in job.progress.stages.values()), default=0))


class JobState(StrEnum):
    QUEUED = "queued"
    ADMITTED = "admitted"
    PLANNED = "planned"
    REJECTED = "rejected"
    # Reached only by what the workers report, never by the orchestrator
    # deciding a job ought to have started. Nothing dispatches, so a plan that
    # no one picks up stays PLANNED, which is the truth about it.
    RUNNING = "running"
    # D23. An empty pool is a state, not a failure.
    #
    # The requirement is ten to twenty student machines present about five hours
    # a day, which is not only "people come and go": it is that for the other
    # nineteen hours there is nobody, every day, and the run has to still be
    # there in the morning. Every clock that governs a running job tops out at
    # ten minutes, so before these existed the room emptying at five o'clock
    # ended the job before six.
    #
    # `DRAINING` is the room emptying and not yet empty: more than half the
    # participants went quiet at once, which is an evacuation rather than that
    # many simultaneous crashes, and the right thing to do about an evacuation
    # is to wait rather than to spend restarts re-planning onto machines that
    # are also leaving.
    #
    # `HIBERNATING` is empty. Every failure clock is suspended in it and the
    # restart budget is untouched, so a job may sit there for nineteen hours or
    # three weeks and lose nothing but time.
    DRAINING = "draining"
    HIBERNATING = "hibernating"
    DONE = "done"
    FAILED = "failed"
    # Asked to stop, rather than having stopped on its own. Terminal, and it
    # still settles: D14 meters completed micro-batches, and twenty of
    # twenty-four steps is twenty steps of real work however the run ended.
    CANCELLED = "cancelled"


# A job in one of these has finished, one way or the other, and must not be
# handed out again. Without this a worker that polls after its trainer exits is
# told to run the same stage forever.
TERMINAL = (JobState.REJECTED, JobState.DONE, JobState.FAILED, JobState.CANCELLED)

# What an operator may bring back to sleep at its frozen resume point.
REVIVABLE = frozenset({JobState.REJECTED, JobState.FAILED})

# A job in one of these is somebody's work in progress: it has been placed, it
# may be reported on, and it must not be treated as finished merely because
# nothing is happening on it right now. `HIBERNATING` is the whole reason this
# is spelled out rather than inferred from `not in TERMINAL`: a hibernating job
# looks idle from every angle and is not.
LIVE = (
    JobState.PLANNED, JobState.RUNNING, JobState.DRAINING, JobState.HIBERNATING,
)

# Why a machine has no work (F20), one per idle machine, `None` for one
# holding a stage or evaluating. The first three say why it is not offered
# work at all; the rest are about a healthy one the planner has not used.
IDLE_REASONS = (
    "paused",             # its owner paused it (D18)
    "stepped-aside",      # a guard fired: battery, heat, full screen, a busy GPU
    "unwell",             # suspect, draining or unheard of
    "no-job",             # nothing is running or waiting in the pool
    "too-little-memory",  # less free memory than the smallest stage of any job
    "standing-by",        # a job takes new machines at its next outer sync, or wakes
    "excluded",           # the plan left it out and will not grow to it
)

# How long an outer step waits for the slowest group before closing without it.
#
# A barrier with no deadline is a job one wedged machine stops forever, and D13
# is already explicit that quiet is not dead. Generous rather than tight: the
# groups are meant to arrive within a step or two of each other, so anything
# this long means something is actually wrong, and closing early would drop a
# group that was merely slow - which costs its whole interval of training.
SYNC_DEADLINE_S = 300.0

# Inner steps between outer syncs, when the planner produces more than one group.
#
# DiLoCo's own experiments use 50 to 500, and the paper's headline result is at
# 500. Ours is lower for a reason that is about this pool rather than about the
# algorithm: a job here is tens to hundreds of steps, so H=500 would mean a run
# that never syncs at all, and a second group that never averages is the exact
# thing #31 exists to stop. The traffic argument that motivates a large H does
# not bind either - the payload is one LoRA adapter, about 1.86 MB, not a model.
DEFAULT_SYNC_EVERY = 20

# T14b. Steps between checkpoints before anything is measured, and the most a
# launch's interval grows to, as doublings of it (Daly, `checkpoint_interval`).
DEFAULT_CHECKPOINT_EVERY = 20
MAX_CHECKPOINT_DOUBLINGS = 16

# S11. How long a job's first plan waits for its boundaries to be measured:
# two of the workers' probe rounds (`PROBE_EVERY` in `worker/src/main.rs`).
LINK_WAIT_S = 120.0

# A stage's share of an outer sync crosses its link to the coordinator twice:
# its weights up, the average back. A relay is near symmetric
# (`docs/research/RELAYED_MACHINE.md`), so the measured uplink times both.
SYNC_CROSSINGS = 2


@dataclass(frozen=True)
class SlowSync:
    """A machine whose share of a pre-training sync the other groups cannot cover.

    From the uplink the coordinator timed on the machine's own uploads, and
    the per-update times the job's groups measured, so nothing here is an
    estimate of a link or a card nobody has used (RELAYED_MACHINE 3.2).
    """

    mb_s: float
    sync_s: float
    covered_s: float

    def said(self, node_id: str) -> str:
        return (
            f"{node_id} sends the coordinator {self.mb_s:.2f} MB/s, so its share of a sync "
            f"takes about {self.sync_s:.0f} s up and back, and the other groups can keep "
            f"training for {self.covered_s:.0f} s while they wait for it"
        )


@dataclass
class Job:
    job_id: str
    model_name: str
    profile: ModelProfile
    # The precision the profile was computed at. A plan is only valid for the
    # dtype it was sized against: the same model is 33 GB at float32 and 4 GB at
    # nf4, so a stage that loads a different one from the planner assumed will
    # not fit the VRAM the planner promised.
    dtype: str = "nf4"
    seq_len: int = 2048
    submitter_id: str | None = None
    pinned_first_k: int = 0
    # How the job is run, decided once here rather than per machine. Every stage
    # builds its 1F1B schedule from `microbatches`, and two stages that disagree
    # about it deadlock waiting for sends the other will never make, so this
    # cannot be a per-worker environment variable.
    steps: int = 24
    microbatches: int = 1
    batch: int = 2
    # D12, revised 2026-08-30. `public` is the default and the only thing the
    # pool is declared for; anything else must be planned Tier 1 only, because
    # labels travel forward with the activation and every stage after the first
    # sees the submitter's text. Pinning the first k layers does not cover that.
    dataset_privacy: str = "public"
    tier1_only: bool = False
    # What this job trains on, as a `DatasetSpec` JSON blob, or empty for the
    # three-sentence smoke corpus. A blob rather than fields because the spec is
    # the trainer's to interpret and the orchestrator's only job is to carry it
    # unchanged - every field this parsed itself would be a second place to keep
    # in step with `daemon/data/source.py`.
    dataset: str = ""
    # For `mode="generate"`: `{"prompts", "max_new_tokens", "temperature"}` as
    # JSON, carried to the first stage unchanged, as `dataset` is. Empty for
    # every training job.
    generate: str = ""
    # D21's two workloads. `lora` adapts a frozen base (D2); `pretrain` trains
    # the stage's own blocks. On the job because it changes what every stage
    # computes, what it writes, and how much memory it needs - a pipeline with
    # one stage in each mode produces a shard set that cannot be merged.
    mode: str = "lora"
    # `random` builds the architecture from `config.json` with no trained
    # weights, which is what makes `pretrain` a from-scratch run rather than
    # continued pre-training. The two are different experiments and the
    # difference is invisible from a loss curve, so it is recorded, not inferred.
    init: str = "pretrained"
    # 8-bit moments are 2 bytes per parameter against 8, which is the difference
    # between a run fitting this pool and not. Refused rather than downgraded
    # when unavailable: a run that asked for it and silently got 32-bit OOMs
    # minutes later on some other machine.
    optimizer: str = "adamw"
    # How often to score the held-out set, and how many forwards that takes.
    # On the job rather than on a machine, because every stage runs the pass in
    # lockstep and one that disagreed would block the pipeline.
    eval_every: int = 0
    eval_batches: int = 4
    # What to recompute in backward rather than store: `none`, `mlp` or `block`.
    # Measured on an RTX 3060 at 16 layers and 2x512 tokens: mlp is -31.2%
    # memory for +25.9% time, block -48.7% for +40.1%. Both cost 0.088 ms per MB
    # saved, so mlp is a middle option rather than a cheaper one.
    recompute: str = "none"
    # Run the head over this many positions at a time. 0 keeps the whole logits
    # tensor, which is the largest in the run. 128 measured -13.2% peak for
    # +1.9% time, the best trade available.
    loss_chunk: int = 0
    # What crosses a pipeline boundary in training: `none` sends the tensors as
    # they are, `int8` half the bytes of bf16 (D32, `daemon/net/codec.py`). On
    # the job because it changes the arithmetic, and a run should say how it
    # was trained; the receiving stage needs no setting.
    boundary_codec: str = "none"
    # O4: `keep` Adam's moments across an ordinary outer sync (D33), or `reset`
    # them on every one. Reaches the trainer; re-seeding resets either way.
    inner_moments: str = "keep"
    # D34: `int8` sends each outer sync's shards and slices as int8 blocks.
    sync_codec: str = "none"
    # Where an outer sync's bytes go: `hub`, through the orchestrator as always,
    # or `auto`, among the groups themselves when every stage's replicas share a
    # wired island (`docs/design/PEER_SYNC.md`). Chosen again at every step, and
    # any doubt or failure is the hub.
    sync_path: str = "hub"
    # D35: set each group's updates per step from measured speed. Off is the
    # control arm, where every group takes one.
    adapt_rates: bool = True
    # The model's config as submitted, JSON. A pre-training job's artefact is
    # the whole model, and weights without the config that says what they are
    # load nowhere; this is the `config.json` served beside them.
    model_config: str = ""
    # How many inner steps between DiLoCo outer syncs (#31). 0 is off.
    #
    # Off by default, and deliberately: a job at G=1 has nothing to average
    # against itself, and turning this on for one would add a barrier that
    # costs an upload and a fetch per interval to reach the weights it already
    # has. `admit` sets it when the plan comes back with more than one group.
    #
    # On the job rather than on a machine, for the reason `microbatches` is:
    # every group has to stop at the same step or the ones that did not are
    # averaged in at a different point in their schedule than the ones that did.
    sync_every: int = 0
    # T14b. Steps between checkpoints, the same for every stage of a launch and
    # sized when the launch is planned (`_size_checkpoints`): a group is
    # recoverable only at a step all its stages hold, and the store keeps two.
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY
    # The learning-rate schedule, and how long its decay is (Sprint E).
    #
    # `wsd` by default, and the default is the point: cosine has to be told
    # where the run ends, and under D23 nothing knows. `steps` is what one
    # launch was told to run while the schedule is asked about the absolute
    # step, so a job resumed at 99 asks cosine for `99/steps` on its first step
    # back - a rate two thirds of the way down a curve it never travelled.
    # WSD holds the peak until somebody names an end, which makes every
    # checkpoint in the stable phase a usable place to start from.
    lr_schedule: str = "wsd"
    decay_steps: int = 0
    # Linear warmup before the peak. **Zero was never a decision for
    # pre-training** - the trainer's own help says warmup is off "because LoRA
    # initialises B to zero, so step 0 is the base model", which is an argument
    # about adapters. D21's `--mode pretrain` from a random init at lr 1e-3 with
    # Adam's moments still empty is exactly the case that reasoning excludes, and
    # until now no job could turn it on because the field did not exist.
    warmup_steps: int = 0
    # The inner optimiser and the adapter (T9): every run was lr 1e-3, no weight
    # decay, rank 8 and alpha 16, because no job could say otherwise. The
    # trainer's own defaults, so a job that names none runs as every job did.
    lr: float = 1e-3
    weight_decay: float = 0.0
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    # O1. The outer optimiser's momentum, per job rather than per build.
    #
    # **Three boundaries, not five.** The outer step happens entirely on the
    # orchestrator - a worker uploads its weights and fetches an average and
    # never sees this - so it stops at sqlite and does not reach the assignment,
    # the Rust struct or a command line.
    #
    # 0.0 is plain averaging and is D6's default, from Spike 10: on a rank-4
    # linear map the degradation was monotonic in the momentum and plain
    # averaging won at every sync interval tried. That is **one synthetic
    # problem**, which is why this is a knob now: O1 is the experiment that
    # settles it on a real language model, and it cannot run against a constant.
    outer_momentum: float = OUTER_MOMENTUM
    # Per-group recovery (#32). A group that lost a machine is replaced on its
    # own, while the other groups keep training - which is only sound because
    # the outer sync gives the replacement somewhere to rejoin from, and only
    # possible because groups exchange adapters rather than activations.
    #
    # `group_resume` is where a replaced group restarts: the last outer sync
    # boundary, because the global weights it will load are the state at that
    # boundary and starting anywhere else would train from weights it does not
    # have. `group_restarts` caps each group separately, so one flaky machine
    # cannot spend the whole job's budget.
    group_resume: dict[int, int] = field(default_factory=dict)
    group_restarts: dict[int, int] = field(default_factory=dict)
    # Loss-spike rollback (D21, step 3). `group_skip` is how many *steps* worth
    # of windows a resuming group advances past, which is PaLM's mitigation
    # verbatim: rewind to a checkpoint before the spike, then skip the batches
    # around it. `group_rollbacks` caps it, because a run that keeps rewinding to
    # the same place is diverging and rolling back will not fix that.
    group_skip: dict[int, int] = field(default_factory=dict)
    group_rollbacks: dict[int, int] = field(default_factory=dict)
    # The highest spike step already acted on, per group. Not `group_resume`:
    # rewinding to step 20 does not make a spike at step 44 history, and using
    # the resume point as the watermark makes a job rediscover the spike it just
    # rolled back from and rewind to the same place forever.
    group_spiked_at: dict[int, int] = field(default_factory=dict)
    # What a stage-0 worker reported about the corpus, so the orchestrator can
    # address it in the same global order the workers do.
    corpus_windows: int = 0
    corpus_seed: int = 0
    corpus_name: str = ""
    # Trade about 50% more compute for roughly a thirtieth of the activation
    # memory. Off by default because it changes what a plan costs, and the
    # fitted memory model is calibrated against runs that did not use it.
    gradient_checkpointing: bool = False
    state: JobState = JobState.QUEUED
    reason: str = ""
    # When `reason` last changed, on the wall clock. It is the latest thing the
    # queue or the dispatcher said about the job, and without a time a page
    # reads it as current: the pilot's job said "group 1 rewound to step 2920"
    # for hours of training after it. Stamped by `_persist`, not by each of the
    # places that write a reason.
    reason_at: float = 0.0
    # When it was submitted, on the wall clock (F10). The store has written it
    # as `created_at` from the first; nothing read it back, so no page could say
    # when a job was asked for.
    submitted_at: float = 0.0
    # Why it cannot be placed, from the one catalogue (`daemon/problems.py`),
    # with the `reason` it was said beside: it stands only while that is still
    # the job's reason (`problem_now`).
    problem: dict[str, str] = field(default_factory=dict)
    plan: Plan | None = None
    warnings: tuple[str, ...] = ()
    progress: JobProgress = field(default_factory=JobProgress)
    # Both on the monotonic clock, and deliberately not persisted: a monotonic
    # reading from before a restart means nothing after it. A restored job gets
    # a fresh grace period, which is honest, because after a restart we really
    # do not know how long a stage has been quiet.
    handed_out_at: float | None = None
    last_report_at: float | None = None
    # Settlement runs once. A job that reaches a terminal state twice, which a
    # restart plus a late report can do, must not be paid for twice.
    settled: bool = False
    # Recovery (D13). A job whose machine went away is re-planned onto whoever
    # is left and resumed from the last checkpoint every stage reached, rather
    # than started again or abandoned.
    restarts: int = 0
    resume_step: int = -1
    # When it last went to sleep (D23), on the wall clock, so the page can say
    # "asleep since 18:02" rather than leave it to be inferred from a gap.
    # Persisted, as a night outlasts a coordinator restart. Meaningful only
    # while the job is hibernating; the next hibernation sets it again.
    asleep_since: float = 0.0
    # D25's ledger, as JSON. Persisted for the reason `restarts` is: a ledger
    # that forgets re-issues `[0, ...)` after a restart and retrains the corpus
    # from the beginning.
    ledger: str = ""
    # Sprint D: Shrink without restarting (Phase 3).
    group_missed_syncs: dict[int, int] = field(default_factory=dict)
    max_missed_syncs: int = 2
    excused_groups: set[int] = field(default_factory=set)
    # D35: optimizer updates per step, by group, set at each outer close from
    # measured speed. Absent means 1, which is what every group starts at.
    group_rates: dict[int, float] = field(default_factory=dict)
    # D35: when each stage's upload for the open outer step arrived, and when
    # the last step closed. Between them is each group's whole interval, fixed
    # costs included, which is what its rate has to level. Not persisted: after
    # a restart the first close falls back to per-update time alone.
    sync_arrived: dict[str, float] = field(default_factory=dict)
    sync_released_at: float | None = None
    # D33/O4: groups whose next sync download must say `x-dscp-reseed`, so the
    # trainer drops Adam's moments. Not persisted: a restart re-plans anyway.
    reseeded_groups: set[int] = field(default_factory=set)
    # Peer outer syncs in flight, by outer step (`docs/design/PEER_SYNC.md`).
    # Not persisted, deliberately: after a restart every member is told to use
    # the hub, which is the path that survives one.
    peer_steps: dict[int, peer_sync.PeerStep] = field(default_factory=dict)
    # Post-training evaluation metrics (docs/design/EVALS.md).
    eval_loss: float | None = None
    eval_perplexity: float | None = None
    eval_accuracy: float | None = None
    eval_benchmarks: dict[str, Any] = field(default_factory=dict)
    eval_unavailable: str | None = None
    evaluator: str | None = None
    evaluator_assigned_at: float = 0.0
    eval_deadline: float = 0.0
    eval_candidates: list[str] = field(default_factory=list)

    @property
    def started(self) -> bool:
        """Whether any stage has reported. Not the same as having been planned."""
        return self.progress.started

    @property
    def serves(self) -> bool:
        """A served model (`mode=generate`, `serve=true`): kept loaded to answer
        requests, holding nothing a new placement could not load again."""
        if self.mode != "generate" or not self.generate:
            return False
        try:
            return bool(json.loads(self.generate).get("serve"))
        except (ValueError, AttributeError):
            return False

    @property
    def anchored(self) -> bool:
        """Whether this job could run on Tier 1 alone, which is what D16 asks."""
        return self.state in (
            JobState.ADMITTED, JobState.PLANNED,
            JobState.RUNNING, JobState.DONE,
        )

    def is_member(self, node_id: str) -> bool:
        """Whether a node was assigned a stage in this job."""
        if node_id in self.progress.stages:
            return True
        if self.plan is not None:
            return any(s.node_id == node_id for g in self.plan.groups for s in g.stages)
        return False


# PaLM restarted about 100 steps before a spike and skipped 200-500 batches. The
# skip is expressed in steps here because that is the unit a worker resumes in,
# and 200 steps of the job's own batch size is the same order of magnitude.
# How much of the free space a job may plan to use. Not all of it: the corpus,
# the logs and whatever else shares that filesystem are still writing, and a
# disk that fills mid-run loses the job either way.
DISK_HEADROOM = 0.8
# How long a rejected or failed job keeps its files, and so can be revived (D43).
KEEP_REVIVABLE_S = 7 * 86400.0

SPIKE_SKIP_STEPS = 200

# How many times one group may rewind before the run is judged to be diverging
# rather than unlucky. OPT-175B took 35+ manual restarts over two months with a
# team watching; an unattended pool needs a number, and repeatedly rewinding to
# the same step is the signature of a problem a rollback cannot fix.
MAX_ROLLBACKS = 5


# Stage states in which the trainer has the model on the card. `assigned` has
# not started, `done` and `error` have let go.
HOLDING_STATES = frozenset({"ready", "connected", "running"})


def _evaluating(job: Job) -> bool:
    """A finished job whose evaluator is still running its benchmarks."""
    return bool(job.evaluator) and not job.eval_benchmarks and not job.eval_unavailable


def eval_bytes(job: Job) -> int:
    """What a finished job's evaluation loads on its one machine: the whole
    model's weights, and a forward's fixed costs at the job's length."""
    return (
        sum(job.profile.per_layer_bytes) + job.profile.embedding_bytes
        + job.profile.lm_head_bytes
        + fixed_bytes(job.profile, idx=0, last=0, tokens=job.seq_len,
                      loss_chunk=job.loss_chunk, generate=True)
    )


def credit_own_footprint(job: Job, peers: list[Peer]) -> list[Peer]:
    """Give a machine back the VRAM this job is already using on it.

    `vram_free_gb` is what a worker reports *while it trains*, so a machine
    holding 3 GB of this very job offers what is left. Re-planning against that
    asks whether the job would fit alongside itself, and the answer is no: on the
    live pool, recovery of a healthy two-group run was refused with
    `stage 1 on node-a needs 2.27 GB but only 1.80 GB is usable` - on the machine
    that was at that moment running stage 1. **Recovery of a running job could
    never succeed on the machines already running it**, so every attempt ended in
    a rejection rather than a re-plan, and the node that had been cut then got
    409 on every sync fetch while both stages went on training.

    Credited from the plan's own `bytes_required` rather than from anything the
    worker reports: it is the number the solver itself produced for that stage,
    so the arithmetic is closed - the planner gives back exactly what it charged.

    Only for stages that actually hold the card. A stage still `assigned` has not
    loaded anything, and crediting it would invent VRAM that was never taken.
    """
    # Asleep, it holds nothing: its trainers stopped for the night (D28), and
    # crediting them back placed a 4 GB stage on 3 GB at the wake (review,
    # 2026-11-08).
    if job.plan is None or job.state is JobState.HIBERNATING:
        return peers
    held: dict[str, int] = {}
    for group in job.plan.groups:
        for stage in group.stages:
            sp = job.progress.stages.get(stage.node_id)
            if sp is not None and sp.state in HOLDING_STATES:
                held[stage.node_id] = held.get(stage.node_id, 0) + stage.bytes_required
    if not held:
        return peers
    return [
        dataclasses.replace(p, vram_free_gb=p.vram_free_gb + held[p.node_id] / 1e9)
        if p.node_id in held
        else p
        for p in peers
    ]



# How often one stage's sync slice is cut again because a close replaced the
# global weights while it was being cut (`sync_fetch_to`). A close is
# minutes apart, so a second try is already rare.
SLICE_TRIES = 3

def _as_its_tensors_say(path: Path, rank: int, targets: str) -> tuple[int, str]:
    """A LoRA shard's rank and target modules, as its tensors name them.

    What the upload's query says is not taken: the config the artefact loads
    by is built from these, and one stage's word for them set it for every
    stage (input review, 2026-11-09). A file with no LoRA tensors keeps what
    it was said to be, which is all there is to go on.
    """
    try:
        entries, _ = read_header(path)
    except MergeError as exc:
        raise AdapterError(str(exc)) from exc
    held = sorted({e.name.split(".lora_")[0].rsplit(".", 1)[-1] for e in entries if ".lora_" in e.name})
    ranks = {e.shape[0] for e in entries if ".lora_A" in e.name and e.shape}
    if not held or len(ranks) != 1:
        return rank, targets
    return ranks.pop(), ",".join(held)


# The Turing cards cut without tensor cores, by the names nvidia-smi gives
# them: the GTX 16-series (TU116, TU117, measured on node-b) and the laptop
# MX450 and MX550 (TU117, the same die). D99.
_NO_TENSOR_CORES = re.compile(r"\bGTX 16\d\d|\bMX[45]50\b")


def _unpinned_hub_dataset(job: Job) -> str:
    """The `hf:` source a job reads with no revision named, or ''."""
    try:
        spec = json.loads(job.dataset) if job.dataset else {}
    except ValueError:
        return ""
    source = str(spec.get("source", "")) if isinstance(spec, dict) else ""
    return source if source.startswith("hf:") and not spec.get("revision") else ""


# How long a machine of an ended job counts as still holding its card when it
# has not registered again: a supervisor stops a trainer within 75 s (30 to
# ask, 15 for SIGTERM, 30 to kill), and one that never comes back is not
# waited for past this.
LEAVING_S = 120.0

def _past_trained_positions(job: Job) -> str:
    """A line when `seq_len` runs past the positions the model was trained on.

    Yi-1.5-6B-Chat names 4,096 and was served at 8,192 without a word
    (2026-11-09); transformers itself warns at generation time. A config that
    scales its rotary positions (YaRN, linear, dynamic) was made for more, so
    it is taken at its word.
    """
    from daemon.models.profiler import _text_config

    try:
        raw = json.loads(job.model_config) if job.model_config else {}
    except ValueError:
        return ""
    cfg = _text_config(raw) if isinstance(raw, dict) else {}
    trained = cfg.get("max_position_embeddings")
    scaling = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    kind = (scaling.get("rope_type") or scaling.get("type")) if isinstance(scaling, dict) else None
    if not isinstance(trained, int) or job.seq_len <= trained or kind not in (None, "default"):
        return ""
    return (
        f"seq_len {job.seq_len} is past the {trained} positions {job.model_name} was trained on, "
        f"and its config scales no rotary positions: what it reads past position {trained} "
        f"is outside anything it learned"
    )

class JobQueue:
    """Submit, admit, plan. Deliberately small and synchronous.

    A store is optional. Without one everything works exactly as before and
    nothing survives a restart, which is the right shape for tests and for a
    deliberately ephemeral run.
    """

    def __init__(
        self, registry: WorkerRegistry, store: Store | None = None,
        max_overdraft: float = MAX_OVERDRAFT_CREDITS,
    ):
        self.registry = registry
        self.store = store
        # D22's floor. A constructor argument rather than a settings lookup so
        # this module keeps no dependency on `daemon.config` - the API passes the
        # department's figure, and a test can set it without touching env.
        self.max_overdraft = max_overdraft
        # The registry's, not a second one. A dispatcher pass reads liveness and
        # writes a plan, and two locks would make that two atomic halves adding
        # up to nothing. See `daemon/utils/locking.py`.
        self.lock = registry.lock
        self._jobs: dict[str, Job] = {}
        # The global window order for each job's corpus (D21). Created on the
        # first `corpus` event, because the window count depends on the
        # tokeniser and only a worker can report it. In memory only: it records
        # which positions a rollback retired, and a job that restarts from a
        # checkpoint rebuilds it from `group_skip`, which is persisted.
        self._schedules: dict[str, Schedule] = {}
        # Who is training which positions (D25). One per job, created on the
        # first `corpus` event for the same reason `_schedules` is, and
        # persisted alongside the job for a reason `_schedules` does not have:
        # a ledger that forgets re-issues `[0, ...)` to the first asker after a
        # restart and retrains the corpus from the beginning, which is worse
        # than the derivation from `G` it replaces.
        self._ledgers: dict[str, Ledger] = {}
        # The outer steps somebody is averaging right now (`claim_close`).
        self._closing: set[tuple[str, int]] = set()
        # Why a job took nobody on at its last boundary, so the reason is logged
        # when it changes rather than on every outer step.
        self._no_admission: dict[str, str] = {}
        # Each job's latest sync upload from each stage, in bytes: what a
        # stage's share of a sync weighs, for `_too_slow_to_sync`. In memory,
        # because an unknown size refuses nobody.
        self._sync_sizes: dict[str, dict[str, int]] = {}
        # Held in memory as well as in the store, so the credit surface works
        # identically with and without persistence. The store is for surviving a
        # restart, not for being the only copy.
        self._credits: list[CreditEntry] = []
        # The state each job was last audited at. A job's row is overwritten on
        # every transition, so without this the store remembers only where a job
        # ended up and never how it got there - which is the question asked
        # after a run goes wrong, and the one nothing could answer.
        self._audited: dict[str, JobState] = {}
        # The reason each job was last persisted with, for `reason_at`.
        self._reasoned: dict[str, str] = {}
        # Each job's changes of state when there is no store to keep them in
        # (`timeline`); with one, `job_events` is the record.
        self._events: dict[str, list[dict[str, Any]]] = {}
        # The outer step each job was at in a copy of the pool's state this
        # queue was started on (`started_from_copy`), and nothing otherwise.
        self._copied: dict[str, int] = {}
        # The step each job caught up to that way. Its global weights are the
        # copy's older ones until that step closes, so they are no step's base.
        self._caught_up: dict[str, int] = {}
        # Each machine's measured seconds of compute per layer and token, by
        # (node, model, dtype, mode), from its stages' accounts (D100). In
        # memory like the credits, the store for surviving a restart.
        self._speeds: dict[tuple[str, str, str, str], float] = {}
        if store is not None:
            self._restore(store)
            self._speeds = store.speeds()

    @guarded
    def started_from_copy(self) -> None:
        """This queue's state is a copy another coordinator kept (D37), which
        can be behind its machines: `_sync_store` may catch a job up."""
        self._copied = {j: self.sync_step(job) for j, job in self._jobs.items()}

    @guarded
    def _restore(self, store: Store) -> None:
        """Bring back what was running when the process stopped.

        A job that was RUNNING stays RUNNING, which is not optimism. The data
        plane is peer to peer: stages talk to each other over their own sockets
        and only *report* to the orchestrator, so a run genuinely continues
        across an orchestrator restart and its next progress POST lands on a job
        that remembers it. If the workers really did die with it, the dispatcher
        notices the silence and fails the job with a reason.
        """
        for rec in store.load_jobs():
            row = rec["row"]
            job = Job(
                job_id=row["job_id"], model_name=row["model_name"],
                profile=rec["profile"], dtype=row["dtype"], seq_len=row["seq_len"],
                submitter_id=row["submitter_id"], pinned_first_k=row["pinned_first_k"],
                steps=row["steps"], microbatches=row["microbatches"],
                batch=row["batch"],
                gradient_checkpointing=bool(row["gradient_checkpointing"]),
                dataset_privacy=row["dataset_privacy"],
                tier1_only=bool(row["tier1_only"]),
                dataset=row["dataset"],
                generate=str(row.get("generate") or ""),
                eval_every=row["eval_every"],
                eval_batches=row["eval_batches"],
                recompute=row["recompute"],
                loss_chunk=row["loss_chunk"],
                boundary_codec=str(row.get("boundary_codec") or "none"),
                inner_moments=str(row.get("inner_moments") or "keep"),
                sync_codec=str(row.get("sync_codec") or "none"),
                sync_path=str(row.get("sync_path") or "hub"),
                adapt_rates=bool(row.get("adapt_rates", 1)),
                model_config=str(row.get("model_config") or ""),
                # `.get` for the reason spelled out below: the defaults are what
                # a job written before D21 ran as, so an older row restores to
                # the behaviour it actually had rather than failing the restore.
                mode=row.get("mode") or "lora",
                init=row.get("init") or "pretrained",
                optimizer=row.get("optimizer") or "adamw",
                sync_every=row["sync_every"],
                checkpoint_every=int(row.get("checkpoint_every") or DEFAULT_CHECKPOINT_EVERY),
                lr_schedule=str(row.get("lr_schedule") or "wsd"),
                decay_steps=int(row.get("decay_steps") or 0),
                warmup_steps=int(row.get("warmup_steps") or 0),
                lr=float(row["lr"]) if row.get("lr") is not None else 1e-3,
                weight_decay=float(row.get("weight_decay") or 0.0),
                lora_rank=int(row.get("lora_rank") or 8),
                lora_alpha=int(row.get("lora_alpha") or 16),
                lora_dropout=float(row.get("lora_dropout") or 0.0),
                outer_momentum=float(
                    row["outer_momentum"] if row.get("outer_momentum") is not None
                    else OUTER_MOMENTUM
                ),
                group_resume={
                    int(k): int(v)
                    for k, v in json.loads(row["group_resume"] or "{}").items()
                },
                group_restarts={
                    int(k): int(v)
                    for k, v in json.loads(row["group_restarts"] or "{}").items()
                },
                # `.get` rather than `row[...]`: a database written before these
                # columns existed is migrated to have them, but a row loaded
                # through any other path (a test fixture, a hand-built dict)
                # need not, and a restore that raises loses every job.
                group_skip={
                    int(k): int(v)
                    for k, v in json.loads(row.get("group_skip") or "{}").items()
                },
                group_rollbacks={
                    int(k): int(v)
                    for k, v in json.loads(row.get("group_rollbacks") or "{}").items()
                },
                group_spiked_at={
                    int(k): int(v)
                    for k, v in json.loads(row.get("group_spiked_at") or "{}").items()
                },
                corpus_windows=int(row.get("corpus_windows") or 0),
                corpus_seed=int(row.get("corpus_seed") or 0),
                corpus_name=str(row.get("corpus_name") or ""),
                # Restored rather than reset. `restarts` is a budget already
                # spent and `resume_step` is where the run got to; defaulting
                # them silently gives a restarted orchestrator a fresh restart
                # allowance and a resume point that means "from zero".
                restarts=int(row.get("restarts") or 0),
                resume_step=int(row["resume_step"]) if row.get("resume_step") is not None else -1,
                asleep_since=float(row.get("asleep_since") or 0.0),
                reason_at=float(row.get("reason_at") or 0.0),
                ledger=str(row.get("ledger") or ""),
                group_missed_syncs={
                    int(k): int(v)
                    for k, v in json.loads(row.get("group_missed_syncs") or "{}").items()
                },
                max_missed_syncs=int(row.get("max_missed_syncs") or 2),
                excused_groups={
                    int(x)
                    for x in json.loads(row.get("excused_groups") or "[]")
                },
                group_rates={
                    int(k): float(v)
                    for k, v in json.loads(row.get("group_rates") or "{}").items()
                },
                eval_loss=row.get("eval_loss"),
                eval_perplexity=row.get("eval_perplexity"),
                eval_accuracy=row.get("eval_accuracy"),
                eval_benchmarks=json.loads(row.get("eval_benchmarks") or "{}"),
                eval_unavailable=row.get("eval_unavailable"),
                evaluator=row.get("evaluator"),
                evaluator_assigned_at=float(row.get("evaluator_assigned_at") or 0.0),
                eval_deadline=float(row.get("eval_deadline") or 0.0),
                eval_candidates=json.loads(row.get("eval_candidates") or "[]"),
                state=JobState(row["state"]), reason=row["reason"],
                submitted_at=float(row.get("created_at") or 0.0),
                problem=json.loads(row.get("problem") or "{}"),
                plan=rec["plan"], warnings=rec["warnings"],
                progress=JobProgress.restore(
                    rec["stages"], rec["losses"], rec.get("eval_losses"),
                    rec.get("outputs"),
                ),
            )
            if job.state is JobState.RUNNING:
                # A fresh grace period rather than a judgement. After a restart
                # we genuinely do not know how long a stage has been quiet, and
                # the monotonic clock that would have told us has been reset.
                job.last_report_at = time.monotonic()
            self._jobs[job.job_id] = job
            # Seeded, not audited: coming back at `running` is not a transition
            # to `running`, and the line below records the restore itself.
            self._audited[job.job_id] = job.state
            # Likewise: a restored reason is not a new one.
            self._reasoned[job.job_id] = job.reason

        for row in store.credit_entries():
            self._credits.append(CreditEntry(
                entry_id=row["entry_id"], job_id=row["job_id"], node_id=row["node_id"],
                kind=row["kind"], flops=row["flops"], microbatches=row["microbatches"],
                credits=row["credits"], verified=bool(row["verified"]), at=row["at"],
            ))
        # A finished job with entries against it has been paid. Without this a
        # restart would settle every finished job a second time. Finished: a
        # running job is paid for the machines that left it as they leave, and
        # counting those as its settlement left the rest of its run unpaid
        # after any restart, as it did a revived job's (review, 2026-11-08).
        settled = {e.job_id for e in self._credits}
        for job in self._jobs.values():
            job.settled = job.state in TERMINAL and job.job_id in settled
            # Finished and never paid: the settlement's store write failed, or
            # the coordinator stopped between the two. Nothing else settles a
            # finished job, so this is the one chance (review, 2026-11-08).
            if job.state in TERMINAL and not job.settled and job.progress.stages:
                try:
                    self.settle(job)
                except Exception:  # noqa: BLE001 - a restart is not refused for it
                    log.error("a finished job could not be settled", job_id=job.job_id,
                              exc_info=True)
        log.info(
            "restored from store",
            jobs=len(self._jobs),
            running=sum(1 for j in self._jobs.values() if j.state is JobState.RUNNING),
            credit_entries=len(self._credits),
        )

    @guarded
    def _persist(
        self, job: Job, progress: bool = False, nodes: tuple[str, ...] | None = None,
    ) -> None:
        # Before the early return: a run with no store still has a history, and
        # the audit channel is where it lives. Every state change in this module
        # ends here, and so does the dispatcher's own - `_recover` sets the state
        # by hand and then persists - so one hook catches all of them.
        self._audit_transition(job)
        if self._reasoned.get(job.job_id) != job.reason:
            self._reasoned[job.job_id] = job.reason
            job.reason_at = time.time()
        if self.store is None:
            return
        self.store.save_job(job)
        if progress:
            self.store.save_progress(job, nodes)
        # Whoever was in it has left. A no-op after the first time.
        if job.state in TERMINAL:
            self.store.leave_job(job.job_id, time.time())

    @guarded
    def _audit_transition(self, job: Job, by: str | None = None) -> None:
        """Record a change of state, once, with who made it (F2).

        `by` is said where it is known: the operator's routes and a stage's
        report pass it. Otherwise a job's first state is the operator's, who
        submitted it, and every later one the dispatcher's, whose loop and
        planner make all the changes nobody asked for.
        """
        was = self._audited.get(job.job_id)
        if was is job.state:
            return
        self._audited[job.job_id] = job.state
        actor = by or ("operator" if was is None else "dispatcher")
        audit().info(
            "job state changed",
            job_id=job.job_id, was=was.value if was else "new", now=job.state.value,
            reason=job.reason, model=job.model_name, by=actor,
            steps_done=_steps_done(job), restarts=job.restarts,
            nodes=sorted(job.progress.stages),
        )
        at, left = time.time(), was.value if was else "new"
        if self.store is None:
            self._events.setdefault(job.job_id, []).append({
                "at": at, "was": left, "kind": job.state.value, "by": actor, "why": job.reason,
            })
        else:
            self.store.add_job_event(job.job_id, at, left, job.state.value, actor, job.reason)

    @guarded
    def timeline(self, job: Job) -> list[dict[str, Any]]:
        """A job's changes of state, oldest first: `{at, was, kind, by, why}`.

        `kind` is the state entered and `was` the one left ('new' for the
        first); `by` is 'operator', 'dispatcher' or a node id; `why` the job's
        reason as it stood. A job older than the record has none.
        """
        if self.store is None:
            return list(self._events.get(job.job_id, []))
        return self.store.job_events(job.job_id)

    @guarded
    def submit(
        self,
        model_name: str,
        profile: ModelProfile,
        *,
        dtype: str = "nf4",
        seq_len: int = 2048,
        submitter_id: str | None = None,
        pinned_first_k: int = 0,
        steps: int = 24,
        microbatches: int = 1,
        batch: int = 2,
        gradient_checkpointing: bool = False,
        dataset_privacy: str = "public",
        tier1_only: bool = False,
        dataset: str = "",
        generate: str = "",
        eval_every: int = 0,
        eval_batches: int = 4,
        recompute: str = "none",
        loss_chunk: int = 0,
        boundary_codec: str = "none",
        inner_moments: str = "keep",
        sync_codec: str = "none",
        sync_path: str = "hub",
        adapt_rates: bool = True,
        model_config: str = "",
        mode: str = "lora",
        init: str = "pretrained",
        optimizer: str = "adamw",
        sync_every: int = 0,
        max_missed_syncs: int = 2,
        lr_schedule: str = "wsd",
        decay_steps: int = 0,
        warmup_steps: int = 0,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        outer_momentum: float = OUTER_MOMENTUM,
        job_id: str | None = None,
        draft: bool = False,
    ) -> Job:
        """A new job, queued. With `draft`, the Job alone, kept nowhere: what
        `preview` is asked about (F8)."""
        job = Job(
            job_id=job_id or uuid.uuid4().hex[:12],
            model_name=model_name,
            profile=profile,
            dtype=dtype,
            seq_len=seq_len,
            submitter_id=submitter_id,
            pinned_first_k=pinned_first_k,
            steps=steps,
            microbatches=microbatches,
            batch=batch,
            gradient_checkpointing=gradient_checkpointing,
            dataset_privacy=dataset_privacy,
            dataset=dataset,
            generate=generate,
            eval_every=eval_every,
            eval_batches=eval_batches,
            recompute=recompute or ("block" if gradient_checkpointing else "none"),
            loss_chunk=loss_chunk,
            boundary_codec=boundary_codec,
            inner_moments=inner_moments,
            sync_codec=sync_codec,
            sync_path=sync_path,
            adapt_rates=adapt_rates,
            model_config=model_config,
            mode=mode,
            init=init,
            optimizer=optimizer,
            sync_every=sync_every,
            max_missed_syncs=max_missed_syncs,
            lr_schedule=lr_schedule,
            decay_steps=decay_steps,
            warmup_steps=warmup_steps,
            lr=lr,
            weight_decay=weight_decay,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            outer_momentum=outer_momentum,
            # A non-public dataset implies it. Stored rather than derived on
            # read, so the record says what was decided - and so an operator can
            # force lab-only for a public job too.
            tier1_only=tier1_only or dataset_privacy != "public",
            submitted_at=time.time(),
        )
        if draft:
            return job
        self._jobs[job.job_id] = job
        self._persist(job)
        log.info(
            "job submitted",
            job_id=job.job_id, model=model_name, dtype=dtype, seq_len=seq_len,
            steps=steps, batch=batch, microbatches=microbatches,
            recompute=gradient_checkpointing, submitter=submitter_id,
            pinned_first_k=pinned_first_k, dataset_privacy=job.dataset_privacy,
            tier1_only=job.tier1_only, dataset=job.dataset or "smoke-corpus",
        )
        return job

    @guarded
    def _note_speed(self, job: Job, node_id: str) -> None:
        """Keep what a finished stage measured: its compute seconds per layer
        and token, for this model, dtype and mode (D100).

        From the account (D38), so it is the stage's own arithmetic and not the
        links or the waits; per layer because the planner hands out layers, and
        per token so a run at another batch or length reads the same machine
        the same. A first or last stage's ends are charged to its layers.
        """
        sp = job.progress.stages.get(node_id)
        if sp is None or job.plan is None:
            return
        stage = next((st for g in job.plan.groups for st in g.stages if st.node_id == node_id), None)
        compute = sp.account.get("compute_s", 0.0)
        if stage is None or compute <= 0 or not sp.steps or sp.tokens_per_step <= 0:
            return
        rate = compute / (stage.num_layers * sp.steps * sp.tokens_per_step)
        key = (node_id, job.model_name, job.dtype, job.mode)
        self._speeds[key] = rate
        if self.store is not None:
            self.store.save_speed(*key, rate, time.time())
        log.info("speed measured", job_id=job.job_id, node_id=node_id, model=job.model_name,
                 dtype=job.dtype, mode=job.mode, s_per_layer_step=round(
                     rate * sp.tokens_per_step, 4), layers=stage.num_layers, steps=sp.steps)

    @guarded
    def speeds(self, job: Job) -> dict[str, float]:
        """Each machine's measured seconds of compute per layer for one step of
        `job`, where it has run this model at this dtype and mode (D100)."""
        tokens = max(job.microbatches, 1) * max(job.batch, 1) * max(job.seq_len, 1)
        return {
            node: rate * tokens for (node, model, dtype, mode), rate in self._speeds.items()
            if (model, dtype, mode) == (job.model_name, job.dtype, job.mode)
        }

    @guarded
    def _solve(self, job: Job, peers: list[Peer]) -> Plan:
        """The planner on `peers`, with everything about the job it sizes by.

        One call for admission, planning, the Tier 1 fallback and the dry run:
        `batch` once reached three of these and not the fourth, and that
        branch sized against weights alone - the 42% undercount, on the path
        taken when the pool has just shrunk and is least able to absorb it.
        """
        return solve(
            peers,
            self.registry.links(),
            job.profile,
            # The ports measured closed: without them every boundary was taken
            # to be openable, and a stage was placed across one that is not
            # and hung on connect (#34, review, 2026-11-08).
            ports=self.registry.ports(),
            seq_len=job.seq_len,
            submitter_id=job.submitter_id,
            pinned_first_k=job.pinned_first_k,
            batch=job.batch,
            microbatches=job.microbatches,
            recompute=job.recompute,
            loss_chunk=job.loss_chunk,
            tier1_only=job.tier1_only,
            # D21. A full-weight stage pays for gradients and optimiser
            # state; a LoRA stage does not.
            mode=job.mode,
            optimizer=job.optimizer,
            speeds=self.speeds(job),
        )

    @guarded
    def _held_elsewhere(self, job: Job) -> dict[str, str]:
        """Each machine holding a stage of another job, and that job's id.

        A machine runs one trainer, and the free memory it reports is the whole
        card until that trainer loads, so the planner on its own cannot see that
        a planned job has it. Two jobs submitted back to back were both planned
        on the same machines (BACKLOG D25); a machine polls for one assignment,
        so the other job waited out `start_within_s` and went to recovery.

        A machine running a finished job's benchmarks is held by that job too,
        for the few minutes it takes: left out of the plan rather than waited
        for, the next job that needed it was refused outright.
        """
        out: dict[str, str] = {}
        for other in self._jobs.values():
            if other.job_id == job.job_id:
                continue
            if other.state is JobState.DONE:
                self._check_evaluator_health(other)
                if other.evaluator and _evaluating(other):
                    out.setdefault(other.evaluator, other.job_id)
                continue
            if other.plan is None or other.state not in (
                JobState.PLANNED, JobState.RUNNING, JobState.DRAINING,
            ):
                for node in self._still_leaving(other):
                    out.setdefault(node, other.job_id)
                continue
            for group in other.plan.groups:
                for stage in group.stages:
                    out.setdefault(stage.node_id, other.job_id)
        return out

    @guarded
    def _still_leaving(self, job: Job) -> list[str]:
        """The machines of an ended `job` whose trainers may still hold their
        cards: those whose stage had loaded and that have not registered since
        it ended, for at most
        `LEAVING_S`. An agent registers again once its trainer has gone, so
        until then the free memory it last reported is the trainer's leftover.
        Without this, a job submitted ten seconds after another was cancelled
        was refused as too large for the pool (D115, 2026-11-09).
        """
        if job.plan is None or job.state not in TERMINAL or not job.reason_at:
            return []
        if time.time() - job.reason_at > LEAVING_S:
            return []
        held = {
            node for node, sp in job.progress.stages.items() if sp.state in HOLDING_STATES
        }
        return [
            node for node in dict.fromkeys(_plan_nodes(job.plan))
            if node in held and self.registry.registered_at(node) < job.reason_at
        ]

    @guarded
    def _as_if_free(self, job: Job, peers: list[Peer]) -> list[Peer]:
        """`peers` as they will be once every job holding them is done: each
        planned, running or draining job's footprint given back, as
        `credit_own_footprint` gives back a job's own.

        What admission sizes against (D16 asks whether Tier 1 can hold the job,
        not whether it can now), and what `_waits_for` asks. A machine running
        another job's trainer reports what that trainer left free, so against
        the pool as it reports, a second job was refused on the very machines
        it would have waited for.
        """
        for other in self._jobs.values():
            if other.job_id != job.job_id and other.state in (
                JobState.PLANNED, JobState.RUNNING, JobState.DRAINING,
            ):
                peers = credit_own_footprint(other, peers)
            elif other.job_id != job.job_id and other.state is JobState.DONE and _evaluating(other):
                # A finished job's benchmarks hold its evaluator's card, which
                # reports what they left free: uncredited, a job waiting for
                # that machine was refused on the next tick (2026-11-09).
                peers = self._credit_evaluation(other, peers)
            elif other.job_id != job.job_id and self._still_leaving(other):
                # Trainers still leaving an ended job hold what they held (D115).
                peers = credit_own_footprint(other, peers)
        return credit_own_footprint(job, peers)

    @guarded
    def _advice(self, job: Job, plan: Plan) -> list[str]:
        """What a submission should be told that does not stop it from running."""
        said = self._slow_half_precision(job, plan)
        past = _past_trained_positions(job)
        return [*said, past] if past else said

    @guarded
    def _slow_half_precision(self, job: Job, plan: Plan) -> list[str]:
        """For a float16 job, one line per card in `plan` with no tensor cores,
        whose float16 matmuls ran at a quarter of bfloat16's speed on node-b
        (0.42 against 1.65 TFLOPS; a pipeline step 39.3 s against 11.0, D99).
        The name is the test because the compute capability is not one: an RTX
        20-series card is sm_75 too, and has them."""
        said: list[str] = []
        if job.dtype != "float16":
            return said
        for node in dict.fromkeys(_plan_nodes(plan)):
            rep = self.registry.report(node)
            gpu = rep.gpu_name if rep is not None else ""
            if _NO_TENSOR_CORES.search(gpu):
                said.append(
                    f"{node}'s {gpu} has no tensor cores, so float16 is its slow precision; "
                    f"bfloat16 ran about four times faster on one"
                )
        return said

    @guarded
    def _credit_evaluation(self, job: Job, peers: list[Peer]) -> list[Peer]:
        """Give the evaluator back what `job`'s evaluation holds on it, no more
        than its card."""
        rep = self.registry.report(job.evaluator or "")
        total = rep.vram_total_gb if rep is not None and rep.vram_total_gb else 0.0
        out = []
        for p in peers:
            if p.node_id == job.evaluator:
                free = p.vram_free_gb + eval_bytes(job) / 1e9
                p = dataclasses.replace(p, vram_free_gb=min(free, total) if total else free)
            out.append(p)
        return out

    @guarded
    def _waits_for(
        self, job: Job, now: float | None, avoid: set[str], held: dict[str, str],
    ) -> tuple[str, dict[str, str], Plan] | None:
        """Whether `job` fits once the machines in `held` are free: why it
        waits, as its reason and its problem, and the plan it would get then.
        None when it would not fit then either, which is a refusal.

        The same two tries as `plan`, everyone and then Tier 1 alone, with only
        `avoid` left out.
        """
        if not held:
            return None
        for offered in (self.registry.dispatchable_peers(now), self.registry.tier1_peers(now)):
            try:
                plan = self._solve(job, [
                    p for p in self._as_if_free(job, offered) if p.node_id not in avoid
                ])
            except TopologyError:
                continue
            wanted = sorted(set(_plan_nodes(plan)) & set(held))
            if not wanted:
                return None
            holders = sorted({held[n] for n in wanted})
            reason = (
                f"waiting for {listed('machine', wanted)}, which "
                f"{listed('job', holders)} {'holds' if len(holders) == 1 else 'hold'}"
            )
            return reason, problems.say(
                "job-waits-for-machines", machines=", ".join(wanted),
            ), plan
        return None

    @guarded
    def _wait(self, job: Job, reason: str, problem: dict[str, str], soft: bool) -> Job:
        """Leave `job` to be planned on a later tick, because what it needs
        another job holds. Not a refusal: the dispatcher asks again each tick.

        ADMITTED unless `soft`, which leaves a hibernating job asleep. A job
        being re-planned keeps its old plan here, and nothing hands out an
        admitted job's plan; the dispatcher, which re-plans those, puts it
        to sleep instead (`Dispatcher._hibernate`).
        """
        changed = job.reason != reason or (not soft and job.state is not JobState.ADMITTED)
        job.reason = reason
        job.problem = {"reason": reason, **problem}
        if not soft:
            job.state = JobState.ADMITTED
        if changed:
            self._persist(job)
            log.info("job waits for machines another job holds", job_id=job.job_id, why=reason)
        return job

    @staticmethod
    def _no_longer_waiting(job: Job) -> None:
        """A job placed after `_wait` says so, rather than still waiting."""
        if job.problem.get("code") == "job-waits-for-machines":
            job.reason = "placed once machines it waited for came free"
            job.problem = {}
        elif job.problem.get("code") == "job-measures-links":
            job.reason = "placed once its links were measured, or it had waited long enough"
            job.problem = {}

    @guarded
    def _checkpoint_readings(self, job: Job) -> tuple[float, float]:
        """What the launch now ending measured, for sizing the next (T14b).

        Seconds per step, as the slowest group's median update, and checkpoint
        bytes per layer, weights and moments, from the shards the stages last
        sent. Zeros where nothing has been measured. Read before a re-plan
        forgets the outgoing stages.
        """
        pace = self._group_update_ms(job)
        step_s = max(pace.values()) / 1000.0 if pace else 0.0
        if self.store is None or job.plan is None:
            return step_s, 0.0
        layers = {s.node_id: s.num_layers for g in job.plan.groups for s in g.stages}
        sent: dict[str, int] = {}
        for kind in ("adapter", "optimizer"):
            for r in self.store.adapter_meta(job.job_id, kind):
                sent[r["node_id"]] = sent.get(r["node_id"], 0) + int(r["bytes"] or 0)
        held = [(b, layers[n]) for n, b in sent.items() if layers.get(n, 0) > 0 and b > 0]
        per_layer = sum(b for b, _ in held) / sum(n for _, n in held) if held else 0.0
        return step_s, per_layer

    @guarded
    def _size_checkpoints(self, job: Job, plan: Plan, readings: tuple[float, float]) -> None:
        """One checkpoint interval for every stage of this launch (T14b).

        Twenty steps for every job wrote a 1-2B stage's weights and moments,
        gigabytes, faster than Wi-Fi could send them. Daly's optimum from what
        the last launch measured: the step time, and a checkpoint's cost as
        the slowest stage's share sent over its measured uplink, against how
        long the group keeps its machines (`group_mtbf_s`). Decided here and
        not by each trainer, because stages that chose differently could hold
        no step in common among the two shards each keeps, and a group is
        recoverable only at one. A job with an outer sync keeps the default:
        a resume at a sync takes its moments from the checkpoint before it.
        A launch with nothing measured keeps what the last one was sized to,
        which for a first launch is the default: a wake after a night (an
        uplink is fresh for 6 h), a coordinator restart (step times are held
        in memory) and a recovery before a step was reported have no
        readings, and went back to 20 from every morning.
        """
        step_s, per_layer = readings
        was = job.checkpoint_every
        if job.sync_every > 0 or job.mode == "generate":
            job.checkpoint_every = DEFAULT_CHECKPOINT_EVERY
        elif step_s <= 0 or per_layer <= 0:
            pass
        else:
            cost_s, mtbf_s = 0.0, math.inf
            for g in plan.groups:
                tiers = []
                for st in g.stages:
                    report = self.registry.report(st.node_id)
                    tiers.append(report.tier if report is not None else 2)
                    mb_s = self.registry.uplink_of(st.node_id)
                    if mb_s:
                        cost_s = max(cost_s, per_layer * st.num_layers / (mb_s * 1e6))
                mtbf_s = min(mtbf_s, group_mtbf_s(tiers))
            if cost_s > 0:
                job.checkpoint_every = checkpoint_interval(
                    DEFAULT_CHECKPOINT_EVERY, step_s, cost_s,
                    mtbf_s if math.isfinite(mtbf_s) else 0.0,
                )
        if job.checkpoint_every != was:
            log.info("checkpoint interval sized", job_id=job.job_id,
                     every=job.checkpoint_every, was=was, step_s=round(step_s, 2),
                     mb_per_layer=round(per_layer / 1e6, 1))

    @guarded
    def _links_to_measure(
        self, job: Job, plan: Plan, now: float | None = None, *, fresh: bool = False,
    ) -> list[tuple[str, str]]:
        """The boundaries of a first plan nobody has measured, while it may wait (S11).

        A job submitted as its machines join was planned before any of them
        had probed the others, and two laptops on Wi-Fi with client isolation
        got a boundary that could never connect. Each worker probes its idle
        peers every minute, so a job's first plan waits up to `LINK_WAIT_S` for
        that, and after it is placed on what is known, with the warning. Only
        the first: a re-plan of a running job is a recovery, and waiting there
        is time the pool is not training. And only for a pair one of whose
        machines is probing (`WorkerRegistry.probing`): a measurement nobody
        will take is not worth two minutes.
        """
        if job.plan is not None or not plan.has_unmeasured_links:
            return []
        if not fresh and time.time() - job.submitted_at >= LINK_WAIT_S:
            return []
        links = self.registry.links()
        return [
            (a.node_id, b.node_id)
            for g in plan.groups if g.slowest_link_mb_s <= 0 and len(g.stages) > 1
            for a, b in itertools.pairwise(g.stages)
            if (a.node_id, b.node_id) not in links and (b.node_id, a.node_id) not in links
            and (self.registry.probing(a.node_id, now) or self.registry.probing(b.node_id, now))
        ]

    @staticmethod
    def _links_said(pairs: list[tuple[str, str]]) -> tuple[str, dict[str, str]]:
        """Why a job waits for `pairs`, and the problem that says so (S11)."""
        said = ", ".join(f"{a} and {b}" for a, b in pairs)
        return (f"waiting for the links between {said} to be measured",
                problems.say("job-measures-links", pairs=said))

    @guarded
    def _wait_for_links(self, job: Job, pairs: list[tuple[str, str]]) -> Job:
        """Leave `job` admitted while its machines measure `pairs` (S11)."""
        reason, problem = self._links_said(pairs)
        changed = job.reason != reason or job.state is not JobState.ADMITTED
        job.reason = reason
        job.problem = {"reason": reason, **problem}
        job.state = JobState.ADMITTED
        if changed:
            self._persist(job)
            log.info("job waits for its links to be measured", job_id=job.job_id, why=reason)
        return job

    @guarded
    def preview(self, job: Job, now: float | None = None) -> dict[str, Any]:
        """What `admit` and then `plan` would decide for `job` now, deciding
        nothing (F8): no job is kept, no state changes, nothing is audited.

        `{fits, waits, reason, problem, plan, warnings, credits}`: `plan` the
        Plan it would get, or None; `reason` and `problem` what a refusal would
        say, word for word; `credits` D22's estimate on the Tier 1 plan
        admission checks a balance against, or None when there is none. `waits`
        when it fits only on machines another job holds: `plan` is the one it
        gets once they are free, and `reason` and `problem` say so (`_wait`).

        The same steps in the same order as `admit` and `plan`, through the
        same `_solve`, `_disk_shortfall` and credit floor; the tests hold the
        two to the same answer. A change to either is a change to this.
        """
        def no(
            reason: str, said: dict[str, str] | None, credits: float | None = None,
        ) -> dict[str, Any]:
            return {"fits": False, "waits": False, "reason": reason, "problem": said,
                    "plan": None, "warnings": [], "credits": credits}

        anchors = self.registry.tier1_peers(now)
        if not anchors:
            return no("no Tier 1 machine is online to anchor the job",
                      problems.say("job-needs-lab"))
        try:
            anchored = self._solve(job, self._as_if_free(job, anchors))
        except TopologyError as exc:
            return no(f"Tier 1 alone cannot hold this job: {exc}", _said(exc))
        owed = estimate_credits(job, anchored)
        if job.submitter_id:
            have = self.balance_of(job.submitter_id)
            floor = -abs(self.max_overdraft)
            if have - owed < floor:
                return no((
                    f"{INSUFFICIENT_CREDIT}: {job.submitter_id} holds "
                    f"{have:.3f} and this job costs about {owed:.3f}, which is "
                    f"past the {floor:.3f} overdraft floor"
                ), problems.say(
                    "job-no-credit", who=job.submitter_id, have=f"{have:.2f}", cost=f"{owed:.2f}",
                ), owed)

        # An evaluator is among `held`: waited for, not left out.
        avoid: set[str] = set()
        held = self._held_elsewhere(job)
        peers = [
            p for p in credit_own_footprint(job, self.registry.dispatchable_peers(now))
            if p.node_id not in avoid and p.node_id not in held
        ]
        try:
            plan = self._solve(job, peers)
            warnings = [*plan.warnings, *self._advice(job, plan)]
        except TopologyError as exc:
            try:
                plan = self._solve(job, [
                    p for p in credit_own_footprint(job, self.registry.tier1_peers(now))
                    if p.node_id not in avoid and p.node_id not in held
                ])
            except TopologyError as anchor_exc:
                waits = self._waits_for(job, now, avoid, held)
                if waits is not None:
                    reason, said, later = waits
                    return {"fits": True, "waits": True, "reason": reason, "problem": said,
                            "plan": later, "credits": owed,
                            "warnings": [*later.warnings, *self._advice(job, later)]}
                return no(f"nothing left that can hold this job: {anchor_exc}",
                          _said(anchor_exc), owed)
            warnings = [*plan.warnings, f"planned on Tier 1 alone: {exc}",
                        *self._advice(job, plan)]
        else:
            short, said = self._disk_shortfall(job, plan)
            if short:
                return no(short, said or None, owed)
            # As a submission now would: it waits while its links are measured.
            if pairs := self._links_to_measure(job, plan, now, fresh=True):
                reason, problem = self._links_said(pairs)
                return {"fits": True, "waits": True, "reason": reason, "problem": problem,
                        "plan": plan, "warnings": warnings, "credits": owed}
        return {"fits": True, "waits": False, "reason": "", "problem": None, "plan": plan,
                "warnings": warnings, "credits": owed}

    @guarded
    def idle_reasons(self, views: list[WorkerView]) -> dict[str, str | None]:
        """Why each machine has no work, by node id (F20; `IDLE_REASONS`).

        Read only: it asks the jobs as they stand and decides nothing, and it
        reads evaluators off the jobs rather than through `evaluators()`, which
        checks their health as it goes. "too-little-memory" is the planner's
        own arithmetic (`Peer.usable_gb` against a stage's `bytes_required`),
        against the smallest stage of any job running or planned.
        """
        working = [j for j in self._jobs.values()
                   if j.state in (JobState.PLANNED, JobState.RUNNING, JobState.DRAINING)]
        waiting = [j for j in self._jobs.values()
                   if j.state in (JobState.QUEUED, JobState.ADMITTED, JobState.HIBERNATING)]
        held = {s.node_id for j in working if j.plan for g in j.plan.groups for s in g.stages}
        held |= {
            j.evaluator for j in self._jobs.values()
            if j.state is JobState.DONE and j.evaluator
            and not j.eval_benchmarks and not j.eval_unavailable
        }
        smallest = min(
            (s.bytes_required for j in working if j.plan for g in j.plan.groups for s in g.stages),
            default=0,
        )
        grows = any(j.mode != "generate" and j.sync_every > 0 for j in working)
        out: dict[str, str | None] = {}
        for v in views:
            node = v.report.node_id
            if node in held:
                out[node] = None
            elif not v.dispatchable:
                aside = v.yield_reason.split(",") if v.yield_reason else []
                out[node] = (
                    "paused" if "paused" in aside
                    else "stepped-aside" if v.health.value == "yielded" else "unwell"
                )
            elif not working and not waiting:
                out[node] = "no-job"
            elif working and Peer(
                node_id=node, tier=v.report.tier, vram_free_gb=v.report.vram_free_gb,
                tflops=v.report.tflops,
            ).usable_gb * 1e9 < smallest:
                out[node] = "too-little-memory"
            elif grows or (waiting and not working):
                out[node] = "standing-by"
            else:
                out[node] = "excluded"
        return out

    @guarded
    def admit(self, job: Job, now: float | None = None) -> Job:
        """D16: size against Tier 1 alone, ignoring whoever happens to be online."""
        anchors = self.registry.tier1_peers(now)
        if not anchors:
            return self._reject(
                job, "no Tier 1 machine is online to anchor the job",
                problems.say("job-needs-lab"),
            )
        try:
            anchored = self._solve(job, self._as_if_free(job, anchors))
        except TopologyError as exc:
            return self._reject(job, f"Tier 1 alone cannot hold this job: {exc}", _said(exc))

        # D22. What it will cost, against what the submitter has.
        #
        # Here rather than at the API, because this is the only place a plan
        # exists before the job runs - the estimate needs the stages, and the
        # stages are what `solve` just produced. An anonymous job is unmetered
        # and exempt: `meter` debits nobody without a `submitter_id`, so there is
        # no balance for a guard to check and refusing one would block the smoke
        # tests and lab infrastructure that run without an identity.
        if job.submitter_id:
            owed = estimate_credits(job, anchored)
            have = self.balance_of(job.submitter_id)
            floor = -abs(self.max_overdraft)
            if have - owed < floor:
                return self._reject(job, (
                    f"{INSUFFICIENT_CREDIT}: {job.submitter_id} holds "
                    f"{have:.3f} and this job costs about {owed:.3f}, which is "
                    f"past the {floor:.3f} overdraft floor"
                ), problems.say(
                    "job-no-credit", who=job.submitter_id, have=f"{have:.2f}", cost=f"{owed:.2f}",
                ))
        job.state = JobState.ADMITTED
        job.reason = f"anchored on {counted(len(anchors), 'Tier 1 machine')}"
        self._persist(job)
        log.info("job admitted", job_id=job.job_id, anchors=len(anchors))
        return job

    @guarded
    def plan(
        self, job: Job, now: float | None = None, avoid: set[str] | None = None,
        soft: bool = False,
    ) -> Job:
        """Plan against everyone dispatchable, which is where Tier 2 helps.

        `avoid` leaves out machines that are answering but should not be given
        this job again - a stage whose trainer just died on them. The machine is
        healthy, which is exactly why the registry still offers it and why a
        re-plan would otherwise put the job straight back where it broke.

        `soft` makes "cannot be placed" a fact about *now* rather than a verdict
        on the job. Every other caller is asking a question whose answer is
        final: a submission that will not fit is refused, and a recovery that
        finds nothing left has run out of pool. Waking a hibernating job is the
        one caller for which it is neither - at eight in the morning one laptop
        is on and the job wants five - so the reason is recorded and the state
        left alone, and it is asked again on the next tick. Rejecting there
        would settle the job and make it terminal, which is a night's work
        thrown away because somebody arrived early.
        """
        if job.state is JobState.QUEUED:
            self.admit(job, now)
        if job.state is JobState.REJECTED:
            return job

        avoid = set(avoid or ())
        # A machine is in one job at a time (BACKLOG D25): what another holds,
        # a finished job's evaluator included, is not offered, and a job that
        # fits only with it waits for it.
        held = self._held_elsewhere(job)
        peers = [
            p for p in credit_own_footprint(job, self.registry.dispatchable_peers(now))
            if p.node_id not in avoid and p.node_id not in held
        ]
        alone = ""
        try:
            plan, slow = self._fast_enough(
                job, peers, lambda some: self._solve(job, some), keep_slow=True,
            )
        except TopologyError as exc:
            # Admission proved Tier 1 alone worked *when it ran*, so a failure
            # here is usually about the wider pool. Usually: a job being
            # re-planned after a machine went away skips admission, and the
            # anchor set may have shrunk since. The fallback is therefore tried
            # rather than assumed, because letting the solver's exception escape
            # turns a pool that got smaller into a 500.
            try:
                plan, slow = self._fast_enough(job, [
                    p for p in credit_own_footprint(job, self.registry.tier1_peers(now))
                    if p.node_id not in avoid and p.node_id not in held
                ], lambda some: self._solve(job, some), keep_slow=True)
            except TopologyError as anchor_exc:
                waits = self._waits_for(job, now, avoid, held)
                if waits is not None:
                    reason, said, _ = waits
                    return self._wait(job, reason, said, soft)
                return self._refuse(
                    job, f"nothing left that can hold this job: {anchor_exc}", soft,
                    _said(anchor_exc),
                )
            # And from here the same as any plan: it returned early, so a job
            # planned this way got no outer sync between its groups, could
            # never grow, and was not checked for the disk a pre-train's
            # weights need here (review, 2026-11-08).
            alone = f"planned on Tier 1 alone: {exc}"
            log.warning(
                "job planned on Tier 1 alone",
                job_id=job.job_id, why=str(exc),
                groups=plan.num_groups, stages_per_group=plan.stages_per_group,
                nodes=_plan_nodes(plan),
            )

        short, said = self._disk_shortfall(job, plan)
        if short:
            return self._refuse(job, short, soft, said)
        if not soft and (unmeasured := self._links_to_measure(job, plan, now)):
            return self._wait_for_links(job, unmeasured)

        readings = self._checkpoint_readings(job)
        self._settle_outgoing(job)
        job.plan = plan
        job.state = JobState.PLANNED
        # DiLoCo averages from a second group on. Set here rather than at
        # submit because how many groups a job gets is the planner's answer,
        # not the submitter's.
        #
        # **And for one group when it is a LoRA.** A new group is admitted
        # only at an outer close (D17), so a job that never syncs never grows:
        # one anchored by a single Tier 1 machine left every laptop idle for
        # good, which is the opposite of D16's "accelerated when Tier 2
        # students are online" and exactly the pilot's shape (the 2026-09-30
        # rehearsal). A lone group's sync is its adapter up and back, a few
        # megabytes; a pre-train's is a whole model, so there it stays opt-in.
        # Not for generation: there are no weights to average, and the missed-
        # sync accounting would excuse a group for answering prompts.
        if (job.sync_every <= 0 and job.mode != "generate"
                and (plan.num_groups > 1 or job.mode == "lora")):
            job.sync_every = DEFAULT_SYNC_EVERY
        self._size_checkpoints(job, plan, readings)
        warnings = list(plan.warnings)
        if plan.has_unmeasured_links:
            # Worth saying out loud. Spike 1 showed hardware does not predict
            # link quality, so an unplanned-for slow hop is entirely possible
            # and the estimated boundary time is meaningless until measured.
            warnings.append(
                "some links between assigned peers have never been measured; "
                "the boundary time for this plan is unknown, not zero"
            )
        warnings.extend(f"left out: {s.said(n)}" for n, s in sorted(slow.items()))
        if alone:
            warnings.append(alone)
        unpinned = _unpinned_hub_dataset(job)
        if unpinned and plan.num_groups > 1:
            # Each group's first stage may build the corpus, and a Hub dataset
            # with no revision is whatever the Hub serves that day: two builds
            # a commit apart give different windows at the same positions, and
            # nothing notices when their counts agree (T27, data review,
            # 2026-11-08).
            warnings.append(
                f"{unpinned} names no revision, so machines that build it on different "
                f"days may train on different data; name a revision to pin it"
            )
        warnings.extend(self._advice(job, plan))
        job.warnings = tuple(warnings)
        self._no_longer_waiting(job)
        self._register_stages(job)
        log.info(
            "job planned",
            job_id=job.job_id, groups=plan.num_groups,
            stages_per_group=plan.stages_per_group, nodes=_plan_nodes(plan),
            layers=_plan_layers(plan),
            unmeasured_links=plan.has_unmeasured_links,
            warnings=len(warnings),
            # How close the tightest stage came to not fitting. This is what
            # decides the shape: a stage that needs one more byte than its card
            # has forces another stage per group, which is one fewer group, and
            # below two groups there is no outer sync. On this pool the whole
            # difference between `batch: 3` and `batch: 4` at 360M was 50 MB on
            # one card - two groups with DiLoCo, or one pipeline without it -
            # and nothing anywhere said so.
            **_tightest(plan),
        )
        return job

    @guarded
    def _settle_outgoing(self, job: Job) -> None:
        """Pay the stages a re-plan is about to replace, and forget them.

        Under the plan they ran in, since the meter reads each stage's layers
        from it. A re-plan swaps the whole stage set - every morning wake,
        every whole-job recovery - and a stage replaced unpaid was never paid:
        in the 2026-09-30 pilot rehearsal a laptop that trained through two
        days earned nothing.
        """
        outgoing = list(job.progress.stages)
        if not outgoing:
            return
        worked = {n for n, s in job.progress.stages.items() if s.first_step >= 0}
        self.settle_departed(job, worked)
        if self.store is not None:
            self.store.delete_stages(job.job_id, outgoing)

    @guarded
    def _register_stages(self, job: Job) -> None:
        """Name the stages a plan created, before any of them has spoken.

        Weight loading is the slowest part of a cold start, so without this the
        dashboard shows an empty job for the minute that takes and a user cannot
        tell a slow start from a dead one.
        """
        # The curves belong to the job, not to the machines that happened to be
        # holding it. A re-plan replaces the stages; wiping the loss history
        # with them would make a recovered job look like a new one and lose the
        # only record that the first attempt happened.
        losses, evals = job.progress.losses, job.progress.eval_losses
        # Only `plan` calls this, and a whole-job plan numbers its groups
        # afresh: a point one group of the old plan was to resume at, skip
        # from or roll back past names nothing in this one, and it outranked
        # the job's own resume step (a wake at 1420 handed a group step 20).
        job.group_resume.clear()
        job.group_skip.clear()
        job.group_spiked_at.clear()
        # And every other thing kept by group number: a group excused the
        # evening before was born excused at the wake, its syncs were counted
        # as missed and the job ended at the other group's last step (review,
        # 2026-11-08).
        # And every lease, whole: each was sized at a rate just cleared and read
        # from a boundary the new plan does not start at. Duplicate over gap,
        # which is D25's trade (review, 2026-11-08).
        led = self.ledger_for(job)
        if led is not None:
            for gid in sorted({x.group_id for x in led.outstanding.values()}):
                self.release_lease(job, gid)
        job.excused_groups.clear()
        job.group_missed_syncs.clear()
        job.group_rates.clear()
        job.group_restarts.clear()
        job.group_rollbacks.clear()
        job.reseeded_groups.clear()
        before = set(job.progress.stages)
        job.progress = JobProgress()
        job.progress.losses = losses
        job.progress.eval_losses = evals
        for a in assignments_for_plan(job, self.registry):
            job.progress.track(a.node_id, a.group_id, a.stage_index)
        job.progress.relaunched = before & set(job.progress.stages)
        self._persist(job, progress=True)

    @guarded
    def record_progress(
        self, job: Job, node_id: str, events: list[dict[str, object]],
        at: float | None = None,
    ) -> int:
        """Fold a worker's forwarded trainer output into the job. Returns applied count.

        The job state follows the reports rather than leading them. An error from
        any stage stops the job, because a pipeline missing a stage computes
        nothing, and once failed it is terminal: a later `done` from a stage that
        had already flushed must not walk a failed job back to complete.

        An error does **not** go terminal while there is a checkpoint to resume
        from. It used to, and that made every recovery in D13 unreachable for
        every failure that actually happens. `worker/trainer.py` catches each
        exception and forwards `event: error` before re-raising, so CUDA OOM, a
        peer socket closing, a bad tensor and a disk error all arrived here and
        were failed and settled before `Dispatcher.tick` - which skips terminal
        jobs - ever looked. What was left firing was a machine that goes silent
        without its supervisor forwarding anything, which is a closed laptop lid.
        Reproduced with a spare machine idle and a complete step-40 checkpoint:
        `restarts` stayed at 0 and three ticks recovered nothing.

        The restart cap is not consulted here. `_recover` owns it, and refuses,
        and the dispatcher fails the job then - with a reason that has been
        through a recovery attempt rather than one that assumed it was pointless.
        """
        # A machine re-placed in this job speaks for its new stage only once it
        # has fetched it; until then it is the old launch's trainer (D102), and
        # it is told it holds no stage, which stops that trainer.
        if node_id in job.progress.relaunched and job.state not in TERMINAL:
            raise KeyError(node_id)
        events = [clean_event(e) for e in events]
        # Only a group's first stage reads the corpus, and only one of this
        # job's: folded before `_apply` refused the stranger, a laptop in no
        # job named a private job's corpus first, and the first name wins
        # (input review, 2026-11-09).
        reader = job.progress.stages.get(node_id)
        for e in events:
            if e.get("event") == "corpus" and reader is not None and reader.stage_index == 0:
                self.note_corpus(job, dict(e))
                self._carve_unleased(job, node_id, dict(e))
        applied = sum(1 for e in events if self._apply(job, node_id, e))
        if applied:
            job.last_report_at = time.monotonic() if at is None else at
            job.progress.stages[node_id].heard_at = time.time()
            if any(e.get("event") == "done" for e in events):
                self._note_speed(job, node_id)
        if job.state in TERMINAL:
            return applied
        was = job.state
        if job.progress.failed and not job.serves and self.checkpoint_step(job) < 0:
            # Before there is anything to resume from, a group that never
            # stepped is dropped and the groups training go on (D114, D43);
            # its failure used to fail them too.
            self._drop_unstarted_groups(job)
        if job.progress.failed and (
            job.serves or self.checkpoint_step(job) >= 0
            or (job.progress.machines_at_fault and not job.progress.trained)
        ):
            # Leave it RUNNING. The dispatcher sees the errored stage on its
            # next pass, re-plans onto whoever is left, and resumes. With no
            # checkpoint there is nothing to resume from and failing now is the
            # honest answer, which is the branch below. A served model needs
            # none: a new placement loads the base weights it was serving (I3).
            # Nor does a plan nobody has trained on whose stage broke on its
            # machine, which loses nothing: a card that needed a reset failed
            # a fresh plan at once, though a spare could have run it (2026-11-05).
            log.warning(
                "stage reported an error; leaving it to the dispatcher to recover",
                job_id=job.job_id, node_id=node_id,
                checkpoint_step=self.checkpoint_step(job),
                error=next(
                    (s.error for s in job.progress.stages.values() if s.state == "error"), ""
                ),
            )
        elif job.progress.failed:
            job.state = JobState.FAILED
            job.reason = next(
                (s.error for s in job.progress.stages.values() if s.state == "error"), ""
            )
            log.error(
                "job failed", job_id=job.job_id, node_id=node_id, reason=job.reason,
                restarts=job.restarts, checkpoint_step=self.checkpoint_step(job),
            )
        elif self._rest_done(job):
            self._complete(job)
        elif job.progress.started and job.state not in (JobState.DRAINING, JobState.HIBERNATING):
            # Draining is a state a report does not overrule. It is a
            # statement about the room - more than half of this job's machines
            # left at once - and a survivor still stepping is not evidence
            # against it. Without this the state would last until the next
            # progress POST, which is milliseconds, and the dispatcher would
            # re-decide it on every tick for as long as the exodus lasted.
            #
            # Nor is hibernating: a job wakes when the dispatcher plans it, and
            # a stage of the plan it slept on is no longer training it. A stuck
            # trainer's agent sends keepalives, and one woke the job (round 7,
            # 2026-11-07), so the reply never said it slept, the agent never
            # stopped the trainer (D28), and the job stalled and slept again.
            job.state = JobState.RUNNING
            if was is not JobState.RUNNING:
                log.info("job running", job_id=job.job_id, first_report_from=node_id)
        # Whatever changed, the report did, and the stage that sent it is named.
        self._audit_transition(job, by=node_id)
        if job.state in TERMINAL:
            self.settle(job)
        # What a report changed and nothing else: a keepalive rewrote every
        # stage row, every curve point and every answer, under the lock (D13).
        if applied or job.state is not was:
            self._persist(job, progress=bool(applied),
                          nodes=None if job.state is not was else (node_id,))
        return applied

    @guarded
    def _drop_unstarted_groups(self, job: Job) -> bool:
        """Drop every errored group that never reported a step, while another
        group is still in the run, stepping or still loading (D114, D43).
        Returns whether any was dropped.

        A group that never started has lost nothing and holds nothing the
        others need, so it leaves as a group that misses its outer syncs
        does (`drop_group`), its machines are told they hold no stage, and the
        job goes on. One that has trained and then broke is a group failure,
        answered by recovery or by the job's own failure as before.
        """
        if job.plan is None or len(job.plan.groups) < 2:
            return False
        by_group: dict[int, list[StageProgress]] = {}
        for stage in job.progress.stages.values():
            by_group.setdefault(stage.group_id, []).append(stage)
        errored = {g for g, stages in by_group.items() if any(s.state == "error" for s in stages)}
        unstarted = {g for g in errored if all(s.step < 0 for s in by_group[g])}
        # Not only one that has stepped: on one machine a broken copy of the
        # weights fails in seconds, before the healthy group's first step, and
        # the job failed whole (chaos scenario 13, 2026-12-08).
        left = [g for g in by_group if g not in errored]
        if not unstarted or unstarted != errored or not left:
            return False
        for g in sorted(unstarted):
            why = next((s.error for s in by_group[g] if s.state == "error"), "")
            self.drop_group(job, g, why=f"it failed before its first step: {why}"[:300])
        return True

    @guarded
    def _disk_shortfall(self, job: Job, plan: Plan) -> tuple[str, dict[str, str]]:
        """Why this job will not fit the orchestrator's disk, or "" if it will.

        A full-weight job keeps, per outer step: one shard per stage, one sync
        shard per stage, the global weights, the momentum at float32 whatever
        the weights are, and a frozen resume point. That is about `2G + 4`
        models. At three groups and a 2B model in bfloat16 it is 40 GB, which is
        all of node-c's free space.

        Checked because nothing else does. `MAX_ADAPTER_BYTES` used to be sized
        by the orchestrator's *memory*, and now that every path streams it is
        sized by disk - which moves the failure from an OOM to a disk-full error
        partway through a run, after hours of GPU time. `provision` refuses a
        worker below 12 GB free; nothing refused a job.

        Zero for a LoRA job: its shards are adapters, tens of megabytes against
        a model, so the estimate would be noise and the refusal would be wrong.
        """
        if job.mode != "pretrain" or self.store is None:
            return "", {}
        wb = job.profile.weight_bytes_per_param
        if wb <= 0:
            return "", {}     # a profile with no parameter size cannot be estimated
        params = job.profile.trainable_params(
            0, job.profile.num_layers, embedding=True, head=True
        )
        model = params * wb
        # Momentum is float32 whatever the weights are: it is the buffer that
        # has to accumulate small values, and rounding it to the weights'
        # precision each outer step discards what it exists to accumulate.
        need = int((2 * plan.num_groups + 3) * model + params * 4)
        try:
            free = shutil.disk_usage(Path(self.store.path).resolve().parent).free
        except OSError:
            return "", {}     # nothing to measure; not a reason to refuse
        if need <= free * DISK_HEADROOM:
            return "", {}
        short = (
            f"needs about {need / 1e9:.1f} GB of orchestrator disk and only "
            f"{free / 1e9:.1f} GB is free. A full-weight run keeps a shard and a "
            f"sync shard per stage, the global weights, the momentum at float32 "
            f"and a resume point - about {2 * plan.num_groups + 4} models at "
            f"{counted(plan.num_groups, 'group')}. Free space, or plan fewer groups."
        )
        # What a person can give back from the pool itself: the files of jobs
        # that ended, which a rejected or failed one keeps for a week (D119).
        ended = self.ended_bytes()
        if ended:
            held = f"{sum(ended.values()) / 1e9:.1f} GB"
            names = ", ".join(sorted(ended, key=ended.__getitem__, reverse=True)[:3])
            return f"{short} Jobs that ended hold {held}: {names}.", problems.say(
                "job-no-disk-ended", need=f"{need / 1e9:.1f} GB", free=f"{free / 1e9:.1f} GB",
                held=held, jobs=counted(len(ended), "job"), names=names,
            )
        return short, problems.say(
            "job-no-disk", need=f"{need / 1e9:.1f} GB", free=f"{free / 1e9:.1f} GB",
        )

    @guarded
    def _refuse(
        self, job: Job, reason: str, soft: bool, problem: dict[str, str] | None = None,
    ) -> Job:
        """Reject, unless the caller said this answer is only about right now."""
        if not soft:
            return self._reject(job, reason, problem)
        # Only when it changes. A job asleep for nineteen hours is asked this
        # every ten seconds, and writing the same sentence to the store 6,840
        # times a night is noise in the audit trail as well as on the disk.
        if job.reason != reason:
            job.reason = reason
            job.problem = {"reason": reason, **problem} if problem else {}
            self._persist(job)
        return job

    @guarded
    def _reject(self, job: Job, reason: str, problem: dict[str, str] | None = None) -> Job:
        """Terminal, and it settles, for the same reason `mark_failed` does.

        Most rejections happen in `admit` or `plan` before a job has run, and
        for those this pays nothing because there is nothing metered to pay for.
        The one that matters is the third caller: **recovery**. A job whose pool
        went away is re-planned, `solve()` raises `no peers offered`, and it
        lands here having trained for hours. Without this it is the only
        terminal state that does not settle, so an entire afternoon of verified
        work goes unpaid while the same run failing any other way pays
        correctly. D14 meters completed micro-batches, not outcomes.
        """
        job.state = JobState.REJECTED
        job.reason = reason
        job.problem = {"reason": reason, **problem} if problem else {}
        # Settled *before* the plan is dropped. `meter` reads each stage's layer
        # range out of the plan to know what that node computed, and returns an
        # empty list for a job that has none - so settling after this line pays
        # nobody and looks exactly like settling correctly.
        self.settle(job)
        job.plan = None
        self._persist(job, progress=True)
        log.warning("job rejected", job_id=job.job_id, reason=reason)
        return job

    @guarded
    def record_eval(
        self,
        job_id: str,
        node_id: str,
        *,
        eval_loss: float | None = None,
        perplexity: float | None = None,
        benchmarks: dict[str, Any] | None = None,
        micro_eval: MicroEvalReport | None = None,
        diverged: bool = False,
    ) -> Job:
        """Record post-training evaluation metrics from a participant worker."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"no job {job_id}")
        if not job.is_member(node_id):
            raise NotJobMemberError(f"{node_id} was not a member of job {job_id}")
        if job.state is not JobState.DONE:
            raise JobNotDoneError(f"job {job_id} is in state {job.state}, must be done to record eval")
        if job.evaluator != node_id:
            # As `report_eval_failure`: any member wrote the job's evaluation,
            # and could again after the real one (input review, 2026-11-09).
            raise NotJobMemberError(f"{node_id} is not the designated evaluator for job {job_id}")

        benchmarks = benchmarks or {}
        accuracy: float | None = None
        if "micro_eval" in benchmarks and isinstance(benchmarks["micro_eval"], dict):
            accuracy = benchmarks["micro_eval"].get("accuracy")
        elif "accuracy" in benchmarks and isinstance(benchmarks["accuracy"], (int, float)):
            accuracy = float(benchmarks["accuracy"])

        job.eval_loss = eval_loss
        job.eval_perplexity = perplexity
        job.eval_accuracy = accuracy
        job.eval_benchmarks = benchmarks
        job.evaluator = None
        job.eval_candidates = []

        prob = evaluate_problem(
            eval_loss=eval_loss,
            perplexity=perplexity,
            micro_eval=micro_eval,
            diverged=diverged,
        )
        if prob:
            job.problem = {"reason": job.reason, **prob}
            if prob["code"] not in job.warnings:
                job.warnings = (*job.warnings, prob["code"])

        self._persist(job)
        return job

    # ───────────────────────── evaluation runner ─────────────────────────

    @guarded
    def evaluators(self) -> set[str]:
        """Nodes currently acting as post-training evaluators for finished jobs."""
        out: set[str] = set()
        for job in self._jobs.values():
            if job.state is JobState.DONE:
                self._check_evaluator_health(job)
                if job.evaluator and not job.eval_benchmarks and not job.eval_unavailable:
                    out.add(job.evaluator)
        return out

    @guarded
    def _select_eval_candidates(self, job: Job) -> list[str]:
        """Candidate nodes among job members, sorted Tier 1 first, fitting forward memory."""
        member_nodes = sorted(list(job.progress.stages.keys()))
        if not member_nodes:
            return []

        total_eval_bytes = eval_bytes(job)

        eligible: list[tuple[int, str]] = []
        for nid in member_nodes:
            rep = self.registry.report(nid)
            if rep is None:
                continue
            if (job.tier1_only or job.dataset_privacy != "public") and rep.tier != 1:
                continue
            # Fit by total VRAM: free VRAM right after a job is still the trainer's.
            total_vram = rep.vram_total_gb if (rep.vram_total_gb and rep.vram_total_gb > 0) else rep.vram_free_gb
            if total_vram * 1e9 < total_eval_bytes:
                continue
            eligible.append((rep.tier, nid))

        eligible.sort(key=lambda x: (x[0], x[1]))
        return [nid for _, nid in eligible[:2]]

    @guarded
    def _eval_deadline_seconds(self, job: Job, node_id: str) -> float:
        """Deadline computed from work (items x choices + held-out windows at measured rate with floor)."""
        from daemon.evals.evaluator import load_micro_eval_questions

        questions = load_micro_eval_questions()
        benchmark_forwards = sum(len(q.get("choices", ())) for q in questions)
        work_items = benchmark_forwards + max(1, job.eval_batches)
        sp = job.progress.stages.get(node_id)
        step_s = (sp.ms / 1000.0) if (sp is not None and sp.ms > 0) else 0.1
        forward_s = max(0.01, step_s / 3.0)
        compute_s = work_items * forward_s * 3.0
        load_budget_s = 120.0
        return max(180.0, compute_s + load_budget_s)

    @guarded
    def _init_job_eval(self, job: Job, now: float | None = None) -> None:
        """Select up to two candidates for post-training evaluation and assign the first."""
        if job.eval_benchmarks or job.eval_unavailable:
            return
        t = time.time() if now is None else now
        candidates = self._select_eval_candidates(job)
        if not candidates:
            job.eval_unavailable = "no machine could finish the evaluation"
            job.evaluator = None
            job.eval_candidates = []
            self._persist(job)
            return

        job.eval_candidates = candidates
        job.evaluator = candidates[0]
        job.evaluator_assigned_at = t
        job.eval_deadline = t + self._eval_deadline_seconds(job, candidates[0])
        log.info(
            "evaluator assigned",
            job_id=job.job_id,
            evaluator=job.evaluator,
            candidates=job.eval_candidates,
            deadline_s=round(job.eval_deadline - t, 1),
        )
        self._persist(job)

    @guarded
    def _check_evaluator_health(self, job: Job) -> None:
        """Check evidence of evaluator failure and advance to the next candidate."""
        if job.state is not JobState.DONE or not job.evaluator or job.eval_benchmarks or job.eval_unavailable:
            return
        t = time.time()

        failed = False
        reason = ""

        rep = self.registry.report(job.evaluator)
        if rep is None:
            failed = True
            reason = f"{job.evaluator} departed registry"
        elif self.registry.detector.status(job.evaluator) is NodeHealth.DRAINING:
            failed = True
            reason = f"{job.evaluator} heartbeat draining"
        elif job.eval_deadline > 0 and t > job.eval_deadline:
            failed = True
            reason = f"{job.evaluator} exceeded deadline"

        if failed:
            log.warning("evaluator failed", job_id=job.job_id, node_id=job.evaluator, reason=reason)
            remaining = [c for c in job.eval_candidates if c != job.evaluator]
            if remaining:
                job.eval_candidates = remaining
                job.evaluator = remaining[0]
                job.evaluator_assigned_at = t
                job.eval_deadline = t + self._eval_deadline_seconds(job, remaining[0])
                log.info("advanced to fallback evaluator", job_id=job.job_id, evaluator=job.evaluator)
                self._persist(job)
            else:
                job.evaluator = None
                job.eval_candidates = []
                job.eval_unavailable = "no machine could finish the evaluation"
                log.warning("all eval candidates failed", job_id=job.job_id)
                self._persist(job)

    @guarded
    def report_eval_failure(self, job_id: str, node_id: str, reason: str) -> Job:
        """Worker reported an evaluation failure; advance to next candidate or mark unavailable."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.state is not JobState.DONE:
            raise JobNotDoneError(f"job {job_id} is in state {job.state.value}, not done")
        if job.evaluator != node_id:
            raise NotJobMemberError(f"{node_id} is not the designated evaluator for job {job_id}")

        log.warning("evaluator reported failure", job_id=job.job_id, node_id=node_id, reason=reason)
        remaining = [c for c in job.eval_candidates if c != node_id]
        t = time.time()
        if remaining:
            job.eval_candidates = remaining
            job.evaluator = remaining[0]
            job.evaluator_assigned_at = t
            job.eval_deadline = t + self._eval_deadline_seconds(job, remaining[0])
            log.info("advanced to fallback evaluator", job_id=job.job_id, evaluator=job.evaluator)
            self._persist(job)
        else:
            job.evaluator = None
            job.eval_candidates = []
            job.eval_unavailable = "no machine could finish the evaluation"
            log.warning("all eval candidates failed", job_id=job.job_id)
            self._persist(job)
        return job

    @guarded
    def eval_unavailable(self, job: Job, why: str) -> None:
        """No machine can evaluate `job`, and `why`. Under the lock and through
        `_persist`, which the route that found out did by hand outside it (D19)."""
        job.evaluator = None
        job.eval_candidates = []
        job.eval_unavailable = why
        self._persist(job)

    @guarded
    def eval_assignment_for(self, node_id: str) -> Job | None:
        """The job for which node_id is currently the designated evaluator."""
        for job in reversed(list(self._jobs.values())):
            if job.state is JobState.DONE:
                self._check_evaluator_health(job)
                if job.evaluator == node_id and not job.eval_benchmarks and not job.eval_unavailable:
                    return job
        return None

    # ───────────────────────── lookup ─────────────────────────

    @guarded
    def busy_nodes(self) -> set[str]:
        """Every node holding a stage of a job that is planned or running.

        What a link probe must leave alone: a few megabytes of probe over Wi-Fi
        is airtime a running pipeline would pay for.
        """
        out: set[str] = set()
        for job in self._jobs.values():
            if job.state in (JobState.PLANNED, JobState.RUNNING) and job.plan is not None:
                for group in job.plan.groups:
                    out.update(s.node_id for s in group.stages)
            elif job.state is JobState.DONE:
                self._check_evaluator_health(job)
                if job.evaluator and not job.eval_benchmarks and not job.eval_unavailable:
                    out.add(job.evaluator)
        return out

    @guarded
    def assignment_for(
        self, node_id: str, registry: WorkerRegistry, at: float | None = None
    ) -> Assignment | None:
        """The most recent planned job that gives this worker something to do.

        `at` is on the monotonic clock and injectable for the same reason the
        registry's is: a test that cannot say when something happened has to
        wait for it to really happen.
        """
        registry.note_asked(node_id, at)
        # A node designated as evaluator for any finished job is not handed a stage
        for job in self._jobs.values():
            if job.state is JobState.DONE:
                self._check_evaluator_health(job)
                if job.evaluator == node_id and not job.eval_benchmarks and not job.eval_unavailable:
                    return None

        for job in reversed(list(self._jobs.values())):
            # RUNNING too: a stage whose trainer died can ask again and rejoin a
            # job the others are still working on. Terminal states cannot, which
            # is what stops a finished job being relaunched on every poll.
            if job.state not in (JobState.PLANNED, JobState.RUNNING):
                continue
            for a in assignments_for_plan(job, registry):
                if a.node_id == node_id:
                    # **A stage that finished the run is not a stage whose
                    # trainer died.** Both look identical here - the supervisor
                    # polls again either way, because its trainer exited - and
                    # the loop above allows RUNNING so the second case can
                    # rejoin. Without this the first case is handed the same
                    # assignment back with `resume_step` of -1 and trains the
                    # whole run a second time from random init.
                    #
                    # Which is not hypothetical and not rare: with G > 1 the
                    # groups finish minutes apart by construction, so the faster
                    # group restarts every time. O1's first answer was measured
                    # on a group that had done this at step 500 and was at step
                    # 19 of its second run when it was caught - and the job read
                    # `running`, `restarts: 0`, with an eval curve that was two
                    # runs concatenated.
                    done = job.progress.stages.get(node_id)
                    if (
                        done is not None
                        and job.steps > 0
                        and (done.state == "done" or done.step + 1 >= job.steps)
                    ):
                        continue
                    self._serve_rewind(job, a)
                    # **And a stage whose trainer died resumes where its group
                    # got to.** The same poll, the same silence: a trainer that
                    # exits without an `error` event - `SystemExit` with a
                    # message, which is how the corpus loader gives up - tells
                    # the orchestrator nothing, so `job.progress.failed` is
                    # never set, the dispatcher never recovers the group, and
                    # `group_resume` stays unwritten. The assignment then falls
                    # through to `job.resume_step`, which is -1 for a job that
                    # never resumed, and -1 means random init.
                    #
                    # O1's rerun died this way at step 259 with a complete
                    # checkpoint on disk, restarted from scratch, and looped.
                    #
                    # **Nor at a resume point it has already trained past.** A
                    # group admitted at a boundary keeps that boundary, and a
                    # job that woke keeps the step it woke at, long after the
                    # stage has trained beyond either. Handed that point, a
                    # laptop of d864906461a3 restarted twice at step 20 with the
                    # job past step 100 (2026-10-29), and its next hundred steps
                    # were dropped as resends. A rewind is not this: the stage's
                    # step went back to just before it, above. Nor is a wake or
                    # a re-plan, which start every stage's record afresh. Only
                    # ever forwards: a point the stage can fetch that is older
                    # than the one it was given would be a rewind nobody asked
                    # for.
                    if done is not None and done.step >= max(a.resume_step, 0):
                        at_step = self._rejoin_step(job, a.group_id)
                        if at_step > a.resume_step:
                            log.warning(
                                "a stage is asking again mid-run; resuming it "
                                "from a checkpoint it can fetch rather than from scratch",
                                job_id=job.job_id, node_id=node_id,
                                group_id=a.group_id, reported_step=done.step,
                                resume_step=at_step, was=a.resume_step,
                            )
                            a = dataclasses.replace(a, resume_step=at_step)
                    # From here this group trains again, so its curves forget
                    # what it trains over (T18).
                    if a.resume_step >= 0 and job.progress.rewind_group(a.group_id, a.resume_step):
                        self._persist(job, progress=True)
                    # Recorded because it makes the plan binding. A worker that
                    # has fetched this is already loading weights, which takes
                    # a cold minute and reports nothing, so re-planning the job
                    # from under it would leave it computing layers no one is
                    # sending activations to.
                    if job.handed_out_at is None:
                        job.handed_out_at = time.monotonic() if at is None else at
                    job.progress.relaunched.discard(node_id)
                    # D25. The span is the orchestrator's answer, not the
                    # trainer's: a stage deriving `lo`/`hi` from `groups` is
                    # exact only while every group agrees on `groups`, which
                    # stops being true the moment one joins. Attached here
                    # rather than inside `assignments_for_plan` because issuing
                    # a lease is a write, and that function is called wherever
                    # somebody wants to know the shape of a plan.
                    lease = self.lease_for(job, a.group_id, a.node_id, start_step=a.resume_step)
                    if lease is None:
                        return a
                    # `replace` and not assignment: `Assignment` is frozen, and
                    # deliberately - it is what one worker was told to run, and
                    # a value somebody can edit after the fact is a plan two
                    # machines can disagree about.
                    return dataclasses.replace(
                        a, span_start=lease.read_from, span_end=lease.end,
                        span_epoch=lease.epoch,
                    )
        return None

    @guarded
    def mark_failed(self, job: Job, reason: str) -> Job:
        """Terminal, and recorded. The dispatcher's only write path."""
        job.state = JobState.FAILED
        job.reason = reason
        log.error(
            "job failed", job_id=job.job_id, reason=reason, restarts=job.restarts,
            by="dispatcher",
        )
        self._audit_transition(job)
        self.settle(job)
        self._persist(job, progress=True)
        return job

    @guarded
    def explain(self, job: Job, reason: str) -> Job:
        """A rejected job's reason, restated with what led to it (I22).

        Recovery re-plans a job whose stage failed, and when nothing is left
        that can hold it, `plan` rejects it with the re-plan's reason: on
        2026-11-07 a 7B refused by one stage for its attention (I18) was
        recorded as "the pool offers only 11.65 GB across 1 peers", and the
        error that caused it was in the log alone. The state does not change;
        the record does.
        """
        if job.state is not JobState.REJECTED:
            return job
        job.reason = reason
        if job.problem:
            job.problem["reason"] = reason
        self._persist(job, progress=True)
        return job

    @staticmethod
    def _apply(job: Job, node_id: str, event: dict[str, object]) -> bool:
        """One event, counted out rather than fatal if it is malformed.

        The body of a progress POST is whatever a worker sent. A step with a
        null loss or a string where a number belongs is a bug somewhere, but
        turning it into a 500 loses the well formed events in the same batch and
        tells the worker to retry a batch that will fail again. An unknown event
        kind is already handled this way; a broken one is the same problem.

        KeyError is not caught: a node reporting on a job it holds no stage of
        is not malformed data, it is the wrong worker, and the endpoint answers
        409 for it.
        """
        try:
            return job.progress.accept(node_id, event)
        except (TypeError, ValueError, ArithmeticError):
            return False

    @guarded
    def cancel(self, job: Job, why: str = "", at: float | None = None) -> Job:
        """Stop a job on request. Returns it whatever state it was in.

        Terminal and settled, like a failure, because the work already done is
        real work. What makes it different from a failure is that nothing went
        wrong, so it must not be recovered: `Dispatcher.tick` skips terminal
        jobs, and `resume_step` is deliberately left alone so a later re-submit
        starts clean rather than inheriting a half-finished run's checkpoint.

        Idempotent. A second cancel is a no-op rather than an error, because the
        dashboard cannot know whether the first one landed.
        """
        if job.state in TERMINAL:
            return job
        previous = job.state
        job.state = JobState.CANCELLED
        job.reason = why or "cancelled"
        log.info(
            "job cancelled", job_id=job.job_id, was=previous.value,
            reason=job.reason, steps=_steps_done(job),
        )
        self._audit_transition(job, by="operator")
        self.settle(job, at=at)
        self._persist(job, progress=True)
        return job

    @guarded
    def revivable(self, job: Job) -> bool:
        """Whether `revive` would act: rejected or failed, with its resume point
        frozen on disk. What the dashboard offers a Revive button from (F1).

        Or its last outer sync's: a job with outer sync resumes at the
        boundary from the global weights, which `/resume` serves with no file
        frozen, and was refused (review, 2026-11-08).
        """
        if job.state not in REVIVABLE or job.resume_step < 0 or self.store is None:
            return False
        if self.store.resume_step(job.job_id) == job.resume_step:
            return True
        meta = self.store.sync_meta(job.job_id) if job.sync_every > 0 else None
        # The weights on disk, not only the row: an ended job's files go after
        # its week and the row stays as its record (D119).
        return (meta is not None and meta["held"]
                and 0 < int(meta["outer_step"]) * job.sync_every == job.resume_step)

    @guarded
    def revive(self, job: Job, why: str) -> str | None:
        """Put a rejected or failed job back to sleep at its frozen resume
        point. Returns why it cannot, or None.

        Failed as well since 2026-11-05: the pilot's week woke onto a card that
        needed a reset and its start clock failed it, though the run itself
        was whole at its frozen point. Whether a failure was the room's or the
        job's is the operator's judgment; this only makes it possible to act
        on it.

        For a rejection that was the pool's absence and not the job's fault,
        found after the fact: the pilot week's job was rejected at an evening
        stop by a dispatcher defect (D24), with 4,479 steps and a resume point
        frozen at 4,460. Asleep, it wakes through the ordinary morning path
        once the pool can hold it.

        The rejection settled it, so `settled` is cleared for the rest of the
        run to be paid at its end. Nothing is paid twice: the rejection dropped
        the plan, and the wake's `_settle_outgoing` meters the old stages under
        no plan, which pays nobody, before it forgets them.
        """
        if job.state not in REVIVABLE:
            return (
                f"job {job.job_id} is {job.state.value}; only a rejected or failed job is revived"
            )
        if not self.revivable(job):
            return f"job {job.job_id} has no frozen checkpoint to wake from"
        # Its stages were paid when it ended. A rejection drops the plan they
        # were metered under; a failure kept it, and the wake's
        # `_settle_outgoing` paid the same run again (review, 2026-11-08).
        job.plan = None
        job.state = JobState.HIBERNATING
        job.reason = f"{why}; hibernating at step {job.resume_step} until the pool can hold it"
        job.problem = {}
        job.settled = False
        job.asleep_since = time.time()
        job.handed_out_at = None
        job.last_report_at = None
        self._audit_transition(job, by="operator")
        self._persist(job, progress=True)
        log.warning("job revived", job_id=job.job_id, resume_step=job.resume_step, why=why)
        return None

    @guarded
    def settle(self, job: Job, at: float | None = None) -> list[CreditEntry]:
        """Pay out D14 credits for a finished job. Once.

        A failed job settles too, for whatever its stages actually completed.
        D14 meters completed micro-batches, and twenty of twenty-four steps is
        twenty steps of real work regardless of how the run ended. Refusing to
        pay for it would be metering outcomes, which is not what was decided.
        """
        if job.settled:
            return []
        entries = meter(
            job, at if at is not None else time.time(),
            checks=self.spot_check_results(job),
        )
        # The store first: memory marked paid and a store write that raised
        # left a job paid until the next restart and never after (review,
        # 2026-11-08). A failure here leaves it unsettled, to be asked again.
        if self.store is not None:
            self.store.add_credit_entries(entries)
        job.settled = True
        self._credits.extend(entries)
        # The audit channel, one line per entry. This is the only durable record
        # of *why* a node was paid what it was: the store keeps the entry, but
        # not the job state it was settled out of or the shape of the run.
        book = audit()
        for e in entries:
            book.info(
                "credit settled",
                entry_id=e.entry_id, job_id=e.job_id, node_id=e.node_id,
                kind=e.kind, credits=e.credits, flops=e.flops,
                microbatches=e.microbatches, verified=e.verified,
                final_state=job.state.value, model=job.model_name,
            )
        book.info(
            "job settled",
            job_id=job.job_id, final_state=job.state.value, reason=job.reason,
            entries=len(entries), credits=round(sum(e.credits for e in entries), 9),
            restarts=job.restarts, model=job.model_name,
        )
        self._reclaim(job, time.time())
        return entries

    @guarded
    def _reclaim(self, job: Job, now: float) -> int:
        """Give back the disk an ended job no longer has a use for (D119, D43).

        `done` keeps the shards its model is merged from; `cancelled` keeps
        nothing, as a re-submit starts clean (`cancel`); `rejected` and `failed`
        keep everything for `KEEP_REVIVABLE_S`, the span `revive` is offered in,
        and then nothing, which is also when `revivable` turns false.
        """
        if self.store is None or job.state not in TERMINAL:
            return 0
        if job.state in REVIVABLE:
            ended = job.reason_at or job.submitted_at
            if not ended or now - ended < KEEP_REVIVABLE_S:
                return 0
        freed = self.store.reclaim(
            job.job_id, keep_artefact=job.state is JobState.DONE, now=now)
        if freed:
            audit().info("ended job's files deleted", job_id=job.job_id,
                         final_state=job.state.value, bytes=freed)
        return freed

    @guarded
    def reclaim_ended(self, now: float) -> int:
        """`_reclaim` over every ended job, for the dispatcher's slow sweep: what
        a week's wait released, and what a late upload left behind. Returns the
        bytes freed."""
        return sum(self._reclaim(j, now) for j in self._jobs.values() if j.state in TERMINAL)

    @guarded
    def delete_files(self, job: Job) -> int | None:
        """The owner's word: delete an ended job's files now, the model of a
        finished one too. Returns the bytes freed, or None for a job that has
        not ended, whose files are its run."""
        if job.state not in TERMINAL:
            return None
        if self.store is None:
            return 0
        freed = self.store.reclaim(job.job_id, keep_artefact=False)
        audit().info("ended job's files deleted", job_id=job.job_id,
                     final_state=job.state.value, bytes=freed, by="operator")
        return freed

    @guarded
    def ended_bytes(self) -> dict[str, int]:
        """What each ended job still holds on the coordinator's disk, where it holds any."""
        if self.store is None:
            return {}
        held = {j.job_id: self.store.job_bytes(j.job_id)
                for j in self._jobs.values() if j.state in TERMINAL}
        return {k: v for k, v in held.items() if v}

    @guarded
    def settle_departed(
        self, job: Job, nodes: set[str], at: float | None = None
    ) -> list[CreditEntry]:
        """Pay machines leaving a running job, before the rows they are paid from go.

        `settle` runs once, at the end, over `job.progress.stages`, and reads each
        stage's layer range out of `job.plan`. A stage removed from either before
        then is not paid zero - it is not metered at all, and the ledger holds no
        record it was ever in the job.

        This is `_reject`'s bug at a second site, and elastic shrink turns it from
        rare into ordinary: a departure now removes a stage instead of restarting
        the job, so every machine that leaves would leave unpaid. Called before
        the deletion, because after it there is nothing left to meter.
        """
        if job.settled or not nodes:
            return []
        entries = meter(
            job, time.time() if at is None else at,
            checks=self.spot_check_results(job), only=set(nodes),
        )
        if not entries:
            return []
        if self.store is not None:
            self.store.add_credit_entries(entries)
        self._credits.extend(entries)
        book = audit()
        for e in entries:
            book.info(
                "credit settled",
                entry_id=e.entry_id, job_id=e.job_id, node_id=e.node_id,
                kind=e.kind, credits=e.credits, flops=e.flops,
                microbatches=e.microbatches, verified=e.verified,
                final_state=job.state.value, model=job.model_name,
            )
        book.info(
            "departing stages settled",
            job_id=job.job_id, nodes=sorted(nodes), entries=len(entries),
            credits=round(sum(e.credits for e in entries), 9),
        )
        return entries

    # ───────────────────────── the artefact ─────────────────────────

    @guarded
    def record_adapter(
        self, job: Job, node_id: str, blob: bytes = b"", *,
        rank: int, alpha: int, targets: str, step: int = -1,
        at: float | None = None, kind: str = "adapter",
        path: str = "", size: int = -1,
    ) -> None:
        """Take one stage's weights, as bytes or as a file already on disk.

        Checked against the plan, like a progress report: a node that holds no
        stage of this job has no adapter for it to have trained.
        """
        if node_id not in job.progress.stages:
            raise KeyError(f"{node_id} holds no stage of this job")
        if self.store is None:
            # Nowhere durable to put it. Better to refuse than to accept an
            # upload that vanishes and leave a student waiting for a download.
            raise RuntimeError("this orchestrator has no store; adapters cannot be kept")
        if kind == "adapter" and job.mode == "lora" and path:
            rank, targets = _as_its_tensors_say(Path(path), rank, targets)
        self.store.put_adapter(
            job.job_id, node_id, blob,
            tensors=0, rank=rank, alpha=alpha, targets=targets, step=step,
            at=at if at is not None else time.time(), kind=kind,
            path=path, size=size,
        )

    @guarded
    def adapter_status(self, job: Job) -> dict[str, Any]:
        """Whether the artefact can be handed over, and what is missing if not."""
        shards = self.store.adapter_meta(job.job_id) if self.store else []
        expected = sorted(job.progress.stages)
        have = sorted(r["node_id"] for r in shards)
        by_group = self.groups(job)

        # With more than one group the artefact comes from one of them, so
        # "complete" is about that group and not about every stage in the job.
        # Reporting otherwise would say a downloadable adapter is not ready.
        ready = [g for g, nodes in by_group.items() if nodes and all(n in have for n in nodes)]
        chosen = (0 if 0 in ready else ready[0]) if ready else None
        needed = by_group.get(chosen, expected) if chosen is not None else expected
        missing = [n for n in (needed if len(by_group) > 1 else expected) if n not in have]

        return {
            "expected": expected,
            "uploaded": have,
            "missing": missing,
            "bytes": sum(int(r["bytes"]) for r in shards),
            "complete": bool(expected) and not missing,
            # What the dashboard draws the redundancy banner from.
            "groups": by_group,
            "assembled_from": chosen,
            "redundant_groups": [g for g in by_group if g != chosen] if chosen is not None else [],
            "shards": shards,
        }

    # ───────────── loss-spike rollback (D21, step 3) ─────────────

    @guarded
    def rollback_spiked_groups(
        self, job: Job, *, skip_steps: int = SPIKE_SKIP_STEPS,
        max_rollbacks: int = MAX_ROLLBACKS,
    ) -> list[dict[str, Any]]:
        """Rewind any group that reported a spike. Returns what was done.

        This is PaLM's mitigation, which is the only one with a published
        rationale: rewind to a checkpoint from before the spike and skip the
        batches around it. The rationale is the part worth keeping - they found
        that **re-running the same batches from a different, earlier checkpoint
        did not spike**, so a spike is a property of *(this data, this parameter
        state)* rather than of the data. The rewind is what fixes it; the skip is
        insurance against the same pair recurring immediately.

        Per group, because one group diverging is not a reason to rewind groups
        that are converging. Groups meet only at the outer sync, so a rolled-back
        group rejoins the others there.

        **Refuses without a checkpoint.** Rewinding to step -1 is not a rollback,
        it is restarting the run, and doing that silently under the name
        "rollback" would throw away every step a healthy job had taken. A job
        that spikes before its first checkpoint gets an unresolved spike and the
        dispatcher's ordinary failure path, which is the honest answer.
        """
        done: list[dict[str, Any]] = []
        for group_id in sorted({s.group_id for s in job.progress.stages.values()}):
            spikes = job.progress.unhandled_spikes(group_id)
            if not spikes:
                continue
            seen = job.group_rollbacks.get(group_id, 0)
            if seen >= max_rollbacks:
                # Not silently: a group that has rewound this many times is
                # diverging, and pretending otherwise burns the whole budget on
                # the same step.
                log.error(
                    "group has rolled back too often; leaving it to fail",
                    job_id=job.job_id, group=group_id, rollbacks=seen,
                    at_step=spikes[-1].step,
                )
                continue
            # **Before the spike, and this is the whole of the mitigation.**
            # `checkpoint_step(job)` alone returns the *latest* checkpoint, and
            # checkpoints land on their own schedule - so the newest one is
            # routinely *after* the step that spiked. Rewinding to it puts the
            # group back into the weights that spiked, which it then re-detects
            # immediately, and the loop runs until `max_rollbacks` is spent
            # going nowhere.
            #
            # Measured: `group 0 rewound to step 119 after a loss spike at 101`.
            # It rewound forwards. PaLM's rationale - that re-running the same
            # batches from an **earlier** checkpoint does not spike - is exactly
            # the part that stops being true.
            # Before the *first* spike seen, not the newest: a checkpoint
            # between them holds weights that already took a bad update.
            #
            # And this group's own: the best over every group was another's
            # further on, which this one's shards cannot make, and the rewind
            # was refused on every pass (review, 2026-11-08).
            first = min(s.step for s in spikes)
            checkpoint = self._group_resume_point(job, group_id, before=first)
            if checkpoint < 0:
                log.error(
                    "loss spike with no checkpoint before it to rewind to",
                    job_id=job.job_id, group=group_id, at_step=spikes[-1].step,
                    reason=spikes[-1].reason,
                    latest=self.checkpoint_step(job),
                )
                continue

            # The weights at `checkpoint` have to be what a rewound stage is
            # served; recording the step alone rewound nothing (2026-09-28).
            if not self.freeze_for_rollback(job, group_id, checkpoint):
                log.error(
                    "loss spike: cannot serve the checkpoint before it",
                    job_id=job.job_id, group=group_id, at_step=spikes[-1].step,
                    checkpoint=checkpoint,
                )
                continue

            job.group_resume[group_id] = checkpoint
            job.group_spiked_at[group_id] = spikes[-1].step
            job.progress.handle_spikes(group_id)
            # The shards from the rewind on are the future it abandons. Left,
            # a later freeze made a model of the spiked weights, or of one
            # stage's replay beside another's old run (review, 2026-11-08).
            if self.store is not None:
                for n in self.groups(job).get(group_id) or []:
                    self.store.drop_shards_from(job.job_id, n, checkpoint)
            job.group_rollbacks[group_id] = seen + 1
            job.group_skip[group_id] = job.group_skip.get(group_id, 0) + skip_steps
            record = {
                "group": group_id, "rewound_to": checkpoint,
                "spike_step": spikes[-1].step, "reason": spikes[-1].reason,
                "skip_steps": skip_steps, "rollbacks": seen + 1,
            }
            done.append(record)
            log.warning("rolling back a spiked group", job_id=job.job_id, **record)
            audit().warning(
                "loss spike rollback", job_id=job.job_id, **record,
            )
            # The whole skip the trainer is told, not this rollback's part of
            # it: a second rollback recorded half of what was stepped past
            # (review, 2026-11-08).
            self._skip_windows(job, group_id, checkpoint, job.group_skip[group_id])
        if done:
            self._persist(job)
        return done

    @guarded
    def _skip_windows(
        self, job: Job, group_id: int, resume_step: int, skip_steps: int
    ) -> None:
        """Retire the positions the rewound group will step past.

        Bookkeeping, not control: the worker skips because its assignment says
        `skip_steps`, and this records *which windows* that was so the run stays
        replayable. Without it the corpus accounting quietly disagrees with what
        was trained, and D14's whole point is that "verified" means the
        arithmetic was checked rather than assumed.

        Silent when the corpus is unknown - a stage-0 worker reports its size in
        the `corpus` event, and a spike before that event has nothing to record
        against.
        """
        if job.corpus_windows <= 0:
            return
        sched = self._schedules.get(job.job_id)
        if sched is None:
            sched = Schedule(count=job.corpus_windows, seed=job.corpus_seed)
            self._schedules[job.job_id] = sched
        per_step = max(1, job.microbatches * job.batch)
        led = self.ledger_for(job)
        held = [x for x in led.outstanding.values() if x.group_id == group_id] if led else []
        if held:
            # Leased (D25), the trainer reads its lease from where the resume
            # falls in it and skips no further than its end (T6b).
            into = (
                rates.updates_before(max(0, resume_step) % job.sync_every,
                                     job.group_rates.get(group_id, 1.0)) * per_step
                if job.sync_every > 0 else max(0, resume_step) * per_step
            )
            lo = min(held[0].end, held[0].read_from + into)
            hi = min(held[0].end, lo + skip_steps * per_step)
        else:
            lo = max(0, resume_step) * per_step
            hi = min(job.corpus_windows, lo + skip_steps * per_step)
        if hi <= lo:
            return
        sched.skip(Span(lo, hi))
        log.info(
            "retired windows after a rollback",
            job_id=job.job_id, group=group_id, positions=[lo, hi],
            retired=sched.done(),
        )

    @guarded
    def _serve_rewind(self, job: Job, a: Assignment) -> None:
        """A rewound stage asking again is the restart `restart_at` asked for.

        `restart_at` reads "past the resume point" from the stage's last step,
        and nothing moved that step back: the relaunched trainer's first report
        still found the pre-rollback step, was told to restart, and was stopped
        before it trained. The pilot's job did that seven times a spike
        (2026-11-03), and its steps from the resume point up to the old one were
        dropped as resends. So the stage's step goes back to just before the
        resume point here, and once every stage of the group has been handed the
        rewound start the group's resume point is spent: left in place, the
        stage would be told to restart again as soon as it trained past it, and
        a later death would rejoin at the rewind instead of what it can fetch.
        """
        resume = job.group_resume.get(a.group_id, -1)
        if resume < 0 or a.group_id not in job.group_spiked_at or a.resume_step != resume:
            return
        sp = job.progress.stages.get(a.node_id)
        if sp is not None and sp.step >= resume:
            sp.step = resume - 1
            sp.state = "assigned"
        # Anything its old trainer sent between the rollback and now is the
        # abandoned run too; from here what it sends is the replay.
        if self.store is not None:
            self.store.drop_shards_from(job.job_id, a.node_id, resume)
        group = [s for s in job.progress.stages.values() if s.group_id == a.group_id]
        if all(s.step < resume for s in group):
            job.group_resume.pop(a.group_id, None)
        self._persist(job, progress=True)

    @guarded
    def restart_at(self, job: Job, node_id: str) -> int:
        """The step this node's group must restart from, or -1.

        Derived rather than stored, and self-clearing. A group is waiting to
        restart when it has been rewound and is still reporting steps past the
        point it was rewound to; once it comes back and reports from there, the
        condition is false on its own. A stored flag would need clearing, and the
        clear would be the thing that goes wrong.

        This travels back on the progress response, which is the channel `cancel`
        already uses and for the same reason: a stage that is training is not
        polling for assignments - its supervisor is blocked reading the trainer's
        stdout - so there is nowhere to push to. It *is* posting progress every
        couple of seconds.
        """
        sp = job.progress.stages.get(node_id)
        if sp is None or sp.group_id not in job.group_spiked_at:
            return -1
        resume = job.group_resume.get(sp.group_id, -1)
        if resume < 0 or sp.step <= resume:
            return -1
        return resume

    @guarded
    def name_corpus(self, job_id: str, name: str) -> None:
        """The corpus file a job reads, from whatever learnt it first: a stage's
        report, a machine sending it, this coordinator building it. What a
        private job's corpus is refused to a Tier 2 machine by (D12)."""
        job = self._jobs.get(job_id)
        if job is not None:
            self._name_corpus(job, name)

    @guarded
    def _name_corpus(self, job: Job, name: str) -> None:
        if name and not job.corpus_name:
            job.corpus_name = name
            self._persist(job)

    @guarded
    def _pin_dataset(self, job: Job, revision: str) -> None:
        """Pin a Hub dataset that names no commit to the first one a stage built
        from, so a group that builds later builds the same windows (T27). A
        submitter's own revision is never rewritten, and a second commit, from a
        build that raced the first, does not move the pin."""
        if not revision or not job.dataset:
            return
        spec = json.loads(job.dataset)
        if not str(spec.get("source", "")).startswith("hf:"):
            return
        if spec.get("revision"):
            if spec["revision"] != revision:
                log.error("a stage built the corpus from another commit",
                          job_id=job.job_id, pinned=spec["revision"], got=revision)
            return
        spec["revision"] = revision
        job.dataset = json.dumps(spec)
        log.info("dataset pinned to the commit its corpus was built from",
                 job_id=job.job_id, source=spec["source"], revision=revision)
        self._persist(job)

    @guarded
    def note_corpus(self, job: Job, event: dict[str, Any]) -> None:
        """Record what a stage-0 worker said the corpus is.

        The orchestrator cannot compute this: the window count depends on the
        tokeniser, which lives in the runtime. Taking it from the worker is the
        same shape as taking free VRAM from a heartbeat.
        """
        self._name_corpus(job, str(event.get("corpus") or ""))
        self._pin_dataset(job, str(event.get("revision") or ""))
        windows = int(event.get("windows", 0) or 0)
        if windows <= 0:
            return
        if job.corpus_windows and job.corpus_windows != windows:
            # Two stage-0 workers disagreeing means two different corpora, which
            # makes every position mean two things. Loud, and the first one wins.
            log.error(
                "stages disagree about the corpus size",
                job_id=job.job_id, had=job.corpus_windows, got=windows,
            )
            return
        job.corpus_windows = windows
        job.corpus_seed = int(event.get("seed", 0) or 0)

    @guarded
    def _carve_unleased(self, job: Job, node_id: str, event: dict[str, Any]) -> None:
        """Keep the ledger off what a group is reading with no lease (T28).

        The group that builds the corpus starts before its size is known and
        reads one interval from where `groups` puts it; its `corpus` event
        says where. Without this the ledger handed that interval to a group
        again later in the pass.
        """
        span = event.get("span")
        gid = self.group_of(job, node_id)
        led = self.ledger_for(job)
        if event.get("leased", True) or gid is None or led is None:
            return
        try:
            lo, hi = int(span[0]), int(span[1])  # type: ignore[index]
            epoch = int(event.get("span_epoch", 0) or 0)
            offset = int(event.get("resume_offset", 0) or 0)
        except (TypeError, ValueError, IndexError):
            return
        if not 0 <= lo < hi <= led.total:
            return
        start = lo + offset % (hi - lo)
        end = min(hi, start + self.interval_windows(job, gid))
        led.carve(epoch, start, end)
        self._save_ledger(job, led)
        log.info("corpus positions read with no lease kept off the ledger",
                 job_id=job.job_id, group_id=gid, span=[start, end], epoch=epoch)

    @guarded
    def interval_windows(self, job: Job, group_id: int | None = None) -> int:
        """How many positions a group is leased at a time.

        One outer-sync interval, because that is exactly when membership is
        allowed to change (D17) and therefore the only moment a span can be
        replaced without restarting a trainer. A job with no outer sync has no
        such moment, so it leases the whole run at once and behaves as it always
        did.

        **Exactly what an interval consumes, never more.** This was generous by
        25% at first, to absorb the held-out windows a stage steps over. That
        was harmless while a lease was only ever issued, and became a silent gap
        the moment renewal started marking the outgoing lease `complete`: the
        surplus is positions the ledger records as trained that nobody read, and
        a hole is the one thing this ledger exists to prevent. A duplicate costs
        compute and shows up in a number; a hole is silent and permanent.

        Running short is the safe direction. A stage that reaches the end of its
        span wraps inside it, so held-out windows cost it a few re-read
        positions rather than leaving anything unread - which is the same trade
        D25 already makes on a range reclaimed from a departure.
        """
        per_step = max(1, job.microbatches * job.batch)
        if job.sync_every > 0:
            # D35: a group at rate `r` reads `r` steps' worth of batches a step.
            rate = job.group_rates.get(group_id, 1.0) if group_id is not None else 1.0
            steps = rates.updates_in_interval(job.sync_every, rate)
        else:
            steps = job.steps
        return max(per_step, per_step * max(1, steps))

    @guarded
    def ledger_for(self, job: Job) -> Ledger | None:
        """This job's ledger, or None while the corpus size is still unknown.

        None is the ordinary state until a stage-0 worker reports its `corpus`
        event: the window count depends on the tokeniser and only a worker has
        one. Every caller treats it as "no lease yet", and a trainer with no
        lease derives its span from `groups` exactly as it always did.
        """
        if job.corpus_windows <= 0:
            return None
        led = self._ledgers.get(job.job_id)
        if led is None:
            if job.ledger:
                try:
                    led = Ledger.from_json(json.loads(job.ledger))
                except (KeyError, ValueError, TypeError) as exc:
                    log.error(
                        "stored ledger could not be read; starting a new one",
                        job_id=job.job_id, why=f"{type(exc).__name__}: {exc}",
                    )
                    led = None
            if led is None:
                led = Ledger(total=job.corpus_windows)
            self._ledgers[job.job_id] = led
        return led

    @guarded
    def _forget_skip(self, job: Job, group_id: int) -> None:
        """Drop a group's rollback skip as its lease goes (T6b).

        Leased, the skip is an offset into the lease it was set in, and it was
        never cleared: every later resume of the group, a morning's wake or a
        recovery hours on, stepped past the head of whatever lease it then
        held. Unleased, positions are the run's own and the skip stays.
        """
        if job.group_skip.pop(group_id, None) is not None:
            self._persist(job)

    @guarded
    def lease_for(
        self, job: Job, group_id: int, node_id: str, at: float | None = None,
        start_step: int = -1,
    ) -> Lease | None:
        """This group's current range of positions, issuing one if it has none.

        Idempotent on purpose: every stage of a group asks, and they must all be
        told the same span. `Ledger.issue` refuses a second live lease per
        group, so the check has to be here rather than being left to fail.
        """
        led = self.ledger_for(job)
        if led is None:
            return None
        held = [x for x in led.outstanding.values() if x.group_id == group_id]
        if held:
            return held[0]
        # Issued mid-interval, at a resume: the trainer reads its lease from
        # the resume's offset in (`into_lease`), so it holds only what the
        # interval has left and is handed out as starting that far earlier.
        # Issued whole, its head was marked trained and nobody read it
        # (review, 2026-11-08).
        lead = 0
        if job.sync_every > 0 and start_step > 0 and start_step % job.sync_every:
            lead = rates.updates_before(
                start_step % job.sync_every, job.group_rates.get(group_id, 1.0),
            ) * max(1, job.microbatches * job.batch)
        try:
            lease = led.issue(
                job.job_id, group_id, node_id, self.interval_windows(job, group_id),
                time.time() if at is None else at, lead=lead,
            )
        except LeaseError as exc:
            log.error(
                "could not lease corpus positions",
                job_id=job.job_id, group_id=group_id, why=str(exc),
            )
            return None
        self._save_ledger(job, led)
        log.info(
            "corpus positions leased",
            job_id=job.job_id, group_id=group_id, node_id=node_id,
            span=[lease.start, lease.end], epoch=lease.epoch,
            of=led.total, issued=led.issued_positions(),
        )
        return lease

    @guarded
    def release_lease(self, job: Job, group_id: int) -> list[Lease]:
        """Give a departing group's positions back, whole.

        Whole because tracking progress inside a lease needs the holder to
        report it, and the holder is the thing that stopped reporting. Duplicate
        over gap, which is D25's trade.
        """
        led = self.ledger_for(job)
        if led is None:
            return []
        released = led.release_group(group_id)
        if released:
            self._forget_skip(job, group_id)
            self._save_ledger(job, led)
            log.info(
                "corpus positions returned",
                job_id=job.job_id, group_id=group_id,
                spans=[[x.start, x.end] for x in released],
            )
        return released

    @guarded
    def reclaim_leases(
        self, job: Job, at: float | None = None, timeout: float = DEFAULT_LEASE_TIMEOUT_S
    ) -> list[Lease]:
        """Take back every lease whose holder has been silent too long (D25).

        Reclaimed positions are returned to the free list and will be re-issued
        before the cursor advances, preventing gaps in corpus coverage.

        Two kinds, on the wall clock the leases are stamped on (T11: the
        dispatcher passed its monotonic one, and nothing was ever taken back):

        - a lease of a group no stage of this plan belongs to. A wake to fewer
          groups left the vanished group's span out for good, a hole of one
          interval in the corpus at every such morning;
        - a lease older than `timeout` whose every stage has been silent that
          long. Of the silence, not of the lease's age, as the ledger says: an
          interval longer than fifteen minutes is ordinary for a 1B model, and
          its span taken back mid-interval is read twice.
        """
        led = self.ledger_for(job)
        if led is None:
            return []
        now = at if at is not None else time.time()
        heard: dict[int, float] = {}
        for s in job.progress.stages.values():
            heard[s.group_id] = max(heard.get(s.group_id, 0.0), s.heard_at)
        reclaimed = [
            lease for lease in list(led.outstanding.values())
            if lease.group_id not in heard
            or (now - lease.issued_at > timeout and now - heard[lease.group_id] > timeout)
        ]
        for lease in reclaimed:
            led.release(lease)
            self._forget_skip(job, lease.group_id)
        if not reclaimed:
            return []
        self._save_ledger(job, led)
        log.warning(
            "reclaimed expired corpus leases",
            job_id=job.job_id, count=len(reclaimed),
            reclaimed=[
                {"group": ls.group_id, "span": [ls.start, ls.end], "epoch": ls.epoch}
                for ls in reclaimed
            ],
        )
        return reclaimed

    @guarded
    def renew_leases_for_completed_groups(
        self, job: Job, completed_groups: list[int], at: float | None = None,
    ) -> list[Lease]:
        """Complete expired interval leases and issue fresh contiguous spans (D25)."""
        led = self.ledger_for(job)
        if led is None:
            return []
        now = time.time() if at is None else at

        new_leases = []
        for gid in completed_groups:
            interval = self.interval_windows(job, gid)
            held = [ls for ls in led.outstanding.values() if ls.group_id == gid]
            # A group that missed a boundary had its lease released, so it holds
            # nothing to copy a holder from. Ask the plan instead: `""` reads in
            # the ledger and in every log line as a lease nobody holds, which is
            # the one thing a ledger exists to make impossible to believe.
            node_id = held[0].node_id if held else self._stage_node(job, gid)
            # A rollback's skip is counted in the lease it was set in (T6b): in
            # the next one it would step past windows nobody spiked on.
            self._forget_skip(job, gid)
            for old_lease in held:
                try:
                    led.complete(old_lease)
                except LeaseError as exc:
                    log.warning(
                        "failed to complete lease",
                        job_id=job.job_id, group_id=gid, why=str(exc),
                    )
            try:
                lease = led.issue(job.job_id, gid, node_id, interval, at=now)
                new_leases.append(lease)
            except LeaseError as exc:
                log.error(
                    "failed to renew corpus lease",
                    job_id=job.job_id, group_id=gid, why=str(exc),
                )

        if new_leases:
            self._save_ledger(job, led)
            log.info(
                "renewed corpus leases at outer-sync boundary",
                job_id=job.job_id, count=len(new_leases),
                renewed=[
                    {"group": ls.group_id, "span": [ls.start, ls.end], "epoch": ls.epoch}
                    for ls in new_leases
                ],
            )
        return new_leases

    @guarded
    def _retune_rates(self, job: Job, groups: list[int], now: float) -> None:
        """Set each group's updates per step so they reach the next barrier together (D35).

        From per-update time and each group's fixed cost an interval, neither
        of which depends on the rate a group was already running at, so the
        answer is the same whatever the last one was and nothing oscillates. A
        pipeline group is as fast as its slowest stage, and arrives when its
        last stage has uploaded. Only the groups that made this step: one that
        missed it is not a measurement of the interval everybody else ran.
        """
        released, arrived = job.sync_released_at, dict(job.sync_arrived)
        job.sync_released_at, job.sync_arrived = now, {}
        if not job.adapt_rates:
            return
        by_group = self.groups(job)
        per_update: dict[int, float] = {}
        span: dict[int, float] = {}
        for gid in groups:
            timed = [
                sorted(sp.update_ms)[len(sp.update_ms) // 2]
                for sp in job.progress.stages.values()
                if sp.group_id == gid and sp.update_ms
            ]
            if timed:
                per_update[gid] = max(timed)
            nodes = by_group.get(gid) or []
            if released is not None and nodes and all(n in arrived for n in nodes):
                span[gid] = max(arrived[n] for n in nodes) - released
        if len(per_update) < 2:
            return
        was = dict(job.group_rates)
        job.group_rates.update(
            rates.rates_to_arrive_together(job.sync_every, per_update, span, was)
        )
        if job.group_rates != was:
            log.info(
                "group rates retuned", job_id=job.job_id,
                per_update_ms={g: round(v, 1) for g, v in per_update.items()},
                interval_s={g: round(v, 2) for g, v in span.items()},
                rates={g: job.group_rates[g] for g in per_update},
            )

    @guarded
    def rate_of(self, job: Job, group_id: int) -> float:
        """Optimizer updates per step for this group (D35)."""
        return job.group_rates.get(group_id, 1.0)

    # ── A machine whose sync the other groups cannot cover (RELAYED_MACHINE 3.2) ──
    #
    # Every outer sync crosses each stage's link to the coordinator, and the
    # planner weighs only the links inside a group. On the pilot node-a reached
    # the coordinator through a relay at about 0.27 MB/s: a LoRA adapter's
    # share is seconds there, and a pre-training share is minutes to an hour.
    # D35 hides a group's slow sync by giving the others more updates a step
    # while they wait, up to `rates.RATE_CAP`; past that they stand idle at
    # every barrier. So for a pre-training job only, a machine whose measured
    # share outlasts what D35 can cover is left out of new groups, and its
    # group is dropped while a group without one remains. Unknown is not slow:
    # a machine that never sent a sync, or a job whose groups have not
    # stepped, is judged by nothing and refused nothing.

    @guarded
    def _group_update_ms(self, job: Job) -> dict[int, float]:
        """Each group's time per update, as its slowest stage's median (D35)."""
        pace: dict[int, float] = {}
        for gid, nodes in self.groups(job).items():
            timed = [
                sorted(sp.update_ms)[len(sp.update_ms) // 2]
                for n in nodes
                if (sp := job.progress.stages.get(n)) is not None and sp.update_ms
            ]
            if timed:
                pace[gid] = max(timed)
        return pace

    @guarded
    def _sync_bytes_per_layer(self, job: Job) -> float | None:
        """The job's measured sync bytes spread over the layers that sent them."""
        sizes = self._sync_sizes.get(job.job_id) or {}
        if job.plan is None or not sizes:
            return None
        layers = {s.node_id: s.num_layers for g in job.plan.groups for s in g.stages}
        sent = [(sizes[n], layers[n]) for n in sizes if layers.get(n, 0) > 0]
        if not sent:
            return None
        return sum(b for b, _ in sent) / sum(n for _, n in sent)

    @guarded
    def _sync_reading(self, job: Job, stage: Stage) -> SlowSync | None:
        """This stage's share of a sync against what the other groups can cover.

        While a group syncs, the others take more updates a step, and the
        first to reach `RATE_CAP` is the fastest: it can stretch an interval to
        `RATE_CAP x sync_every` of its updates, of which the stage's own group
        spends `sync_every` of its own. A stage not yet in a group is taken to
        be as slow as the slowest. None when there is nothing to judge by, or
        when compute alone already uses the slack, which is not the link's to
        answer for.
        """
        if job.mode != "pretrain" or job.sync_every <= 0:
            return None
        pace = self._group_update_ms(job)
        gid = self.group_of(job, stage.node_id)
        others = [ms for g, ms in pace.items() if g != gid]
        per_layer = self._sync_bytes_per_layer(job)
        mb_s = self.registry.uplink_of(stage.node_id)
        if not others or per_layer is None or mb_s is None or mb_s <= 0:
            return None
        own = pace[gid] if gid in pace else max(pace.values())
        covered_s = job.sync_every * (rates.RATE_CAP * min(others) - own) / 1000.0
        if covered_s <= 0:
            return None
        sync_s = SYNC_CROSSINGS * per_layer * stage.num_layers / (mb_s * 1e6)
        return SlowSync(mb_s=mb_s, sync_s=sync_s, covered_s=covered_s)

    @guarded
    def _too_slow_to_sync(self, job: Job, plan: Plan) -> dict[str, SlowSync]:
        """The machines of `plan` whose share of a sync the other groups cannot cover."""
        slow: dict[str, SlowSync] = {}
        for group in plan.groups:
            for stage in group.stages:
                reading = self._sync_reading(job, stage)
                if reading is not None and reading.sync_s > reading.covered_s:
                    slow[stage.node_id] = reading
        return slow

    @guarded
    def _fast_enough(
        self, job: Job, peers: list[Peer], solve_with: Callable[[list[Peer]], Plan],
        *, keep_slow: bool,
    ) -> tuple[Plan, dict[str, SlowSync]]:
        """Solve on `peers`, then again without any machine too slow to sync.

        Returns the plan and who was left out. When nothing fits without them,
        `keep_slow` returns the plan that held them, because a job that syncs
        slowly is better than none; otherwise the refusal names them.
        """
        plan = solve_with(peers)
        left_out: dict[str, SlowSync] = {}
        while slow := self._too_slow_to_sync(job, plan):
            left_out.update(slow)
            fewer = [p for p in peers if p.node_id not in left_out]
            try:
                plan = solve_with(fewer)
            except TopologyError:
                if keep_slow:
                    held = {s.node_id for g in plan.groups for s in g.stages}
                    return plan, {n: s for n, s in left_out.items() if n not in held}
                raise TopologyError("; ".join(
                    s.said(n) for n, s in sorted(left_out.items())
                )) from None
            peers = fewer
        if left_out:
            log.info(
                "left out of a pre-training plan for a slow sync", job_id=job.job_id,
                nodes={n: round(s.sync_s) for n, s in left_out.items()},
            )
        return plan, left_out

    @guarded
    def stage_held(self, job: Job, node_id: str) -> Stage | None:
        """The stage this machine holds in the job's plan, if any."""
        if job.plan is None:
            return None
        return next(
            (s for g in job.plan.groups for s in g.stages if s.node_id == node_id), None,
        )

    @guarded
    def sync_reading(self, job: Job, stage: Stage | None) -> dict[str, Any] | None:
        """What a sync reply tells a stage about its link, for `uplink-slow`.

        The stage as it was when the upload came in: the close that upload
        made may have dropped its group for exactly this reading.
        """
        reading = None if stage is None else self._sync_reading(job, stage)
        if reading is None:
            return None
        return {
            "mb_s": round(reading.mb_s, 3), "sync_s": round(reading.sync_s, 1),
            "covered_s": round(reading.covered_s, 1),
            "slow": reading.sync_s > reading.covered_s,
        }

    @guarded
    def _drop_slow_groups(self, job: Job, leaving: frozenset[int] = frozenset()) -> None:
        """Drop each group holding a stage too slow to sync, while a group without one remains.

        At a close, where the measurement is new and a group leaves at a
        boundary as a missed sync's would. The machines go back to the pool,
        and `_fast_enough` keeps them out of the admission that follows. Only
        while a group with no slow stage remains: groups that are all slow
        send their shares at once, each over its own link, and hold nobody up.
        `leaving` are dropped for their misses at this close: they do not
        remain, so a slow group is kept if they were the only fast ones (the
        job was left with none), and a slow one of them goes for its link.
        """
        if job.plan is None:
            return
        slow = self._too_slow_to_sync(job, job.plan)
        if not slow:
            return
        by_group = self.groups(job)
        fast_stays = any(gid not in leaving and not any(n in slow for n in nodes)
                         for gid, nodes in by_group.items())
        for gid, nodes in by_group.items():
            held = [n for n in nodes if n in slow]
            if not held or (gid not in leaving and not fast_stays):
                continue
            why = "; ".join(slow[n].said(n) for n in held)
            audit().warning("group dropped for a slow sync", job_id=job.job_id,
                            group_id=gid, why=why)
            self.drop_group(job, gid, why=why)

    @guarded
    def _stage_node(self, job: Job, group_id: int) -> str:
        """The first stage of a group, by name, or `""` if it has none left."""
        nodes = sorted(
            n for n, sp in job.progress.stages.items() if sp.group_id == group_id
        )
        return nodes[0] if nodes else ""

    @guarded
    def _save_ledger(self, job: Job, led: Ledger) -> None:
        job.ledger = json.dumps(led.as_json())
        self._persist(job)

    @guarded
    def checkpoint_step(self, job: Job, before: int | None = None) -> int:
        """The step a resume from this job's checkpoints runs first, or -1.

        **The next step to run, as a sync's is** (T18). A shard is written
        after its step ran and is labelled with it, and resuming at that label
        ran the step again; a sync at boundary `b` is the weights before step
        `b`. So a shard at `s` is a resume at `s + 1`, and every resume point,
        frozen file and `resume_step` means one thing.

        `before` bounds it: the best checkpoint **at or before** that step. A
        rollback needs that and nothing else - see `rollback_spiked_groups` -
        because a checkpoint taken after the spike already contains the weights
        that spiked, and rewinding to one is not a rewind.

        The **lowest** step across the shards, not the highest. Stages
        checkpoint independently, so at any instant one may be a step ahead;
        resuming from the highest would replay the others from a point they
        never reached and quietly train some layers on data others had already
        seen.
        """
        if self.store is None:
            return -1
        # Each stage's current checkpoint and the one before it, newest first.
        # The previous one is what makes `before` answerable at all: the newest
        # is routinely after the spike a rollback is rewinding past.
        have: dict[str, set[int]] = {}
        for n, rows in self.store.adapter_history(job.job_id).items():
            # A shard at `s` resumes at `s + 1`; at or before `before` is that.
            # One at the spike's own step already took the spiked update.
            have[n] = {int(r["step"]) for r in rows if before is None or int(r["step"]) < before}
        if not job.progress.stages:
            return -1
        # Per group, and the best any *complete* group reached. Requiring every
        # stage of every group is why a G>1 job could never be recovered: one
        # group still uploading held the whole job at -1, and `_recover` refuses
        # without a checkpoint. A group that has all its layers is a resumable
        # point whatever the others are doing.
        #
        # **At a step every stage of the group holds**, which is what a freeze
        # can make a model of (`_freeze_streaming`). The lowest of each stage's
        # newest said "recoverable" where it was not: one stage holding 79 and
        # 59 and the other 39 alone (its 59 superseded before it was sent)
        # answered 39, which no freeze can make a model of.
        best = -1
        for nodes in self.groups(job).values():
            if nodes and all(have.get(n) for n in nodes):
                common = set.intersection(*(have[n] for n in nodes))
                if common:
                    best = max(best, max(common) + 1)

        # The point already frozen is one too. After a recovery or a wake
        # cleared the shards, nothing else answered until the new stages
        # checkpointed: the next error failed the job and the next departure
        # was refused a recovery, with the resume file standing (review,
        # 2026-11-08).
        frozen = self.store.resume_step(job.job_id)
        if frozen is not None and (before is None or frozen <= before):
            held = self.store.resume_path(job.job_id)
            if held is None or held[0].exists():
                best = max(best, frozen)

        # A completed outer sync is a checkpoint too, and a better one (#31,
        # #32). The global weights are the state every group agreed on at that
        # boundary, so a job that has synced is recoverable even if no stage has
        # uploaded an adapter checkpoint of its own - which is the common case
        # early on, since `checkpoint_every` is 20 steps and so is the sync
        # interval, and the sync writes first.
        if job.sync_every > 0:
            state = self.store.sync_meta(job.job_id)
            if state is not None and int(state["outer_step"]) > 0:
                at = int(state["outer_step"]) * job.sync_every
                if before is None or at <= before:
                    best = max(best, at)
        return best

    @guarded
    def _write_manifest(
        self, job: Job, step: int, when: float, entries: Any, *,
        chosen: int, optimizer_tensors: int = 0,
        sources: dict[str, str] | None = None,
    ) -> None:
        """Say what the checkpoint just frozen actually is (Sprint E).

        Best effort, and last. A manifest is an index into bytes that are
        already safely written, so failing to write it costs a reader some
        convenience and costs the run nothing - while raising here would turn a
        recoverable job into a failed one over the description of the thing that
        would have recovered it.
        """
        if self.store is None:
            return
        out = self.store.scratch(job.job_id, "resume.manifest.json")
        if out is None:
            return
        by_group = self.groups(job)
        stages = [
            {
                "node_id": st.node_id, "group_id": g.group_id,
                "stage_index": i,
                "layer_start": st.layer_start, "layer_end": st.layer_end,
                "holds_embedding": st.holds_embedding, "holds_head": st.holds_head,
            }
            for g in (job.plan.groups if job.plan else ())
            if g.group_id == chosen
            for i, st in enumerate(g.stages)
        ]
        try:
            manifest.write(out, manifest.build(
                job_id=job.job_id, step=step, mode=job.mode,
                num_layers=job.profile.num_layers, entries=entries,
                groups=by_group, stages=stages,
                optimizer=job.optimizer, optimizer_tensors=optimizer_tensors,
                sources=sources, created_at=when,
            ))
        except (OSError, ValueError, TypeError) as exc:
            log.warning(
                "could not write the checkpoint manifest",
                job_id=job.job_id, step=step, why=f"{type(exc).__name__}: {exc}",
            )

    @guarded
    def freeze_checkpoint(self, job: Job, at: float | None = None) -> int:
        """Turn the current shards into one resume file. Does not drop them.

        Called when a job is about to be re-planned. The resume file is a
        complete adapter that any arrangement of stages can read: each one takes
        the keys for the layers it now holds.

        Clearing is a separate step (`clear_shards`) and happens only once the
        re-plan has actually succeeded. Doing both here would mean a re-plan
        that changed nothing had still destroyed the shards, leaving the job
        running with no way to be recovered a second time.

        Returns the step it froze at, or -1 if there was nothing complete to
        freeze.
        """
        step = self.checkpoint_step(job)
        if step < 0 or self.store is None:
            return -1
        if self.store.resume_step(job.job_id) == step:
            return step     # frozen already, and nothing newer to freeze
        when = at if at is not None else time.time()
        streamed = self._freeze_streaming(job, step, when)
        if streamed is not None:
            return streamed
        shards = self.store.adapter_shards(job.job_id)
        try:
            # One group's, for the same reason the artefact is: the groups
            # diverge, and a resume file merged from all of them is refused.
            by_group = self.groups(job)
            chosen = 0
            if len(by_group) > 1:
                chosen, _ = self.assemble_from(job, shards)
                shards = {n: b for n, b in shards.items() if n in set(by_group[chosen])}
            blob, _ = merge(shards, job.profile.num_layers)
        except AdapterError:
            # Incomplete or overlapping. Not a checkpoint, and pretending it is
            # would resume some layers from a point they never reached.
            return -1
        self.store.put_resume(job.job_id, blob, step, when)

        # Adam's moments, best effort. A job whose stages have not all uploaded
        # them - one crashed between the two writes, or the run predates them -
        # still freezes a usable adapter checkpoint and resumes from zero
        # moments, which is what every resume did before this. Refusing the
        # whole freeze over the optional half would turn a recoverable job into
        # a failed one to protect a head start.
        moments = self.store.adapter_shards(job.job_id, "optimizer")
        if len(by_group) > 1:
            # The same one group as the weights, and it was not filtered.
            # Two groups that have both trained hold moments for the same
            # layers, so merging all of them raises an overlap - which was
            # caught and logged as "optimiser state incomplete". It was not
            # incomplete; it was more than one group's worth of a thing only one
            # group's worth of which is wanted. Every multi-group job on this
            # path therefore threw away the optimiser state Sprint A exists to
            # keep, and said something else had gone wrong while doing it.
            #
            # `_freeze_streaming` had this right, which is why it survived: on a
            # real pool the shards are files and the streamed path runs. This is
            # the fallback for a job whose shards are still database blobs.
            moments = {
                n: b for n, b in moments.items() if n in set(by_group[chosen])
            }
        if moments:
            try:
                merged, _ = merge(moments, job.profile.num_layers)
            except AdapterError as exc:
                log.warning(
                    "optimiser state incomplete; resuming with fresh moments",
                    job_id=job.job_id, why=str(exc), stages=sorted(moments),
                )
            else:
                self.store.put_resume(job.job_id, merged, step, when, kind="optimizer")
        # No manifest on this path, deliberately. `adapter.merge` returns bytes
        # and warnings; the table a manifest is built from is what
        # `merger.merge_to` works out on its way past, and re-deriving it here
        # would be a second opinion about a file this path does not even write
        # to disk. This is the fallback for a job whose shards are still
        # database blobs - a real pool takes the streamed route.
        return step

    @guarded
    def freeze_for_rollback(self, job: Job, group_id: int, step: int,
                            at: float | None = None) -> bool:
        """Make `/resume` serve the checkpoint a rollback chose. Returns whether it can.

        Before this, a rollback recorded where to rewind to and froze nothing, so
        a rewound stage fetched whatever the resume point already was - a frozen
        file from some earlier recovery, the latest global weights, or a 409 and
        a fresh start - and none of those is "the weights at `step`".

        The checkpoint is either this group's shards (each stage's newest at or
        before `step`, current or previous) or, on a job with outer sync, the
        global weights of the boundary at `step`, which `/resume` already serves
        and now caps at the step a worker asks for.
        """
        if self.store is None:
            return False
        nodes = self.groups(job).get(group_id) or []
        history = self.store.adapter_history(job.job_id)
        picked: dict[str, dict[str, Any]] = {}
        for n in nodes:
            # A shard ran its step; `step` is the one a resume runs first (T18).
            rows = [r for r in history.get(n, []) if int(r["step"]) < step]
            if not rows:
                break
            picked[n] = rows[0]
        if nodes and len(picked) == len(nodes) and min(
            int(r["step"]) for r in picked.values()
        ) + 1 == step:
            when = at if at is not None else time.time()
            # Moments only from the same checkpoint as the weights, or none:
            # a later stage's moments over earlier weights is not a resume.
            moments = self.store.adapter_history(job.job_id, "optimizer")
            same = {
                n: next((r for r in moments.get(n, [])
                         if int(r["step"]) == int(picked[n]["step"])), None)
                for n in picked
            }
            if self._pend_rows(job, picked, same, step, when):
                return True
            if self._freeze_rows(job, picked, "adapter", step, when):
                if all(same.values()):
                    self._freeze_rows(
                        job, {n: r for n, r in same.items() if r is not None},
                        "optimizer", step, when,
                    )
                return True
        if job.sync_every > 0:
            meta = self.store.sync_meta(job.job_id)
            if meta is not None and int(meta["outer_step"]) * job.sync_every == step:
                return True
        return False

    @guarded
    def _pend_rows(self, job: Job, picked: dict[str, dict[str, Any]],
                   same: dict[str, dict[str, Any] | None], step: int,
                   when: float) -> bool:
        """`_pend` for a rollback's rows, when they are all files that make a model."""
        assert self.store is not None
        if self.store.freezing(job.job_id) is None or not all(
            r["path"] for r in picked.values()
        ):
            return False
        kinds = {"adapter": {n: Path(r["path"]) for n, r in picked.items()}}
        try:
            plan(kinds["adapter"], job.profile.num_layers)
        except (MergeError, OSError) as exc:
            log.warning("cannot freeze the rollback checkpoint", job_id=job.job_id,
                        kind="adapter", step=step, why=str(exc))
            return False
        if all(r is not None and r["path"] for r in same.values()):
            moments = {n: Path(r["path"]) for n, r in same.items() if r is not None}
            try:
                plan(moments, job.profile.num_layers)
                kinds["optimizer"] = moments
            except (MergeError, OSError) as exc:
                log.warning("cannot freeze the rollback checkpoint", job_id=job.job_id,
                            kind="optimizer", step=step, why=str(exc))
        self._pend(job, step, when, kinds, chosen=None)
        return True

    @guarded
    def _freeze_rows(self, job: Job, rows: dict[str, dict[str, Any]], kind: str,
                     step: int, when: float) -> bool:
        """Merge the chosen shard rows into the job's resume file of `kind`."""
        assert self.store is not None
        name = "resume.safetensors" if kind == "adapter" else "resume.optim.safetensors"
        try:
            if all(r["path"] for r in rows.values()):
                out = self.store.scratch(job.job_id, name)
                if out is not None:
                    merge_to({n: Path(r["path"]) for n, r in rows.items()}, out,
                             job.profile.num_layers)
                    self.store.put_resume(job.job_id, b"", step, when, kind=kind,
                                          path=str(out))
                    return True
            blobs = {n: self.store.read_shard(r) for n, r in rows.items()}
            blob, _ = merge(blobs, job.profile.num_layers)
        except (AdapterError, MergeError, OSError) as exc:
            log.warning("cannot freeze the rollback checkpoint", job_id=job.job_id,
                        kind=kind, step=step, why=str(exc))
            return False
        self.store.put_resume(job.job_id, blob, step, when, kind=kind)
        return True

    @guarded
    def _freeze_streaming(self, job: Job, step: int, when: float) -> int | None:
        """Freeze the resume point from files, or None when that is not possible.

        `merge` reads one group's shards into memory and builds the merged file
        there too - about twice the model. That fires on **every recovery**,
        which is exactly when the pool is already under strain: the orchestrator
        was measured at 4.45 GB of RSS on a 7.7 GB machine doing the equivalent
        for the outer sync.

        Returns None for a job whose shards are still database blobs, or for a
        store with nowhere to write, and the caller does it the old way. The
        optimiser moments follow the same rule and stay best-effort: a job whose
        stages never uploaded them still freezes a usable checkpoint, because
        refusing the whole freeze over the optional half turns a recoverable job
        into a failed one to protect a head start.
        """
        assert self.store is not None
        out = self.store.scratch(job.job_id, "resume.safetensors")
        if out is None:
            return None
        # One group, and every one of its stages at the *same* step: the file
        # is labelled with that step, and a stage resuming from it takes its
        # layers from it. Each stage's newest shard used to be taken instead,
        # so with stage 0's step-79 checkpoint landed and stage 1's still in
        # flight, a file labelled 59 held stage 0 at 79: a model that never
        # existed (T5). History holds each stage's current and previous rows,
        # which is what a common step is found among.
        history = self.store.adapter_history(job.job_id)
        by_group = self.groups(job) or {0: sorted(job.progress.stages)}
        best, chosen = -1, 0
        for gid, nodes in sorted(by_group.items()):
            if not nodes:
                continue
            # Shards labelled with the step they ran, `step` the next to run.
            common = set.intersection(*(
                {int(r["step"]) for r in history.get(n, []) if int(r["step"]) < step}
                for n in nodes
            ))
            if common and max(common) > best:
                best, chosen = max(common), gid
        if best < 0:
            # No group has a whole model at one step. On a job whose last outer
            # sync is `step`, `/resume` serves the global weights there and
            # nothing needs freezing; otherwise this is not a checkpoint.
            if self._sync_is(job, step):
                return step
            log.warning("cannot freeze a checkpoint: no group has every stage at one step",
                        job_id=job.job_id, at_most=step)
            return -1
        rows = {
            n: next(r for r in history[n] if int(r["step"]) == best)
            for n in by_group[chosen]
        }
        if not all(r["path"] for r in rows.values()):
            return None
        paths = {n: Path(r["path"]) for n, r in rows.items()}

        # Only the headers are read here: whether these shards make a whole
        # model is decided now, and the merge itself, which at 1-2B is tens of
        # seconds of disk, waits for `settle_freezes` with no lock held.
        try:
            plan(paths, job.profile.num_layers)
        except (MergeError, OSError) as exc:
            # Incomplete or overlapping. Not a checkpoint, and pretending it is
            # would resume some layers from a point they never reached.
            log.warning("cannot freeze a checkpoint", job_id=job.job_id, why=str(exc))
            return -1
        kinds = {"adapter": paths}

        # The moments of the same step, or none: another step's moments with
        # these weights is the same mismatch one level down.
        optim = self.store.adapter_history(job.job_id, "optimizer")
        same = {
            n: next((r for r in optim.get(n, []) if int(r["step"]) == best and r["path"]), None)
            for n in paths
        }
        if all(same.values()):
            moments = {n: Path(r["path"]) for n, r in same.items() if r is not None}
            try:
                plan(moments, job.profile.num_layers)
            except (MergeError, OSError) as exc:
                log.warning(
                    "optimiser state incomplete; resuming with fresh moments",
                    job_id=job.job_id, why=str(exc),
                )
            else:
                kinds["optimizer"] = moments
        # Frozen under the step a resume runs first (T18).
        self._pend(job, best + 1, when, kinds, chosen=chosen)
        # A sync boundary newer than the shards is still the resume point:
        # `/resume` serves the global weights there, and this file stands
        # behind them under its own step.
        return step if best + 1 < step and self._sync_is(job, step) else best + 1

    @guarded
    def _sync_is(self, job: Job, step: int) -> bool:
        """Whether `step` is the boundary of the job's last stored outer sync."""
        if self.store is None or job.sync_every <= 0:
            return False
        meta = self.store.sync_meta(job.job_id)
        return meta is not None and int(meta["outer_step"]) * job.sync_every == step

    @guarded
    def _pend(self, job: Job, step: int, when: float,
              kinds: dict[str, dict[str, Path]], *, chosen: int | None) -> None:
        """Hold the shards a freeze chose, for `settle_freezes` to merge.

        Hard links, so a re-plan that clears the shards the moment this returns
        takes nothing the merge still needs, and a file on disk with what to do
        with them, so an orchestrator stopped before the merge does it at its
        next start. `chosen` None is a freeze that writes no manifest.
        """
        assert self.store is not None
        held = self.store.freezing(job.job_id)
        assert held is not None
        at = held / f"{time.time_ns():020d}"
        at.mkdir(parents=True)
        listed: dict[str, dict[str, str]] = {}
        for kind, shards in kinds.items():
            listed[kind] = {}
            for i, (node, src) in enumerate(sorted(shards.items())):
                name = f"{kind}.{i}.safetensors"
                try:
                    os.link(src, at / name)
                except OSError:
                    shutil.copyfile(src, at / name)
                listed[kind][node] = name
        (at / "pending.json").write_text(json.dumps({
            "step": step, "when": when, "chosen": chosen, "kinds": listed,
            # The manifest names a tensor's machine by the file it came from,
            # and the merge reads these links.
            "sources": {f: n for n, f in listed.get("adapter", {}).items()},
        }))

    @guarded
    def _commit_freeze(self, job_id: str, step: int, when: float,
                       written: dict[str, tuple[Path, int]], entries: Any,
                       chosen: int | None, sources: dict[str, str]) -> None:
        """Make the merged files the resume point: `settle_freezes`' last step."""
        assert self.store is not None
        for kind, (out, _) in written.items():
            self.store.put_resume(job_id, b"", step, when, kind=kind, path=str(out))
        job = self._jobs.get(job_id)
        if job is not None and chosen is not None and entries is not None:
            # From the table `merge_to` worked out on its way past. Building it
            # from anything else would be a second opinion about the file that
            # was just written.
            self._write_manifest(
                job, step, when, entries, chosen=chosen,
                optimizer_tensors=written.get("optimizer", (None, 0))[1],
                sources=sources,
            )

    @guarded
    def clear_shards(self, job: Job) -> None:
        """Drop the shards, once their contents are safely frozen.

        The new stage set uploads its own. Keeping the old ones risks a merge
        where two shards claim the same layer because the split moved under
        them.
        """
        if self.store is not None:
            self.store.clear_adapters(job.job_id)
        self._forget_peer_steps(job)

    @guarded
    def resume_checkpoint(
        self, job: Job, kind: str = "adapter", at_most: int | None = None
    ) -> tuple[bytes, int]:
        """The frozen checkpoint this job resumes from.

        `optimizer` may legitimately be absent where `adapter` is not: a job
        checkpointed before moments were kept, or a stage that crashed between
        writing the two. Resuming without them is what every resume did until
        now, so it is a 404 the worker treats as "start Adam at zero" rather
        than a failure.
        """
        frozen = self.store.get_resume(job.job_id, kind) if self.store else None
        # A row whose file has gone reads as empty bytes, and empty bytes served
        # as a checkpoint kill the trainer on "header too small" (2026-09-28).
        # Missing is missing: the worker handles a 409.
        if frozen is not None and not frozen[0]:
            frozen = None
        frozen = _within(frozen, kind, at_most)

        # The global weights from the last outer sync, when they are newer
        # (#31, #32).
        #
        # This is what a group replaced on its own has to load: the other groups
        # went on training from those weights, and a replacement starting from a
        # frozen checkpoint taken before the last sync would be behind everyone
        # and would drag the average back at the next outer step. It is also the
        # better answer for a whole-job restart, for the same reason - it is the
        # most recent state every group agreed on.
        #
        # Adapter only. There is no averaged optimiser state and there should
        # not be: the outer step replaces the weights. But a stage's own moments
        # are not cleared at a sync (`inner_moments` is `keep` by default, O4),
        # so the route serves each stage its own from the interval's end
        # (`own_moments_path`) rather than starting Adam at zero.
        if kind == "adapter" and job.sync_every > 0 and self.store is not None:
            # Decide from the metadata, then read the weights only if this
            # branch is the answer. It used to read them to find out whether it
            # wanted them, which on a job with a frozen point newer than the
            # last sync is a whole model loaded and discarded.
            meta = self.store.sync_meta(job.job_id)
            if meta is not None and int(meta["outer_step"]) > 0:
                at = int(meta["outer_step"]) * job.sync_every
                if (frozen is None or at >= frozen[1]) and (at_most is None or at <= at_most):
                    state = self.store.get_sync(job.job_id)
                    if state is not None and state["weights"]:
                        return bytes(state["weights"]), at

        if frozen is None:
            raise AdapterError(
                f"job {job.job_id} has no {kind} checkpoint to resume from"
            )
        return frozen

    @guarded
    def _sync_point(
        self, job: Job, node_id: str, outer_step: int,
    ) -> tuple[int, Path | None, tuple[int, int, bool, bool]] | None:
        """What `sync_fetch_to` cuts from: the step served, the weights file, and
        this stage's part of the model. None while `outer_step` is still open."""
        if self.store is None:
            raise AdapterError("this orchestrator has no store; nothing can be synced")
        state = self.store.sync_meta(job.job_id)
        if state is None or int(state["outer_step"]) <= outer_step:
            return None
        held = self._held_by(job, node_id)
        if held is None:
            raise AdapterError(f"{node_id} is not a stage of job {job.job_id}")
        paths = self.store.sync_paths(job.job_id)
        return int(state["outer_step"]), (paths[0] if paths is not None else None), held

    @guarded
    def _sync_served(self, job: Job) -> int:
        """The outer step the global weights are from now, or -1 for none."""
        state = self.store.sync_meta(job.job_id) if self.store is not None else None
        return int(state["outer_step"]) if state is not None else -1

    @guarded
    def resume_checkpoint_path(
        self, job: Job, kind: str = "adapter", at_most: int | None = None
    ) -> tuple[Path, int] | None:
        """The same answer as `resume_checkpoint`, as a file, or None.

        Same precedence: the global weights when the last outer sync is newer
        than the frozen point, because a group replaced on its own has to load
        what the others went on training from. None means there is no file to
        stream and the caller reads bytes - an old job's checkpoint is still
        that job's checkpoint.
        """
        if self.store is None:
            return None
        frozen = _within(self.store.resume_path(job.job_id, kind), kind, at_most)
        if kind == "adapter" and job.sync_every > 0:
            paths = self.store.sync_paths(job.job_id)
            state = self.store.sync_meta(job.job_id) if paths else None
            if paths is not None and state is not None and int(state["outer_step"]) > 0:
                at = int(state["outer_step"]) * job.sync_every
                if (frozen is None or at >= frozen[1]) and (at_most is None or at <= at_most):
                    return paths[0], at
            # A boundary the sync has since passed, where its weights were
            # kept: a machine admitted at 310 that asked after the next close
            # was served the frozen point from 220 as 310 (`netns_pilot`,
            # 2026-11-08).
            if at_most is not None and at_most > 0 and at_most % job.sync_every == 0 and (
                frozen is None or at_most > frozen[1]
            ):
                kept = self.store.step_weights(job.job_id, at_most // job.sync_every)
                if kept is not None:
                    return kept, at_most
        return frozen

    @guarded
    def held_by(self, job: Job, node_id: str) -> tuple[int, int, bool, bool] | None:
        """`_held_by` under the lock: what `node_id` holds in the plan now."""
        return self._held_by(job, node_id)

    @guarded
    def own_checkpoint_path(
        self, job: Job, node_id: str, kind: str, step: int
    ) -> tuple[Path, int] | None:
        """This stage's own shard of `kind` written at `step - 1`, or None.

        What a resume at `step` is, for a stage still in the plan that wrote
        it (a re-plan clears every shard). The job has one resume file, so a
        freeze for one group, a rollback or a rejoin, replaced the one another
        group's stages were about to fetch, and they resumed on the other's
        weights from an earlier step (review, 2026-11-08). For where the job's
        own answer does not carry the step asked for.
        """
        if self.store is None or not node_id or step <= 0:
            return None
        for r in self.store.adapter_history(job.job_id, kind).get(node_id, []):
            if int(r["step"]) == step - 1 and r["path"] and Path(r["path"]).exists():
                return Path(r["path"]), step
        return None

    @guarded
    def own_moments_path(
        self, job: Job, node_id: str, at_most: int | None = None
    ) -> tuple[Path, int] | None:
        """This stage's own moments, when what it resumes from is the sync's weights.

        The global weights carry no moments and a stage keeps its own across a
        sync (`inner_moments` keep, O4), so the moments that go with the weights
        at boundary `b` are the stage's own from step `b - 1`, the interval's
        last, which is the step its checkpoint is written at. Per stage because
        each group's moments are its own: the frozen file holds one group's.
        Where it has none from there, its newest from before: a checkpoint
        lands on every k-th boundary only (the trainer's `_checkpoint_due`: a
        sync every 10, a checkpoint every 20), and a stage that sat out
        intervals resumes after them. Older moments are what the stage would
        carry into a sync anyway (DiLoCo pairs its own with the global weights
        at every boundary), and the second moment, which sets each step's
        size, moves over a thousand steps; zeros make every first update full
        size, the spike a restart measures as. And the moments a clear kept
        (`Store.kept_moments`): a machine that left a sync job had its shards
        dropped and nothing froze its moments, so it came back at zero, at
        eight resumes of ten in one `netns_pilot` run (2026-11-08).
        None, and the frozen answer stands, wherever that is not the case.
        """
        if self.store is None or job.sync_every <= 0 or not node_id:
            return None
        weights = self.resume_checkpoint_path(job, "adapter", at_most)
        meta = self.store.sync_meta(job.job_id)
        if weights is None or meta is None:
            return None
        at = int(meta["outer_step"]) * job.sync_every
        if weights[1] != at:
            # Or the kept weights of a boundary the sync has since passed.
            if weights[0] != self.store.step_weights(job.job_id, weights[1] // job.sync_every):
                return None
            at = weights[1]
        rows = self.store.adapter_history(job.job_id, "optimizer").get(node_id, [])
        kept = self.store.kept_moments(job.job_id, node_id)
        held = [r for r in [*rows, *([kept] if kept else [])]
                if int(r["step"]) < at and r["path"] and Path(r["path"]).exists()]
        row = max(held, key=lambda r: int(r["step"]), default=None)
        if row is None:
            return None
        return Path(row["path"]), at

    @guarded
    def _rejoin_step(self, job: Job, group_id: int) -> int:
        """Where a stage asking again mid-run resumes, from weights `/resume` serves.

        Its group's own checkpoint is a shard, and `/resume` serves only a
        frozen file or the global weights, so promising that step answered 409
        and the stage trained on from fresh weights while reporting the step
        (2026-09-29, a laptop leaving a two-group run and coming back). A job
        that has synced resumes at its last outer boundary instead: the weights
        every group holds, and a loop that syncs in step with theirs again. One
        that has not freezes its checkpoint first, as a recovery does; if there
        is nothing to freeze the step stands, and the trainer says so.
        """
        closed = self.sync_step(job)
        if job.sync_every > 0 and closed > 0:
            return closed * job.sync_every
        # This group's own checkpoint, frozen for it: the job's best was
        # another group's further on, whose weights this one never trained
        # toward (review, 2026-11-08). The shard ran `at_step` (T18).
        at_step = self._group_checkpoint(job, group_id)
        if at_step >= 0 and self.freeze_for_rollback(job, group_id, at_step + 1):
            return at_step + 1
        return -1

    @guarded
    def _group_checkpoint(self, job: Job, group_id: int, before: int | None = None) -> int:
        """The last step this one group has a shard for on every stage, or -1.

        `checkpoint_step` answers the same question for the *best* complete
        group, which is what a rollback and a recovery want. A stage rejoining
        its own group wants its own group: resuming it at another group's
        further-on checkpoint would hand it weights it never trained toward.

        A step every stage holds, by `checkpoint_step`'s rule: the lowest of
        each one's newest promised 40 where one held 79 and 59 and the other
        39 alone, a point no freeze makes, and the stage ran on fresh weights.
        """
        if self.store is None:
            return -1
        nodes = self.groups(job).get(group_id) or []
        if not nodes:
            return -1
        history = self.store.adapter_history(job.job_id)
        have = [{int(r["step"]) for r in history.get(n, [])
                 if before is None or int(r["step"]) < before} for n in nodes]
        return max(set.intersection(*have), default=-1)

    @guarded
    def _group_resume_point(self, job: Job, group_id: int, before: int) -> int:
        """Where one group can rewind to from a spike at `before`, or -1.

        Its own shards' common step (a resume at the step after it), or the
        last outer boundary at or before `before`: the two things
        `freeze_for_rollback` can serve for this group.
        """
        at = self._group_checkpoint(job, group_id, before=before)
        best = at + 1 if at >= 0 else -1
        if job.sync_every > 0 and self.store is not None:
            meta = self.store.sync_meta(job.job_id)
            if meta is not None and int(meta["outer_step"]) > 0:
                boundary = int(meta["outer_step"]) * job.sync_every
                if boundary <= before:
                    best = max(best, boundary)
        return best

    @guarded
    def groups(self, job: Job) -> dict[int, list[str]]:
        """Which stages belong to which data-parallel group, by node."""
        out: dict[int, list[str]] = {}
        for node_id, sp in job.progress.stages.items():
            out.setdefault(sp.group_id, []).append(node_id)
        return {g: sorted(nodes) for g, nodes in sorted(out.items())}

    @guarded
    def assemble_from(self, job: Job, shards: Collection[str]) -> tuple[int, list[int]]:
        """Pick the group to build the artefact from. Returns `(chosen, redundant)`.

        **This is the whole of #12.** `n_groups = len(peers) // stages_per_group`
        happily produced four groups of one stage from four lab machines and a
        model that fits on one card, and at the time nothing all-reduced, so the
        groups trained disjoint slices of the corpus and diverged into four
        different adapters. Merging all of them raised
        `layer 0 is in shards from both lab0 and lab1`, so `GET /jobs/{id}/adapter`
        answered 409 forever and `freeze_checkpoint` returned -1, meaning the job
        could never be recovered either. Reproduced.

        Group 0 by preference, because with nothing to distinguish the groups the
        arbitrary choice should at least be stable - a job assembled twice must
        produce the same bytes. But preference, not a rule: a group that did not
        finish uploading has no artefact in it, and refusing on that basis while
        a complete group sits beside it would be throwing away the run to honour
        a tie-break.

        Clamping to one group was the other option and was rejected: it breaks
        D16's promise that volunteers are used once a job is anchored, leaving
        three of four lab machines idle. This wastes their compute instead, which
        is the same waste made visible rather than prevented - and it disappears
        when DiLoCo (#31) gives the second group something to do.
        """
        by_group = self.groups(job)
        complete = [
            g for g, nodes in by_group.items() if nodes and all(n in shards for n in nodes)
        ]
        if not complete:
            raise AdapterError(
                "no data-parallel group has uploaded all of its stages; a partial "
                "adapter loads as the untouched base for the missing layers"
            )
        chosen = 0 if 0 in complete else complete[0]
        return chosen, [g for g in by_group if g != chosen]

    @guarded
    def merged_adapter(self, job: Job) -> tuple[bytes, list[str]]:
        """The finished adapter, or a refusal that says exactly what is wrong.

        Merged on demand rather than at upload. The shards are the durable
        thing; a second stored copy could disagree with them after a re-upload,
        and re-deriving twenty megabytes is cheaper than that class of bug.

        Assembled from **one** data-parallel group. See `assemble_from`.
        """
        if self.store is None:
            raise AdapterError("this orchestrator has no store; nothing was kept")
        shards = self.store.adapter_shards(job.job_id)
        if not shards:
            raise AdapterError("no stage has uploaded its adapter yet")

        by_group = self.groups(job)
        if len(by_group) <= 1:
            missing = [n for n in job.progress.stages if n not in shards]
            if missing:
                raise AdapterError(
                    f"still waiting on {', '.join(sorted(missing))}; a partial adapter "
                    "loads as the untouched base for the missing layers"
                )
            return merge(shards, job.profile.num_layers)

        chosen, redundant = self.assemble_from(job, shards)
        mine = {n: b for n, b in shards.items() if n in set(by_group[chosen])}
        blob, warnings = merge(mine, job.profile.num_layers)
        warnings.append(self.redundancy_note(job, chosen, redundant))
        # The audit channel, because this is compute the pool spent and cannot
        # show anything for. Silently wasting three quarters of a pool is a
        # different bug from silently producing an unassemblable plan, but it is
        # still a silent one.
        audit().info(
            "adapter assembled from one group",
            job_id=job.job_id, group=chosen, redundant_groups=redundant,
            stages_used=by_group[chosen],
            stages_redundant=[n for g in redundant for n in by_group[g]],
        )
        return blob, warnings

    @guarded
    def artefact_sources(
        self, job: Job
    ) -> tuple[dict[str, Path], int | None, list[int]]:
        """The shard files the finished artefact is merged from (`merge_artefact_to`).

        `merger.merge_to` refuses the same two things `merge` does - a layer
        claimed twice, and a layer claimed by nobody - because both produce a
        file that loads perfectly and is a different model. It needs the shards
        as paths, so a job whose shards predate them raises `_NotOnDisk` and the
        caller falls back to the in-memory merge: an old artefact is still
        somebody's artefact. Returns the paths, the group chosen (None for one
        group), and the groups left out.
        """
        if self.store is None:
            raise AdapterError("this orchestrator has no store; nothing was kept")
        paths = {
            n: Path(p) for n, p in self.store.adapter_paths(job.job_id).items()
        }
        by_group = self.groups(job)
        if len(by_group) > 1:
            # Who has a shard, from the rows: the bytes are a model per group,
            # and this runs under the lock for every adapter download (D3).
            have = {
                str(r["node_id"]) for r in self.store.adapter_meta(job.job_id)
                if r["node_id"] not in paths or paths[r["node_id"]].is_file()
            }
            if not have:
                raise AdapterError("no stage has uploaded its adapter yet")
            chosen, redundant = self.assemble_from(job, have)
            wanted = set(by_group[chosen])
            audit().info(
                "adapter assembled from one group",
                job_id=job.job_id, group=chosen, redundant_groups=redundant,
                stages_used=by_group[chosen],
                stages_redundant=[n for g in redundant for n in by_group[g]],
            )
        else:
            chosen, redundant, wanted = None, [], set(job.progress.stages)

        missing_paths = wanted - set(paths)
        if missing_paths:
            raise _NotOnDisk(sorted(missing_paths))
        return {n: p for n, p in paths.items() if n in wanted}, chosen, redundant

    @guarded
    def layers_of(self, job_id: str) -> int:
        """How many layers this job's model has, for a merge done outside the lock."""
        return self._jobs[job_id].profile.num_layers

    # ───────────── spot-checked arithmetic (#33, D14) ─────────────
    #
    # D14 meters *verified* work. What `corroborated_steps` checks is whether a
    # stage's step count matched its group's median - a real check on a real lie,
    # and not a check on any arithmetic. These are what let it mean more.
    #
    # A stage commits to the boundary activations it computed; the orchestrator
    # samples a few and asks somebody to recompute them. The commitment is
    # cheap, the recomputation is not, and because a stage cannot know which of
    # its claims will be sampled, honesty is incentivised on all of them.

    @guarded
    def record_commitment(
        self, job: Job, node_id: str, payload: dict[str, Any],
        at: float | None = None,
    ) -> Commitment:
        """Take one claim about one microbatch.

        The node comes from the authenticated request rather than the payload:
        a stage must not be able to commit as another stage, since a false
        commitment attributed elsewhere is a way to have somebody else's credit
        marked unverified.
        """
        if self.store is None:
            raise AdapterError("this orchestrator has no store; nothing can be checked")
        if node_id not in job.progress.stages:
            raise AdapterError(f"{node_id} is not a stage of job {job.job_id}")
        claim = Commitment.from_json({**payload, "job_id": job.job_id}, node_id=node_id)
        # D92: each (step, microbatch) is a row here and in every replica, so
        # only work the job asks for is taken.
        if not (0 <= claim.step < job.steps and 0 <= claim.microbatch < job.microbatches):
            raise CommitError(
                f"step {claim.step}, microbatch {claim.microbatch} is not in this job "
                f"({job.steps} steps of {job.microbatches} microbatches)"
            )
        self.store.put_commitment(
            job.job_id, node_id, claim.step, claim.microbatch,
            json.dumps(claim.as_json()),
            at if at is not None else time.time(),
        )
        return claim

    @guarded
    def challenges(self, job: Job, limit: int = 4, seed: int = 0) -> list[dict[str, Any]]:
        """Which commitments to have recomputed, and what a verifier needs.

        Sampled rather than exhaustive - that is the whole design; checking
        everything doubles the cost of the pool. Sampled *pseudo-randomly from a
        seed* so the same question asked twice gets the same answer, which makes
        this testable and makes a challenge idempotent if a verifier retries.

        **Only steps whose weights still exist can be challenged**, and that is
        a real constraint rather than a simplification. A LoRA adapter changes
        every step, so recomputing step 7 needs the weights as they were at step
        7; the pool keeps a checkpoint every 20 steps or more (T14b) and an outer sync every 20,
        not one per step. A commitment at a step nobody can reconstruct is a
        claim nobody can check, so it is not offered as a challenge and is not
        counted as unverified either - it is simply not evidence.
        """
        if self.store is None:
            return []
        rows = [
            r for r in self.store.commitments(job.job_id, unchecked_only=True)
            if self._reconstructable(job, int(r["step"]))
        ]
        if not rows:
            return []
        rng = random.Random(f"{job.job_id}:{seed}")
        rng.shuffle(rows)
        out = []
        for row in rows[:limit]:
            claim = json.loads(row["claim"])
            stage = job.progress.stages.get(row["node_id"])
            out.append({
                "job_id": job.job_id,
                "node_id": row["node_id"],
                "step": int(row["step"]),
                "microbatch": int(row["microbatch"]),
                "layers": claim["layers"],
                "dtype": claim["dtype"],
                # The positions to look at, and **not** the values there.
                # A challenge carrying the committed values would let a verifier
                # echo them back and pass everything without computing anything,
                # which is the cheapest possible way to be a useless verifier.
                "indices": claim["indices"],
                "count": claim["count"],
                # The windows the claim says it read, which the verifier reads
                # too rather than rebuilding a stream a lease made (D20).
                "windows": claim.get("windows", []),
                "corpus": claim.get("corpus", ""),
                "width": claim.get("width", 0),
                # What weights to load. The verifier fetches this checkpoint
                # rather than guessing, because "the current adapter" is a
                # different model from the one that produced the claim.
                "weights_at": self._checkpoint_at(job, int(row["step"])),
                # Which shard the tokens come from. Groups train disjoint slices
                # of the corpus (#31), so a verifier reading the wrong group's
                # shard recomputes a different microbatch and condemns honest
                # work.
                "group_id": stage.group_id if stage else 0,
                "groups": job.plan.num_groups if job.plan else 1,
                "model_name": job.model_name,
                "microbatches": job.microbatches,
                "batch": job.batch,
                "seq_len": job.seq_len,
                # Parsed, and None when there is none - the same shape the
                # assignment uses. Handing the raw string across would send
                # `--dataset ""` to a verifier, which then tries to parse an
                # empty spec instead of falling back to the smoke corpus the
                # claimant actually trained on.
                "dataset": json.loads(job.dataset) if job.dataset else None,
                # The job's, which a verifier must build the same adapter with
                # to reproduce the claim (T9).
                "lora_rank": job.lora_rank,
                "lora_alpha": job.lora_alpha,
            })
        return out

    @guarded
    def _reconstructable(self, job: Job, step: int) -> bool:
        return self._checkpoint_at(job, step) >= 0

    @guarded
    def _checkpoint_at(self, job: Job, step: int) -> int:
        """The weights `step` ran on, by the step the pool holds them under, or -1.

        Only those, exactly (D20): recomputed on any other weights an honest
        stage's activation differs, the check fails and its credit is refused.
        An outer sync's step is the next to run, and so is a frozen
        checkpoint's since T18, so either at `step` is what `step` ran on. One
        further back is a model the weights have moved on from, and a claim
        with neither is not challenged. A file frozen before T18 is labelled
        with the step done, so its claim goes unchallenged rather than wrongly
        challenged, which is the safe side.

        The frozen step is read without its file, which is the whole model for
        a full-weight job, once per unchecked commitment and under the lock.
        """
        if self.store is None:
            return -1
        if job.sync_every > 0 and step > 0 and step % job.sync_every == 0:
            state = self.store.sync_meta(job.job_id)
            if state is not None and int(state["outer_step"]) * job.sync_every == step:
                return step
        if self.store.resume_step(job.job_id, "adapter") == step:
            return step
        return -1

    @guarded
    def record_verdict(
        self, job: Job, node_id: str, step: int, microbatch: int,
        got: Evidence, by: str = "",
    ) -> Verdict:
        """Check what a verifier reported against what was claimed, and store it."""
        if self.store is None:
            raise AdapterError("this orchestrator has no store; nothing can be checked")
        rows = [
            r for r in self.store.commitments(job.job_id, node_id)
            if int(r["step"]) == step and int(r["microbatch"]) == microbatch
        ]
        if not rows:
            raise AdapterError(
                f"no commitment from {node_id} for step {step} microbatch {microbatch}"
            )
        claim = Commitment.from_json(json.loads(rows[0]["claim"]), node_id=node_id)
        verdict = check_against(claim, got)
        self.store.record_verdict(
            job.job_id, node_id, step, microbatch, verdict.ok, verdict.reason
        )
        audit().info(
            "arithmetic spot-check",
            job_id=job.job_id, node_id=node_id, step=step, microbatch=microbatch,
            ok=verdict.ok, checked_by=by, reason=verdict.reason,
            layers=[claim.layer_start, claim.layer_end],
        )
        if not verdict.ok:
            log.warning(
                "a stage's arithmetic did not check out",
                job_id=job.job_id, node_id=node_id, step=step,
                microbatch=microbatch, reason=verdict.reason,
            )
        return verdict

    @guarded
    def spot_check_results(self, job: Job) -> dict[str, dict[str, int]]:
        """Per node: how many of its claims were checked, and how many held.

        Three states per commitment and this keeps them apart. A node with no
        checked commitments is not a node that failed - it is a node nobody
        looked at, and a ledger that cannot tell those apart is the one D14
        already had.
        """
        if self.store is None:
            return {}
        out: dict[str, dict[str, int]] = {}
        for row in self.store.commitments(job.job_id):
            got = out.setdefault(
                row["node_id"], {"claimed": 0, "checked": 0, "passed": 0}
            )
            got["claimed"] += 1
            if row["checked"] is None:
                continue
            got["checked"] += 1
            got["passed"] += int(row["checked"])
        return out

    @guarded
    def verification_work(self, limit: int = 1, seed: int = 0) -> list[dict[str, Any]]:
        """Challenges across every running job, for an idle anchor to pick up.

        Pool-wide rather than per job, because a verifier does not know which
        jobs exist and should not have to ask about each one. Terminal jobs are
        skipped: their credit is already settled, and re-litigating a payment
        made an hour ago is a different feature from spot-checking a run.
        """
        out: list[dict[str, Any]] = []
        for job in reversed(list(self._jobs.values())):
            if job.state in TERMINAL:
                continue
            for one in self.challenges(job, limit, seed):
                out.append(one)
                if len(out) >= limit:
                    return out
        return out

    # ─────────────── the group as the failure domain (#32) ───────────────
    #
    # Recovery used to restart the whole job with a replacement set, which is
    # the industry baseline rather than a deficit: TorchElastic kills every
    # surviving worker on a membership change, and Determined and Ray Train both
    # restart from a checkpoint.
    #
    # TorchFT does better on exactly this topology, and the reason it can is the
    # reason we can: pipeline stages live **inside** a data-parallel group, so a
    # stage death is confined to its group and the other G-1 keep training. Meta
    # measured 82.3% step efficiency at a failure every 60 seconds over 1100
    # failures. It depends on DiLoCo, which is why this comes after #31 and not
    # before it.
    #
    # What makes it sound here is that groups exchange **adapters, not
    # activations**. A replacement group has no peer waiting on a tensor from
    # the old one; it only has to be present at the next outer sync. So there is
    # no live re-stitching, which is the thing #32 explicitly says not to
    # attempt - ReCycle, Oobleck and Gemini all achieve it and all were measured
    # on interconnects 450 to 1400 times faster than ours.

    @guarded
    def group_of(self, job: Job, node_id: str) -> int | None:
        """Which data-parallel group a node holds a stage in."""
        sp = job.progress.stages.get(node_id)
        return sp.group_id if sp else None

    @guarded
    def healthy_groups(self, job: Job, broken: set[str]) -> list[int]:
        """Groups with no broken stage in them, and not already excused.

        A group is whole or it is nothing: it holds a contiguous pipeline, so
        one dead stage in the middle stops the group as surely as all of them.

        An excused group is still in the plan until an outer close drops it,
        and it is not training. Counted here, it let the last group standing
        be excused on the strength of ones that had already gone, and a job
        with nobody in it waited for the stall clock (the 2026-10-01
        rehearsal).
        """
        out = []
        for group_id, nodes in self.groups(job).items():
            if group_id not in job.excused_groups and not set(nodes) & broken:
                out.append(group_id)
        return out

    @guarded
    def replan_group(
        self, job: Job, group_id: int, *, avoid: set[str] | None = None,
        resume_step: int = -1, now: float | None = None,
    ) -> tuple[bool, str]:
        """Put one group back on new machines, leaving the others alone.

        Returns `(replaced, why)`. The job's plan, progress and assignments are
        updated for this group only; every other group keeps the machines,
        layer split and stage ordering it already had, so nothing that is
        currently training is disturbed.

        The replacement is free to have a **different number of stages and a
        different layer split** from the group it replaces, and that is not a
        loophole - it is what lets a group come back on whatever is spare rather
        than only on machines shaped like the ones that died. Nothing downstream
        cares: groups meet only at the outer sync, and `diloco.average` keys on
        the parameter name, so two groups that split the model differently
        average correctly. This is the payoff for that decision.
        """
        if job.plan is None:
            return False, "the job has no plan to replace a group in"
        if not any(g.group_id == group_id for g in job.plan.groups):
            return False, f"group {group_id} is not in this job"

        avoid = set(avoid or ()) | self.evaluators()
        # Machines the other groups are using. They are still training and must
        # not be taken, whatever the solver would prefer; nor what other jobs
        # hold (BACKLOG D25).
        elsewhere = {
            node
            for g in job.plan.groups if g.group_id != group_id
            for node in (s.node_id for s in g.stages)
        } | set(self._held_elsewhere(job))
        candidates = [
            p for p in credit_own_footprint(job, self.registry.dispatchable_peers(now))
            if p.node_id not in elsewhere and p.node_id not in avoid
        ]
        if not candidates:
            return False, "nothing is left that is not already in this job"

        try:
            one, _ = self._fast_enough(job, candidates, lambda some: solve(
                some,
                self.registry.links(),
                job.profile,
                ports=self.registry.ports(),
                # Group 0 keeps the submitter's pin when it is the one replaced
                # (D12); a replacement planned without it dropped the pin.
                submitter_id=job.submitter_id if group_id == 0 else None,
                pinned_first_k=job.pinned_first_k if group_id == 0 else 0,
                seq_len=job.seq_len,
                max_groups=1,
                batch=job.batch,
                microbatches=job.microbatches,
                recompute=job.recompute,
                loss_chunk=job.loss_chunk,
                tier1_only=job.tier1_only,
                # D21. A full-weight stage pays for gradients and
                # optimiser state; a LoRA stage does not. Passed at
                # every call site rather than three of them, because
                # `batch` reached three and the shrunken-pool fallback
                # went on sizing against weights alone - the 42%
                # undercount, on the one branch least able to absorb it.
                mode=job.mode,
                optimizer=job.optimizer,
            ), keep_slow=False)
        except TopologyError as exc:
            return False, f"no replacement group fits: {exc}"
        if not one.groups:
            return False, "the solver returned no group"

        before = {s.node_id for g in job.plan.groups if g.group_id == group_id
                  for s in g.stages}
        replacement = dataclasses.replace(one.groups[0], group_id=group_id)
        after = {s.node_id for s in replacement.stages}
        if after == before:
            # The same machines, including whichever one just died. Restarting
            # onto them would lose the interval since the last sync again, and
            # again.
            return False, "the solver returned the same machines"

        # Before the plan moves: `before`'s stage rows and layer ranges are the
        # only basis D14 has for what these machines ran, and both are about to
        # be replaced.
        self.settle_departed(job, before, at=now)
        job.plan = dataclasses.replace(
            job.plan,
            groups=tuple(
                replacement if g.group_id == group_id else g for g in job.plan.groups
            ),
        )
        # Only this group's stage rows. The others are mid-run and their step
        # counts, losses and credit basis are live data.
        for node in before:
            job.progress.stages.pop(node, None)
        for i, stage in enumerate(replacement.stages):
            job.progress.track(stage.node_id, group_id, i)
        job.progress.relaunched |= set(before) & {s.node_id for s in replacement.stages}
        # And out of the store, as `drop_group` does: a restart brought a
        # replaced stage back, to be paid again and to count in its old
        # group's median (review, 2026-11-08).
        if self.store is not None:
            self.store.delete_stages(job.job_id, sorted(set(before) - set(after)))

        job.group_resume[group_id] = resume_step
        # The old group's rollback skip is no offset for its replacement, which
        # reads the lease from the boundary (review, 2026-11-08).
        self._forget_skip(job, group_id)
        job.group_restarts[group_id] = job.group_restarts.get(group_id, 0) + 1
        # Its shards belong to a stage set that no longer exists and to a layer
        # split that may have moved. The other groups' shards are untouched,
        # which is the whole point.
        self.clear_group_shards(job, before)
        self._persist(job, progress=True)
        return True, (
            f"group {group_id} replaced {', '.join(sorted(before))} with "
            f"{', '.join(sorted(after))}"
        )

    @guarded
    def clear_group_shards(self, job: Job, nodes: set[str]) -> None:
        """Drop the adapter and sync shards of machines leaving a job.

        Scoped to the nodes given, unlike `clear_shards`. The surviving groups'
        shards are the thing that makes an outer sync possible while one group
        is being replaced, so clearing all of them would turn a group failure
        into a job-wide loss of exactly the state #32 exists to preserve.
        """
        if self.store is None:
            return
        for node in nodes:
            self.store.drop_adapter(job.job_id, node)

    @guarded
    def try_admit_group(self, job: Job, now: float | None = None) -> tuple[bool, str]:
        """Admit a new data-parallel group to a running job at an outer-sync boundary (D17).

        Zero mid-step disruption: existing groups keep training undisturbed.
        The new group is assigned the current global weights and issued a fresh lease
        from the Ledger.
        """
        if job.plan is None:
            return False, "the job has no plan"
        if job.state is not JobState.RUNNING:
            return False, f"job is {job.state.value}, not running"
        if job.sync_every <= 0:
            return False, "job has no outer sync"
        led = self.ledger_for(job)
        if led is None:
            return False, "job has no lease ledger"
        # A group admitted where the run ends has nothing to train: it takes one
        # microbatch, reports done, misses every sync after, and is dropped. On
        # 2026-10-29 one was admitted at step 220 of a 200-step run, and again
        # at 260.
        if job.steps > 0 and self.sync_step(job) * job.sync_every >= job.steps:
            return False, "the run ends at this boundary"

        in_use = {
            s.node_id
            for g in job.plan.groups
            for s in g.stages
        }
        # **`None`, not `now`.** Two clocks, and neither mentions the other:
        # `now` here is `accept_sync`'s `time.time()`, because a lease is stamped
        # in wall time, while the registry runs entirely on `time.monotonic()`.
        # Handing it a wall-clock reading made every heartbeat look about fifty
        # years old, so phi saturated, every node read as draining, and
        # `dispatchable_peers` returned nothing. Admission could never fire and
        # said only "no spare machines".
        #
        # It passed every unit test, because a test picks one number - 420.0 -
        # and uses it for the heartbeats and the lease alike, so the two clocks
        # agree in a test and disagree everywhere else. Found on hardware with
        # three idle machines and `G` stuck at 2.
        # Nor an evaluator, nor a machine another job holds (BACKLOG D25).
        taken = in_use | self.evaluators() | set(self._held_elsewhere(job))
        candidates = [
            p for p in credit_own_footprint(job, self.registry.dispatchable_peers())
            if p.node_id not in taken
        ]
        if not candidates:
            return False, "no spare machines"

        try:
            one, _ = self._fast_enough(job, candidates, lambda some: solve(
                some,
                self.registry.links(),
                job.profile,
                ports=self.registry.ports(),
                seq_len=job.seq_len,
                max_groups=1,
                batch=job.batch,
                microbatches=job.microbatches,
                recompute=job.recompute,
                loss_chunk=job.loss_chunk,
                tier1_only=job.tier1_only,
                mode=job.mode,
                optimizer=job.optimizer,
            ), keep_slow=False)
        except TopologyError as exc:
            return False, f"no new group fits: {exc}"

        if not one.groups:
            return False, "the solver returned no group"

        new_gid = max(g.group_id for g in job.plan.groups) + 1
        new_group = dataclasses.replace(one.groups[0], group_id=new_gid)

        job.plan = dataclasses.replace(
            job.plan,
            groups=tuple(list(job.plan.groups) + [new_group]),
        )
        obsolete_warning = job.plan.tier1_group_limit_warning
        if obsolete_warning is not None:
            job.plan = dataclasses.replace(
                job.plan,
                warnings=tuple(w for w in job.plan.warnings if w != obsolete_warning),
                tier1_group_limit_warning=None,
            )
            job.warnings = tuple(w for w in job.warnings if w != obsolete_warning)

        for i, stage in enumerate(new_group.stages):
            job.progress.track(stage.node_id, new_gid, i)

        resume_step = self.sync_step(job) * job.sync_every
        job.group_resume[new_gid] = resume_step

        first_node = new_group.stages[0].node_id
        lease = self.lease_for(job, new_gid, first_node, at=now)

        self._persist(job, progress=True)
        log.info(
            "admitted new group to running job",
            job_id=job.job_id, group_id=new_gid,
            stages=[s.node_id for s in new_group.stages],
            total_groups=len(job.plan.groups),
            resume_step=resume_step,
            lease=lease.as_json() if lease else None,
        )
        audit().info(
            "group admitted",
            job_id=job.job_id, group_id=new_gid,
            num_groups=len(job.plan.groups),
            stages=[s.node_id for s in new_group.stages],
            resume_step=resume_step,
        )
        return True, f"admitted group {new_gid} with {len(new_group.stages)} stages"

    @guarded
    def _rest_done(self, job: Job) -> bool:
        """Every stage done, not counting groups already excused.

        An excused group is dropped at the next outer close, and a group lost
        in a job's last interval has none: its stages stayed "running" forever,
        the job could not complete, and the stall clock restarted a job whose
        every other group had finished (the 2026-09-30 cable-pull drill).
        """
        rest = [s for s in job.progress.stages.values()
                if s.group_id not in job.excused_groups]
        return bool(rest) and all(s.state == "done" for s in rest)

    @guarded
    def _complete(self, job: Job) -> None:
        """Mark the job done, dropping (and paying) any group excused on the way."""
        gone = sorted(g for g in job.excused_groups
                      if any(s.group_id == g for s in job.progress.stages.values()))
        for g in gone:
            self.drop_group(job, g, why="it was excused and the job finished without it")
        job.state = JobState.DONE
        job.reason = "every stage reported done" + (
            f"; {listed('group', gone)} left before the end" if gone else "")
        log.info("job done", job_id=job.job_id, steps=_steps_done(job),
                 restarts=job.restarts, left=gone)
        if job.mode == "pretrain":
            job.eval_unavailable = "full-weight evaluation is not built yet"
            job.evaluator = None
            job.eval_candidates = []
        elif job.mode == "lora":
            self._init_job_eval(job)
        else:
            job.eval_unavailable = None
            job.evaluator = None
            job.eval_candidates = []

    @guarded
    def finish_if_the_rest_are_done(self, job: Job) -> bool:
        """After a group is excused: finish the job now if everyone else already has."""
        if job.state in TERMINAL or not self._rest_done(job):
            return False
        self._complete(job)
        self._audit_transition(job)
        self.settle(job)
        self._persist(job, progress=True)
        return True

    @guarded
    def excuse_group(self, job: Job, group_id: int, why: str = "") -> bool:
        """Excuse a group from the active outer step (Sprint D).

        The group's outstanding lease is returned whole to Ledger.free immediately (D25),
        and the DiLoCo sync barrier will not block waiting for it. Surviving groups
        continue training without restarts.
        """
        if job.plan is None or not any(g.group_id == group_id for g in job.plan.groups):
            return False
        job.excused_groups.add(group_id)
        released = self.release_lease(job, group_id)
        self._persist(job, progress=True)
        log.warning(
            "group excused from outer step",
            job_id=job.job_id, group_id=group_id, why=why,
            released_leases=len(released),
        )
        audit().info(
            "group excused",
            job_id=job.job_id, group_id=group_id, why=why,
            released_leases=len(released),
        )
        return True

    @guarded
    def drop_group(
        self, job: Job, group_id: int, why: str = "it missed consecutive outer syncs",
    ) -> bool:
        """Drop a group permanently from the job: after N consecutive missed syncs
        (Sprint D), when an excused one is left at the end, or when it is too
        slow to sync (RELAYED_MACHINE 3.2). `why` says which, in the log.

        Removes the group from job.plan.groups without disturbing surviving groups.
        G drops by 1. Zero restarts on surviving stages.
        """
        if job.plan is None:
            return False
        target = next((g for g in job.plan.groups if g.group_id == group_id), None)
        if target is None:
            return False

        # Release any lingering lease back to the ledger (D25)
        self.release_lease(job, group_id)

        # Pay it first. `meter` reads this group's layer ranges out of `job.plan`
        # and its step counts out of `job.progress.stages`, and the next two
        # statements delete both.
        self.settle_departed(job, {s.node_id for s in target.stages})

        # Remove group from plan
        remaining = tuple(g for g in job.plan.groups if g.group_id != group_id)
        job.plan = dataclasses.replace(job.plan, groups=remaining)

        # Drop its stages from progress tracking
        dropped_nodes = [s.node_id for s in target.stages]
        for node_id in dropped_nodes:
            job.progress.stages.pop(node_id, None)
        if self.store is not None:
            self.store.delete_stages(job.job_id, dropped_nodes)

        # Clean up per-group metadata
        job.group_missed_syncs.pop(group_id, None)
        job.group_resume.pop(group_id, None)
        job.group_restarts.pop(group_id, None)
        job.group_skip.pop(group_id, None)
        job.group_rollbacks.pop(group_id, None)
        job.group_spiked_at.pop(group_id, None)
        job.excused_groups.discard(group_id)

        # Drop stored shards for dropped nodes
        self.clear_group_shards(job, set(dropped_nodes))

        self._persist(job, progress=True)
        log.warning(
            "dropped group from job",
            job_id=job.job_id, group_id=group_id, why=why,
            remaining_groups=len(job.plan.groups),
            dropped_nodes=dropped_nodes,
        )
        audit().info(
            "group dropped",
            job_id=job.job_id, group_id=group_id, why=why,
            remaining_groups=len(job.plan.groups),
            dropped_stages=dropped_nodes,
        )
        return True

    # ───────────────────────── outer sync (#31) ─────────────────────────
    #
    # D6 makes DiLoCo between data-parallel groups the load-bearing idea, and
    # until now nothing all-reduced. The consequence was not the redundancy #12
    # reports: `corpus.shard()` already gives group `g` every G-th window, so a
    # job at G=2 trained on half the corpus and threw away the half group 1
    # learned. This is what makes the second group data parallelism.
    #
    # The shape follows D9 - workers poll, and are never pushed. A stage uploads
    # its weights for outer step n and then asks for the result; the orchestrator
    # is the all-reduce point because it is the one thing every stage already
    # talks to, and it is where the shards were already going.
    #
    # The arithmetic is in `daemon/models/diloco.py`, without torch.

    @guarded
    def _sync_store(
        self, job: Job, node_id: str, blob: bytes, outer_step: int,
        at: float | None = None, path: str = "", size: int = -1,
    ) -> dict[str, Any] | None:
        """Take one stage's weights for outer step `n`. Cheap, and under the lock.

        Returns an answer when there is nothing more to do, or `None` when the
        caller should try to close the step - which is expensive and must not
        happen here. See `accept_sync`.

        Stored with `kind='sync'` and the outer step in `step`, so a stage that
        uploads twice for the same step replaces itself rather than appearing
        as two contributions, and a stage still on the previous step is visibly
        behind rather than silently counted.
        """
        if self.store is None:
            raise AdapterError("this orchestrator has no store; nothing can be synced")
        if job.sync_every <= 0:
            raise AdapterError(
                f"job {job.job_id} does not sync: it was planned with one "
                "data-parallel group, which has nothing to average against"
            )
        stage = job.progress.stages.get(node_id)
        if stage is None:
            raise AdapterError(f"{node_id} is not a stage of job {job.job_id}")
        current = self.sync_step(job)
        # A coordinator started on a copy of the pool's state is up to a
        # heartbeat behind the machines (D37): the steps between were closed by
        # the coordinator that is gone, and nobody will upload for them again.
        # So the first upload it is sent, past the step the copy held, says
        # where the job is, and it catches up. Only then: the copy's own rows
        # cannot tell, since a copy made while a step was open holds uploads
        # for that step. Its global weights stay the older ones until the next
        # close, which at the default outer momentum of 0 is the groups' mean
        # and reads none.
        if (outer_step > current and self._copied.get(job.job_id) == current
                and self.store.advance_outer_step(job.job_id, outer_step)):
            audit().info("outer step caught up", job_id=job.job_id, was=current,
                         now=outer_step, by=node_id)
            self._caught_up[job.job_id] = outer_step
            job.sync_arrived.clear()
            current = outer_step
        if outer_step < current:
            late = self._late_store(job, node_id, outer_step, current, path, size, at)
            if late is not None:
                return late
            # Not an error. A stage that was slow to upload finds the step
            # already closed, and the right answer is to hand it the newer
            # weights rather than to make it redo a step nobody is waiting for.
            return {"accepted": False, "outer_step": current, "reason": "already closed"}

        now = at if at is not None else time.time()
        self.store.put_adapter(
            job.job_id, node_id, blob, tensors=0, rank=0, alpha=0, targets="",
            at=now, step=outer_step, kind="sync", path=path, size=size,
        )
        if outer_step == current:
            job.sync_arrived[node_id] = now
            # A member that went to the hub (its manifest refused, a cut) takes
            # the step there for everyone: left open, the peers waited on a
            # plan while the hub's deadline ran from this upload, and the step
            # closed over this group alone (review, 2026-11-08).
            ps = job.peer_steps.get(outer_step)
            if ps is not None:
                self._peer_to_hub(job, outer_step, ps, f"{node_id} sent its weights to the hub")
        weighs = size if size >= 0 else len(blob)
        if weighs > 0:
            self._sync_sizes.setdefault(job.job_id, {})[node_id] = weighs
        return None

    # ── Late groups (D33) ──
    #
    # A group that missed an outer step is not discarded: its upload for that
    # step is kept, and folded into the *next* close at `w(s) / G`. Not into
    # the global weights when it arrives - at `mu = 0` a close is the plain mean
    # of the groups and never reads the previous global weights, so a delta
    # written there mid-interval is gone one close later. Merging inside the
    # close also means it rides the close's compare-and-set (`_already_closed`)
    # rather than racing it.

    @guarded
    def _late_store(
        self, job: Job, node_id: str, outer_step: int, current: int,
        path: str, size: int, at: float | None,
    ) -> dict[str, Any] | None:
        """Keep a stage's upload for a step that already closed, or say why not.

        None means this is not a late group at all - a stage that was merely
        slow while its group still made the step - and the caller answers as it
        always did.
        """
        assert self.store is not None
        gid = self.group_of(job, node_id)
        if gid is None or not job.group_missed_syncs.get(gid) or not path:
            # Only a group the close counted as missing has something to add.
            # A shard that is not a file predates streaming, and the late merge
            # is streamed only.
            return None
        staleness = current - outer_step
        base = self.store.step_weights(job.job_id, outer_step)
        if staleness > diloco.MAX_STALENESS or base is None:
            why = (
                f"{staleness} outer steps late, past the bound of {diloco.MAX_STALENESS}"
                if staleness > diloco.MAX_STALENESS
                else f"the weights outer step {outer_step} started from are not kept"
            )
            job.reseeded_groups.add(gid)
            audit().warning(
                "late sync refused", job_id=job.job_id, group_id=gid,
                outer_step=outer_step, staleness=staleness, reason=why,
            )
            return {"accepted": False, "outer_step": current, "reason": why, "reseed": True}
        # Its own name: the stage's next upload streams to the same `sync-` file.
        kept = Path(path).with_name(f"late-{node_id}-{outer_step}.safetensors")
        Path(path).replace(kept)
        self.store.put_adapter(
            job.job_id, node_id, b"", tensors=0, rank=0, alpha=0, targets="",
            at=at if at is not None else time.time(), step=outer_step,
            kind=_LATE, path=str(kept), size=size,
        )
        log.info("late sync kept for the next close", job_id=job.job_id,
                 group_id=gid, outer_step=outer_step, staleness=staleness)
        return {
            "accepted": True, "outer_step": current, "closed": False,
            "late": True, "staleness": staleness,
        }

    @guarded
    def _late_inputs(self, job: Job, closing: int) -> dict[int, diloco.Late]:
        """Every late group whose stages have all arrived, as of closing step `closing`."""
        if self.store is None:
            return {}
        steps = {
            str(r["node_id"]): int(r["step"])
            for r in self.store.adapter_meta(job.job_id, kind=_LATE)
        }
        if not steps:
            return {}
        paths = self.store.adapter_paths(job.job_id, kind=_LATE)
        out: dict[int, diloco.Late] = {}
        for gid, nodes in self.groups(job).items():
            if not nodes or not all(n in steps and n in paths for n in nodes):
                continue
            mine = {steps[n] for n in nodes}
            if len(mine) != 1:
                continue
            step = mine.pop()
            base = self.store.step_weights(job.job_id, step)
            if base is None or closing - step > diloco.MAX_STALENESS:
                continue  # `_settle_late` drops it
            out[gid] = diloco.Late(
                staleness=closing - step, base=base,
                shards=[Path(paths[n]) for n in nodes],
            )
        return out

    @guarded
    def _settle_late(
        self, job: Job, closing: int, complete: set[int],
        merged: dict[int, tuple[diloco.Late, float]], refused: dict[int, str],
    ) -> None:
        """After a close: forget the late shards it used, refused, or can never use."""
        assert self.store is not None
        for gid, (late, cos) in merged.items():
            # Its work counted, so it is not missing. It may still miss this
            # step - `_outer_step_closed` counts that next - but a group that is
            # always one step late is a slow participant, not a lost one.
            job.group_missed_syncs[gid] = 0
            audit().info(
                "late sync applied", job_id=job.job_id, group_id=gid,
                outer_step=closing - late.staleness, staleness=late.staleness,
                weight=round(diloco.staleness_weight(late.staleness), 4),
                cos=round(cos, 4),
            )
        for gid, why in refused.items():
            audit().warning("late sync refused", job_id=job.job_id, group_id=gid,
                            reason=why)
            # A group that also made this step trained from the weights it was
            # handed, so its moments are its own. One that did not is re-seeded.
            if gid not in complete:
                job.reseeded_groups.add(gid)
        rows = {
            str(r["node_id"]): int(r["step"])
            for r in self.store.adapter_meta(job.job_id, kind=_LATE)
        }
        paths = self.store.adapter_paths(job.job_id, kind=_LATE)
        done = {n for g in (*merged, *refused) for n in self.groups(job).get(g, [])}
        for node, step in rows.items():
            if node in done or closing + 1 - step > diloco.MAX_STALENESS:
                if node in paths:
                    Path(paths[node]).unlink(missing_ok=True)
                self.store.drop_adapter(job.job_id, node, kind=_LATE)

    @guarded
    def _keep_for_late(self, job: Job, outer_step: int, complete: dict[int, Any]) -> None:
        """Before a close replaces the global weights: keep them if a group missed it.

        They are what the missing group started from, and its late upload is
        measured against them. Kept only then, because at 1-2B each is gigabytes
        and a step every group made needs none.
        """
        assert self.store is not None
        # Not after a catch-up to this step: the weights are still the copy's,
        # from before it, and a group late for it was merged against weights it
        # never started from. Without a base it is refused and re-seeded, as
        # D33 has it (review, 2026-11-08).
        caught_up = self._caught_up.pop(job.job_id, None) == outer_step
        if set(self.groups(job)) - set(complete) and not caught_up:
            self.store.keep_step_weights(job.job_id, outer_step)
        self.store.prune_step_weights(job.job_id, outer_step + 1 - diloco.MAX_STALENESS)

    @guarded
    def sync_step(self, job: Job) -> int:
        """How many outer steps this job has completed."""
        if self.store is None:
            return 0
        got = self.store.sync_meta(job.job_id)
        return int(got["outer_step"]) if got else 0

    @guarded
    def forget_open_sync(self, job: Job) -> None:
        """Drop the uploads for the outer step still open, and when they came.

        For a wake onto the same machines: they were sent before the sleep,
        from the steps the resume goes back past, and kept they closed the
        morning's first outer step with them (review, 2026-11-08).
        """
        if self.store is not None:
            for r in self.store.adapter_meta(job.job_id, kind="sync"):
                self.store.drop_adapter(job.job_id, r["node_id"], kind="sync")
        job.sync_arrived.clear()
        self._forget_peer_steps(job)

    @guarded
    def sync_open(self, job: Job) -> bool:
        """Whether a stage of this job is legitimately blocked at the barrier.

        A group that has uploaded for the current outer step and is waiting on
        the others reports nothing while it waits, and the wait is bounded only
        by the trainer's `--sync-timeout`. It is the longest a healthy stage is
        ever deliberately idle, which is exactly what the stall clock is not
        allowed to read as death.
        """
        if job.sync_every <= 0 or self.store is None:
            return False
        step = self.sync_step(job)
        # Somebody has arrived and somebody has not. Nobody arrived means the
        # groups are still training toward the boundary, which the ordinary
        # stall clock is the right judge of.
        #
        # **Counted, never read.** This used to go through `_sync_arrivals`,
        # which loads every shard's bytes - so asking "is anyone waiting?" read
        # three 269 MB files on the live 135M run, and the dispatcher asks it
        # every tick. That is 807 MB allocated and discarded every ten seconds,
        # for a boolean.
        arrived = {n for n, at in self._sync_steps(job).items() if at == step}
        if not arrived:
            # A peer exchange in flight is a barrier too: its members wait on
            # each other, and have uploaded nothing here to say so.
            ps = job.peer_steps.get(step)
            return ps is not None and bool(ps.manifests) and not ps.hub and not ps.closed
        return bool(self.sync_waiting_for(job, step))

    # ── Peer outer sync (docs/design/PEER_SYNC.md) ──
    #
    # The barrier is the same one: a manifest is an arrival, stamped for D35's
    # rates, and the step is committed by `_commit_outer_step_from_files` like
    # any other. What differs is who moves the bytes. Every answer here that is
    # not "peer" is "hub", and a member told "hub" uploads its file as always.

    @guarded
    def peer_manifest(
        self, job: Job, node_id: str, outer_step: int, tensors: dict[str, int],
        registry: WorkerRegistry, now: float | None = None,
    ) -> dict[str, Any]:
        """A member's tensors for this step, in place of its weights. Says which
        path the member takes."""
        now = time.time() if now is None else now
        ps = job.peer_steps.get(outer_step)
        why = self._peer_refusal(job, node_id, outer_step, registry)
        if why is None and ps is not None and ps.hub:
            why = ps.hub
        if why is not None:
            return {"path": "hub", "reason": why}
        for old in [k for k in job.peer_steps if k < outer_step]:
            del job.peer_steps[old]
        ps = job.peer_steps.setdefault(outer_step, peer_sync.PeerStep(began=now))
        ps.manifests[node_id] = dict(tensors)
        job.sync_arrived[node_id] = now
        return {"path": "peer"}

    @guarded
    def _peer_refusal(
        self, job: Job, node_id: str, outer_step: int, registry: WorkerRegistry,
    ) -> str | None:
        """Why this step cannot be a peer exchange, or None when it can."""
        if job.sync_path != "auto":
            return "the job syncs through the hub"
        if self.store is None or job.sync_every <= 0:
            return "the job has no outer sync"
        if node_id not in job.progress.stages:
            return f"{node_id} is not a stage of this job"
        if job.outer_momentum != 0:
            return "outer momentum needs one keeper of its buffer"
        if outer_step != self.sync_step(job):
            return "not the open outer step"
        held = self.store.sync_paths(job.job_id)
        if held is None or not held[0].is_file():
            return "the first outer step seeds the global weights"
        if any(job.group_missed_syncs.values()) or job.excused_groups:
            return "a late group is folded in against weights only the orchestrator holds"
        try:
            stages = peer_sync.by_stage({
                n: (sp.group_id, sp.stage_index) for n, sp in job.progress.stages.items()
            })
        except ValueError as exc:
            return str(exc)
        if len(stages[0]) < 2:
            return "one group has nothing to exchange"
        links = registry.links()
        if not all(peer_sync.one_island(members, links) for members in stages):
            return "the groups are not one wired island"
        return None

    @guarded
    def peer_plan(
        self, job: Job, node_id: str, outer_step: int, registry: WorkerRegistry,
        now: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """`(202, ...)` while members are still arriving, else `(200, view)`:
        this member's peers and owners, or `{"path": "hub"}`."""
        now = time.time() if now is None else now
        ps = job.peer_steps.get(outer_step)
        if ps is None:
            return 200, {"path": "hub", "reason": "no peer exchange for this step"}
        if not ps.hub and not ps.views:
            if set(job.progress.stages) <= set(ps.manifests):
                why = self._peer_refusal(job, node_id, outer_step, registry)
                if why is None:
                    stages = peer_sync.by_stage({
                        n: (sp.group_id, sp.stage_index)
                        for n, sp in job.progress.stages.items()
                    })
                    try:
                        ps.views = peer_sync.plan(
                            stages, ps.manifests,
                            {n: registry.report(n) for n in job.progress.stages},
                            registry.paths(), secrets.token_hex(16),
                        )
                        ps.planned_at = now
                    except ValueError as exc:
                        why = str(exc)
                if why is not None:
                    self._peer_to_hub(job, outer_step, ps, why)
            elif now - ps.began > SYNC_DEADLINE_S:
                self._peer_to_hub(job, outer_step, ps, "a group did not arrive in time")
            else:
                return 202, {"path": "peer", "waiting_for": sorted(
                    set(job.progress.stages) - set(ps.manifests))}
        if (not ps.hub and not ps.closed and ps.planned_at
                and now - ps.planned_at > peer_sync.PEER_TIMEOUT_S):
            self._peer_to_hub(job, outer_step, ps, "the exchange did not finish in time")
        if ps.hub:
            return 200, {"path": "hub", "reason": ps.hub}
        view = ps.views.get(node_id)
        if view is None:
            return 200, {"path": "hub", "reason": f"{node_id} is not in this exchange"}
        return 200, view

    @guarded
    def peer_fallback(self, job: Job, node_id: str, outer_step: int, why: str) -> dict[str, Any]:
        """A member's exchange failed: the step goes to the hub for everyone."""
        ps = job.peer_steps.get(outer_step)
        if ps is not None and ps.closed:
            return {"path": "done"}
        if ps is not None:
            self._peer_to_hub(job, outer_step, ps, f"{node_id}: {why}")
        return {"path": "hub"}

    @guarded
    def _peer_to_hub(self, job: Job, outer_step: int, ps: peer_sync.PeerStep, why: str) -> None:
        if ps.hub or ps.closed:
            return
        ps.hub = why
        # Nobody stitches a step that fell back, and only a close removed them.
        self._drop_shares(ps)
        log.warning("a peer outer sync fell back to the hub", job_id=job.job_id,
                    outer_step=outer_step, reason=why)

    @guarded
    def _drop_shares(self, ps: peer_sync.PeerStep) -> None:
        for share in ps.shares.values():
            share.unlink(missing_ok=True)
        ps.shares.clear()

    @guarded
    def _forget_peer_steps(self, job: Job) -> None:
        """Every exchange still open, and its shares: one from before a sleep or
        a recovery kept `sync_open` true from the first second and, its `began`
        hours old, fell back at once and closed the morning's step over
        whichever group got there first (review, 2026-11-08). A closed one is
        its closer's to clean up."""
        for ps in job.peer_steps.values():
            if not ps.closed:
                self._drop_shares(ps)
        job.peer_steps.clear()

    @guarded
    def peer_share_taken(self, job: Job, node_id: str, outer_step: int) -> bool | None:
        """Whether the step closed, when this owner's share is already in; None
        when it is not."""
        ps = job.peer_steps.get(outer_step)
        if ps is None or node_id not in ps.shares:
            return None
        return ps.closed

    @guarded
    def peer_share(
        self, job: Job, node_id: str, outer_step: int, path: Path,
    ) -> list[Path] | None:
        """An owner's averaged tensors. Returns every share once the last has
        arrived, for exactly one caller to stitch; None until then."""
        ps = job.peer_steps.get(outer_step)
        if ps is None or ps.hub or ps.closed or node_id not in ps.views:
            raise AdapterError(
                f"no peer exchange for outer step {outer_step} includes {node_id}; "
                "use the hub"
            )
        ps.shares[node_id] = path
        if set(ps.views) <= set(ps.shares):
            ps.closed = True
            return [ps.shares[n] for n in sorted(ps.shares)]
        return None

    @guarded
    def peer_failed_to_close(self, job: Job, outer_step: int, why: str) -> None:
        """Stitching or committing failed after every share arrived."""
        ps = job.peer_steps.get(outer_step)
        if ps is not None:
            ps.closed = False
            self._peer_to_hub(job, outer_step, ps, why)

    @guarded
    def peer_served(self, job: Job, outer_step: int) -> dict[str, Any] | None:
        """None while the step is open; `{"path": "hub"}` once it fell back;
        else the step the members now hold."""
        # The hub first: a step that fell back and then closed there averaged
        # whoever uploaded, which is not what a member assembled from its peers.
        ps = job.peer_steps.get(outer_step)
        if ps is None or ps.hub:
            return {"path": "hub", "reason": ps.hub if ps is not None else "no peer exchange"}
        step = self.sync_step(job)
        if step > outer_step:
            return {"path": "peer", "outer_step": step}
        return None

    @guarded
    def owed_to_open_step(self, job: Job) -> set[str]:
        """The machines the open outer step is waiting for, while it waits.

        Empty unless somebody has arrived and somebody has not: before the
        first arrival nothing is owed yet, and after the last one the step is
        closing.
        """
        if not self.sync_open(job):
            return set()
        step = self.sync_step(job)
        return {n for nodes in self.sync_waiting_for(job, step).values() for n in nodes}

    @guarded
    def sync_waiting_for(self, job: Job, outer_step: int) -> dict[int, list[str]]:
        """Which stages of which groups have not uploaded for `outer_step` yet.

        By group, because that is the unit the barrier is over: a group with one
        stage outstanding contributes nothing, since averaging a group that is
        missing a layer scales that layer toward the others by (G-1)/G.
        """
        if self.store is None:
            return {}
        # The rows, never the uploads: this is asked on every poll and every
        # tick, under the lock, and the bytes are a model per stage (D1).
        have = {n for n, step in self._sync_steps(job).items() if step == outer_step}
        out: dict[int, list[str]] = {}
        for group_id, nodes in self.groups(job).items():
            late = [n for n in nodes if n not in have]
            if late:
                out[group_id] = late
        return out

    @guarded
    def sync_state(self, job: Job) -> dict[str, Any] | None:
        """The stored global weights, read into memory. Only the fallback wants
        this - the streamed path takes paths."""
        return self.store.get_sync(job.job_id) if self.store else None

    @guarded
    def sync_arrivals(self, job: Job, outer_step: int) -> dict[str, bytes]:
        """Uploads standing at exactly `outer_step`, as bytes.

        **Reads a model per stage.** Call it only where the bytes are actually
        used, which since the outer step began streaming is the fallback alone.
        """
        return self._sync_arrivals(job, outer_step)

    @guarded
    def _sync_arrivals(self, job: Job, outer_step: int) -> dict[str, bytes]:
        """Uploads standing at exactly `outer_step`."""
        if self.store is None:
            return {}
        blobs = self.store.adapter_shards(job.job_id, kind="sync")
        steps = self._sync_steps(job)
        return {n: b for n, b in blobs.items() if steps.get(n) == outer_step}

    @guarded
    def _sync_steps(self, job: Job) -> dict[str, int]:
        """Which outer step each stage's standing upload is for.

        Only an upload that is here: a coordinator that took the pool over
        started from a copy whose rows can name a file it did not bring
        (D37), and that stage has to be waited for, so it sends it again.
        """
        if self.store is None:
            return {}
        paths = self.store.adapter_paths(job.job_id, kind="sync")
        return {
            str(r["node_id"]): int(r["step"])
            for r in self.store.adapter_meta(job.job_id, kind="sync")
            if r["node_id"] not in paths or Path(paths[r["node_id"]]).is_file()
        }

    @guarded
    def sync_arrival_paths(self, job: Job, outer_step: int) -> dict[str, Path]:
        """Where each stage's upload for `outer_step` is, for the ones on disk.

        The streamed outer step needs files rather than bytes. A stage whose
        shard predates the move to disk is absent here, and the caller falls
        back to the in-memory step for that job rather than failing - an old
        job's sync is still that job's sync.
        """
        if self.store is None:
            return {}
        steps = self._sync_steps(job)
        return {
            n: Path(p)
            for n, p in self.store.adapter_paths(job.job_id, kind="sync").items()
            if steps.get(n) == outer_step
        }

    @guarded
    def _sync_inputs(
        self, job: Job, outer_step: int, now: float
    ) -> tuple[dict[str, Any] | None, dict[int, list[str]], dict[int, list[str]], Any]:
        """Everything the DiLoCo update needs, gathered under the lock.

        Returns `(answer, complete, late, prior)`. A non-None `answer` means
        there is nothing to average and it is the reply. Otherwise the caller
        does the arithmetic **with the lock released** - see `accept_sync` for
        why that is not a style preference.
        """
        assert self.store is not None
        # Which stages have arrived, by name. The bytes are read only if the
        # in-memory fallback actually needs them: `complete` is used for group
        # ids and stage counts, and the streamed path takes its inputs from
        # paths - so loading three models to decide whether a step can close
        # was pure waste, repeated on every upload.
        here = {n for n, at in self._sync_steps(job).items() if at == outer_step}
        by_group = self.groups(job)
        ready = {
            g: nodes for g, nodes in by_group.items()
            if nodes and all(n in here for n in nodes)
        }
        late = {g: [n for n in nodes if n not in here] for g, nodes in by_group.items()}
        late = {g: n for g, n in late.items() if n}

        waiting = {g: n for g, n in late.items() if g not in job.excused_groups}
        ps = job.peer_steps.get(outer_step)
        if ps is not None and ps.hub and now - ps.began > SYNC_DEADLINE_S:
            # A peer step that fell back because a group never sent its
            # manifest: that group has had its deadline. The ones that did send
            # one are alive and uploading now, and are waited for as usual; a
            # clock started at the manifests would close the step over
            # whichever survivor uploaded first (the 2026-09-30 drill).
            waiting = {g: n for g, n in waiting.items()
                       if any(x in ps.manifests for x in n)}
            if not waiting and ready:
                return None, ready, late, None
        if waiting and not self._sync_deadline_passed(job, outer_step, now):
            return {
                "accepted": True, "outer_step": outer_step, "closed": False,
                "waiting_for": waiting,
            }, {}, late, None
        if not ready:
            # Every group is incomplete and the deadline has gone. Nothing can be
            # averaged, so the step stays open rather than being closed on
            # nothing: a "sync" over zero groups would advance the counter and
            # let every stage carry on with its own diverged weights believing
            # it had synced.
            return {
                "accepted": True, "outer_step": outer_step, "closed": False,
                "waiting_for": late,
            }, {}, late, None

        return None, ready, late, None

    @guarded
    def _commit_outer_step(
        self, job: Job, outer_step: int, now: float, *,
        weights: bytes, momentum: bytes, drift: float,
        complete: dict[int, list[Any]], late: dict[int, list[str]],
    ) -> dict[str, Any]:
        """Store the averaged weights and say what closed. Cheap, and locked."""
        assert self.store is not None
        settled = self._already_closed(job, outer_step, complete, drift)
        if settled is not None:
            return settled
        self._keep_for_late(job, outer_step, complete)
        self.store.put_sync(
            job.job_id, outer_step=outer_step + 1, weights=weights,
            momentum=momentum, drift=drift, groups=sorted(complete), at=now,
        )
        self._settle_late(job, outer_step, set(complete), {}, {})
        return self._outer_step_closed(job, outer_step, drift, complete, late, now=now)

    @guarded
    def _commit_outer_step_from_files(
        self, job: Job, outer_step: int, now: float, *,
        weights: Path, momentum: Path, drift: float,
        complete: dict[int, list[Any]], late: dict[int, list[str]],
        merged: dict[int, tuple[diloco.Late, float]] | None = None,
        refused: dict[int, str] | None = None,
    ) -> dict[str, Any]:
        """The same commit for a step the streamed path already wrote to disk.

        Handing those files back as bytes only to write them again is the copy
        the streaming exists to remove. `merged` and `refused` are the late
        groups (D33) this close folded in or turned away; the loser of a race
        for the step settles none of them, so none is counted twice.
        """
        assert self.store is not None
        settled = self._already_closed(job, outer_step, complete, drift)
        if settled is not None:
            return settled
        self._keep_for_late(job, outer_step, complete)
        self.store.put_sync_paths(
            job.job_id, outer_step=outer_step + 1, weights=weights,
            momentum=momentum, drift=drift, groups=sorted(complete), at=now,
        )
        # Before `_outer_step_closed`, whose drop check reads the missed count
        # that a merged late group has just had reset.
        self._settle_late(job, outer_step, set(complete), merged or {}, refused or {})
        closed = self._outer_step_closed(job, outer_step, drift, complete, late, now=now)
        if merged or refused:
            closed["late_merged"] = sorted(merged or {})
            closed["late_refused"] = dict(sorted((refused or {}).items()))
        return closed

    @guarded
    def claim_close(self, job: Job, outer_step: int) -> bool:
        """Become the one caller averaging this step, or learn that another is.

        The averaging holds no lock, so two uploads that land together both
        pass "this step can close" and both start. `_already_closed` makes the
        commit a compare-and-set, which is enough for the commit and not for
        the files: the winner moves the shards and the output while the loser
        is still reading them, the loser falls to the in-memory route, and
        that route cannot read an int8 shard (D34). Measured on one card with
        two workers: both uploads within a second, the second answered 409
        `cannot average I8`, its group never fetched the result and the job
        stood still. So there is one closer, and the other caller is told the
        step is not closed yet - what an early group is always told - and
        fetches the result when it is.
        """
        key = (job.job_id, outer_step)
        if key in self._closing:
            return False
        self._closing.add(key)
        return True

    @guarded
    def release_close(self, job: Job, outer_step: int) -> None:
        self._closing.discard((job.job_id, outer_step))

    @guarded
    def _already_closed(
        self, job: Job, outer_step: int, complete: dict[int, list[Any]], drift: float,
    ) -> dict[str, Any] | None:
        """Has somebody else closed this step while this caller was averaging?

        The averaging runs with no lock held - it has to, it is minutes long -
        so two callers can pass the "this step can close" test and both compute
        it. `accept_sync` called that harmless, and for a long time it was: they
        read the same inputs, `diloco.apply` is a pure function of them, and
        `put_sync` writes one row either way.

        **Sprint D made it not harmless.** `_outer_step_closed` now counts a
        group's consecutive missed syncs, completes and re-issues leases, and
        admits at most one group per boundary. None of those survive being run
        twice for one boundary. Measured on hardware: two survivors both closed
        outer step 2, committing 2m25s apart because they contended for the same
        disk, and the second close dropped a group after one real miss and
        advanced both leases over forty positions nobody had read.

        So the commit is a compare-and-set. `@guarded` is what makes it one -
        the check and the write are the same lock acquisition - and the loser
        reports the step closed, which it is, without repeating the side effects.
        """
        if self.sync_step(job) == outer_step:
            return None
        by_group = self.groups(job)
        log.info(
            "an outer step was already closed by another caller",
            job_id=job.job_id, outer_step=outer_step + 1,
        )
        return {
            "accepted": True, "outer_step": outer_step + 1, "closed": True,
            "groups": sorted(complete),
            "dropped_groups": sorted(set(by_group) - set(complete)),
            "drift": drift, "admitted_groups": [], "already_closed": True,
        }

    @guarded
    def _outer_step_closed(
        self, job: Job, outer_step: int, drift: float,
        complete: dict[int, list[Any]], late: dict[int, list[str]],
        now: float | None = None,
    ) -> dict[str, Any]:
        """What to report once the step is stored, however it got there."""
        by_group = self.groups(job)
        dropped = sorted(set(by_group) - set(complete))
        audit().info(
            "outer sync applied",
            job_id=job.job_id, outer_step=outer_step + 1,
            groups=sorted(complete), dropped_groups=dropped,
            drift=round(drift, 6), stages=sum(len(v) for v in complete.values()),
        )
        if dropped:
            log.warning(
                "an outer step closed without every group",
                job_id=job.job_id, outer_step=outer_step + 1, dropped_groups=dropped,
                waiting_for=late,
            )

        # Completed groups: reset consecutive misses and clear excused state
        for gid in complete:
            job.group_missed_syncs[gid] = 0
            job.excused_groups.discard(gid)
            job.reseeded_groups.discard(gid)

        # For groups that missed this boundary: ensure lease is released back to free (D25)
        for gid in dropped:
            job.group_missed_syncs[gid] = job.group_missed_syncs.get(gid, 0) + 1
            self.release_lease(job, gid)

        # D35. Before the leases, which are sized by it.
        self._retune_rates(job, sorted(complete), time.time() if now is None else now)

        # Renew leases for groups that completed this interval (D25).
        # Any positions returned to free above are re-issued to completed groups first before cursor moves.
        self.renew_leases_for_completed_groups(job, sorted(complete), at=now)

        # A group whose machine's share of the sync outlasts the interval,
        # before admission, which then leaves that machine out. Before the
        # misses: a slow machine misses because it is slow, and its last miss
        # and its timing come together; dropped for the misses, the job said
        # so where it could name the link (netns_chaos 12, 2026-11-08).
        leaving = frozenset(gid for gid in dropped
                            if job.group_missed_syncs.get(gid, 0) >= job.max_missed_syncs)
        self._drop_slow_groups(job, leaving)
        # Then groups that have missed N consecutive outer steps (Sprint D).
        for gid in sorted(leaving):
            self.drop_group(job, gid)

        # Elastic group admission at the sync boundary (D17).
        #
        # **One per boundary.** This admitted every spare machine at once, and
        # D17 says why that is wrong in its own text: "admitting a group means a
        # full model transfer to each of its nodes, a bandwidth burst at sync
        # boundaries - schedule against relay capacity." Twenty spare laptops
        # would have taken twenty full models off a 7 GB orchestrator in one
        # moment, and this campus measures 9.8-26.6 MB/s.
        #
        # One at a time needs no scheduler and paces itself: a boundary comes
        # round every `sync_every` steps, so a room filling up over a morning is
        # absorbed over a morning. The pool still ends up using everybody, which
        # is D16's promise, just not all in the same second.
        admitted = []
        ok, why = self.try_admit_group(job, now=now)
        if ok:
            admitted.append(why)
        elif self._no_admission.get(job.job_id) != why:
            # Said once, and again only when the answer changes. An admission
            # that silently never happens is indistinguishable from one that was
            # never wired, which is the shape of half the defects in this
            # project's history - and it was found exactly that way: three
            # machines idle, two boundaries closed, `G` stuck at 2, and nothing
            # anywhere saying why.
            self._no_admission[job.job_id] = why
            log.info(
                "no group admitted at this boundary",
                job_id=job.job_id, outer_step=outer_step + 1, why=why,
                groups=len(job.plan.groups) if job.plan else 0,
            )

        return {
            "accepted": True, "outer_step": outer_step + 1, "closed": True,
            "groups": sorted(complete), "dropped_groups": dropped, "drift": drift,
            "admitted_groups": admitted,
        }

    @guarded
    def _sync_deadline_passed(self, job: Job, outer_step: int, now: float) -> bool:
        """Has the slowest group had long enough?

        A barrier with no deadline is a job that one wedged machine stops
        forever, and D13 already refuses to treat quiet as dead. Measured from
        the *first* arrival for this step rather than from the step beginning,
        because the orchestrator does not know when a group started its inner
        steps - only when one of them finished.
        """
        assert self.store is not None
        arrivals = [
            r["at"] for r in self.store.adapter_meta(job.job_id, kind="sync")
            if r["step"] == outer_step
        ]
        return bool(arrivals) and (now - min(arrivals)) > SYNC_DEADLINE_S

    @guarded
    def sync_fetch(self, job: Job, node_id: str, outer_step: int) -> bytes | None:
        """The global weights for this stage's layers, or None if the step is
        still open.

        Sliced to the layers this stage holds. Handing every stage the whole
        adapter would multiply the return traffic by P for no gain, and that is
        the direction that scales with G x P.
        """
        if self.store is None:
            raise AdapterError("this orchestrator has no store; nothing can be synced")
        # The readiness check first, and from the metadata: a stage polling a
        # step that is still open must not read a model to be told "not yet".
        meta = self.store.sync_meta(job.job_id)
        if meta is None or int(meta["outer_step"]) <= outer_step:
            return None
        held = self._held_by(job, node_id)
        if held is None:
            raise AdapterError(f"{node_id} is not a stage of job {job.job_id}")
        state = self.store.get_sync(job.job_id)
        if state is None:
            return None
        start, end, embedding, head = held
        return diloco.for_layers(
            state["weights"], start, end, embedding=embedding, head=head
        )

    @staticmethod
    def _held_by(job: Job, node_id: str) -> tuple[int, int, bool, bool] | None:
        """What a node holds, from the plan rather than from what it uploaded.

        Layers, and whether this stage owns the embedding and the head. Groups
        split the model in different places, so none of this can be derived from
        the stage index.

        Ownership of the ends matters here for the same reason it does in the
        trainer: a full-weight run trains the embedding on exactly one stage, so
        that stage has to be handed the averaged copy back. Slicing by layer
        range alone returned only blocks, and every group then kept its own
        embedding for the whole run while the blocks around it were averaged
        every interval - which is worse than not syncing, because the two halves
        of the model would be drawn from different trajectories.
        """
        if job.plan is None:
            return None
        for group in job.plan.groups:
            for stage in group.stages:
                if stage.node_id == node_id:
                    return (
                        stage.layer_start, stage.layer_end,
                        stage.holds_embedding, stage.holds_head,
                    )
        return None

    @guarded
    def sync_status(self, job: Job) -> dict[str, Any]:
        """What the dashboard and `/jobs/{id}` show about outer sync."""
        if job.sync_every <= 0 or self.store is None:
            return {"enabled": False}
        # `sync_meta`, not `get_sync`. This answers `GET /jobs/{id}`, so a
        # dashboard poll used to read the global weights *and* the float32
        # momentum off disk - 1.45 GB at 360M - to report three numbers, on the
        # 7 GB orchestrator, while a job was training. Same mistake
        # `adapter_shards` made: ask for facts about the state, not the state.
        state = self.store.sync_meta(job.job_id)
        step = int(state["outer_step"]) if state else 0
        return {
            "enabled": True,
            "every": job.sync_every,
            "outer_step": step,
            "rates": {str(g): r for g, r in sorted(job.group_rates.items())},
            "groups": state["groups"] if state else [],
            "drift": state["drift"] if state else None,
            "waiting_for": self.sync_waiting_for(job, step),
        }

    @staticmethod
    def redundancy_note(job: Job, chosen: int, redundant: list[int]) -> str:
        """What to tell a person about the groups whose work was not used.

        Two different situations wear the same shape, and the message used to
        assert the worse one unconditionally. A run that synced was told "outer
        sync was off for this job, so the groups never averaged" while its own
        record showed nine completed outer steps - a warning that contradicts
        the thing it is warning about teaches an operator to ignore warnings.
        """
        if not redundant:
            return ""
        head = (
            f"ran across {len(redundant) + 1} data-parallel groups; group "
            f"{chosen} was assembled into the adapter and {listed('group', redundant)} "
            f"{'was' if len(redundant) == 1 else 'were'} not."
        )
        if job.sync_every > 0:
            # Averaged every `sync_every` steps, so every group holds the same
            # weights at each outer boundary and one of them is the artefact.
            # Nothing was wasted: that is what the extra groups were for.
            return (
                f"{head} They averaged every {job.sync_every} steps, so each one "
                f"holds what all of them learned and any of them would do."
            )
        return (
            f"{head} Outer sync was off for this job, so the groups never "
            f"averaged and their adapters diverged - and because each group "
            f"trains its own slice of the corpus, what the others learned is "
            f"gone rather than duplicated. Set sync_every to turn the extra "
            f"groups into data parallelism."
        )

    @guarded
    def adapter_config(self, job: Job) -> dict[str, Any]:
        """What loads beside the artefact: PEFT's config for an adapter, and
        for a pre-training job the model's own `config.json`, because its
        artefact is the whole model and an adapter config does not describe it.
        """
        if job.mode == "pretrain":
            if not job.model_config:
                raise AdapterError(
                    "this job was submitted before its model config was recorded; "
                    "use the config.json it was submitted with"
                )
            cfg: dict[str, Any] = json.loads(job.model_config)
            # The weights are saved at the precision the job trained in, which
            # need not be what the config was published with.
            cfg["torch_dtype"] = job.dtype
            # A split run untied the head (T3) and the artefact carries it as
            # `lm_head.weight`; said to be tied, a loader would drop it and
            # point the head at the embedding again.
            if cfg.get("tie_word_embeddings", True) and self._artefact_has_head(job):
                cfg["tie_word_embeddings"] = False
            return cfg
        rows = self.store.adapter_meta(job.job_id) if self.store else []
        if not rows:
            raise AdapterError("no stage has uploaded its adapter yet")
        # The rank and the targets are the stages' files', checked against
        # them as each arrived; the alpha is the job's. Taken from the first
        # row, one stage's query set them for the whole artefact (input
        # review, 2026-11-09).
        ranks = {int(r["rank"]) for r in rows}
        if len(ranks) != 1:
            raise AdapterError(f"the stages' adapters are of different ranks {sorted(ranks)}")
        targets = tuple(sorted({t for r in rows for t in str(r["targets"]).split(",") if t}))
        return peft_config(job.model_name, ranks.pop(), job.lora_alpha, targets)

    @guarded
    def _artefact_has_head(self, job: Job) -> bool:
        """Whether the shards the artefact is merged from hold an LM head of
        their own. Headers only."""
        try:
            sources, _, _ = self.artefact_sources(job)
        except (AdapterError, _NotOnDisk):
            return False
        return any(
            e.name.endswith("lm_head.weight") for p in sources.values() for e in read_header(p)[0]
        )

    @guarded
    def get(self, job_id: str) -> Job | None:
        job = self._jobs.get(job_id)
        if job is not None and job.state is JobState.DONE:
            self._check_evaluator_health(job)
        return job

    @guarded
    def heard(self, job: Job, at: float | None = None) -> None:
        """A stage of this job was heard from, with nothing to fold in.

        A served model that nobody is talking to reports no steps, and the
        stall clock reads silence as a dead pipeline. Its first stage asking
        for the next request, or sending a token, is the sign of life.
        """
        if job.state not in TERMINAL:
            job.last_report_at = time.monotonic() if at is None else at

    @guarded
    def all(self) -> list[Job]:
        for job in self._jobs.values():
            if job.state is JobState.DONE:
                self._check_evaluator_health(job)
        return list(self._jobs.values())

    @guarded
    def credit_entries(self, job_id: str | None = None) -> list[CreditEntry]:
        if job_id is None:
            return list(self._credits)
        return [e for e in self._credits if e.job_id == job_id]

    @guarded
    def balance_of(self, node_id: str) -> float:
        """One node's net credit. Zero for a node nobody has paid or charged.

        Zero rather than an error, because a submitter's first job is submitted
        before they have any entries at all, and refusing an unknown identity
        would make the overdraft floor unreachable by exactly the people it
        exists for.
        """
        return sum(e.credits for e in self._credits if e.node_id == node_id)

    @guarded
    def balances(self) -> list[dict[str, Any]]:
        """Net credit per node, with verified work reported separately.

        Separately because they are different claims. A balance says what the
        pool owes; the verified share says how much of it another machine
        corroborated. Adding them together would hide exactly the number that
        matters when someone disputes a bill.
        """
        acc: dict[str, dict[str, float]] = {}
        for e in self._credits:
            a = acc.setdefault(e.node_id, {
                "balance": 0.0, "verified_credits": 0.0,
                "flops": 0.0, "microbatches": 0.0, "entries": 0.0, "refused": 0.0,
            })
            a["balance"] += e.credits
            if e.verified:
                a["verified_credits"] += e.credits
            a["flops"] += e.flops
            a["microbatches"] += e.microbatches
            a["entries"] += 1
            # Paid nothing, so invisible in every sum above: counted, or a
            # refused machine reads as one with nothing to verify (U32).
            if e.kind == "rejected":
                a["refused"] += 1
        return sorted(
            (
                {
                    "node_id": n,
                    "balance": round(v["balance"], 6),
                    "verified_credits": round(v["verified_credits"], 6),
                    "flops": v["flops"],
                    "microbatches": int(v["microbatches"]),
                    "entries": int(v["entries"]),
                    "refused": int(v["refused"]),
                }
                for n, v in acc.items()
            ),
            key=lambda r: -float(r["balance"]),
        )




@dataclass(frozen=True)
class Link:
    """One end of a connection to an adjacent stage.

    Exactly one of `listen_port` and `dial` is set.
    """

    listen_port: int | None = None
    dial: str | None = None      # "host:port"
    # Every address the listening end advertised, in the order the dialler
    # should try them: the cable first. `dial` stays for a worker too old to
    # read this, and is the first of these a worker without zones can use.
    candidates: tuple[DialCandidate, ...] = ()


@dataclass(frozen=True)
class Assignment:
    """What one worker should actually run, derived from a plan.

    A plan says which layers sit where. A worker needs more before it can
    launch: which layers, and for each neighbour whether it answers or dials.
    """

    job_id: str
    model_name: str
    dtype: str
    node_id: str
    group_id: int
    stage_index: int
    total_stages: int
    layer_start: int
    layer_end: int
    holds_embedding: bool
    holds_head: bool
    upstream: Link | None        # toward stage_index - 1
    downstream: Link | None      # toward stage_index + 1
    bytes_required: int
    steps: int = 24
    microbatches: int = 1
    batch: int = 2
    seq_len: int = 2048
    gradient_checkpointing: bool = False
    # The trainer shards by group, so a stage has to know which one it is in.
    # Its own `group_id` is already on the assignment; `groups` is how many
    # there are, which only the plan knows.
    groups: int = 1
    dataset: str = ""
    generate: str = ""
    eval_every: int = 0
    eval_batches: int = 4
    recompute: str = "none"
    loss_chunk: int = 0
    boundary_codec: str = "none"
    inner_moments: str = "keep"
    sync_codec: str = "none"
    # D21. From the job, never per machine: two stages in different modes write
    # incompatible shards, and the one that adapted a frozen base has no weights
    # to contribute to the merge at all.
    mode: str = "lora"
    init: str = "pretrained"
    optimizer: str = "adamw"
    # DiLoCo outer sync interval (#31). From the job, like `eval_every` and for
    # a sharper reason: a stage syncing on different steps from its peers has
    # its group averaged in at a point in the schedule nobody chose.
    sync_every: int = 0
    # Sprint E. On the job and not the machine, for the reason `sync_every` is:
    # two groups on different learning rates are averaged together as though
    # they were not.
    lr_schedule: str = "wsd"
    decay_steps: int = 0
    warmup_steps: int = 0
    lr: float = 1e-3
    weight_decay: float = 0.0
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    # Set when this job is picking up after a machine went away. The worker
    # fetches the merged adapter and hands the trainer the layers it needs; -1
    # means start from scratch.
    resume_step: int = -1
    skip_steps: int = 0
    # D25. The half-open range of positions in the global order this group is
    # leased for the coming interval, and which epoch's permutation they are
    # positions in. `-1` means no lease, which is what a job whose corpus size
    # nobody has reported yet gets: the trainer then derives its span from
    # `groups` exactly as it always did. That fallback is why turning this on
    # cannot break a running job.
    span_start: int = -1
    span_end: int = -1
    span_epoch: int = 0
    # D35. Optimizer updates per step for this stage's group.
    rate: float = 1.0
    # T14b. The launch's checkpoint interval, the same for every stage.
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY


# T14b. How long a machine stays in the pool, by tier, for sizing checkpoints
# (Daly). From `docs/research/SCALE_DIRECTION.md`: a laptop on campus Wi-Fi is
# there about 3 hours at a time, a lab machine about 12.
LAPTOP_MTBF_S = 3 * 3600.0
MTBF_S = {TIER_LAB: 12 * 3600.0, 2: LAPTOP_MTBF_S}


def checkpoint_interval(base: int, step_s: float, cost_s: float, mtbf_s: float) -> int:
    """Daly's checkpoint interval, in steps, as `base x 2^k` (T14b).

    The first-order optimum is `sqrt(2 x cost x MTBF)`: a checkpoint that
    costs more, or a group that keeps its machines longer, wants fewer. Never
    below `base`, which is what an unmeasured launch keeps; on doublings of it
    so the interval moves in steps worth a log line.
    """
    if base <= 0 or step_s <= 0 or cost_s <= 0 or mtbf_s <= 0:
        return base
    want = math.sqrt(2.0 * cost_s * mtbf_s) / step_s
    if want <= base:
        return base
    return int(base * 2 ** min(MAX_CHECKPOINT_DOUBLINGS, round(math.log2(want / base))))


def group_mtbf_s(tiers: list[int]) -> float:
    """How long a group is expected to keep every machine, in seconds.

    Any one leaving costs the group its progress since the last checkpoint, so
    the departure rates add.
    """
    rate = sum(1.0 / MTBF_S.get(t, LAPTOP_MTBF_S) for t in tiers)
    return 1.0 / rate if rate > 0 else 0.0


def _port_of(reports: list[WorkerReport | None], j: int, idx: int) -> int:
    """The port boundary `j` binds if stage `idx` answers it."""
    report = reports[idx]
    return (report.port if report is not None else 47600) + j


def _dialable(
    stages: list[Stage],
    reports: list[WorkerReport | None],
    ports: dict[tuple[str, str], dict[int, bool]] | None,
    j: int,
    listen_at: int,
) -> bool:
    """Can the other end of boundary `j` reach `listen_at` on the port it binds?

    Module level rather than a closure inside the loop. Both helpers read `j`,
    and a function defined in a loop that captures the loop variable is a bug
    waiting for someone to defer the call - which ruff's B023 says out loud.
    """
    dial_from = j + 1 if listen_at == j else j
    return carries(
        ports,
        stages[dial_from].node_id,
        stages[listen_at].node_id,
        _port_of(reports, j, listen_at),
    )


def _link_owners(
    stages: list[Stage],
    reports: list[WorkerReport | None],
    links: dict[tuple[str, str], float] | None = None,
    ports: dict[tuple[str, str], dict[int, bool]] | None = None,
) -> list[tuple[int, int]]:
    """For each adjacent pair, which stage answers and on which port.

    **The Tier 1 machine answers and the other dials.** Conflating "which layers
    do I hold" with "which end of the socket am I" cost a real run: a laptop was
    bound to a port its own firewall dropped while the lab machine's inbound was
    open the whole time. A lab machine has a stable address and rules an
    administrator can change; a volunteer laptop does not. D16, seen from the
    transport side.

    Link `j` listens on `base + j`, so a node holding two links does not try to
    bind one port twice. A group of P stages needs P-1 consecutive ports
    reachable on whichever machines answer.
    """
    reach = links or {}
    owners: list[tuple[int, int]] = []
    for j in range(len(stages) - 1):
        upper, lower = reports[j], reports[j + 1]
        upper_is_lab = upper is not None and upper.tier == TIER_LAB
        lower_is_lab = lower is not None and lower.tier == TIER_LAB
        # With two lab machines or none, the upper stage answers, so the result
        # is deterministic rather than dependent on iteration order.
        listener = j if upper_is_lab or not lower_is_lab else j + 1
        # Tier is a proxy for "has an address the other end can open a socket
        # to". A measurement is that fact itself, so it wins when the two
        # disagree: if nobody has ever reached the machine the tiers chose and
        # somebody has reached the other one, the other one answers. Only ever
        # swaps on positive evidence for the alternative and none for the
        # preference, so an unmeasured pool behaves exactly as it did.
        other = j + 1 if listener == j else j
        chosen_id, other_id = stages[listener].node_id, stages[other].node_id
        if (other_id, chosen_id) not in reach and (chosen_id, other_id) in reach:
            listener = other

        # And per port (#34). The planner ordered these stages using
        # `boundary_is_workable`, which asks whether *either* end could answer;
        # the choice of which one is made here. Picking the end the other cannot
        # dial on this boundary's port would take an arrangement the planner
        # accepted for a good reason and make it hang on connect - so the same
        # rule has to run in both places.
        #
        # Only ever swaps away from a port measured closed and toward one that
        # is not, so a pool nobody has probed lands exactly where it did before.
        if not _dialable(stages, reports, ports, j, listener):
            alternative = j + 1 if listener == j else j
            if _dialable(stages, reports, ports, j, alternative):
                log.info(
                    "boundary listener swapped: the chosen end's port is blocked",
                    boundary=j, was=stages[listener].node_id,
                    now=stages[alternative].node_id,
                    port=_port_of(reports, j, listener),
                )
                listener = alternative

        owner = reports[listener]
        base = owner.port if owner is not None else 47600
        owners.append((listener, base + j))
    return owners


def _end_of_link(
    j: int, me: int, owners: list[tuple[int, int]], reports: list[WorkerReport | None],
    stages: list[Stage] | None = None,
    measured: dict[tuple[str, str], LinkPath] | None = None,
) -> Link | None:
    """This stage's end of link `j`, or None when it has no such link.

    The dialling end gets every address the listener advertised, ordered by
    `dial_candidates`: the address a probe from this dialler reached first, then
    the cable, then the address that routes to the orchestrator.
    """
    if not 0 <= j < len(owners):
        return None
    listener, port = owners[j]
    if listener == me:
        return Link(listen_port=port)
    other = reports[listener]
    host = other.host if other is not None and other.host else ""
    if other is None:
        return Link(dial=f"{host}:{port}")
    seen = ""
    if stages is not None and measured:
        p = measured.get((stages[me].node_id, stages[listener].node_id))
        seen = p.addr if p is not None else ""
    cands = tuple(dial_candidates(other.endpoints, host, port, measured_addr=seen))
    return Link(dial=dial_spec(list(cands)) or f"{host}:{port}", candidates=cands)


def assignments_for_plan(job: Job, registry: WorkerRegistry) -> list[Assignment]:
    """Turn a planned job into one launch spec per participating worker.

    Takes the orchestrator lock explicitly: this is a module function, so the
    decorator the classes use does not reach it, and it reads `job.plan` across
    several registry calls while the dispatcher may be replacing that plan.
    """
    with registry.lock:
        return _assignments_for_plan(job, registry)


class _NotOnDisk(Exception):
    """Some shard of this job is still a database blob, not a file.

    Not an error the caller reports: it means the streaming merge cannot be used
    for this job and the in-memory one has to be, which is what every job
    written before shards moved to disk needs.
    """

    def __init__(self, nodes: list[str]):
        super().__init__(", ".join(nodes))
        self.nodes = nodes


_settling: dict[str, threading.Lock] = {}
_settling_lock = threading.Lock()


def settle_freezes(queue: JobQueue, job_id: str | None = None) -> None:
    """Merge the checkpoints a freeze held aside, with the shared lock not held.

    `freeze_checkpoint` runs inside the dispatcher's pass, which holds the lock
    every heartbeat needs, and merging there held it for 10 s per 3 GB on an
    NVMe (2026-10-07): a 1-2B job with its optimiser moments is about 50 s, past
    a heartbeat's 10 s timeout, and on a lab machine's disk past the 90 s after
    which the machines elect another coordinator. So a freeze only checks the
    headers and links the shards (`_pend`), and this does the merge: after every
    pass, and before `/resume` serves, which therefore never serves the point
    before a freeze it was asked after. One merge per job at a time; a caller
    that finds one running waits for it.
    """
    store = queue.store
    if store is None:
        return
    ids = [job_id] if job_id is not None else [j.job_id for j in queue.all()]
    for jid in ids:
        held = store.freezing(jid)
        if held is None or not held.is_dir():
            continue
        with _settling_lock:
            lock = _settling.setdefault(jid, threading.Lock())
        with lock:
            _settle(queue, jid, held)


def _settle(queue: JobQueue, job_id: str, held: Path) -> None:
    assert queue.store is not None
    pending = sorted(d for d in held.iterdir() if (d / "pending.json").exists())
    if not pending:
        shutil.rmtree(held, ignore_errors=True)
        return
    # The newest is the resume point; anything older it replaces unmerged.
    at = pending[-1]
    try:
        said = json.loads((at / "pending.json").read_text())
        layers = queue.layers_of(job_id)
        written: dict[str, tuple[Path, int]] = {}
        entries: Any = None
        for kind, files in said["kinds"].items():
            name = "resume.safetensors" if kind == "adapter" else "resume.optim.safetensors"
            out = queue.store.scratch(job_id, name)
            assert out is not None
            try:
                merged, _ = merge_to({n: at / f for n, f in files.items()}, out, layers)
            except (MergeError, OSError) as exc:
                if kind == "adapter":
                    raise
                log.warning("optimiser state incomplete; resuming with fresh moments",
                            job_id=job_id, why=str(exc))
                continue
            written[kind] = (out, len(merged))
            if kind == "adapter":
                entries = merged
        queue._commit_freeze(                    # noqa: SLF001 - same module
            job_id, int(said["step"]), float(said["when"]), written, entries,
            said.get("chosen"), said.get("sources", {}),
        )
    except (MergeError, OSError, ValueError, KeyError) as exc:
        # The headers were whole when the freeze looked; a merge that fails now
        # is a disk that failed under it, and the last resume point stands.
        log.error("could not merge a frozen checkpoint", job_id=job_id,
                  why=f"{type(exc).__name__}: {exc}")
    for d in pending:
        shutil.rmtree(d, ignore_errors=True)


def merge_artefact_to(queue: JobQueue, job: Job, out: Path) -> list[str]:
    """Write the finished artefact to `out`, with the shared lock not held.

    Peak memory is one 8 MB buffer, and the merge is the whole model's bytes,
    so it is done outside the lock every heartbeat needs (`settle_freezes`).
    """
    paths, chosen, redundant = queue.artefact_sources(job)
    _, warnings = merge_to(paths, out, job.profile.num_layers)
    if chosen is not None:
        warnings.append(queue.redundancy_note(job, chosen, redundant))
    return warnings


def _global_here(queue: JobQueue, job: Job) -> tuple[Path, Path] | None:
    """The global weights to close the next outer step against, or None to
    close it on the plain mean of the groups, as a job's first close does.

    None too when the row names weights that are not on this disk: a
    coordinator that took the pool over from a copy holds no job over
    `DSCP_REPLICA_MAX_GB` (D39). Every group trained on from the weights it was
    last served, the same ones, so at the default outer momentum of 0 the
    mean of their uploads is what an update against those weights would
    give. What is lost is a momentum other than 0, and a late group's merge.
    """
    paths = queue.store.sync_paths(job.job_id) if queue.store is not None else None
    if paths is not None and not paths[0].is_file():
        audit().info("outer step closed without the global weights", job_id=job.job_id,
                     missing=str(paths[0]), outer_momentum=job.outer_momentum)
        return None
    return paths


def sync_fetch_to(
    queue: JobQueue, job: Job, node_id: str, outer_step: int, out: Path
) -> tuple[int | None, int]:
    """`sync_fetch`, written to a file: `(result, served)`.

    `result` is None when the step is still open. The slice is bytes rather
    than arithmetic, so it needs an 8 MB buffer and not the model. Falls
    back by returning -1 when the global weights are still a database blob,
    which is a job that predates them being files.

    `served` is the outer step the weights are from - later than
    `outer_step + 1` for a group that fell behind (D33).

    **A module-level function, cut with the lock released** (D7), as
    `accept_sync` averages. Every stage fetches at the close,
    one after another, and the default int8 codec runs numpy over a stage's
    whole slice: under the lock, each held every other request in the pool
    for its length. The point is read under the lock, the slice cut outside
    it, and the point read again: a close replaces the file and moves the
    step in one locked commit, so a slice whose step still stands was cut
    from that step's weights, and one that does not is cut again.
    """
    for _ in range(SLICE_TRIES):
        point = queue._sync_point(job, node_id, outer_step)
        if point is None:
            return None, outer_step
        served, weights, (start, end, embedding, head) = point
        if weights is None:
            return -1, served
        slicer = diloco.for_layers_int8_to if job.sync_codec == "int8" else diloco.for_layers_to
        try:
            n = slicer(weights, out, start, end, embedding=embedding, head=head)
        except FileNotFoundError:
            continue
        if queue._sync_served(job) == served:
            return n, served
    raise AdapterError(
        f"the global weights of job {job.job_id} changed {SLICE_TRIES} times "
        "while one stage's slice was cut; ask again"
    )


def accept_sync(
    queue: JobQueue, job: Job, node_id: str, blob: bytes, outer_step: int,
    at: float | None = None, path: str = "", size: int = -1,
) -> dict[str, Any]:
    """Take one stage's weights for an outer step, and close the step if it can.

    **A module-level function, and that is the whole point.** Every method on
    `JobQueue` holds one shared RLock, which is what `test_every_public_method_
    of_the_shared_state_takes_the_lock` exists to enforce - and averaging is far
    too slow to hold it through. Measured on a 33.4M-parameter model, three
    groups, bf16: **13.7 seconds** of pure-Python arithmetic. It is linear in
    parameters, so 135M is about a minute and 1B is several.

    While that lock is held nothing else moves: no heartbeat, no progress
    report, no assignment poll, no dispatcher tick. On the live three-GPU run
    the fourth outer step took long enough that every worker's heartbeat timed
    out, the registry saw three stale machines, recovery re-planned, and the
    re-plan asked for dispatchable peers in the window when there were none. A
    healthy job with three stages training at step 59 was rejected by its own
    coordinator, and the heartbeats were back to 200 OK a second later.

    So the shard is stored under the lock, the arithmetic runs with it released,
    and the result is committed under it again. Both locked halves are O(1) in
    the model size.

    Two uploads can race into the averaging and both compute it. That is wasted
    work and not a wrong answer: they read the same inputs, `diloco.apply` is a
    pure function of them, and `put_sync` writes one row either way.
    """
    answer = queue._sync_store(job, node_id, blob, outer_step, at, path, size)
    if answer is not None:
        return answer
    return _finish_outer_step(queue, job, outer_step, at if at is not None else time.time())


def close_peer_step(
    queue: JobQueue, job: Job, node_id: str, outer_step: int, share: Path,
    now: float | None = None,
) -> dict[str, Any]:
    """Take an owner's share, and once every share is in, stitch and commit.

    Module level for `accept_sync`'s reason: stitching copies a model, and must
    not hold the lock. The commit is the ordinary one, so rates, leases, the
    audit trail and the compare-and-set are exactly those of a hub step.
    """
    now = time.time() if now is None else now
    shares = queue.peer_share(job, node_id, outer_step, share)
    if shares is None:
        return {"accepted": True, "outer_step": outer_step, "closed": False}
    assert queue.store is not None
    out_w = queue.store.scratch(job.job_id, "global-weights.next.safetensors")
    out_m = queue.store.scratch(job.job_id, "global-momentum.next.bin")
    try:
        if out_w is None or out_m is None:
            raise diloco.SyncError("the store has nowhere to write the step")
        diloco.stitch_to(shares, out_w)
        # Empty is "no momentum", which is what `mu = 0` keeps (`seed_to` too).
        out_m.write_bytes(b"")
        # Drift is not measured here: it needs the previous global weights,
        # which the owners do not hold. Reported as 0 and the path says why.
        answer = queue._commit_outer_step_from_files(
            job, outer_step, now, weights=out_w, momentum=out_m, drift=0.0,
            complete=queue.groups(job), late={},
        )
    except (diloco.SyncError, AdapterError, OSError) as exc:
        queue.peer_failed_to_close(job, outer_step, f"closing failed: {exc}")
        raise AdapterError(f"the peer step could not be closed: {exc}") from exc
    finally:
        for s in shares:
            s.unlink(missing_ok=True)
    return {**answer, "path": "peer"}


def close_stalled_sync(
    queue: JobQueue, job: Job, outer_step: int, at: float | None = None
) -> dict[str, Any] | None:
    """Close an outer step whose deadline passed and whose stragglers are gone.

    **The barrier's deadline was only ever evaluated by an upload**, and the
    group that has not uploaded is the one that left. So the last arrival opened
    a window nothing would ever look at again: the step stayed open, and an open
    step is exactly what forbids condemning a quiet machine - the rule that
    exists because averaging takes minutes and heartbeats stall through it. The
    two are each right and together they wedge. Reproduced on hardware: two
    survivors parked at step 59 while the dispatcher logged "not condemning a
    machine while the outer step is open" every ten seconds for a machine that
    had been killed eleven minutes earlier. `G` could never drop, because the
    departure could never be noticed.

    So the stages still waiting are the ones that close it. They poll
    `download_sync` throughout, which is the one request that arrives while
    nothing else is happening, and it is not under the dispatcher's lock - the
    dispatcher tick is `@guarded`, and averaging must never run under that lock.

    Returns the closing answer, or None when there was nothing to close.
    """
    if job.sync_every <= 0 or queue.store is None:
        return None
    if not queue.sync_open(job) or queue.sync_step(job) != outer_step:
        return None
    # `time.time()`, because an arrival is stamped in wall clock. The dispatcher
    # runs on `time.monotonic()` and must not be the one to pass a reading here.
    now = time.time() if at is None else at
    # The deadline, or nobody left to wait for: a group excused mid-step (its
    # machine condemned while the step waited for it) owes nothing, and the
    # others should not sit out the rest of the deadline for it.
    owed = {g for g in queue.sync_waiting_for(job, outer_step) if g not in job.excused_groups}
    if owed and not queue._sync_deadline_passed(job, outer_step, now):
        return None
    answer = _finish_outer_step(queue, job, outer_step, now)
    if answer is None or not answer.get("closed"):
        return None
    if answer.get("already_closed"):
        # Somebody else's arithmetic won. Saying "closed an outer step" here
        # would put two of these in the log for one boundary, which is the exact
        # shape of the defect this line exists to make visible.
        return answer
    log.warning(
        "closed an outer step over whoever arrived: its deadline passed, or "
        "every group still owed was excused",
        job_id=job.job_id, outer_step=outer_step,
        groups=answer.get("groups"), dropped_groups=answer.get("dropped_groups"),
    )
    return answer


def _finish_outer_step(
    queue: JobQueue, job: Job, outer_step: int, now: float
) -> dict[str, Any]:
    """The expensive half of closing a step, with no lock held.

    Shared by the upload that completes a barrier and by the poll that gives up
    waiting for one, because they differ only in what made the step closable.
    """
    answer, ready, late, _ = queue._sync_inputs(job, outer_step, now)
    if answer is not None:
        return answer
    if not queue.claim_close(job, outer_step):
        return {"accepted": True, "outer_step": outer_step, "closed": False, "waiting_for": {}}
    try:
        return _average_outer_step(queue, job, outer_step, now, ready, late)
    finally:
        queue.release_close(job, outer_step)


def _average_outer_step(
    queue: JobQueue, job: Job, outer_step: int, now: float,
    ready: dict[int, list[str]], late: dict[int, list[str]],
) -> dict[str, Any]:
    """The step over the groups that arrived, less any whose weights are not
    finite. Those close as having missed it (counted, their lease returned,
    dropped after `max_missed_syncs`) and load the new weights at the next one.
    Before this a NaN group was averaged into everyone at the first close, and
    at later closes refused the step on every poll until it uploaded again."""
    try:
        return _average_once(queue, job, outer_step, now, ready, late)
    except diloco.Diverged as exc:
        kept = {g: nodes for g, nodes in ready.items() if g not in exc.groups}
        if not kept:
            raise
        log.error(
            "a group sent weights that are not finite; the step closes without it",
            job_id=job.job_id, outer_step=outer_step + 1, groups=exc.groups, why=str(exc),
        )
        return _average_outer_step(queue, job, outer_step, now, kept, late)


def _average_once(
    queue: JobQueue, job: Job, outer_step: int, now: float,
    ready: dict[int, list[str]], late: dict[int, list[str]],
) -> dict[str, Any]:
    # No lock held from here to the commit. Everything below is the expensive
    # half: reading three models, averaging them, and writing one back.
    streamed = _stream_outer_step(queue, job, outer_step, ready, now, late)
    if streamed is not None:
        return streamed
    # Two callers can race into a close. The loser can find the winner has
    # already moved the shards it would stream, and the in-memory route below
    # cannot read int8 (D34): answer as the step closed, which it has.
    settled = queue._already_closed(job, outer_step, ready, 0.0)
    if settled is not None:
        return settled

    # Only now are the bytes needed. Reading them to *decide* whether the step
    # could close meant every upload - and every dispatcher tick, through
    # `sync_open` - loaded three models: 807 MB allocated and discarded on the
    # live 135M run, every ten seconds, for a boolean.
    have = queue.sync_arrivals(job, outer_step)
    complete = {g: [have[n] for n in nodes] for g, nodes in ready.items()}
    prior = queue.sync_state(job)
    # No weights where the row says (`_global_here`): the plain mean, as at a
    # job's first close.
    if prior is None or not prior["weights"]:
        weights, momentum, drift = diloco.seed(complete), b"", 0.0
    else:
        update, momentum = diloco.apply(
            prior["weights"], prior["momentum"], complete, job.outer_momentum
        )
        weights, drift = update.blob, update.drift

    return queue._commit_outer_step(
        job, outer_step, now, weights=weights, momentum=momentum, drift=drift,
        complete=complete, late=late,
    )


def _stream_outer_step(
    queue: JobQueue, job: Job, outer_step: int,
    ready: dict[int, list[str]], now: float, late: dict[int, list[str]],
) -> dict[str, Any] | None:
    """The outer step over files, or None when this job cannot take that path.

    `diloco.apply` parses every group's whole model, the previous global weights
    and the momentum buffer at once. Measured with `tracemalloc`: **9.1x the
    model** - so 2.4 GB for SmolLM2-135M and about 18 GB at D21's 1-2B, on an
    orchestrator with 7 GB of RAM. `apply_to` holds a chunk of each instead, and
    a 2M-value tensor at a 0.26M chunk peaked at 9.3 MB.

    Returns None - and the caller falls back - for a job whose shards are still
    database blobs, for the first outer step of a run (which is `seed`, not an
    update, and is one pass over the shards rather than five), and for a store
    with nowhere to write. An old job's sync is still that job's sync.
    """
    if queue.store is None:
        return None
    paths = queue.sync_arrival_paths(job, outer_step)
    # The groups being averaged, not every group the job has. A step that closes
    # without one - which is what shrink is - would otherwise fail this test and
    # fall back to the in-memory route, and that route measures 9.1x the model
    # on an orchestrator with 7 GB of RAM. The check still catches the thing it
    # was written for: a shard that arrived and was not streamed to disk.
    wanted = {
        n for g, nodes in queue.groups(job).items() if g in ready for n in nodes
    }
    if not wanted or not wanted.issubset(paths):
        # Loud, because a silent fallback is how this hid. `upload_sync` was
        # left buffering into SQLite for an hour after `upload_adapter` was
        # converted, so no arrival had a path, every step took the in-memory
        # route, and the only symptom was an orchestrator at 4.45 GB of RSS on
        # a 7.7 GB machine. The slow path is legitimate for an old job; taking
        # it for a new one is a bug and should say so.
        log.warning(
            "outer step is averaging in memory: not every shard is a file",
            job_id=job.job_id, outer_step=outer_step,
            on_disk=sorted(paths), expected=sorted(wanted),
        )
        return None
    out_w = queue.store.scratch(job.job_id, "global-weights.next.safetensors")
    out_m = queue.store.scratch(job.job_id, "global-momentum.next.bin")
    if out_w is None or out_m is None:
        return None

    by_group = {
        g: [paths[n] for n in nodes]
        for g, nodes in queue.groups(job).items()
        if g in ready
    }
    prior_paths = _global_here(queue, job)
    merged: dict[int, tuple[diloco.Late, float]] = {}
    refused: dict[int, str] = {}
    try:
        if prior_paths is None:
            # The first outer step of a run: there is nothing to update against,
            # so this is the plain mean. Streamed all the same - `seed` builds
            # every group's model as float32 arrays, which took node-c from
            # 1.1 GB to 4.0 GB of resident memory on the live 135M run.
            diloco.seed_to(by_group, out_w)
            out_m.write_bytes(b"")
            drift = 0.0
        else:
            merged, refused = _judge_late(queue, job, outer_step, prior_paths[0])
            _, drift = diloco.apply_to(
                prior_paths[0], prior_paths[1], by_group, out_w, out_m,
                job.outer_momentum, late=[g for g, _ in merged.values()],
            )
    except FileNotFoundError:
        # A shard the row still points at is gone. Falling back reads what the
        # store can still give, and says so rather than failing the barrier.
        log.warning("a sync shard named on disk is missing; averaging in memory",
                    job_id=job.job_id, outer_step=outer_step)
        return None
    return queue._commit_outer_step_from_files(
        job, outer_step, now, weights=out_w, momentum=out_m, drift=drift,
        complete=ready, late=late, merged=merged, refused=refused,
    )


def _judge_late(
    queue: JobQueue, job: Job, outer_step: int, current: Path,
) -> tuple[dict[int, tuple[diloco.Late, float]], dict[int, str]]:
    """Which late groups this close folds in, and why the others are refused.

    With no lock held: the direction test reads three models, a chunk at a time.
    """
    merged: dict[int, tuple[diloco.Late, float]] = {}
    refused: dict[int, str] = {}
    for gid, g in queue._late_inputs(job, outer_step).items():
        try:
            cos = diloco.late_alignment(current, g)
        except (diloco.SyncError, OSError) as exc:
            refused[gid] = str(exc)
            continue
        # `not >= 0` and not `< 0`: weights that are not finite give NaN, which
        # compares false both ways, and merged they failed every later close
        # (review, 2026-11-08).
        if not cos >= 0:
            refused[gid] = (f"it points against where the others went (cos {cos:.3f})"
                            if cos == cos else "its weights are not finite")
        else:
            merged[gid] = (g, cos)
    return merged, refused


def _assignments_for_plan(job: Job, registry: WorkerRegistry) -> list[Assignment]:
    if job.plan is None:
        return []

    out: list[Assignment] = []
    for group in job.plan.groups:
        stages = list(group.stages)
        reports = [registry.report(s.node_id) for s in stages]
        owners = _link_owners(stages, reports, registry.links(), registry.ports())
        measured = registry.paths()
        for i, stage in enumerate(stages):
            out.append(
                Assignment(
                    job_id=job.job_id,
                    model_name=job.model_name,
                    dtype=job.dtype,
                    node_id=stage.node_id,
                    group_id=group.group_id,
                    stage_index=i,
                    total_stages=len(stages),
                    layer_start=stage.layer_start,
                    layer_end=stage.layer_end,
                    holds_embedding=stage.holds_embedding,
                    holds_head=stage.holds_head,
                    upstream=_end_of_link(i - 1, i, owners, reports, stages, measured),
                    downstream=_end_of_link(i, i, owners, reports, stages, measured),
                    bytes_required=stage.bytes_required,
                    steps=job.steps,
                    groups=job.plan.num_groups if job.plan else 1,
                    dataset=job.dataset,
                    generate=job.generate,
                    eval_every=job.eval_every,
                    sync_every=job.sync_every,
                    lr_schedule=job.lr_schedule,
                    decay_steps=job.decay_steps,
                    warmup_steps=job.warmup_steps,
                    lr=job.lr,
                    weight_decay=job.weight_decay,
                    lora_rank=job.lora_rank,
                    lora_alpha=job.lora_alpha,
                    lora_dropout=job.lora_dropout,
                    eval_batches=job.eval_batches,
                    recompute=job.recompute,
                    loss_chunk=job.loss_chunk,
                    boundary_codec=job.boundary_codec,
                    inner_moments=job.inner_moments,
                    sync_codec=job.sync_codec,
                    mode=job.mode,
                    init=job.init,
                    optimizer=job.optimizer,
                    microbatches=job.microbatches,
                    batch=job.batch,
                    seq_len=job.seq_len,
                    gradient_checkpointing=job.gradient_checkpointing,
                    # Per group (#32): a group replaced on its own resumes at
                    # the last outer sync, not at the job's own resume point,
                    # because the global weights it loads are the state there.
                    resume_step=job.group_resume.get(
                        group.group_id, job.resume_step
                    ),
                    # Steps' worth of windows to step past after resuming. PaLM
                    # found that the same batches from a *different* earlier
                    # checkpoint did not spike, so the rewind is what fixes it
                    # and this is insurance against the same combination
                    # recurring immediately.
                    skip_steps=job.group_skip.get(group.group_id, 0),
                    rate=job.group_rates.get(group.group_id, 1.0),
                    checkpoint_every=job.checkpoint_every,
                )
            )
    return out


_Frozen = TypeVar("_Frozen", tuple[bytes, int], tuple[Path, int])


def _within(frozen: _Frozen | None, kind: str, at_most: int | None) -> _Frozen | None:
    """A frozen `(value, step)` if a worker resuming at `at_most` may have it.

    Weights from after the resume step are the future a rollback is rewinding
    past, so never. Moments must come from exactly that step, because a later
    stage's moments over earlier weights are not a resume; absent, the worker
    starts Adam at zero, which is what every resume did before moments were
    kept. `None` asks nothing, as an older worker does.
    """
    if frozen is None or at_most is None:
        return frozen
    step = int(frozen[1])
    if step > at_most or (kind == "optimizer" and step != at_most):
        return None
    return frozen
