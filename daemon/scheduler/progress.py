"""What a running job is actually doing, assembled from what its stages report.

Step 5 of the lifecycle in `docs/design/ARCHITECTURE.md` §4. Everything before it
(submit, admit, plan) decides where a job goes; this is the first thing here that
observes it once it is going.

The trainer already emits one JSON object per line on stdout, because the
supervisor has to follow it anyway. This turns that stream into job state:
`dscp-worker` forwards the lines it reads, and the orchestrator folds them into a
per-stage view plus a loss curve.

Three things shape the design.

**The reporter is identified by node_id, never by the stage index in the event.**
A job with G data-parallel groups has G stages numbered 0, and they are different
machines doing different work. The orchestrator maps node_id to (group, stage)
through the plan it made, so a stage cannot claim to be one it was not given.

**Loss is per group.** Only the last stage of a group computes a loss, and each
group computes its own on its own data. Merging them into one series would draw a
zigzag between two curves that are both fine.

**The series is bounded but keeps its shape.** A loss curve is most interesting
where it falls fastest, which is at the start, so keeping only a recent window is
exactly the wrong trade. `LossSeries` halves its resolution instead of dropping
its history, so a run of any length costs the same memory and still looks like
itself.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass, field, replace
from typing import Any

from daemon.utils.account import PARTS, STEP_PARTS
from daemon.utils.text import printable

# Points kept per group before the curve is thinned. 512 draws smoothly at any
# chart size, and a run long enough to exceed it is thinned rather than cropped.
SERIES_CAPACITY = 512
# The most losses one `done` event is read for. It only fills what the
# per-step events missed, and the curve keeps 512 points: 2.5 million held
# the shared lock 1.3 s, and `done` can be sent again (input review,
# 2026-11-09).
DONE_LOSSES_MAX = 65_536


# How many spikes to keep. Enough to see a pattern - a run rolling back to the
# same step repeatedly is diverging rather than unlucky - and bounded, because
# a job that spikes every step must not grow the orchestrator's state without
# limit while it does.
SPIKES_KEPT = 32
# Steps of per-update timing a stage keeps for D35's rate: a median over this many.
UPDATE_MS_KEPT = 9
# Recent completed steps used for each pipeline's displayed throughput.
THROUGHPUT_STEPS_KEPT = 9
# Settled steps of compute a stage keeps for its speed (D100): a median over this
# many, the last eighty steps at one settled in ten.
STEP_COMPUTE_KEPT = 8
# A sync failure's message comes from a worker and is kept; bounded like any field that is.
SYNC_ERROR_MAX = 500

# Generated answers kept per job, and how much of each. A generation job is a
# batch of prompts, not a service; these bound what one job can make the
# orchestrator hold and store.
OUTPUTS_KEPT = 256
OUTPUT_TEXT_MAX = 32_000


@dataclass(frozen=True)
class Spiked:
    """One reported spike. Evidence, not a decision."""

    group_id: int
    node_id: str
    step: int
    reason: str
    loss: float | None = None
    ema: float | None = None
    # Set by the rollback that acted on it. A step watermark missed a spike
    # in the replay after a rewind: its step is below the one rewound from.
    handled: bool = False

    def as_json(self) -> dict[str, Any]:
        return {
            "group": self.group_id, "node_id": self.node_id, "step": self.step,
            "reason": self.reason, "loss": self.loss, "ema": self.ema,
        }


class LossSeries:
    """A loss curve in bounded memory that keeps its overall shape.

    When it fills, the stride doubles and every second point is dropped. The
    curve stays the same curve at half the resolution, so the early descent is
    still visible after ten thousand steps.
    """

    def __init__(self, capacity: int = SERIES_CAPACITY):
        if capacity < 2:
            raise ValueError("a series needs room for at least two points")
        self.capacity = capacity
        self.stride = 1
        self.points: list[tuple[int, float]] = []
        self.last_step = -1
        # The first step whose stored points a rewind voided and the store has
        # not yet deleted, or None. The store appends only past what it wrote.
        self.cut_from: int | None = None

    def add(self, step: int, loss: float) -> bool:
        """Record a step. Returns False for a step already seen.

        A worker that retries a failed POST resends events it already sent, so
        this has to be idempotent in the direction that matters: a duplicate must
        not appear twice on the curve.
        """
        if step <= self.last_step:
            return False
        self.last_step = step
        if step % self.stride == 0:
            self.points.append((step, loss))
            if len(self.points) > self.capacity:
                self.stride *= 2
                self.points = [p for p in self.points if p[0] % self.stride == 0]
        return True

    def rewind(self, step: int) -> bool:
        """Forget every point from `step` on, which is trained again (T18).

        A group handed a resume point trains from there: a rollback's weights
        are not the ones that spiked, and a wake's run the steps after its
        checkpoint again. `add` dropped every one of those as a resend, so the
        curve kept the spike a rollback had undone. Returns whether anything
        was forgotten.
        """
        if step > self.last_step:
            return False
        self.points = [p for p in self.points if p[0] < step]
        self.last_step = step - 1
        self.cut_from = step if self.cut_from is None else min(self.cut_from, step)
        return True

    def as_json(self) -> dict[str, Any]:
        return {
            "stride": self.stride,
            "last_step": self.last_step,
            "points": [{"step": s, "loss": v} for s, v in self.points],
        }

    @classmethod
    def from_points(cls, points: list[tuple[int, float]]) -> LossSeries:
        """Rebuild a curve from storage.

        Replayed through `add` rather than assigned, so a series restored from a
        long run thins itself exactly as the live one did. The stride may end up
        coarser than it was, never finer, which is the safe direction: it can
        only ever claim less resolution than it has.
        """
        series = cls()
        for step, loss in sorted(points):
            series.add(step, loss)
        return series


@dataclass
class StageProgress:
    """One worker's stage of one job, as it last described itself."""

    node_id: str
    group_id: int
    stage_index: int
    # When this stage last said anything, on the wall clock its group's lease
    # is stamped on. From when it was placed or restored until it speaks: a
    # coordinator just started has heard nobody, and has not stopped hearing.
    heard_at: float = field(default_factory=time.time)
    # "assigned" until the stage says otherwise. The trainer's own vocabulary
    # from there: ready, connected, running, done, error.
    state: str = "assigned"
    step: int = -1
    steps: int | None = None
    # The first step this stage reported, -1 before any. What it ran is the
    # difference; credit used to be paid for `step + 1`, so a stage resumed at
    # step R was paid for R steps it never ran (D22, 2026-09-30).
    first_step: int = -1
    ms: float = 0.0
    vram_mb: float = 0.0
    peak_vram_mb: float = 0.0
    wall_s: float = 0.0
    bytes_sent: int = 0
    bytes_received: int = 0
    error: str = ""
    # "machine" when the error is the machine's and not the job's - its card
    # needs a reset - which another machine would not repeat; "link" when the
    # stage lost its peer's socket, which a machine that still answers comes
    # back from. Anything else is "", and is taken to be the job's, as every
    # error was before.
    fault: str = ""
    # From the `ready` event. The orchestrator meters credit in FLOPs and cannot
    # derive these: batch size and microbatch count are the trainer's arguments,
    # not the plan's.
    microbatches: int = 1
    tokens_per_step: int = 0
    # Seconds of compute per update on this stage's settled steps (D38's
    # `account`, one step in ten), newest last: the machine's speed while it
    # trains, so a run cancelled before its end still leaves one (D100). Not
    # stored with the stage; the speed it gives is, in the `speeds` table.
    step_compute_s: list[float] = field(default_factory=list)
    # The artefact. A stage that trained perfectly and failed to save is a
    # different outcome from one that failed to train, and the two must not
    # look alike: the loss curve from the first one is real.
    adapter_tensors: int = 0
    adapter_bytes: int = 0
    adapter_error: str = ""
    # How many spikes this stage has reported. A count rather than a flag: one
    # is an incident, a stream of them is a run that is not going to converge
    # and that rolling back will not fix.
    spikes: int = 0
    # Which path each of this stage's links took, by side ("upstream",
    # "downstream"), from the trainer's `path` event. "The job ran over Wi-Fi
    # with a cable plugged in" is invisible from the loss curve and from the
    # step time of a small model; this is where it shows.
    links: dict[str, dict[str, Any]] = field(default_factory=dict)
    # D35. A group running faster than the slowest takes more than one optimizer
    # update per step; these are the updates beyond one, from applied step
    # events only, so a resent batch cannot count twice. Credit pays for them.
    updates_extra: int = 0
    # Per-update time of the last few steps, which is what the rate is set
    # from: independent of the rate itself, and a median, so one slow step
    # (a checkpoint write, a garbage collection) does not set a whole interval.
    # Not stored: an orchestrator that restarts measures again.
    update_ms: list[float] = field(default_factory=list)
    # Recent step timings, aligned by step across the group's stages. Rebuilt
    # from new reports after an orchestrator restart, like update_ms.
    step_ms: list[tuple[int, float, int]] = field(default_factory=list)
    # Seconds spent at outer-sync barriers, from the trainer's `synced` events:
    # waiting for the other groups and the averaging. What D35 exists to shrink,
    # and without it the only sign was a stage that went quiet.
    sync_wait_s: float = 0.0
    # Outer syncs this stage gave up on and trained past on its own group's
    # weights, and why the last one did. A group doing this is not averaging,
    # and before this was counted the orchestrator never heard it happen.
    sync_failures: int = 0
    sync_error: str = ""
    # Where this stage's wall clock went, in seconds, from its `done` event:
    # compute, codec, wire, wait, disk, eval, and what none of them covers
    # (D38). Empty until the stage finishes, and from a trainer with it off.
    account: dict[str, float] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        return self.state in ("done", "error")

    def as_json(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "group": self.group_id,
            "stage": self.stage_index,
            "state": self.state,
            "step": self.step,
            "steps": self.steps,
            "ms": self.ms,
            "vram_mb": self.vram_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "wall_s": self.wall_s,
            "bytes_sent": self.bytes_sent,
            "bytes_received": self.bytes_received,
            "error": self.error,
            "fault": self.fault,
            "microbatches": self.microbatches,
            "tokens_per_step": self.tokens_per_step,
            "adapter_tensors": self.adapter_tensors,
            "adapter_bytes": self.adapter_bytes,
            "adapter_error": self.adapter_error,
            "links": dict(self.links),
            "updates_extra": self.updates_extra,
            "sync_wait_s": round(self.sync_wait_s, 3),
            "sync_failures": self.sync_failures,
            "sync_error": self.sync_error,
            "account": dict(self.account),
        }


# What an `account` may carry: seconds over a run, or milliseconds of a token.
# Larger than any count a stage can report, and inside SQLite's 64-bit integer.
NUMBER_MAX = 2**62


def clean_event(value: Any) -> Any:
    """A worker's event with every number a store can hold, the rest `None` (D5).

    Python's JSON parser takes `NaN`, `Infinity` and 1e19, and one of them in one
    event made every later save of the job fail: a NaN is NULL in a `REAL NOT
    NULL` column, 1e19 overflows SQLite's integer, and `int(inf)` raised out of
    the route. As `None`, a field that must be a number fails its cast and the
    event is dropped as malformed; a NaN loss still counts its step, and draws
    no point.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) and abs(value) <= NUMBER_MAX else None
    if isinstance(value, dict):
        return {k: clean_event(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_event(v) for v in value]
    return value


# It comes from a worker and is stored, so it is these names and finite numbers.
_ACCOUNT_KEYS = frozenset(
    {f"{part}_s" for part in PARTS} | {"wall_s", "unaccounted_s"} | set(STEP_PARTS)
)


def _account(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    return {
        key: float(value) for key, value in raw.items()
        if key in _ACCOUNT_KEYS
        and isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    }


# The fields a `path` event may carry, and how long a string field may be: the
# event comes from a worker and is stored.
_LINK_FIELDS = ("role", "peer", "via")
_LINK_TEXT_MAX = 128
# What a stage may say went wrong with it.
ERROR_TEXT_MAX = 2000


def over_cable(link: dict[str, Any]) -> bool:
    """A link-local peer can only have been reached over a cable (D28 dials
    link-local candidates through wired interfaces only), and a dialler that
    chose a `wired:` candidate says so outright - a switch with DHCP, say."""
    return bool(link.get("link_local")) or str(link.get("via", "")).startswith("wired")


@dataclass
class JobProgress:
    """Every stage of one job, plus a loss curve per data-parallel group."""

    stages: dict[str, StageProgress] = field(default_factory=dict)
    losses: dict[int, LossSeries] = field(default_factory=dict)
    # Held-out loss, kept apart from the training curve rather than merged into
    # it. They are measured on different data at different frequencies, and the
    # only reason to have both is to compare them: a training curve falling
    # while this one flattens is memorisation, and that is exactly the question
    # a student has. One series would hide it.
    eval_losses: dict[int, LossSeries] = field(default_factory=dict)
    # Reported spikes, newest last, capped. Evidence for the rollback decision,
    # which `JobQueue` makes - this only records what was seen.
    spikes: list[Spiked] = field(default_factory=list)
    # What a `generate` job produced, one entry per prompt, in prompt order.
    outputs: list[dict[str, Any]] = field(default_factory=list)
    # Machines that held a stage of the launch before this one and hold one of
    # this, until each fetches its new assignment: what they say until then is
    # their old trainer's, a socket timing out a minute after the re-plan
    # (D102). Not stored: after a restart every stage is trusted, as before.
    relaunched: set[str] = field(default_factory=set)

    def rewind_group(self, group_id: int, step: int) -> bool:
        """Both of a group's curves, from `step` on (`LossSeries.rewind`)."""
        changed = False
        for curves in (self.losses, self.eval_losses):
            series = curves.get(group_id)
            if series is not None and series.rewind(step):
                changed = True
        return changed

    def unhandled_spikes(self, group_id: int) -> list[Spiked]:
        """One group's spikes no rollback has acted on yet.

        Without this a job that rolled back once would keep rediscovering the
        same spike and rewinding to the same place forever. By flag, not by
        step: the replay after a rewind runs steps below the spike it undid,
        and a spike there was filtered out as old (review, 2026-11-08).
        """
        return [s for s in self.spikes if s.group_id == group_id and not s.handled]

    def handle_spikes(self, group_id: int) -> None:
        """Mark one group's spikes as acted on, by the rollback that did."""
        self.spikes = [replace(s, handled=True) if s.group_id == group_id else s
                       for s in self.spikes]

    @classmethod
    def restore(
        cls, stages: list[dict[str, Any]], losses: dict[int, list[tuple[int, float]]],
        eval_losses: dict[int, list[tuple[int, float]]] | None = None,
        outputs: list[dict[str, Any]] | None = None,
    ) -> JobProgress:
        """Rebuild from storage, as it was."""
        p = cls()
        for row in stages:
            p.stages[row["node_id"]] = StageProgress(
                node_id=row["node_id"], group_id=row["group_id"],
                stage_index=row["stage_index"], state=row["state"], step=row["step"],
                steps=row["steps"], ms=row["ms"], vram_mb=row["vram_mb"],
                peak_vram_mb=row["peak_vram_mb"], wall_s=row["wall_s"],
                bytes_sent=row["bytes_sent"], bytes_received=row["bytes_received"],
                error=row["error"], fault=row.get("fault") or "",
                microbatches=row["microbatches"],
                tokens_per_step=row["tokens_per_step"],
                adapter_tensors=row["adapter_tensors"],
                adapter_bytes=row["adapter_bytes"],
                adapter_error=row["adapter_error"],
                links=json.loads(row.get("links") or "{}"),
                updates_extra=int(row.get("updates_extra") or 0),
                sync_wait_s=float(row.get("sync_wait_s") or 0.0),
                account=_account(json.loads(row.get("account") or "{}")),
                first_step=int(row["first_step"]) if row.get("first_step") is not None else -1,
            )
        p.losses = {g: LossSeries.from_points(pts) for g, pts in losses.items()}
        p.eval_losses = {
            g: LossSeries.from_points(pts) for g, pts in (eval_losses or {}).items()
        }
        p.outputs = sorted(outputs or [], key=lambda o: int(o.get("index", 0)))
        return p

    def track(self, node_id: str, group_id: int, stage_index: int) -> StageProgress:
        """Register a stage the plan assigned, before it has said anything.

        Called at plan time so the dashboard shows the shape of the job while its
        machines are still loading weights, which on a cold disk is a minute of
        looking like nothing is happening.
        """
        sp = self.stages.get(node_id)
        if sp is None:
            sp = StageProgress(node_id=node_id, group_id=group_id, stage_index=stage_index)
            self.stages[node_id] = sp
        return sp

    def _computes_loss(self, sp: StageProgress) -> bool:
        """Whether `sp` is its group's last stage: the one that holds the head
        and computes a loss. The curve is the group's, and another stage
        reporting step 2^61 froze it on a forged point (input review,
        2026-11-09)."""
        return sp.stage_index == max(
            s.stage_index for s in self.stages.values() if s.group_id == sp.group_id)

    def accept(self, node_id: str, event: dict[str, Any]) -> bool:
        """Fold one trainer event in. Returns whether it changed anything.

        Unknown event names are ignored rather than rejected. A worker may be a
        version ahead and emitting something this orchestrator has not learned
        yet; refusing the whole batch over one line would lose the steps around
        it. The count of applied events comes back to the caller, so a version
        skew shows up as a number rather than as silence.
        """
        sp = self.stages.get(node_id)
        if sp is None:
            raise KeyError(f"{node_id} holds no stage of this job")
        kind = event.get("event")

        if kind == "ready":
            sp.state = "ready"
            sp.microbatches = int(event.get("microbatches", 1))
            sp.tokens_per_step = int(event.get("tokens_per_step", 0))
            return True
        if kind == "connected":
            sp.state = "connected"
            return True
        if kind == "step":
            step = int(event.get("step", -1))
            if step <= sp.step:
                return False       # a resend of a batch we already folded in
            sp.state = "running"
            if sp.first_step < 0:
                sp.first_step = step
            sp.step = step
            sp.ms = float(event.get("ms", 0.0))
            updates = max(1, int(event.get("updates", 1) or 1))
            sp.updates_extra += updates - 1
            compute_ms = _account(event.get("account")).get("compute", 0.0)
            if compute_ms > 0:
                sp.step_compute_s.append(compute_ms / 1000 / updates)
                del sp.step_compute_s[:-STEP_COMPUTE_KEPT]
            if math.isfinite(sp.ms) and sp.ms > 0:
                sp.update_ms.append(sp.ms / updates)
                del sp.update_ms[:-UPDATE_MS_KEPT]
                sp.step_ms.append((step, sp.ms, updates))
                del sp.step_ms[:-THROUGHPUT_STEPS_KEPT]
            sp.vram_mb = float(event.get("vram_mb", 0.0))
            # Running totals of the stage's links, so the traffic a run moves is
            # seen while it moves; `done` carries the final figure.
            if "bytes_sent" in event:
                sp.bytes_sent = int(event["bytes_sent"])
                sp.bytes_received = int(event.get("bytes_received", 0))
            if event.get("loss") is not None and self._computes_loss(sp):
                series = self.losses.setdefault(sp.group_id, LossSeries())
                series.add(step, float(event["loss"]))
            # The trainer reports a spike; the orchestrator decides what to do
            # about it, because it owns the checkpoints and the data schedule.
            # Recorded per group: one group diverging is a rollback for that
            # group, not for a job whose other groups are healthy.
            raw = event.get("spike")
            if isinstance(raw, dict):
                sp.spikes += 1
                self.spikes.append(Spiked(
                    group_id=sp.group_id, node_id=node_id,
                    step=int(raw.get("step", step)),
                    reason=str(raw.get("reason", "")),
                    loss=raw.get("loss"), ema=raw.get("ema"),
                ))
                del self.spikes[:-SPIKES_KEPT]
            return True
        if kind == "synced":
            sp.sync_wait_s += max(0.0, float(event.get("waited_s", 0.0) or 0.0))
            return True
        if kind == "sync_failed":
            sp.sync_failures += 1
            sp.sync_error = str(event.get("error", ""))[:SYNC_ERROR_MAX]
            return True
        if kind == "corpus":
            # Folded in by `JobQueue.note_corpus` before this runs.
            return True
        if kind in ("sync", "lease_renewed", "corpus_want", "span_want"):
            # Known and deliberately not folded in: the upload itself, and the
            # lease the orchestrator issued, are the records of both, and a
            # stage asking for a shared corpus is between it and its supervisor. Counted
            # as applied so the "not all applied" warning means version skew
            # again rather than firing on every sync.
            return True
        if kind == "eval":
            step = int(event.get("step", -1))
            if "loss" not in event:
                return False
            series = self.eval_losses.setdefault(sp.group_id, LossSeries())
            # Not gated on `step > sp.step`, unlike the training events: the
            # evaluation for step N arrives after the step event for N, so that
            # test would reject every one of them.
            return series.add(step, float(event["loss"]))
        if kind == "done":
            sp.state = "done"
            sp.steps = int(event["steps"]) if "steps" in event else None
            sp.wall_s = float(event.get("wall_s", 0.0))
            sp.peak_vram_mb = float(event.get("peak_vram_mb", 0.0))
            sp.bytes_sent = int(event.get("bytes_sent", 0))
            sp.bytes_received = int(event.get("bytes_received", 0))
            sp.account = _account(event.get("account"))
            # The done event carries the full-precision curve. Trust the
            # per-step events for the shape and this only for what they missed:
            # a supervisor that started late still gets a complete curve.
            # At their own steps: a launch resumed at 100 sent its losses from
            # index 0, which landed on steps the curve already had (T18).
            first = int(event.get("first_step", 0) or 0)
            if self._computes_loss(sp):
                for i, v in enumerate((event.get("losses") or [])[:DONE_LOSSES_MAX]):
                    self.losses.setdefault(sp.group_id, LossSeries()).add(first + i, float(v))
            return True
        if kind == "generated":
            index = int(event.get("index", -1))
            if index < 0 or any(o["index"] == index for o in self.outputs):
                return False       # malformed, or a resend
            if len(self.outputs) >= OUTPUTS_KEPT:
                return False
            self.outputs.append({
                "index": index, "node_id": node_id, "group": sp.group_id,
                "prompt": str(event.get("prompt", ""))[:200],
                "text": str(event.get("text", ""))[:OUTPUT_TEXT_MAX],
                "tokens": int(event.get("tokens", 0)),
                "ttft_ms": float(event.get("ttft_ms", 0.0)),
                "tok_s": float(event.get("tok_s", 0.0)),
                # Milliseconds of a token on the first stage (D38).
                "account": _account(event.get("account")),
            })
            self.outputs.sort(key=lambda o: o["index"])
            return True
        if kind == "adapter":
            sp.adapter_tensors = int(event.get("tensors", 0))
            sp.adapter_bytes = int(event.get("bytes", 0))
            sp.adapter_error = ""
            return True
        if kind == "adapter_failed":
            # Not a run failure. The training happened; only the write did not.
            sp.adapter_error = printable(event.get("error", "unspecified"), ERROR_TEXT_MAX)
            return True
        if kind == "path":
            side = str(event.get("side", ""))
            if side not in ("upstream", "downstream"):
                return False
            link: dict[str, Any] = {
                k: str(event[k])[:_LINK_TEXT_MAX] for k in _LINK_FIELDS if k in event
            }
            link["link_local"] = bool(event.get("link_local"))
            link["sealed"] = bool(event.get("sealed"))
            if sp.links.get(side) == link:
                return False       # a resend
            sp.links[side] = link
            return True
        if kind == "error":
            sp.state = "error"
            # The job's reason when it fails, so on the dashboard and in the
            # operator's terminal: a laptop's words, bounded and printable.
            sp.error = printable(event.get("error", "unspecified"), ERROR_TEXT_MAX)
            fault = event.get("fault")
            sp.fault = fault if fault in ("machine", "link") else ""
            return True
        return False

    # ───────────────────────── derived ─────────────────────────

    @property
    def started(self) -> bool:
        return any(s.state != "assigned" for s in self.stages.values())

    @property
    def failed(self) -> bool:
        return any(s.state == "error" for s in self.stages.values())

    @property
    def trained(self) -> bool:
        """Whether any stage has reported a step since this plan began.

        Not `started`, which an error alone makes true. A plan nobody trained
        on has lost nothing when a stage of it dies, so it can be planned again
        from the resume point it was given, with no checkpoint to freeze.
        """
        return any(s.step >= 0 for s in self.stages.values())

    @property
    def machines_at_fault(self) -> bool:
        """Every stage that errored says its machine, not the job, is at fault.

        Only then is planning around them an answer. A job error - a model
        that is not there, a config that does not load - fails the same way on
        every machine, and waiting for another would wait forever.
        """
        errored = [s for s in self.stages.values() if s.state == "error"]
        return bool(errored) and all(s.fault == "machine" for s in errored)

    @property
    def complete(self) -> bool:
        """Every assigned stage reported done.

        Deliberately not "the last stage reported done". A stage that owns the
        head finishes while the others are still flushing gradients, and calling
        the job complete there would settle it before its work was.
        """
        return bool(self.stages) and all(s.state == "done" for s in self.stages.values())

    def group_throughput(self, seq_len: int) -> dict[str, dict[str, float] | None]:
        groups: dict[int, list[StageProgress]] = {}
        for stage in self.stages.values():
            groups.setdefault(stage.group_id, []).append(stage)
        result: dict[str, dict[str, float] | None] = {}
        for group_id, stages in sorted(groups.items()):
            stages.sort(key=lambda s: s.stage_index)
            reports = [dict((step, (ms, updates)) for step, ms, updates in s.step_ms)
                       for s in stages]
            common = set.intersection(*(set(r) for r in reports)) if reports else set()
            last = max(stages, key=lambda s: s.stage_index)
            if not common or seq_len <= 0 or last.tokens_per_step <= 0:
                result[str(group_id)] = None
                continue
            steps = sorted(common)[-THROUGHPUT_STEPS_KEPT:]
            # Each stage's ms includes pipeline waits, but stages run at the
            # same time. Their times must not be added: the slowest stage bounds
            # a completed group step, including its network and compute waits.
            # A rate per step, then the median of each: a slow outlier moves
            # nothing, and a step's updates (D35) stay paired with its time.
            per_step = [(max(r[step][0] for r in reports), reports[-1][step][1]) for step in steps]
            steps_s = statistics.median(1000.0 / ms for ms, _ in per_step)
            updates_s = statistics.median(1000.0 * updates / ms for ms, updates in per_step)
            rates = {
                "steps_s": steps_s,
                "samples_s": updates_s * last.tokens_per_step / seq_len,
                "tokens_s": updates_s * last.tokens_per_step,
            }
            # A positive but absurd ms (1e-320) divides to infinity, which
            # strict JSON refuses: no rate rather than an unreadable page.
            result[str(group_id)] = rates if all(math.isfinite(v) for v in rates.values()) else None
        return result

    def as_json(self, seq_len: int = 0) -> dict[str, Any]:
        return {
            "stages": [s.as_json() for s in sorted(
                self.stages.values(), key=lambda s: (s.group_id, s.stage_index)
            )],
            "losses": {str(g): s.as_json() for g, s in sorted(self.losses.items())},
            "eval_losses": {
                str(g): s.as_json() for g, s in sorted(self.eval_losses.items())
            },
            "spikes": [s.as_json() for s in self.spikes],
            "outputs": list(self.outputs),
            # Said apart from them, for a page that leaves them out (D12b).
            "output_count": len(self.outputs),
            "boundaries": self.boundaries(),
            "groups": {
                group: {"throughput": throughput}
                for group, throughput in self.group_throughput(seq_len).items()
            },
        }

    def boundaries(self) -> list[dict[str, Any]]:
        """Each pipeline boundary, with both ends' view of its link merged.

        Boundary `j` of a group joins stage `j` (its downstream side) to stage
        `j + 1` (its upstream side). Only the dialling end knows which candidate
        carried it; only the listening end knows the address it was reached on
        as the other machine saw it. Either end seeing a link-local peer, or the
        dialler naming a wired candidate, means the bytes crossed a cable.

        `sealed` is the other way about: both ends know it, and it is true only
        while no end has said otherwise, because one end sending in the clear
        is a link in the clear.
        """
        merged: dict[tuple[int, int], dict[str, Any]] = {}
        for sp in self.stages.values():
            for side, link in sp.links.items():
                j = sp.stage_index - 1 if side == "upstream" else sp.stage_index
                b = merged.setdefault((sp.group_id, j), {
                    "group": sp.group_id, "boundary": j, "nodes": {}, "via": "",
                    "cable": False, "sealed": True,
                })
                b["nodes"]["downstream" if side == "upstream" else "upstream"] = sp.node_id
                if link.get("role") == "dial" and link.get("via"):
                    b["via"] = link["via"]
                b["cable"] = b["cable"] or over_cable(link)
                b["sealed"] = b["sealed"] and bool(link.get("sealed"))
        return [merged[k] for k in sorted(merged)]
