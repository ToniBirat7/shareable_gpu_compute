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

Everything is in-memory. One institution runs one orchestrator (D9), and a
restart losing the worker set is recoverable in one heartbeat interval; a job
queue that survives restarts needs the ledger, which is not built.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from daemon.models.profiler import ProfileError, profile_config
from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import Job, JobQueue, JobState, Link
from daemon.scheduler.topology import TopologyError

router = APIRouter()

# One institution, one orchestrator (D9). Module level so the router can be
# mounted without threading state through every call site.
_registry = WorkerRegistry()
_jobs = JobQueue(_registry)


def reset_state() -> None:
    """Drop all workers and jobs. For tests, and for a deliberate restart."""
    global _registry, _jobs
    _registry = WorkerRegistry()
    _jobs = JobQueue(_registry)


def get_registry() -> WorkerRegistry:
    return _registry


def get_queue() -> JobQueue:
    return _jobs


# ───────────────────────── request bodies ─────────────────────────
# Module level: FastAPI cannot resolve body models defined inside a function.


class RegisterBody(BaseModel):
    node_id: str
    tier: int = Field(ge=1, le=2)
    vram_free_gb: float = Field(ge=0)
    vram_total_gb: float = 0.0
    tflops: float = 0.0
    gpu_name: str = ""
    runtime: str = ""
    # Reported, not taken from the HTTP connection: a worker behind NAT sees a
    # different source address than the one its peers must dial.
    host: str = ""
    port: int = 47600
    compute_capability: str = ""


class HeartbeatBody(BaseModel):
    node_id: str
    vram_free_gb: float | None = None
    # PAUSE_YIELD and its release (D18). Told to us, never inferred from timing.
    yielded: bool | None = None


class LinkBody(BaseModel):
    src: str
    dst: str
    mb_s: float = Field(gt=0, description="measured throughput in MB/s, directional")


# What a worker forwards from its trainer. The events are the trainer's own JSON
# lines, passed through verbatim rather than reshaped by the supervisor: the
# supervisor would have to understand them to reshape them, and it does not need
# to. Bounded so one POST cannot hand the orchestrator an unbounded list.
class ProgressBody(BaseModel):
    node_id: str
    events: list[dict[str, Any]] = Field(default_factory=list, max_length=512)


class SubmitBody(BaseModel):
    model_name: str
    # The HuggingFace config.json verbatim. A few kilobytes of JSON is enough to
    # plan a job, so nothing is downloaded to decide whether it can run at all.
    config: dict[str, Any]
    dtype: str = "nf4"
    seq_len: int = 2048
    submitter_id: str | None = None
    pinned_first_k: int = 0


# ───────────────────────── workers ─────────────────────────


@router.post("/workers/register")
def register_worker(body: RegisterBody) -> dict[str, Any]:
    try:
        report = WorkerReport(
            node_id=body.node_id, tier=body.tier, vram_free_gb=body.vram_free_gb,
            vram_total_gb=body.vram_total_gb, tflops=body.tflops,
            gpu_name=body.gpu_name, runtime=body.runtime,
            host=body.host, port=body.port,
            compute_capability=body.compute_capability,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _registry.register(report)
    return {"node_id": report.node_id, "tier": report.tier, "registered": True}


@router.post("/workers/heartbeat")
def worker_heartbeat(body: HeartbeatBody) -> dict[str, Any]:
    try:
        if body.yielded is not None:
            _registry.set_yielded(body.node_id, body.yielded)
        _registry.heartbeat(body.node_id, vram_free_gb=body.vram_free_gb)
    except KeyError as exc:
        # 409, not 404: the worker exists, it just has not told us what it is.
        # The correct response is to register, which a 404 would not suggest.
        raise HTTPException(
            status_code=409, detail=f"{body.node_id} must register before heartbeating"
        ) from exc
    return {
        "node_id": body.node_id,
        "health": _registry.detector.status(body.node_id).value,
    }


@router.post("/workers/link")
def record_link(body: LinkBody) -> dict[str, Any]:
    _registry.record_link(body.src, body.dst, body.mb_s)
    return {"src": body.src, "dst": body.dst, "mb_s": body.mb_s}


@router.get("/workers")
def list_workers() -> dict[str, Any]:
    views = _registry.snapshot()
    return {
        "count": len(views),
        "dispatchable": sum(1 for v in views if v.dispatchable),
        "unmeasured_links": len(_registry.unmeasured_pairs()),
        "workers": [
            {
                "node_id": v.report.node_id,
                "tier": v.report.tier,
                "vram_free_gb": v.report.vram_free_gb,
                # Free alone cannot say whether a machine is busy or small. A
                # lab GPU with 3 GB free of 6 is somebody using it; a laptop
                # with 3 GB free of 4 is a laptop.
                "vram_total_gb": v.report.vram_total_gb,
                "gpu_name": v.report.gpu_name,
                "compute_capability": v.report.compute_capability,
                # Where peers dial, which is not where the HTTP request came
                # from. Shown because an unreachable address is the failure that
                # looks most like a network fault and is not one.
                "host": v.report.host,
                "port": v.report.port,
                "health": v.health.value,
                "dispatchable": v.dispatchable,
                "phi": round(v.phi, 2),
                "seconds_since_heartbeat": round(v.seconds_since_heartbeat, 1),
            }
            for v in views
        ],
    }


@router.get("/workers/{node_id}/assignment")
def worker_assignment(node_id: str) -> dict[str, Any]:
    """What this worker should run, if anything.

    Polled rather than pushed: a worker knows when it is ready to ask, and the
    orchestrator does not have to hold a connection open to every laptop on
    campus. `assigned: false` is the normal answer and is not an error.
    """
    if _registry.report(node_id) is None:
        raise HTTPException(
            status_code=409, detail=f"{node_id} must register before asking for work"
        )
    a = _jobs.assignment_for(node_id, _registry)
    if a is None:
        return {"assigned": False, "node_id": node_id}

    def link(x: Link | None) -> dict[str, Any] | None:
        if x is None:
            return None
        return {"listen_port": x.listen_port, "dial": x.dial}

    return {
        "assigned": True,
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
    }


@router.delete("/workers/{node_id}")
def drop_worker(node_id: str) -> dict[str, Any]:
    _registry.drop(node_id)
    return {"node_id": node_id, "dropped": True}


# ───────────────────────── jobs ─────────────────────────


def _job_json(job: Job) -> dict[str, Any]:
    out: dict[str, Any] = {
        "job_id": job.job_id,
        "model_name": job.model_name,
        "state": job.state.value,
        "reason": job.reason,
        "warnings": list(job.warnings),
        "layers": job.profile.num_layers,
        "progress": job.progress.as_json(),
    }
    if job.plan is not None:
        boundary = job.plan.slowest_boundary_seconds()
        out["plan"] = {
            "groups": job.plan.num_groups,
            "stages_per_group": job.plan.stages_per_group,
            "activation_bytes": job.plan.activation_bytes,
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
                for g in job.plan.groups
            ],
        }
    return out


@router.post("/jobs")
def submit_job(body: SubmitBody) -> dict[str, Any]:
    try:
        profile = profile_config(
            body.config, name=body.model_name, dtype=body.dtype, seq_len=body.seq_len
        )
    except ProfileError as exc:
        # The profiler refuses rather than guesses, and so do we: a wrong profile
        # produces a wrong split, which produces wrong gradients.
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    job = _jobs.submit(
        body.model_name, profile,
        dtype=body.dtype,
        seq_len=body.seq_len,
        submitter_id=body.submitter_id,
        pinned_first_k=body.pinned_first_k,
    )
    try:
        _jobs.plan(job)
    except TopologyError as exc:  # pragma: no cover - plan() handles its own
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if job.state is JobState.REJECTED:
        # 409: the request is valid, the pool cannot honour it right now.
        raise HTTPException(status_code=409, detail={"job": _job_json(job)})
    return _job_json(job)


@router.post("/jobs/{job_id}/progress")
def report_progress(job_id: str, body: ProgressBody) -> dict[str, Any]:
    """A worker forwards what its trainer said.

    The reporter is identified by `node_id` and checked against the plan, not
    trusted from the events. A job with several data-parallel groups has several
    stages numbered 0 on different machines, so the stage index in an event
    cannot say who sent it.
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    try:
        applied = _jobs.record_progress(job, body.node_id, body.events)
    except KeyError as exc:
        raise HTTPException(
            status_code=409, detail=f"{body.node_id} holds no stage of job {job_id}"
        ) from exc
    return {
        "job_id": job_id,
        "node_id": body.node_id,
        "received": len(body.events),
        # Not always equal to `received`: a resent batch and an event kind this
        # orchestrator does not know are both counted out here rather than
        # silently absorbed.
        "applied": applied,
        "state": job.state.value,
    }


@router.get("/jobs")
def list_jobs() -> dict[str, Any]:
    jobs = _jobs.all()
    return {"count": len(jobs), "jobs": [_job_json(j) for j in jobs]}


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return _job_json(job)
