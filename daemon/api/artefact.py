"""The artefact: what a fine-tuning job exists to produce.

Per D2's Petals split, workers hold frozen base layers and never update them;
each stage trains adapters for its own layers and uploads that shard, and the
finished file is the shards put back in layer order. Here: a stage's upload,
the merged download, the eval and served-adapter fetches, and download tickets.

Split out of `daemon/api/orchestrator.py` (W25); the coordinator's own state is
read through that module at call time.
"""

from __future__ import annotations

import contextlib
import hashlib
import time
import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from daemon.api import auth, transfer
from daemon.api import orchestrator as orch
from daemon.models.adapter import MAX_ADAPTER_BYTES, AdapterError
from daemon.models.merger import MergeError
from daemon.scheduler.jobs import Job, JobState, _NotOnDisk
from daemon.scheduler.outer import merge_artefact_to
from daemon.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter()


def _cancelled(job: Job) -> bool:
    """Asked before an upload's body and again after: a call, so the second is
    a fresh look at a state the cancel route may have changed meanwhile."""
    return job.state is JobState.CANCELLED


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
    job = await run_in_threadpool(orch._jobs.get, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    # Asked before the body is read as well as after: a group excused while its
    # checkpoint was on the way sent 36 MB over the relay to be refused
    # (2026-11-03). After, too, because the group can be excused mid-stream.
    if node_id not in job.progress.stages:
        raise HTTPException(status_code=409, detail=f"{node_id} holds no stage of job {job_id}")
    # A cancelled job keeps nothing (D119): a checkpoint its stage sends on the
    # way out was hundreds of megabytes over the link, kept for the sweep.
    if _cancelled(job):
        raise HTTPException(status_code=409, detail=f"job {job_id} was cancelled")
    # Streamed straight to disk. A full-weight shard is hundreds of megabytes and
    # three groups upload at once, so buffering it here was the orchestrator's
    # memory ceiling on a machine with 7 GB of RAM.
    # Named by step, so the previous checkpoint survives the next one: the
    # store keeps it as `<kind>-prev` for a rollback, and deletes the one
    # before it (`Store._rotate`).
    # `@` is in no node name: with `-`, `a` at step -1 and `a-` at step 1 were
    # one file.
    dest = transfer._shard_dir(job_id) / f"{kind}-{node_id}@{step}.safetensors"
    if (held := transfer._held(request, dest)) is not None:
        return {"held": held}
    began = time.monotonic()
    try:
        size = await transfer._stream_to_file(request, dest, MAX_ADAPTER_BYTES)
    except transfer._TooLarge as exc:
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
        orch._registry.record_upload, node_id, size - transfer._resumed_from(request), time.monotonic() - began,
    )
    if _cancelled(job):
        # Cancelled while it streamed.
        with contextlib.suppress(OSError):
            dest.unlink()
        raise HTTPException(status_code=409, detail=f"job {job_id} was cancelled")
    was_complete = (await run_in_threadpool(orch._jobs.adapter_status, job))["complete"]
    try:
        await run_in_threadpool(
            orch._jobs.record_adapter,
            job, node_id, rank=rank, alpha=alpha, targets=targets, step=step,
            kind=kind, path=str(dest), size=size,
        )
    except KeyError as exc:
        # Refused after it landed, so nothing will ever point at the file: on
        # the pilot each such checkpoint stayed, 36 MB a time, and the job's
        # shard directory grew with every group excused mid-upload.
        if orch._store is not None:
            await run_in_threadpool(orch._store.discard_unrecorded, str(dest))
        raise HTTPException(
            status_code=409,
            detail=f"job {job_id} was cancelled" if _cancelled(job)
            else f"{node_id} holds no stage of job {job_id}",
        ) from exc
    except AdapterError as exc:
        # Its tensors say another rank or other modules than the upload did.
        if orch._store is not None:
            await run_in_threadpool(orch._store.discard_unrecorded, str(dest))
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        # No store. Refusing beats accepting an upload that vanishes and leaving
        # someone waiting for a download that will never work.
        with contextlib.suppress(OSError):
            dest.unlink()
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    status = await run_in_threadpool(orch._jobs.adapter_status, job)
    if status["complete"] and not was_complete:
        # The adapter is ready to download: what *Try it* waits for (U4).
        orch._publish_state(job)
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
    out = transfer._shard_dir(job.job_id) / f"merged-{uuid.uuid4().hex[:8]}.safetensors"
    try:
        warnings = merge_artefact_to(orch._jobs, job, out)
    except MergeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except _NotOnDisk:
        # Every shard of this job predates the move to files, so there is
        # nothing to stream from. The in-memory merge is what it was built with.
        try:
            blob, warnings = orch._jobs.merged_adapter(job)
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
    headers["x-dscp-sha256"] = transfer._sha256_of(out)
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
    job = orch._jobs.get(job_id)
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
    job = orch._jobs.get(job_id)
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


def attachable(base: str, adapter_id: str | None = None) -> list[tuple[Job, float]]:
    """Finished adapters over `base` that a served model can attach, with their alpha.

    A LoRA job that is done, trained over a model of this name, whose shards
    are all here. With `adapter_id`, that one or nothing.
    """
    out: list[tuple[Job, float]] = []
    for j in orch._jobs.all():
        if j.mode != "lora" or j.state is not JobState.DONE or j.model_name != base:
            continue
        if adapter_id is not None and j.job_id != adapter_id:
            continue
        try:
            alpha = float(orch._jobs.adapter_config(j)["lora_alpha"])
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
    job = orch._jobs.get(job_id)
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
    if orch._private(adapter):
        orch._lab_only(node_id, orch.PRIVATE_TIER_1)
    out = transfer._shard_dir(adapter.job_id) / f"merged-{uuid.uuid4().hex[:8]}.safetensors"
    try:
        merge_artefact_to(orch._jobs, adapter, out)
    except (MergeError, AdapterError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except _NotOnDisk:
        try:
            blob, _ = orch._jobs.merged_adapter(adapter)
        except AdapterError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return Response(content=blob, media_type="application/octet-stream",
                        headers={"x-dscp-sha256": hashlib.sha256(blob).hexdigest()})
    return FileResponse(
        out, media_type="application/octet-stream",
        headers={"x-dscp-sha256": transfer._sha256_of(out)},
        background=BackgroundTask(out.unlink, missing_ok=True),
    )
