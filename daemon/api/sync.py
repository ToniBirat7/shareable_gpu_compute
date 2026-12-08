"""Outer sync (#31): a stage puts its weights in for outer step n and asks for
the result, through the coordinator or between peers (docs/design/PEER_SYNC.md),
and a group that lost its place asks for the resume point.

Split out of `daemon/api/orchestrator.py` (W25); the coordinator's own state
(the registry, the job queue) is read through that module at call time.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import AfterValidator, BaseModel, Field
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from daemon.api import auth, transfer
from daemon.api import orchestrator as orch
from daemon.models.adapter import MAX_ADAPTER_BYTES, AdapterError
from daemon.models.diloco import SyncError, stage_part_to
from daemon.models.merger import MergeError
from daemon.scheduler.jobs import Job
from daemon.scheduler.outer import (
    accept_sync,
    close_peer_step,
    close_stalled_sync,
    settle_freezes,
    sync_fetch_to,
)
from daemon.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter()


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
    job = await run_in_threadpool(orch._jobs.get, job_id)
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
    dest = transfer._shard_dir(job_id) / f"sync-{node_id}.safetensors"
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
    # The body arrives as the machine sends it, so reading it is its uplink.
    # Only what this request carried: a resumed upload's size is the file's.
    await run_in_threadpool(
        orch._registry.record_upload, node_id, size - transfer._resumed_from(request), time.monotonic() - began,
    )
    # Before the close: it may drop this machine's group for being slow, and
    # the reply still says why (`uplink-slow`).
    stage = await run_in_threadpool(orch._jobs.stage_held, job, node_id)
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
            orch._jobs, job, node_id, b"", outer_step, path=str(dest), size=size,
        )
    except AdapterError as exc:
        if node_id not in job.progress.stages:
            # Let go while it was sending: nothing will read the file.
            with contextlib.suppress(OSError):
                dest.unlink()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    uplink = await run_in_threadpool(orch._jobs.sync_reading, job, stage)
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
    job = orch._jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    # Sliced on disk when the global weights are a file. `for_layers` parses
    # them to slice them, so serving one stage its share read the whole model -
    # 269 MB per fetch at 135M, with three stages fetching at once.
    # Before asking for the result: the stages still waiting are the only thing
    # that can close a step whose stragglers are gone. Nothing else looks at the
    # barrier's deadline once the last upload has landed, and an open step is
    # what forbids condemning the machine that owes it - see `close_stalled_sync`.
    close_stalled_sync(orch._jobs, job, outer_step)
    # One file a request, as `_stream_adapter`'s: each response removes its own
    # when it ends, and a fetch of the same slice resuming by range while the
    # cut one was still being sent lost its file to it (D17).
    slice_path = (transfer._shard_dir(job_id)
                  / f"slice-{node_id}-{outer_step}-{uuid.uuid4().hex[:8]}.safetensors")
    try:
        streamed, served = sync_fetch_to(orch._jobs, job, node_id, outer_step, slice_path)
    except (SyncError, MergeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except AdapterError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    # The step the weights are *from*: later than asked for when the group fell
    # behind, and its trainer labels its next upload by it (D33).
    headers = {"x-dscp-job": job_id, "x-dscp-outer-step": str(served)}
    gid = orch._jobs.group_of(job, node_id)
    if gid is not None:
        if gid in job.reseeded_groups:
            headers["x-dscp-reseed"] = "1"
        # D35. Set at the close these weights came from, for the interval they start.
        headers["x-dscp-rate"] = str(orch._jobs.rate_of(job, gid))
        lease = orch._jobs.lease_for(job, gid, node_id)
        if lease is not None:
            headers["x-dscp-span-start"] = str(lease.read_from)
            headers["x-dscp-span-end"] = str(lease.end)
            headers["x-dscp-span-epoch"] = str(lease.epoch)

    if streamed is not None and streamed >= 0:
        # Of the whole slice, whatever range is asked for: a stage that was cut
        # continues by range and checks the file it ends up with.
        headers["x-dscp-sha256"] = transfer._sha256_of(slice_path)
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
        blob = orch._jobs.sync_fetch(job, node_id, outer_step)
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
    waiting = orch._jobs.sync_waiting_for(job, outer_step)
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
    reason: Annotated[str, Field(max_length=500), AfterValidator(orch._said)] = ""


def _sync_job(job_id: str, outer_step: int, node_id: str) -> Job:
    """The job of a peer-exchange route, asked by one of its members.

    A machine in no job ended any job's exchange, and `share` read its body
    before anything asked whose it was (input review, 2026-11-09).
    """
    job = orch._jobs.get(job_id)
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
    return orch._jobs.peer_manifest(job, node_id, outer_step, body.tensors, orch._registry)


@router.get("/jobs/{job_id}/sync/{outer_step}/plan")
def peer_plan(job_id: str, outer_step: int, request: Request, node_id: str) -> Response:
    """202 while members are arriving; then this member's peers and owners, or `hub`."""
    auth.verify_worker(request, node_id)
    job = _sync_job(job_id, outer_step, node_id)
    status, view = orch._jobs.peer_plan(job, node_id, outer_step, orch._registry)
    return Response(content=json.dumps(view), status_code=status,
                    media_type="application/json")


@router.post("/jobs/{job_id}/sync/{outer_step}/fallback")
def peer_fallback(
    job_id: str, outer_step: int, body: FallbackBody, request: Request, node_id: str,
) -> dict[str, Any]:
    """A member's exchange failed; the step goes to the hub for every member."""
    auth.verify_worker(request, node_id)
    job = _sync_job(job_id, outer_step, node_id)
    return orch._jobs.peer_fallback(job, node_id, outer_step, body.reason or "exchange failed")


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
    dest = transfer._shard_dir(job_id) / f"share-{node_id}-{outer_step}.safetensors"
    if (held := transfer._held(request, dest)) is not None:
        return {"held": held}
    # A share sent again (a cut, a reply that outlived the client's timeout)
    # is the one already taken. Written over and then removed as refused, it
    # was the file the closer was stitching, and the step went to the hub
    # (review, 2026-11-08).
    taken = orch._jobs.peer_share_taken(job, node_id, outer_step)
    if taken is not None:
        return {"accepted": True, "outer_step": outer_step, "closed": taken, "path": "peer"}
    try:
        size = await transfer._stream_to_file(request, dest, MAX_ADAPTER_BYTES)
    except transfer._TooLarge as exc:
        raise HTTPException(
            status_code=413,
            detail=f"over the {MAX_ADAPTER_BYTES} byte limit; stopped reading at {exc.read}",
        ) from exc
    if not size:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="empty body")
    try:
        return await asyncio.to_thread(close_peer_step, orch._jobs, job, node_id, outer_step, dest)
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
    served = orch._jobs.peer_served(job, outer_step)
    if served is None:
        return Response(content=json.dumps({"path": "peer", "ready": False}),
                        status_code=202, media_type="application/json")
    if served["path"] == "peer":
        gid = orch._jobs.group_of(job, node_id)
        if gid is not None:
            served["reseed"] = gid in job.reseeded_groups
            served["rate"] = orch._jobs.rate_of(job, gid)
            lease = orch._jobs.lease_for(job, gid, node_id)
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
    job = orch._jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    # The submitter's weights (D2), so not any enrolled worker's: a stage of
    # the job, whichever machine the solver just chose, and a Tier 1 verifier
    # recomputing a claim (D16). A private job's go to lab machines only (D12).
    if orch._private(job):
        orch._lab_only(caller, orch.PRIVATE_TIER_1)
    elif orch._jobs.held_by(job, caller) is None:
        orch._lab_only(caller, (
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
    settle_freezes(orch._jobs, job_id)
    # The asker's own moments where the weights are the sync's: they carry
    # none, and a stage keeps its own across a sync. `node_id` is the token's.
    on_disk = (orch._jobs.own_moments_path(job, node_id, step) if kind == "optimizer" else None) \
        or orch._jobs.resume_checkpoint_path(job, kind, step)
    # Not the step it resumes at: its own shard from the step before is.
    if step is not None and node_id and (on_disk is None or on_disk[1] != step):
        on_disk = orch._jobs.own_checkpoint_path(job, node_id, kind, step) or on_disk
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
        held = orch._jobs.held_by(job, node_id) if node_id else None
        if held is not None:
            part = transfer._shard_dir(job_id) / f"resume-{node_id}-{kind}-{uuid.uuid4().hex[:8]}.safetensors"
            try:
                cut = stage_part_to(on_disk[0], part, held[0], held[1])
            except (OSError, MergeError, SyncError) as exc:
                # The store rotated it while it was read: the whole file, as before.
                log.warning("resume part not cut", job_id=job_id, node_id=node_id, error=str(exc))
                cut = None
            if cut is not None:
                headers["x-dscp-sha256"] = transfer._sha256_of(part)
                return FileResponse(
                    part, media_type="application/octet-stream", headers=headers,
                    background=BackgroundTask(lambda: part.unlink(missing_ok=True)),
                )
            part.unlink(missing_ok=True)
        headers["x-dscp-sha256"] = transfer._file_digest(on_disk[0])
        return FileResponse(on_disk[0], media_type="application/octet-stream", headers=headers)
    try:
        blob, at = orch._jobs.resume_checkpoint(job, kind, step)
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
