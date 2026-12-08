"""Outer sync and frozen checkpoints, the work done with the queue's lock released
(split out of `jobs.py`, W25).

Each function takes the `JobQueue` and asks it, under its lock, what to read and
what to record; the merging, averaging and cutting of whole models in between
runs without the lock, which every heartbeat needs (`settle_freezes`, #31, D33).
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from daemon.models import diloco
from daemon.models.adapter import AdapterError
from daemon.models.merger import MergeError, merge_to
from daemon.scheduler.jobs import SLICE_TRIES, Job, JobQueue
from daemon.utils.logging import audit, get_logger

log = get_logger(__name__)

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
