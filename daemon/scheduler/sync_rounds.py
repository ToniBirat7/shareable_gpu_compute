"""sync_rounds: JobQueue methods moved out of jobs.py (W25).

Each is a function of the queue, called through a thin method on `JobQueue`
that holds its lock, or directly by another function here that already does.
"""

from __future__ import annotations

import secrets
import time
from pathlib import Path
from typing import Any

from daemon.models import diloco
from daemon.models.adapter import AdapterError
from daemon.node.workers import WorkerRegistry
from daemon.scheduler import peer_sync
from daemon.scheduler.jobs import (  # noqa: E402
    _LATE,
    SYNC_DEADLINE_S,
    Job,
    JobQueue,
    log,
)
from daemon.utils.logging import audit


def _sync_store(
    q: JobQueue, job: Job, node_id: str, blob: bytes, outer_step: int,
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
    if q.store is None:
        raise AdapterError("this orchestrator has no store; nothing can be synced")
    if job.sync_every <= 0:
        raise AdapterError(
            f"job {job.job_id} does not sync: it was planned with one "
            "data-parallel group, which has nothing to average against"
        )
    stage = job.progress.stages.get(node_id)
    if stage is None:
        raise AdapterError(f"{node_id} is not a stage of job {job.job_id}")
    current = sync_step(q, job)
    # A coordinator started on a copy of the pool's state is up to a
    # heartbeat behind the machines (D37): the steps between were closed by
    # the coordinator that is gone, and nobody will upload for them again.
    # So the first upload it is sent, past the step the copy held, says
    # where the job is, and it catches up. Only then: the copy's own rows
    # cannot tell, since a copy made while a step was open holds uploads
    # for that step. Its global weights stay the older ones until the next
    # close, which at the default outer momentum of 0 is the groups' mean
    # and reads none.
    if (outer_step > current and q._copied.get(job.job_id) == current
            and q.store.advance_outer_step(job.job_id, outer_step)):
        audit().info("outer step caught up", job_id=job.job_id, was=current,
                     now=outer_step, by=node_id)
        q._caught_up[job.job_id] = outer_step
        job.sync_arrived.clear()
        current = outer_step
    if outer_step < current:
        late = _late_store(q, job, node_id, outer_step, current, path, size, at)
        if late is not None:
            return late
        # Not an error. A stage that was slow to upload finds the step
        # already closed, and the right answer is to hand it the newer
        # weights rather than to make it redo a step nobody is waiting for.
        return {"accepted": False, "outer_step": current, "reason": "already closed"}

    now = at if at is not None else time.time()
    q.store.put_adapter(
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
            _peer_to_hub(q, job, outer_step, ps, f"{node_id} sent its weights to the hub")
    weighs = size if size >= 0 else len(blob)
    if weighs > 0:
        q._sync_sizes.setdefault(job.job_id, {})[node_id] = weighs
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

def _late_store(
    q: JobQueue, job: Job, node_id: str, outer_step: int, current: int,
    path: str, size: int, at: float | None,
) -> dict[str, Any] | None:
    """Keep a stage's upload for a step that already closed, or say why not.

    None means this is not a late group at all - a stage that was merely
    slow while its group still made the step - and the caller answers as it
    always did.
    """
    assert q.store is not None
    gid = q.group_of(job, node_id)
    if gid is None or not job.group_missed_syncs.get(gid) or not path:
        # Only a group the close counted as missing has something to add.
        # A shard that is not a file predates streaming, and the late merge
        # is streamed only.
        return None
    staleness = current - outer_step
    base = q.store.step_weights(job.job_id, outer_step)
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
    q.store.put_adapter(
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

def _late_inputs(q: JobQueue, job: Job, closing: int) -> dict[int, diloco.Late]:
    """Every late group whose stages have all arrived, as of closing step `closing`."""
    if q.store is None:
        return {}
    steps = {
        str(r["node_id"]): int(r["step"])
        for r in q.store.adapter_meta(job.job_id, kind=_LATE)
    }
    if not steps:
        return {}
    paths = q.store.adapter_paths(job.job_id, kind=_LATE)
    out: dict[int, diloco.Late] = {}
    for gid, nodes in q.groups(job).items():
        if not nodes or not all(n in steps and n in paths for n in nodes):
            continue
        mine = {steps[n] for n in nodes}
        if len(mine) != 1:
            continue
        step = mine.pop()
        base = q.store.step_weights(job.job_id, step)
        if base is None or closing - step > diloco.MAX_STALENESS:
            continue  # `_settle_late` drops it
        out[gid] = diloco.Late(
            staleness=closing - step, base=base,
            shards=[Path(paths[n]) for n in nodes],
        )
    return out

def _settle_late(
    q: JobQueue, job: Job, closing: int, complete: set[int],
    merged: dict[int, tuple[diloco.Late, float]], refused: dict[int, str],
) -> None:
    """After a close: forget the late shards it used, refused, or can never use."""
    assert q.store is not None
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
        for r in q.store.adapter_meta(job.job_id, kind=_LATE)
    }
    paths = q.store.adapter_paths(job.job_id, kind=_LATE)
    done = {n for g in (*merged, *refused) for n in q.groups(job).get(g, [])}
    for node, step in rows.items():
        if node in done or closing + 1 - step > diloco.MAX_STALENESS:
            if node in paths:
                Path(paths[node]).unlink(missing_ok=True)
            q.store.drop_adapter(job.job_id, node, kind=_LATE)

def _keep_for_late(q: JobQueue, job: Job, outer_step: int, complete: dict[int, Any]) -> None:
    """Before a close replaces the global weights: keep them if a group missed it.

    They are what the missing group started from, and its late upload is
    measured against them. Kept only then, because at 1-2B each is gigabytes
    and a step every group made needs none.
    """
    assert q.store is not None
    # Not after a catch-up to this step: the weights are still the copy's,
    # from before it, and a group late for it was merged against weights it
    # never started from. Without a base it is refused and re-seeded, as
    # D33 has it (review, 2026-11-08).
    caught_up = q._caught_up.pop(job.job_id, None) == outer_step
    if set(q.groups(job)) - set(complete) and not caught_up:
        q.store.keep_step_weights(job.job_id, outer_step)
    q.store.prune_step_weights(job.job_id, outer_step + 1 - diloco.MAX_STALENESS)

def sync_step(q: JobQueue, job: Job) -> int:
    """How many outer steps this job has completed."""
    if q.store is None:
        return 0
    got = q.store.sync_meta(job.job_id)
    return int(got["outer_step"]) if got else 0

def forget_open_sync(q: JobQueue, job: Job) -> None:
    """Drop the uploads for the outer step still open, and when they came.

    For a wake onto the same machines: they were sent before the sleep,
    from the steps the resume goes back past, and kept they closed the
    morning's first outer step with them (review, 2026-11-08).
    """
    if q.store is not None:
        for r in q.store.adapter_meta(job.job_id, kind="sync"):
            q.store.drop_adapter(job.job_id, r["node_id"], kind="sync")
    job.sync_arrived.clear()
    _forget_peer_steps(q, job)

def sync_open(q: JobQueue, job: Job) -> bool:
    """Whether a stage of this job is legitimately blocked at the barrier.

    A group that has uploaded for the current outer step and is waiting on
    the others reports nothing while it waits, and the wait is bounded only
    by the trainer's `--sync-timeout`. It is the longest a healthy stage is
    ever deliberately idle, which is exactly what the stall clock is not
    allowed to read as death.
    """
    if job.sync_every <= 0 or q.store is None:
        return False
    step = sync_step(q, job)
    # Somebody has arrived and somebody has not. Nobody arrived means the
    # groups are still training toward the boundary, which the ordinary
    # stall clock is the right judge of.
    #
    # **Counted, never read.** This used to go through `_sync_arrivals`,
    # which loads every shard's bytes - so asking "is anyone waiting?" read
    # three 269 MB files on the live 135M run, and the dispatcher asks it
    # every tick. That is 807 MB allocated and discarded every ten seconds,
    # for a boolean.
    arrived = {n for n, at in _sync_steps(q, job).items() if at == step}
    if not arrived:
        # A peer exchange in flight is a barrier too: its members wait on
        # each other, and have uploaded nothing here to say so.
        ps = job.peer_steps.get(step)
        return ps is not None and bool(ps.manifests) and not ps.hub and not ps.closed
    return bool(sync_waiting_for(q, job, step))

# ── Peer outer sync (docs/design/PEER_SYNC.md) ──
#
# The barrier is the same one: a manifest is an arrival, stamped for D35's
# rates, and the step is committed by `_commit_outer_step_from_files` like
# any other. What differs is who moves the bytes. Every answer here that is
# not "peer" is "hub", and a member told "hub" uploads its file as always.

def peer_manifest(
    q: JobQueue, job: Job, node_id: str, outer_step: int, tensors: dict[str, int],
    registry: WorkerRegistry, now: float | None = None,
) -> dict[str, Any]:
    """A member's tensors for this step, in place of its weights. Says which
    path the member takes."""
    now = time.time() if now is None else now
    ps = job.peer_steps.get(outer_step)
    why = _peer_refusal(q, job, node_id, outer_step, registry)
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

def _peer_refusal(
    q: JobQueue, job: Job, node_id: str, outer_step: int, registry: WorkerRegistry,
) -> str | None:
    """Why this step cannot be a peer exchange, or None when it can."""
    if job.sync_path != "auto":
        return "the job syncs through the hub"
    if q.store is None or job.sync_every <= 0:
        return "the job has no outer sync"
    if node_id not in job.progress.stages:
        return f"{node_id} is not a stage of this job"
    if job.outer_momentum != 0:
        return "outer momentum needs one keeper of its buffer"
    if outer_step != sync_step(q, job):
        return "not the open outer step"
    held = q.store.sync_paths(job.job_id)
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

def peer_plan(
    q: JobQueue, job: Job, node_id: str, outer_step: int, registry: WorkerRegistry,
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
            why = _peer_refusal(q, job, node_id, outer_step, registry)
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
                _peer_to_hub(q, job, outer_step, ps, why)
        elif now - ps.began > SYNC_DEADLINE_S:
            _peer_to_hub(q, job, outer_step, ps, "a group did not arrive in time")
        else:
            return 202, {"path": "peer", "waiting_for": sorted(
                set(job.progress.stages) - set(ps.manifests))}
    if (not ps.hub and not ps.closed and ps.planned_at
            and now - ps.planned_at > peer_sync.PEER_TIMEOUT_S):
        _peer_to_hub(q, job, outer_step, ps, "the exchange did not finish in time")
    if ps.hub:
        return 200, {"path": "hub", "reason": ps.hub}
    view = ps.views.get(node_id)
    if view is None:
        return 200, {"path": "hub", "reason": f"{node_id} is not in this exchange"}
    return 200, view

def peer_fallback(q: JobQueue, job: Job, node_id: str, outer_step: int, why: str) -> dict[str, Any]:
    """A member's exchange failed: the step goes to the hub for everyone."""
    ps = job.peer_steps.get(outer_step)
    if ps is not None and ps.closed:
        return {"path": "done"}
    if ps is not None:
        _peer_to_hub(q, job, outer_step, ps, f"{node_id}: {why}")
    return {"path": "hub"}

def _peer_to_hub(q: JobQueue, job: Job, outer_step: int, ps: peer_sync.PeerStep, why: str) -> None:
    if ps.hub or ps.closed:
        return
    ps.hub = why
    # Nobody stitches a step that fell back, and only a close removed them.
    _drop_shares(q, ps)
    log.warning("a peer outer sync fell back to the hub", job_id=job.job_id,
                outer_step=outer_step, reason=why)

def _drop_shares(q: JobQueue, ps: peer_sync.PeerStep) -> None:
    for share in ps.shares.values():
        share.unlink(missing_ok=True)
    ps.shares.clear()

def _forget_peer_steps(q: JobQueue, job: Job) -> None:
    """Every exchange still open, and its shares: one from before a sleep or
    a recovery kept `sync_open` true from the first second and, its `began`
    hours old, fell back at once and closed the morning's step over
    whichever group got there first (review, 2026-11-08). A closed one is
    its closer's to clean up."""
    for ps in job.peer_steps.values():
        if not ps.closed:
            _drop_shares(q, ps)
    job.peer_steps.clear()

def peer_share_taken(q: JobQueue, job: Job, node_id: str, outer_step: int) -> bool | None:
    """Whether the step closed, when this owner's share is already in; None
    when it is not."""
    ps = job.peer_steps.get(outer_step)
    if ps is None or node_id not in ps.shares:
        return None
    return ps.closed

def peer_share(
    q: JobQueue, job: Job, node_id: str, outer_step: int, path: Path,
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

def peer_failed_to_close(q: JobQueue, job: Job, outer_step: int, why: str) -> None:
    """Stitching or committing failed after every share arrived."""
    ps = job.peer_steps.get(outer_step)
    if ps is not None:
        ps.closed = False
        _peer_to_hub(q, job, outer_step, ps, why)

def peer_served(q: JobQueue, job: Job, outer_step: int) -> dict[str, Any] | None:
    """None while the step is open; `{"path": "hub"}` once it fell back;
    else the step the members now hold."""
    # The hub first: a step that fell back and then closed there averaged
    # whoever uploaded, which is not what a member assembled from its peers.
    ps = job.peer_steps.get(outer_step)
    if ps is None or ps.hub:
        return {"path": "hub", "reason": ps.hub if ps is not None else "no peer exchange"}
    step = sync_step(q, job)
    if step > outer_step:
        return {"path": "peer", "outer_step": step}
    return None

def owed_to_open_step(q: JobQueue, job: Job) -> set[str]:
    """The machines the open outer step is waiting for, while it waits.

    Empty unless somebody has arrived and somebody has not: before the
    first arrival nothing is owed yet, and after the last one the step is
    closing.
    """
    if not sync_open(q, job):
        return set()
    step = sync_step(q, job)
    return {n for nodes in sync_waiting_for(q, job, step).values() for n in nodes}

def sync_waiting_for(q: JobQueue, job: Job, outer_step: int) -> dict[int, list[str]]:
    """Which stages of which groups have not uploaded for `outer_step` yet.

    By group, because that is the unit the barrier is over: a group with one
    stage outstanding contributes nothing, since averaging a group that is
    missing a layer scales that layer toward the others by (G-1)/G.
    """
    if q.store is None:
        return {}
    # The rows, never the uploads: this is asked on every poll and every
    # tick, under the lock, and the bytes are a model per stage (D1).
    have = {n for n, step in _sync_steps(q, job).items() if step == outer_step}
    out: dict[int, list[str]] = {}
    for group_id, nodes in q.groups(job).items():
        late = [n for n in nodes if n not in have]
        if late:
            out[group_id] = late
    return out

def sync_state(q: JobQueue, job: Job) -> dict[str, Any] | None:
    """The stored global weights, read into memory. Only the fallback wants
    this - the streamed path takes paths."""
    return q.store.get_sync(job.job_id) if q.store else None

def sync_arrivals(q: JobQueue, job: Job, outer_step: int) -> dict[str, bytes]:
    """Uploads standing at exactly `outer_step`, as bytes.

    **Reads a model per stage.** Call it only where the bytes are actually
    used, which since the outer step began streaming is the fallback alone.
    """
    return _sync_arrivals(q, job, outer_step)

def _sync_arrivals(q: JobQueue, job: Job, outer_step: int) -> dict[str, bytes]:
    """Uploads standing at exactly `outer_step`."""
    if q.store is None:
        return {}
    blobs = q.store.adapter_shards(job.job_id, kind="sync")
    steps = _sync_steps(q, job)
    return {n: b for n, b in blobs.items() if steps.get(n) == outer_step}

def _sync_steps(q: JobQueue, job: Job) -> dict[str, int]:
    """Which outer step each stage's standing upload is for.

    Only an upload that is here: a coordinator that took the pool over
    started from a copy whose rows can name a file it did not bring
    (D37), and that stage has to be waited for, so it sends it again.
    """
    if q.store is None:
        return {}
    paths = q.store.adapter_paths(job.job_id, kind="sync")
    return {
        str(r["node_id"]): int(r["step"])
        for r in q.store.adapter_meta(job.job_id, kind="sync")
        if r["node_id"] not in paths or Path(paths[r["node_id"]]).is_file()
    }

def sync_arrival_paths(q: JobQueue, job: Job, outer_step: int) -> dict[str, Path]:
    """Where each stage's upload for `outer_step` is, for the ones on disk.

    The streamed outer step needs files rather than bytes. A stage whose
    shard predates the move to disk is absent here, and the caller falls
    back to the in-memory step for that job rather than failing - an old
    job's sync is still that job's sync.
    """
    if q.store is None:
        return {}
    steps = _sync_steps(q, job)
    return {
        n: Path(p)
        for n, p in q.store.adapter_paths(job.job_id, kind="sync").items()
        if steps.get(n) == outer_step
    }

def _sync_inputs(
    q: JobQueue, job: Job, outer_step: int, now: float
) -> tuple[dict[str, Any] | None, dict[int, list[str]], dict[int, list[str]], Any]:
    """Everything the DiLoCo update needs, gathered under the lock.

    Returns `(answer, complete, late, prior)`. A non-None `answer` means
    there is nothing to average and it is the reply. Otherwise the caller
    does the arithmetic **with the lock released** - see `accept_sync` for
    why that is not a style preference.
    """
    assert q.store is not None
    # Which stages have arrived, by name. The bytes are read only if the
    # in-memory fallback actually needs them: `complete` is used for group
    # ids and stage counts, and the streamed path takes its inputs from
    # paths - so loading three models to decide whether a step can close
    # was pure waste, repeated on every upload.
    here = {n for n, at in _sync_steps(q, job).items() if at == outer_step}
    by_group = q.groups(job)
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
    if waiting and not _sync_deadline_passed(q, job, outer_step, now):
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

def _commit_outer_step(
    q: JobQueue, job: Job, outer_step: int, now: float, *,
    weights: bytes, momentum: bytes, drift: float,
    complete: dict[int, list[Any]], late: dict[int, list[str]],
) -> dict[str, Any]:
    """Store the averaged weights and say what closed. Cheap, and locked."""
    assert q.store is not None
    settled = _already_closed(q, job, outer_step, complete, drift)
    if settled is not None:
        return settled
    _keep_for_late(q, job, outer_step, complete)
    q.store.put_sync(
        job.job_id, outer_step=outer_step + 1, weights=weights,
        momentum=momentum, drift=drift, groups=sorted(complete), at=now,
    )
    _settle_late(q, job, outer_step, set(complete), {}, {})
    return _outer_step_closed(q, job, outer_step, drift, complete, late, now=now)

def _commit_outer_step_from_files(
    q: JobQueue, job: Job, outer_step: int, now: float, *,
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
    assert q.store is not None
    settled = _already_closed(q, job, outer_step, complete, drift)
    if settled is not None:
        return settled
    _keep_for_late(q, job, outer_step, complete)
    q.store.put_sync_paths(
        job.job_id, outer_step=outer_step + 1, weights=weights,
        momentum=momentum, drift=drift, groups=sorted(complete), at=now,
    )
    # Before `_outer_step_closed`, whose drop check reads the missed count
    # that a merged late group has just had reset.
    _settle_late(q, job, outer_step, set(complete), merged or {}, refused or {})
    closed = _outer_step_closed(q, job, outer_step, drift, complete, late, now=now)
    if merged or refused:
        closed["late_merged"] = sorted(merged or {})
        closed["late_refused"] = dict(sorted((refused or {}).items()))
    return closed

def claim_close(q: JobQueue, job: Job, outer_step: int) -> bool:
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
    if key in q._closing:
        return False
    q._closing.add(key)
    return True

def release_close(q: JobQueue, job: Job, outer_step: int) -> None:
    q._closing.discard((job.job_id, outer_step))

def _already_closed(
    q: JobQueue, job: Job, outer_step: int, complete: dict[int, list[Any]], drift: float,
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
    if sync_step(q, job) == outer_step:
        return None
    by_group = q.groups(job)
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

def _outer_step_closed(
    q: JobQueue, job: Job, outer_step: int, drift: float,
    complete: dict[int, list[Any]], late: dict[int, list[str]],
    now: float | None = None,
) -> dict[str, Any]:
    """What to report once the step is stored, however it got there."""
    by_group = q.groups(job)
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
        q.release_lease(job, gid)

    # D35. Before the leases, which are sized by it.
    q._retune_rates(job, sorted(complete), time.time() if now is None else now)

    # Renew leases for groups that completed this interval (D25).
    # Any positions returned to free above are re-issued to completed groups first before cursor moves.
    q.renew_leases_for_completed_groups(job, sorted(complete), at=now)

    # A group whose machine's share of the sync outlasts the interval,
    # before admission, which then leaves that machine out. Before the
    # misses: a slow machine misses because it is slow, and its last miss
    # and its timing come together; dropped for the misses, the job said
    # so where it could name the link (netns_chaos 12, 2026-11-08).
    leaving = frozenset(gid for gid in dropped
                        if job.group_missed_syncs.get(gid, 0) >= job.max_missed_syncs)
    q._drop_slow_groups(job, leaving)
    # Then groups that have missed N consecutive outer steps (Sprint D).
    for gid in sorted(leaving):
        q.drop_group(job, gid)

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
    ok, why = q.try_admit_group(job, now=now)
    if ok:
        admitted.append(why)
    elif q._no_admission.get(job.job_id) != why:
        # Said once, and again only when the answer changes. An admission
        # that silently never happens is indistinguishable from one that was
        # never wired, which is the shape of half the defects in this
        # project's history - and it was found exactly that way: three
        # machines idle, two boundaries closed, `G` stuck at 2, and nothing
        # anywhere saying why.
        q._no_admission[job.job_id] = why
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

def _sync_deadline_passed(q: JobQueue, job: Job, outer_step: int, now: float) -> bool:
    """Has the slowest group had long enough?

    A barrier with no deadline is a job that one wedged machine stops
    forever, and D13 already refuses to treat quiet as dead. Measured from
    the *first* arrival for this step rather than from the step beginning,
    because the orchestrator does not know when a group started its inner
    steps - only when one of them finished.
    """
    assert q.store is not None
    arrivals = [
        r["at"] for r in q.store.adapter_meta(job.job_id, kind="sync")
        if r["step"] == outer_step
    ]
    return bool(arrivals) and (now - min(arrivals)) > SYNC_DEADLINE_S

def sync_fetch(q: JobQueue, job: Job, node_id: str, outer_step: int) -> bytes | None:
    """The global weights for this stage's layers, or None if the step is
    still open.

    Sliced to the layers this stage holds. Handing every stage the whole
    adapter would multiply the return traffic by P for no gain, and that is
    the direction that scales with G x P.
    """
    if q.store is None:
        raise AdapterError("this orchestrator has no store; nothing can be synced")
    # The readiness check first, and from the metadata: a stage polling a
    # step that is still open must not read a model to be told "not yet".
    meta = q.store.sync_meta(job.job_id)
    if meta is None or int(meta["outer_step"]) <= outer_step:
        return None
    held = _held_by(job, node_id)
    if held is None:
        raise AdapterError(f"{node_id} is not a stage of job {job.job_id}")
    state = q.store.get_sync(job.job_id)
    if state is None:
        return None
    start, end, embedding, head = held
    return diloco.for_layers(
        state["weights"], start, end, embedding=embedding, head=head
    )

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

def sync_status(q: JobQueue, job: Job) -> dict[str, Any]:
    """What the dashboard and `/jobs/{id}` show about outer sync."""
    if job.sync_every <= 0 or q.store is None:
        return {"enabled": False}
    # `sync_meta`, not `get_sync`. This answers `GET /jobs/{id}`, so a
    # dashboard poll used to read the global weights *and* the float32
    # momentum off disk - 1.45 GB at 360M - to report three numbers, on the
    # 7 GB orchestrator, while a job was training. Same mistake
    # `adapter_shards` made: ask for facts about the state, not the state.
    state = q.store.sync_meta(job.job_id)
    step = int(state["outer_step"]) if state else 0
    return {
        "enabled": True,
        "every": job.sync_every,
        "outer_step": step,
        "rates": {str(g): r for g, r in sorted(job.group_rates.items())},
        "groups": state["groups"] if state else [],
        "drift": state["drift"] if state else None,
        "waiting_for": sync_waiting_for(q, job, step),
    }
