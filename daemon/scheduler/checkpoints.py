"""checkpoints: JobQueue methods moved out of jobs.py (W25).

Each is a function of the queue, called through a thin method on `JobQueue`
that holds its lock, or directly by another function here that already does.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Collection
from pathlib import Path
from typing import Any

from daemon.models import manifest
from daemon.models.adapter import AdapterError, merge
from daemon.models.merger import MergeError, merge_to, plan
from daemon.scheduler.jobs import (
    Job,
    JobQueue,
    JobState,
    _NotOnDisk,
    _within,
    log,
)
from daemon.utils.logging import audit


def checkpoint_step(q: JobQueue, job: Job, before: int | None = None) -> int:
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
    if q.store is None:
        return -1
    # Each stage's current checkpoint and the one before it, newest first.
    # The previous one is what makes `before` answerable at all: the newest
    # is routinely after the spike a rollback is rewinding past.
    have: dict[str, set[int]] = {}
    for n, rows in q.store.adapter_history(job.job_id).items():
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
    for nodes in groups(q, job).values():
        if nodes and all(have.get(n) for n in nodes):
            common = set.intersection(*(have[n] for n in nodes))
            if common:
                best = max(best, max(common) + 1)

    # The point already frozen is one too. After a recovery or a wake
    # cleared the shards, nothing else answered until the new stages
    # checkpointed: the next error failed the job and the next departure
    # was refused a recovery, with the resume file standing (review,
    # 2026-11-08).
    frozen = q.store.resume_step(job.job_id)
    if frozen is not None and (before is None or frozen <= before):
        held = q.store.resume_path(job.job_id)
        if held is None or held[0].exists():
            best = max(best, frozen)

    # A completed outer sync is a checkpoint too, and a better one (#31,
    # #32). The global weights are the state every group agreed on at that
    # boundary, so a job that has synced is recoverable even if no stage has
    # uploaded an adapter checkpoint of its own - which is the common case
    # early on, since `checkpoint_every` is 20 steps and so is the sync
    # interval, and the sync writes first.
    if job.sync_every > 0:
        state = q.store.sync_meta(job.job_id)
        if state is not None and int(state["outer_step"]) > 0:
            at = int(state["outer_step"]) * job.sync_every
            if before is None or at <= before:
                best = max(best, at)
    return best

def _write_manifest(
    q: JobQueue, job: Job, step: int, when: float, entries: Any, *,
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
    if q.store is None:
        return
    out = q.store.scratch(job.job_id, "resume.manifest.json")
    if out is None:
        return
    by_group = groups(q, job)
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

def freeze_checkpoint(q: JobQueue, job: Job, at: float | None = None) -> int:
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
    step = checkpoint_step(q, job)
    if step < 0 or q.store is None:
        return -1
    if q.store.resume_step(job.job_id) == step:
        return step     # frozen already, and nothing newer to freeze
    when = at if at is not None else time.time()
    streamed = _freeze_streaming(q, job, step, when)
    if streamed is not None:
        return streamed
    shards = q.store.adapter_shards(job.job_id)
    try:
        # One group's, for the same reason the artefact is: the groups
        # diverge, and a resume file merged from all of them is refused.
        by_group = groups(q, job)
        chosen = 0
        if len(by_group) > 1:
            chosen, _ = assemble_from(q, job, shards)
            shards = {n: b for n, b in shards.items() if n in set(by_group[chosen])}
        blob, _ = merge(shards, job.profile.num_layers)
    except AdapterError:
        # Incomplete or overlapping. Not a checkpoint, and pretending it is
        # would resume some layers from a point they never reached.
        return -1
    q.store.put_resume(job.job_id, blob, step, when)

    # Adam's moments, best effort. A job whose stages have not all uploaded
    # them - one crashed between the two writes, or the run predates them -
    # still freezes a usable adapter checkpoint and resumes from zero
    # moments, which is what every resume did before this. Refusing the
    # whole freeze over the optional half would turn a recoverable job into
    # a failed one to protect a head start.
    moments = q.store.adapter_shards(job.job_id, "optimizer")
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
            q.store.put_resume(job.job_id, merged, step, when, kind="optimizer")
    # No manifest on this path, deliberately. `adapter.merge` returns bytes
    # and warnings; the table a manifest is built from is what
    # `merger.merge_to` works out on its way past, and re-deriving it here
    # would be a second opinion about a file this path does not even write
    # to disk. This is the fallback for a job whose shards are still
    # database blobs - a real pool takes the streamed route.
    return step

def freeze_for_rollback(q: JobQueue, job: Job, group_id: int, step: int,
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
    if q.store is None:
        return False
    nodes = groups(q, job).get(group_id) or []
    history = q.store.adapter_history(job.job_id)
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
        moments = q.store.adapter_history(job.job_id, "optimizer")
        same = {
            n: next((r for r in moments.get(n, [])
                     if int(r["step"]) == int(picked[n]["step"])), None)
            for n in picked
        }
        if _pend_rows(q, job, picked, same, step, when):
            return True
        if _freeze_rows(q, job, picked, "adapter", step, when):
            if all(same.values()):
                _freeze_rows(q, 
                    job, {n: r for n, r in same.items() if r is not None},
                    "optimizer", step, when,
                )
            return True
    if job.sync_every > 0:
        meta = q.store.sync_meta(job.job_id)
        if meta is not None and int(meta["outer_step"]) * job.sync_every == step:
            return True
    return False

def _pend_rows(q: JobQueue, job: Job, picked: dict[str, dict[str, Any]],
               same: dict[str, dict[str, Any] | None], step: int,
               when: float) -> bool:
    """`_pend` for a rollback's rows, when they are all files that make a model."""
    assert q.store is not None
    if q.store.freezing(job.job_id) is None or not all(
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
    _pend(q, job, step, when, kinds, chosen=None)
    return True

def _freeze_rows(q: JobQueue, job: Job, rows: dict[str, dict[str, Any]], kind: str,
                 step: int, when: float) -> bool:
    """Merge the chosen shard rows into the job's resume file of `kind`."""
    assert q.store is not None
    name = "resume.safetensors" if kind == "adapter" else "resume.optim.safetensors"
    try:
        if all(r["path"] for r in rows.values()):
            out = q.store.scratch(job.job_id, name)
            if out is not None:
                merge_to({n: Path(r["path"]) for n, r in rows.items()}, out,
                         job.profile.num_layers)
                q.store.put_resume(job.job_id, b"", step, when, kind=kind,
                                      path=str(out))
                return True
        blobs = {n: q.store.read_shard(r) for n, r in rows.items()}
        blob, _ = merge(blobs, job.profile.num_layers)
    except (AdapterError, MergeError, OSError) as exc:
        log.warning("cannot freeze the rollback checkpoint", job_id=job.job_id,
                    kind=kind, step=step, why=str(exc))
        return False
    q.store.put_resume(job.job_id, blob, step, when, kind=kind)
    return True

def _freeze_streaming(q: JobQueue, job: Job, step: int, when: float) -> int | None:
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
    assert q.store is not None
    out = q.store.scratch(job.job_id, "resume.safetensors")
    if out is None:
        return None
    # One group, and every one of its stages at the *same* step: the file
    # is labelled with that step, and a stage resuming from it takes its
    # layers from it. Each stage's newest shard used to be taken instead,
    # so with stage 0's step-79 checkpoint landed and stage 1's still in
    # flight, a file labelled 59 held stage 0 at 79: a model that never
    # existed (T5). History holds each stage's current and previous rows,
    # which is what a common step is found among.
    history = q.store.adapter_history(job.job_id)
    by_group = groups(q, job) or {0: sorted(job.progress.stages)}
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
        if _sync_is(q, job, step):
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
    optim = q.store.adapter_history(job.job_id, "optimizer")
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
    _pend(q, job, best + 1, when, kinds, chosen=chosen)
    # A sync boundary newer than the shards is still the resume point:
    # `/resume` serves the global weights there, and this file stands
    # behind them under its own step.
    return step if best + 1 < step and _sync_is(q, job, step) else best + 1

def _sync_is(q: JobQueue, job: Job, step: int) -> bool:
    """Whether `step` is the boundary of the job's last stored outer sync."""
    if q.store is None or job.sync_every <= 0:
        return False
    meta = q.store.sync_meta(job.job_id)
    return meta is not None and int(meta["outer_step"]) * job.sync_every == step

def _pend(q: JobQueue, job: Job, step: int, when: float,
          kinds: dict[str, dict[str, Path]], *, chosen: int | None) -> None:
    """Hold the shards a freeze chose, for `settle_freezes` to merge.

    Hard links, so a re-plan that clears the shards the moment this returns
    takes nothing the merge still needs, and a file on disk with what to do
    with them, so an orchestrator stopped before the merge does it at its
    next start. `chosen` None is a freeze that writes no manifest.
    """
    assert q.store is not None
    held = q.store.freezing(job.job_id)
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

def _commit_freeze(q: JobQueue, job_id: str, step: int, when: float,
                   written: dict[str, tuple[Path, int]], entries: Any,
                   chosen: int | None, sources: dict[str, str]) -> None:
    """Make the merged files the resume point: `settle_freezes`' last step."""
    assert q.store is not None
    job = q._jobs.get(job_id)
    if job is not None and job.state in (JobState.CANCELLED, JobState.DONE):
        # It ended while this merged outside the lock, and its files were
        # given back then (D119): committed now, they came back and stayed
        # (the linger repeat, 2026-12-08). Nothing resumes it.
        for out, _ in written.values():
            out.unlink(missing_ok=True)
        q.store.reclaim(job_id, keep_artefact=job.state is JobState.DONE)
        return
    for kind, (out, _) in written.items():
        q.store.put_resume(job_id, b"", step, when, kind=kind, path=str(out))
    if job is not None and chosen is not None and entries is not None:
        # From the table `merge_to` worked out on its way past. Building it
        # from anything else would be a second opinion about the file that
        # was just written.
        _write_manifest(q, 
            job, step, when, entries, chosen=chosen,
            optimizer_tensors=written.get("optimizer", (None, 0))[1],
            sources=sources,
        )

def clear_shards(q: JobQueue, job: Job) -> None:
    """Drop the shards, once their contents are safely frozen.

    The new stage set uploads its own. Keeping the old ones risks a merge
    where two shards claim the same layer because the split moved under
    them.
    """
    if q.store is not None:
        q.store.clear_adapters(job.job_id)
    q._forget_peer_steps(job)

def resume_checkpoint(
    q: JobQueue, job: Job, kind: str = "adapter", at_most: int | None = None
) -> tuple[bytes, int]:
    """The frozen checkpoint this job resumes from.

    `optimizer` may legitimately be absent where `adapter` is not: a job
    checkpointed before moments were kept, or a stage that crashed between
    writing the two. Resuming without them is what every resume did until
    now, so it is a 404 the worker treats as "start Adam at zero" rather
    than a failure.
    """
    frozen = q.store.get_resume(job.job_id, kind) if q.store else None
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
    if kind == "adapter" and job.sync_every > 0 and q.store is not None:
        # Decide from the metadata, then read the weights only if this
        # branch is the answer. It used to read them to find out whether it
        # wanted them, which on a job with a frozen point newer than the
        # last sync is a whole model loaded and discarded.
        meta = q.store.sync_meta(job.job_id)
        if meta is not None and int(meta["outer_step"]) > 0:
            at = int(meta["outer_step"]) * job.sync_every
            if (frozen is None or at >= frozen[1]) and (at_most is None or at <= at_most):
                state = q.store.get_sync(job.job_id)
                if state is not None and state["weights"]:
                    return bytes(state["weights"]), at

    if frozen is None:
        raise AdapterError(
            f"job {job.job_id} has no {kind} checkpoint to resume from"
        )
    return frozen

def _sync_point(
    q: JobQueue, job: Job, node_id: str, outer_step: int,
) -> tuple[int, Path | None, tuple[int, int, bool, bool]] | None:
    """What `sync_fetch_to` cuts from: the step served, the weights file, and
    this stage's part of the model. None while `outer_step` is still open."""
    if q.store is None:
        raise AdapterError("this orchestrator has no store; nothing can be synced")
    state = q.store.sync_meta(job.job_id)
    if state is None or int(state["outer_step"]) <= outer_step:
        return None
    held = q._held_by(job, node_id)
    if held is None:
        raise AdapterError(f"{node_id} is not a stage of job {job.job_id}")
    paths = q.store.sync_paths(job.job_id)
    return int(state["outer_step"]), (paths[0] if paths is not None else None), held

def _sync_served(q: JobQueue, job: Job) -> int:
    """The outer step the global weights are from now, or -1 for none."""
    state = q.store.sync_meta(job.job_id) if q.store is not None else None
    return int(state["outer_step"]) if state is not None else -1

def resume_checkpoint_path(
    q: JobQueue, job: Job, kind: str = "adapter", at_most: int | None = None
) -> tuple[Path, int] | None:
    """The same answer as `resume_checkpoint`, as a file, or None.

    Same precedence: the global weights when the last outer sync is newer
    than the frozen point, because a group replaced on its own has to load
    what the others went on training from. None means there is no file to
    stream and the caller reads bytes - an old job's checkpoint is still
    that job's checkpoint.
    """
    if q.store is None:
        return None
    frozen = _within(q.store.resume_path(job.job_id, kind), kind, at_most)
    if kind == "adapter" and job.sync_every > 0:
        paths = q.store.sync_paths(job.job_id)
        state = q.store.sync_meta(job.job_id) if paths else None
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
            kept = q.store.step_weights(job.job_id, at_most // job.sync_every)
            if kept is not None:
                return kept, at_most
    return frozen

def held_by(q: JobQueue, job: Job, node_id: str) -> tuple[int, int, bool, bool] | None:
    """`_held_by` under the lock: what `node_id` holds in the plan now."""
    return q._held_by(job, node_id)

def own_checkpoint_path(
    q: JobQueue, job: Job, node_id: str, kind: str, step: int
) -> tuple[Path, int] | None:
    """This stage's own shard of `kind` written at `step - 1`, or None.

    What a resume at `step` is, for a stage still in the plan that wrote
    it (a re-plan clears every shard). The job has one resume file, so a
    freeze for one group, a rollback or a rejoin, replaced the one another
    group's stages were about to fetch, and they resumed on the other's
    weights from an earlier step (review, 2026-11-08). For where the job's
    own answer does not carry the step asked for.
    """
    if q.store is None or not node_id or step <= 0:
        return None
    for r in q.store.adapter_history(job.job_id, kind).get(node_id, []):
        if int(r["step"]) == step - 1 and r["path"] and Path(r["path"]).exists():
            return Path(r["path"]), step
    return None

def own_moments_path(
    q: JobQueue, job: Job, node_id: str, at_most: int | None = None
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
    if q.store is None or job.sync_every <= 0 or not node_id:
        return None
    weights = resume_checkpoint_path(q, job, "adapter", at_most)
    meta = q.store.sync_meta(job.job_id)
    if weights is None or meta is None:
        return None
    at = int(meta["outer_step"]) * job.sync_every
    if weights[1] != at:
        # Or the kept weights of a boundary the sync has since passed.
        if weights[0] != q.store.step_weights(job.job_id, weights[1] // job.sync_every):
            return None
        at = weights[1]
    rows = q.store.adapter_history(job.job_id, "optimizer").get(node_id, [])
    kept = q.store.kept_moments(job.job_id, node_id)
    held = [r for r in [*rows, *([kept] if kept else [])]
            if int(r["step"]) < at and r["path"] and Path(r["path"]).exists()]
    row = max(held, key=lambda r: int(r["step"]), default=None)
    if row is None:
        return None
    return Path(row["path"]), at

def _rejoin_step(q: JobQueue, job: Job, group_id: int) -> int:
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
    closed = q.sync_step(job)
    if job.sync_every > 0 and closed > 0:
        return closed * job.sync_every
    # This group's own checkpoint, frozen for it: the job's best was
    # another group's further on, whose weights this one never trained
    # toward (review, 2026-11-08). The shard ran `at_step` (T18).
    at_step = _group_checkpoint(q, job, group_id)
    if at_step >= 0 and freeze_for_rollback(q, job, group_id, at_step + 1):
        return at_step + 1
    return -1

def _group_checkpoint(q: JobQueue, job: Job, group_id: int, before: int | None = None) -> int:
    """The last step this one group has a shard for on every stage, or -1.

    `checkpoint_step` answers the same question for the *best* complete
    group, which is what a rollback and a recovery want. A stage rejoining
    its own group wants its own group: resuming it at another group's
    further-on checkpoint would hand it weights it never trained toward.

    A step every stage holds, by `checkpoint_step`'s rule: the lowest of
    each one's newest promised 40 where one held 79 and 59 and the other
    39 alone, a point no freeze makes, and the stage ran on fresh weights.
    """
    if q.store is None:
        return -1
    nodes = groups(q, job).get(group_id) or []
    if not nodes:
        return -1
    history = q.store.adapter_history(job.job_id)
    have = [{int(r["step"]) for r in history.get(n, [])
             if before is None or int(r["step"]) < before} for n in nodes]
    return max(set.intersection(*have), default=-1)

def _group_resume_point(q: JobQueue, job: Job, group_id: int, before: int) -> int:
    """Where one group can rewind to from a spike at `before`, or -1.

    Its own shards' common step (a resume at the step after it), or the
    last outer boundary at or before `before`: the two things
    `freeze_for_rollback` can serve for this group.
    """
    at = _group_checkpoint(q, job, group_id, before=before)
    best = at + 1 if at >= 0 else -1
    if job.sync_every > 0 and q.store is not None:
        meta = q.store.sync_meta(job.job_id)
        if meta is not None and int(meta["outer_step"]) > 0:
            boundary = int(meta["outer_step"]) * job.sync_every
            if boundary <= before:
                best = max(best, boundary)
    return best

def groups(q: JobQueue, job: Job) -> dict[int, list[str]]:
    """Which stages belong to which data-parallel group, by node."""
    out: dict[int, list[str]] = {}
    for node_id, sp in job.progress.stages.items():
        out.setdefault(sp.group_id, []).append(node_id)
    return {g: sorted(nodes) for g, nodes in sorted(out.items())}

def assemble_from(q: JobQueue, job: Job, shards: Collection[str]) -> tuple[int, list[int]]:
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
    by_group = groups(q, job)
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

def merged_adapter(q: JobQueue, job: Job) -> tuple[bytes, list[str]]:
    """The finished adapter, or a refusal that says exactly what is wrong.

    Merged on demand rather than at upload. The shards are the durable
    thing; a second stored copy could disagree with them after a re-upload,
    and re-deriving twenty megabytes is cheaper than that class of bug.

    Assembled from **one** data-parallel group. See `assemble_from`.
    """
    if q.store is None:
        raise AdapterError("this orchestrator has no store; nothing was kept")
    shards = q.store.adapter_shards(job.job_id)
    if not shards:
        raise AdapterError("no stage has uploaded its adapter yet")

    by_group = groups(q, job)
    if len(by_group) <= 1:
        missing = [n for n in job.progress.stages if n not in shards]
        if missing:
            raise AdapterError(
                f"still waiting on {', '.join(sorted(missing))}; a partial adapter "
                "loads as the untouched base for the missing layers"
            )
        return merge(shards, job.profile.num_layers)

    chosen, redundant = assemble_from(q, job, shards)
    mine = {n: b for n, b in shards.items() if n in set(by_group[chosen])}
    blob, warnings = merge(mine, job.profile.num_layers)
    warnings.append(q.redundancy_note(job, chosen, redundant))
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

def artefact_sources(
    q: JobQueue, job: Job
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
    if q.store is None:
        raise AdapterError("this orchestrator has no store; nothing was kept")
    paths = {
        n: Path(p) for n, p in q.store.adapter_paths(job.job_id).items()
    }
    by_group = groups(q, job)
    if len(by_group) > 1:
        # Who has a shard, from the rows: the bytes are a model per group,
        # and this runs under the lock for every adapter download (D3).
        have = {
            str(r["node_id"]) for r in q.store.adapter_meta(job.job_id)
            if r["node_id"] not in paths or paths[r["node_id"]].is_file()
        }
        if not have:
            raise AdapterError("no stage has uploaded its adapter yet")
        chosen, redundant = assemble_from(q, job, have)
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

def layers_of(q: JobQueue, job_id: str) -> int:
    """How many layers this job's model has, for a merge done outside the lock."""
    return q._jobs[job_id].profile.num_layers
