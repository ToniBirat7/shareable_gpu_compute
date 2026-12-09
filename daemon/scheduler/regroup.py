"""regroup: JobQueue methods moved out of jobs.py (W25).

Each is a function of the queue, called through a thin method on `JobQueue`
that holds its lock, or directly by another function here that already does.
"""

from __future__ import annotations

import dataclasses

from daemon.scheduler.jobs import (  # noqa: E402
    TERMINAL,
    Job,
    JobQueue,
    JobState,
    _steps_done,
    credit_own_footprint,
    log,
)
from daemon.scheduler.topology import (
    TopologyError,
    solve,
)
from daemon.utils.logging import audit
from daemon.utils.plural import listed


def healthy_groups(q: JobQueue, job: Job, broken: set[str]) -> list[int]:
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
    for group_id, nodes in q.groups(job).items():
        if group_id not in job.excused_groups and not set(nodes) & broken:
            out.append(group_id)
    return out

def replan_group(
    q: JobQueue, job: Job, group_id: int, *, avoid: set[str] | None = None,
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

    avoid = set(avoid or ()) | q.evaluators()
    # Machines the other groups are using. They are still training and must
    # not be taken, whatever the solver would prefer; nor what other jobs
    # hold (BACKLOG D25).
    elsewhere = {
        node
        for g in job.plan.groups if g.group_id != group_id
        for node in (s.node_id for s in g.stages)
    } | set(q._held_elsewhere(job))
    candidates = [
        p for p in credit_own_footprint(job, q.registry.dispatchable_peers(now))
        if p.node_id not in elsewhere and p.node_id not in avoid
    ]
    if not candidates:
        return False, "nothing is left that is not already in this job"

    try:
        one, _ = q._fast_enough(job, candidates, lambda some: solve(
            some,
            q.registry.links(),
            job.profile,
            ports=q.registry.ports(),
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
    q.settle_departed(job, before, at=now)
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
    if q.store is not None:
        q.store.delete_stages(job.job_id, sorted(set(before) - set(after)))

    job.group_resume[group_id] = resume_step
    # The old group's rollback skip is no offset for its replacement, which
    # reads the lease from the boundary (review, 2026-11-08).
    q._forget_skip(job, group_id)
    job.group_restarts[group_id] = job.group_restarts.get(group_id, 0) + 1
    # Its shards belong to a stage set that no longer exists and to a layer
    # split that may have moved. The other groups' shards are untouched,
    # which is the whole point.
    clear_group_shards(q, job, before)
    q._persist(job, progress=True)
    return True, (
        f"group {group_id} replaced {', '.join(sorted(before))} with "
        f"{', '.join(sorted(after))}"
    )

def clear_group_shards(q: JobQueue, job: Job, nodes: set[str]) -> None:
    """Drop the adapter and sync shards of machines leaving a job.

    Scoped to the nodes given, unlike `clear_shards`. The surviving groups'
    shards are the thing that makes an outer sync possible while one group
    is being replaced, so clearing all of them would turn a group failure
    into a job-wide loss of exactly the state #32 exists to preserve.
    """
    if q.store is None:
        return
    for node in nodes:
        q.store.drop_adapter(job.job_id, node)

def try_admit_group(q: JobQueue, job: Job, now: float | None = None) -> tuple[bool, str]:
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
    led = q.ledger_for(job)
    if led is None:
        return False, "job has no lease ledger"
    # A group admitted where the run ends has nothing to train: it takes one
    # microbatch, reports done, misses every sync after, and is dropped. On
    # 2026-10-29 one was admitted at step 220 of a 200-step run, and again
    # at 260.
    if job.steps > 0 and q.sync_step(job) * job.sync_every >= job.steps:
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
    taken = in_use | q.evaluators() | set(q._held_elsewhere(job))
    candidates = [
        p for p in credit_own_footprint(job, q.registry.dispatchable_peers())
        if p.node_id not in taken
    ]
    if not candidates:
        return False, "no spare machines"

    try:
        one, _ = q._fast_enough(job, candidates, lambda some: solve(
            some,
            q.registry.links(),
            job.profile,
            ports=q.registry.ports(),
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

    resume_step = q.sync_step(job) * job.sync_every
    job.group_resume[new_gid] = resume_step

    first_node = new_group.stages[0].node_id
    lease = q.lease_for(job, new_gid, first_node, at=now)

    q._persist(job, progress=True)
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

def _rest_done(q: JobQueue, job: Job) -> bool:
    """Every stage done, not counting groups already excused.

    An excused group is dropped at the next outer close, and a group lost
    in a job's last interval has none: its stages stayed "running" forever,
    the job could not complete, and the stall clock restarted a job whose
    every other group had finished (the 2026-09-30 cable-pull drill).
    """
    rest = [s for s in job.progress.stages.values()
            if s.group_id not in job.excused_groups]
    return bool(rest) and all(s.state == "done" for s in rest)

def _complete(q: JobQueue, job: Job) -> None:
    """Mark the job done, dropping (and paying) any group excused on the way."""
    gone = sorted(g for g in job.excused_groups
                  if any(s.group_id == g for s in job.progress.stages.values()))
    for g in gone:
        drop_group(q, job, g, why="it was excused and the job finished without it")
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
        q._init_job_eval(job)
    else:
        job.eval_unavailable = None
        job.evaluator = None
        job.eval_candidates = []

def finish_if_the_rest_are_done(q: JobQueue, job: Job) -> bool:
    """After a group is excused: finish the job now if everyone else already has."""
    if job.state in TERMINAL or not _rest_done(q, job):
        return False
    _complete(q, job)
    q._audit_transition(job)
    q.settle(job)
    q._persist(job, progress=True)
    return True

def excuse_group(q: JobQueue, job: Job, group_id: int, why: str = "") -> bool:
    """Excuse a group from the active outer step (Sprint D).

    The group's outstanding lease is returned whole to Ledger.free immediately (D25),
    and the DiLoCo sync barrier will not block waiting for it. Surviving groups
    continue training without restarts.
    """
    if job.plan is None or not any(g.group_id == group_id for g in job.plan.groups):
        return False
    job.excused_groups.add(group_id)
    released = q.release_lease(job, group_id)
    q._persist(job, progress=True)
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

def drop_group(
    q: JobQueue, job: Job, group_id: int, why: str = "it missed consecutive outer syncs",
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
    q.release_lease(job, group_id)

    # Pay it first. `meter` reads this group's layer ranges out of `job.plan`
    # and its step counts out of `job.progress.stages`, and the next two
    # statements delete both.
    q.settle_departed(job, {s.node_id for s in target.stages})

    # Remove group from plan
    remaining = tuple(g for g in job.plan.groups if g.group_id != group_id)
    job.plan = dataclasses.replace(job.plan, groups=remaining)

    # Drop its stages from progress tracking
    dropped_nodes = [s.node_id for s in target.stages]
    for node_id in dropped_nodes:
        job.progress.stages.pop(node_id, None)
    if q.store is not None:
        q.store.delete_stages(job.job_id, dropped_nodes)

    # Clean up per-group metadata
    job.group_missed_syncs.pop(group_id, None)
    job.group_resume.pop(group_id, None)
    job.group_restarts.pop(group_id, None)
    job.group_skip.pop(group_id, None)
    job.group_rollbacks.pop(group_id, None)
    job.group_spiked_at.pop(group_id, None)
    job.excused_groups.discard(group_id)

    # Drop stored shards for dropped nodes
    clear_group_shards(q, job, set(dropped_nodes))

    q._persist(job, progress=True)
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
