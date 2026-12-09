"""rollback: JobQueue methods moved out of jobs.py (W25).

Each is a function of the queue, called through a thin method on `JobQueue`
that holds its lock, or directly by another function here that already does.
"""

from __future__ import annotations

from typing import Any

from daemon.data.schedule import Schedule, Span
from daemon.scheduler import rates
from daemon.scheduler.assignments import (
    Assignment,
)
from daemon.scheduler.jobs import (  # noqa: E402
    MAX_ROLLBACKS,
    SPIKE_SKIP_STEPS,
    Job,
    JobQueue,
    log,
)
from daemon.utils.logging import audit


def rollback_spiked_groups(
    q: JobQueue, job: Job, *, skip_steps: int = SPIKE_SKIP_STEPS,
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
        checkpoint = q._group_resume_point(job, group_id, before=first)
        if checkpoint < 0:
            log.error(
                "loss spike with no checkpoint before it to rewind to",
                job_id=job.job_id, group=group_id, at_step=spikes[-1].step,
                reason=spikes[-1].reason,
                latest=q.checkpoint_step(job),
            )
            continue

        # The weights at `checkpoint` have to be what a rewound stage is
        # served; recording the step alone rewound nothing (2026-09-28).
        if not q.freeze_for_rollback(job, group_id, checkpoint):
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
        if q.store is not None:
            for n in q.groups(job).get(group_id) or []:
                q.store.drop_shards_from(job.job_id, n, checkpoint)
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
        _skip_windows(q, job, group_id, checkpoint, job.group_skip[group_id])
    if done:
        q._persist(job)
    return done

def _skip_windows(
    q: JobQueue, job: Job, group_id: int, resume_step: int, skip_steps: int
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
    sched = q._schedules.get(job.job_id)
    if sched is None:
        sched = Schedule(count=job.corpus_windows, seed=job.corpus_seed)
        q._schedules[job.job_id] = sched
    per_step = max(1, job.microbatches * job.batch)
    led = q.ledger_for(job)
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

def _serve_rewind(q: JobQueue, job: Job, a: Assignment) -> None:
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
    if q.store is not None:
        q.store.drop_shards_from(job.job_id, a.node_id, resume)
    group = [s for s in job.progress.stages.values() if s.group_id == a.group_id]
    if all(s.step < resume for s in group):
        job.group_resume.pop(a.group_id, None)
    q._persist(job, progress=True)

def restart_at(q: JobQueue, job: Job, node_id: str) -> int:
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
