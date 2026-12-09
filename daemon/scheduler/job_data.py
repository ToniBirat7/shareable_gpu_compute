"""job_data: JobQueue methods moved out of jobs.py (W25).

Each is a function of the queue, called through a thin method on `JobQueue`
that holds its lock, or directly by another function here that already does.
"""

from __future__ import annotations

import json
import time
from typing import Any

from daemon.data.leases import DEFAULT_LEASE_TIMEOUT_S, Lease, LeaseError, Ledger
from daemon.scheduler import rates
from daemon.scheduler.jobs import (  # noqa: E402
    Job,
    JobQueue,
    log,
)


def name_corpus(q: JobQueue, job_id: str, name: str) -> None:
    """The corpus file a job reads, from whatever learnt it first: a stage's
    report, a machine sending it, this coordinator building it. What a
    private job's corpus is refused to a Tier 2 machine by (D12)."""
    job = q._jobs.get(job_id)
    if job is not None:
        _name_corpus(q, job, name)

def _name_corpus(q: JobQueue, job: Job, name: str) -> None:
    if name and not job.corpus_name:
        job.corpus_name = name
        q._persist(job)

def _pin_dataset(q: JobQueue, job: Job, revision: str) -> None:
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
    q._persist(job)

def note_corpus(q: JobQueue, job: Job, event: dict[str, Any]) -> None:
    """Record what a stage-0 worker said the corpus is.

    The orchestrator cannot compute this: the window count depends on the
    tokeniser, which lives in the runtime. Taking it from the worker is the
    same shape as taking free VRAM from a heartbeat.
    """
    _name_corpus(q, job, str(event.get("corpus") or ""))
    _pin_dataset(q, job, str(event.get("revision") or ""))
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

def _carve_unleased(q: JobQueue, job: Job, node_id: str, event: dict[str, Any]) -> None:
    """Keep the ledger off what a group is reading with no lease (T28).

    The group that builds the corpus starts before its size is known and
    reads one interval from where `groups` puts it; its `corpus` event
    says where. Without this the ledger handed that interval to a group
    again later in the pass.
    """
    span = event.get("span")
    gid = q.group_of(job, node_id)
    led = ledger_for(q, job)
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
    end = min(hi, start + interval_windows(q, job, gid))
    led.carve(epoch, start, end)
    q._save_ledger(job, led)
    log.info("corpus positions read with no lease kept off the ledger",
             job_id=job.job_id, group_id=gid, span=[start, end], epoch=epoch)

def interval_windows(q: JobQueue, job: Job, group_id: int | None = None) -> int:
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

def ledger_for(q: JobQueue, job: Job) -> Ledger | None:
    """This job's ledger, or None while the corpus size is still unknown.

    None is the ordinary state until a stage-0 worker reports its `corpus`
    event: the window count depends on the tokeniser and only a worker has
    one. Every caller treats it as "no lease yet", and a trainer with no
    lease derives its span from `groups` exactly as it always did.
    """
    if job.corpus_windows <= 0:
        return None
    led = q._ledgers.get(job.job_id)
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
        q._ledgers[job.job_id] = led
    return led

def _forget_skip(q: JobQueue, job: Job, group_id: int) -> None:
    """Drop a group's rollback skip as its lease goes (T6b).

    Leased, the skip is an offset into the lease it was set in, and it was
    never cleared: every later resume of the group, a morning's wake or a
    recovery hours on, stepped past the head of whatever lease it then
    held. Unleased, positions are the run's own and the skip stays.
    """
    if job.group_skip.pop(group_id, None) is not None:
        q._persist(job)

def lease_for(
    q: JobQueue, job: Job, group_id: int, node_id: str, at: float | None = None,
    start_step: int = -1,
) -> Lease | None:
    """This group's current range of positions, issuing one if it has none.

    Idempotent on purpose: every stage of a group asks, and they must all be
    told the same span. `Ledger.issue` refuses a second live lease per
    group, so the check has to be here rather than being left to fail.
    """
    led = ledger_for(q, job)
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
            job.job_id, group_id, node_id, interval_windows(q, job, group_id),
            time.time() if at is None else at, lead=lead,
        )
    except LeaseError as exc:
        log.error(
            "could not lease corpus positions",
            job_id=job.job_id, group_id=group_id, why=str(exc),
        )
        return None
    q._save_ledger(job, led)
    log.info(
        "corpus positions leased",
        job_id=job.job_id, group_id=group_id, node_id=node_id,
        span=[lease.start, lease.end], epoch=lease.epoch,
        of=led.total, issued=led.issued_positions(),
    )
    return lease

def release_lease(q: JobQueue, job: Job, group_id: int) -> list[Lease]:
    """Give a departing group's positions back, whole.

    Whole because tracking progress inside a lease needs the holder to
    report it, and the holder is the thing that stopped reporting. Duplicate
    over gap, which is D25's trade.
    """
    led = ledger_for(q, job)
    if led is None:
        return []
    released = led.release_group(group_id)
    if released:
        _forget_skip(q, job, group_id)
        q._save_ledger(job, led)
        log.info(
            "corpus positions returned",
            job_id=job.job_id, group_id=group_id,
            spans=[[x.start, x.end] for x in released],
        )
    return released

def reclaim_leases(
    q: JobQueue, job: Job, at: float | None = None, timeout: float = DEFAULT_LEASE_TIMEOUT_S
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
    led = ledger_for(q, job)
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
        _forget_skip(q, job, lease.group_id)
    if not reclaimed:
        return []
    q._save_ledger(job, led)
    log.warning(
        "reclaimed expired corpus leases",
        job_id=job.job_id, count=len(reclaimed),
        reclaimed=[
            {"group": ls.group_id, "span": [ls.start, ls.end], "epoch": ls.epoch}
            for ls in reclaimed
        ],
    )
    return reclaimed

def renew_leases_for_completed_groups(
    q: JobQueue, job: Job, completed_groups: list[int], at: float | None = None,
) -> list[Lease]:
    """Complete expired interval leases and issue fresh contiguous spans (D25)."""
    led = ledger_for(q, job)
    if led is None:
        return []
    now = time.time() if at is None else at

    new_leases = []
    for gid in completed_groups:
        interval = interval_windows(q, job, gid)
        held = [ls for ls in led.outstanding.values() if ls.group_id == gid]
        # A group that missed a boundary had its lease released, so it holds
        # nothing to copy a holder from. Ask the plan instead: `""` reads in
        # the ledger and in every log line as a lease nobody holds, which is
        # the one thing a ledger exists to make impossible to believe.
        node_id = held[0].node_id if held else q._stage_node(job, gid)
        # A rollback's skip is counted in the lease it was set in (T6b): in
        # the next one it would step past windows nobody spiked on.
        _forget_skip(q, job, gid)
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
        q._save_ledger(job, led)
        log.info(
            "renewed corpus leases at outer-sync boundary",
            job_id=job.job_id, count=len(new_leases),
            renewed=[
                {"group": ls.group_id, "span": [ls.start, ls.end], "epoch": ls.epoch}
                for ls in new_leases
            ],
        )
    return new_leases
