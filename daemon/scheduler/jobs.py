"""Job submission, admission and planning.

Implements steps 1 to 3 of the lifecycle in `docs/design/ARCHITECTURE.md` §4: submit,
admit, plan. Staging, running, outer sync and settlement are not here.

The rule that shapes everything is D16. **A job is admitted against Tier 1
capacity alone.** Lab machines are always on; student laptops come and go. If a
job is only feasible when eight volunteers happen to be online, it is a gang
scheduling problem under churn, and it will fail at the worst moment. Sizing
against the anchor set and treating Tier 2 as acceleration turns that into an
ordinary queue.

So admission and planning ask different questions, and both are recorded:

    admit   can this run on the lab machines alone?      -> yes or rejected
    plan    what should it use given who is online now?  -> the actual plan

A job that passes admission and then plans onto more peers is the normal case.
A job that cannot be admitted is rejected with the solver's own reason, never
queued in the hope that enough volunteers appear.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import StrEnum

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.progress import JobProgress
from daemon.scheduler.topology import (
    TIER_LAB,
    ModelProfile,
    Plan,
    Stage,
    TopologyError,
    solve,
)


class JobState(StrEnum):
    QUEUED = "queued"
    ADMITTED = "admitted"
    PLANNED = "planned"
    REJECTED = "rejected"
    # Reached only by what the workers report, never by the orchestrator
    # deciding a job ought to have started. Nothing dispatches, so a plan that
    # no one picks up stays PLANNED, which is the truth about it.
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


# A job in one of these has finished, one way or the other, and must not be
# handed out again. Without this a worker that polls after its trainer exits is
# told to run the same stage forever.
TERMINAL = (JobState.REJECTED, JobState.DONE, JobState.FAILED)


@dataclass
class Job:
    job_id: str
    model_name: str
    profile: ModelProfile
    # The precision the profile was computed at. A plan is only valid for the
    # dtype it was sized against: the same model is 33 GB at float32 and 4 GB at
    # nf4, so a stage that loads a different one from the planner assumed will
    # not fit the VRAM the planner promised.
    dtype: str = "nf4"
    seq_len: int = 2048
    submitter_id: str | None = None
    pinned_first_k: int = 0
    state: JobState = JobState.QUEUED
    reason: str = ""
    plan: Plan | None = None
    warnings: tuple[str, ...] = ()
    progress: JobProgress = field(default_factory=JobProgress)

    @property
    def anchored(self) -> bool:
        """Whether this job could run on Tier 1 alone, which is what D16 asks."""
        return self.state in (
            JobState.ADMITTED, JobState.PLANNED,
            JobState.RUNNING, JobState.DONE,
        )


class JobQueue:
    """Submit, admit, plan. Deliberately small and synchronous."""

    def __init__(self, registry: WorkerRegistry):
        self.registry = registry
        self._jobs: dict[str, Job] = {}

    def submit(
        self,
        model_name: str,
        profile: ModelProfile,
        *,
        dtype: str = "nf4",
        seq_len: int = 2048,
        submitter_id: str | None = None,
        pinned_first_k: int = 0,
        job_id: str | None = None,
    ) -> Job:
        job = Job(
            job_id=job_id or uuid.uuid4().hex[:12],
            model_name=model_name,
            profile=profile,
            dtype=dtype,
            seq_len=seq_len,
            submitter_id=submitter_id,
            pinned_first_k=pinned_first_k,
        )
        self._jobs[job.job_id] = job
        return job

    def admit(self, job: Job, now: float | None = None) -> Job:
        """D16: size against Tier 1 alone, ignoring whoever happens to be online."""
        anchors = self.registry.tier1_peers(now)
        if not anchors:
            return self._reject(job, "no Tier 1 machine is online to anchor the job")
        try:
            solve(
                anchors,
                self.registry.links(),
                job.profile,
                seq_len=job.seq_len,
                submitter_id=job.submitter_id,
                pinned_first_k=job.pinned_first_k,
            )
        except TopologyError as exc:
            return self._reject(job, f"Tier 1 alone cannot hold this job: {exc}")
        job.state = JobState.ADMITTED
        job.reason = f"anchored on {len(anchors)} Tier 1 machine(s)"
        return job

    def plan(self, job: Job, now: float | None = None) -> Job:
        """Plan against everyone dispatchable, which is where Tier 2 helps."""
        if job.state is JobState.QUEUED:
            self.admit(job, now)
        if job.state is JobState.REJECTED:
            return job

        peers = self.registry.dispatchable_peers(now)
        try:
            plan = solve(
                peers,
                self.registry.links(),
                job.profile,
                seq_len=job.seq_len,
                submitter_id=job.submitter_id,
                pinned_first_k=job.pinned_first_k,
            )
        except TopologyError as exc:
            # Admission already proved Tier 1 alone works, so a failure here is
            # about the wider pool, not the job. Fall back rather than reject.
            job.state = JobState.PLANNED
            job.plan = solve(
                self.registry.tier1_peers(now),
                self.registry.links(),
                job.profile,
                seq_len=job.seq_len,
                submitter_id=job.submitter_id,
                pinned_first_k=job.pinned_first_k,
            )
            job.warnings = (*job.plan.warnings, f"planned on Tier 1 alone: {exc}")
            self._register_stages(job)
            return job

        job.plan = plan
        job.state = JobState.PLANNED
        warnings = list(plan.warnings)
        if plan.has_unmeasured_links:
            # Worth saying out loud. Spike 1 showed hardware does not predict
            # link quality, so an unplanned-for slow hop is entirely possible
            # and the estimated boundary time is meaningless until measured.
            warnings.append(
                "some links between assigned peers have never been measured; "
                "the boundary time for this plan is unknown, not zero"
            )
        job.warnings = tuple(warnings)
        self._register_stages(job)
        return job

    def _register_stages(self, job: Job) -> None:
        """Name the stages a plan created, before any of them has spoken.

        Weight loading is the slowest part of a cold start, so without this the
        dashboard shows an empty job for the minute that takes and a user cannot
        tell a slow start from a dead one.
        """
        job.progress = JobProgress()
        for a in assignments_for_plan(job, self.registry):
            job.progress.track(a.node_id, a.group_id, a.stage_index)

    def record_progress(
        self, job: Job, node_id: str, events: list[dict[str, object]]
    ) -> int:
        """Fold a worker's forwarded trainer output into the job. Returns applied count.

        The job state follows the reports rather than leading them. An error from
        any stage fails the job, because a pipeline missing a stage computes
        nothing, and it is terminal: a later `done` from a stage that had already
        flushed must not walk a failed job back to complete.
        """
        applied = sum(1 for e in events if job.progress.accept(node_id, e))
        if job.state in TERMINAL:
            return applied
        if job.progress.failed:
            job.state = JobState.FAILED
            job.reason = next(
                (s.error for s in job.progress.stages.values() if s.state == "error"), ""
            )
        elif job.progress.complete:
            job.state = JobState.DONE
            job.reason = "every stage reported done"
        elif job.progress.started:
            job.state = JobState.RUNNING
        return applied

    def _reject(self, job: Job, reason: str) -> Job:
        job.state = JobState.REJECTED
        job.reason = reason
        job.plan = None
        return job

    # ───────────────────────── lookup ─────────────────────────

    def assignment_for(self, node_id: str, registry: WorkerRegistry) -> Assignment | None:
        """The most recent planned job that gives this worker something to do."""
        for job in reversed(list(self._jobs.values())):
            # RUNNING too: a stage whose trainer died can ask again and rejoin a
            # job the others are still working on. Terminal states cannot, which
            # is what stops a finished job being relaunched on every poll.
            if job.state not in (JobState.PLANNED, JobState.RUNNING):
                continue
            for a in assignments_for_plan(job, registry):
                if a.node_id == node_id:
                    return a
        return None

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        return list(self._jobs.values())




@dataclass(frozen=True)
class Link:
    """One end of a connection to an adjacent stage.

    Exactly one of `listen_port` and `dial` is set.
    """

    listen_port: int | None = None
    dial: str | None = None      # "host:port"


@dataclass(frozen=True)
class Assignment:
    """What one worker should actually run, derived from a plan.

    A plan says which layers sit where. A worker needs more before it can
    launch: which layers, and for each neighbour whether it answers or dials.
    """

    job_id: str
    model_name: str
    dtype: str
    node_id: str
    group_id: int
    stage_index: int
    total_stages: int
    layer_start: int
    layer_end: int
    holds_embedding: bool
    holds_head: bool
    upstream: Link | None        # toward stage_index - 1
    downstream: Link | None      # toward stage_index + 1
    bytes_required: int


def _link_owners(
    stages: list[Stage], reports: list[WorkerReport | None]
) -> list[tuple[int, int]]:
    """For each adjacent pair, which stage answers and on which port.

    **The Tier 1 machine answers and the other dials.** Conflating "which layers
    do I hold" with "which end of the socket am I" cost a real run: a laptop was
    bound to a port its own firewall dropped while the lab machine's inbound was
    open the whole time. A lab machine has a stable address and rules an
    administrator can change; a volunteer laptop does not. D16, seen from the
    transport side.

    Link `j` listens on `base + j`, so a node holding two links does not try to
    bind one port twice. A group of P stages needs P-1 consecutive ports
    reachable on whichever machines answer.
    """
    owners: list[tuple[int, int]] = []
    for j in range(len(stages) - 1):
        upper, lower = reports[j], reports[j + 1]
        upper_is_lab = upper is not None and upper.tier == TIER_LAB
        lower_is_lab = lower is not None and lower.tier == TIER_LAB
        # With two lab machines or none, the upper stage answers, so the result
        # is deterministic rather than dependent on iteration order.
        listener = j if upper_is_lab or not lower_is_lab else j + 1
        owner = reports[listener]
        base = owner.port if owner is not None else 47600
        owners.append((listener, base + j))
    return owners


def _end_of_link(
    j: int, me: int, owners: list[tuple[int, int]], reports: list[WorkerReport | None]
) -> Link | None:
    """This stage's end of link `j`, or None when it has no such link."""
    if not 0 <= j < len(owners):
        return None
    listener, port = owners[j]
    if listener == me:
        return Link(listen_port=port)
    other = reports[listener]
    host = other.host if other is not None and other.host else ""
    return Link(dial=f"{host}:{port}")


def assignments_for_plan(job: Job, registry: WorkerRegistry) -> list[Assignment]:
    """Turn a planned job into one launch spec per participating worker."""
    if job.plan is None:
        return []

    out: list[Assignment] = []
    for group in job.plan.groups:
        stages = list(group.stages)
        reports = [registry.report(s.node_id) for s in stages]
        owners = _link_owners(stages, reports)
        for i, stage in enumerate(stages):
            out.append(
                Assignment(
                    job_id=job.job_id,
                    model_name=job.model_name,
                    dtype=job.dtype,
                    node_id=stage.node_id,
                    group_id=group.group_id,
                    stage_index=i,
                    total_stages=len(stages),
                    layer_start=stage.layer_start,
                    layer_end=stage.layer_end,
                    holds_embedding=stage.holds_embedding,
                    holds_head=stage.holds_head,
                    upstream=_end_of_link(i - 1, i, owners, reports),
                    downstream=_end_of_link(i, i, owners, reports),
                    bytes_required=stage.bytes_required,
                )
            )
    return out
