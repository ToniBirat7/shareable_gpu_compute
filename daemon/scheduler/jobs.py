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
from dataclasses import dataclass
from enum import StrEnum

from daemon.node.workers import WorkerRegistry
from daemon.scheduler.topology import ModelProfile, Plan, TopologyError, solve


class JobState(StrEnum):
    QUEUED = "queued"
    ADMITTED = "admitted"
    PLANNED = "planned"
    REJECTED = "rejected"


@dataclass
class Job:
    job_id: str
    model_name: str
    profile: ModelProfile
    seq_len: int = 2048
    submitter_id: str | None = None
    pinned_first_k: int = 0
    state: JobState = JobState.QUEUED
    reason: str = ""
    plan: Plan | None = None
    warnings: tuple[str, ...] = ()

    @property
    def anchored(self) -> bool:
        """Whether this job could run on Tier 1 alone, which is what D16 asks."""
        return self.state in (JobState.ADMITTED, JobState.PLANNED)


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
        seq_len: int = 2048,
        submitter_id: str | None = None,
        pinned_first_k: int = 0,
        job_id: str | None = None,
    ) -> Job:
        job = Job(
            job_id=job_id or uuid.uuid4().hex[:12],
            model_name=model_name,
            profile=profile,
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
        return job

    def _reject(self, job: Job, reason: str) -> Job:
        job.state = JobState.REJECTED
        job.reason = reason
        job.plan = None
        return job

    # ───────────────────────── lookup ─────────────────────────

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        return list(self._jobs.values())


