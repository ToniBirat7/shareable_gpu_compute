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
from daemon.scheduler.topology import TIER_LAB, ModelProfile, Plan, TopologyError, solve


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

    def assignment_for(self, node_id: str, registry: WorkerRegistry) -> Assignment | None:
        """The most recent planned job that gives this worker something to do."""
        for job in reversed(list(self._jobs.values())):
            if job.state is not JobState.PLANNED:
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
class Assignment:
    """What one worker should actually run, derived from a plan.

    A plan says which layers sit where. A worker needs rather more than that
    before it can launch anything: which end of the TCP connection it is, whom
    to dial, and where its own layer range starts. Deriving that here keeps the
    decision in one place rather than in each worker's head.
    """

    job_id: str
    model_name: str
    node_id: str
    group_id: int
    stage_index: int
    layer_start: int
    layer_end: int
    split_at: int
    holds_embedding: bool
    holds_head: bool
    role: str            # "a" for the first stage, "b" for the last
    listen: bool
    peer_host: str | None
    peer_port: int
    bytes_required: int


def assignments_for_plan(job: Job, registry: WorkerRegistry) -> list[Assignment]:
    """Turn a planned job into one launch spec per participating worker.

    Which node listens is not the same question as which node holds which
    layers, and conflating them cost a real run: a worker was bound to a port
    its own firewall dropped while the other end's inbound was open the whole
    time. So the **Tier 1 anchor listens and everyone else dials it**. A lab
    machine has a stable address and rules an administrator can change; a
    volunteer laptop sits behind a firewall nobody administers. That is D16
    arriving from the transport side.
    """
    if job.plan is None:
        return []

    out: list[Assignment] = []
    for group in job.plan.groups:
        stages = list(group.stages)
        # The anchor is the first Tier 1 stage, falling back to stage 0 so a
        # group with no lab machine still forms rather than silently failing.
        anchor_idx = next(
            (i for i, s in enumerate(stages)
             if (r := registry.report(s.node_id)) is not None and r.tier == TIER_LAB),
            0,
        )
        anchor = registry.report(stages[anchor_idx].node_id)
        for i, stage in enumerate(stages):
            out.append(
                Assignment(
                    job_id=job.job_id,
                    model_name=job.model_name,
                    node_id=stage.node_id,
                    group_id=group.group_id,
                    stage_index=i,
                    layer_start=stage.layer_start,
                    layer_end=stage.layer_end,
                    split_at=stages[0].layer_end if len(stages) > 1 else stage.layer_end,
                    holds_embedding=stage.holds_embedding,
                    holds_head=stage.holds_head,
                    role="a" if i == 0 else "b",
                    listen=i == anchor_idx,
                    peer_host=None if i == anchor_idx else (anchor.host if anchor else None),
                    peer_port=anchor.port if anchor else 47600,
                    bytes_required=stage.bytes_required,
                )
            )
    return out
