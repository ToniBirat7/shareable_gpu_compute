"""D14: credit meters verified work, not attachment time.

D14 is a decision about incentives before it is one about arithmetic. A node that
joins a pipeline group and leaves mid-step has **negative** value: it stalled
every other node in its group and forced a recovery. Per-second accrual pays
exactly that behaviour, so accrual here is per unit of work that finished.

The unit is FLOPs rather than GPU-seconds, because a 4090-second and a
3060-second are not the same good. For a stage holding `L` layers of a model,
one training step over `T` tokens is

    6 x params(L) x T

which is the usual 2ND forward plus 4ND backward. Parameters come from the plan,
which sized them; tokens come from the trainer, which is the only thing that
knows its own batch size and microbatch count and now says so in its `ready`
event. Nothing here is estimated from wall clock.

**What "verified" means here, precisely.** D14 requires verification within a
tolerance rather than by hashing, because Spike 2b measured honest peers on an
AMD Ryzen 5 6600H and an Intel i7-12700H producing float32 gradients differing by
up to 1.49e-08, so output hashing would flag every heterogeneous node as a cheat.
That comparison needs the same microbatch computed twice, and nothing recomputes
anything yet. So this module does not claim it.

What it can check today is corroboration inside a pipeline group. Stages of one
group run the same steps in lockstep, so their reported step counts have to
agree; a stage is credited for the work its own group corroborates, which is the
**median** of the group, and is marked verified only when its own claim matches.
A stage claiming a hundred steps beside peers that ran twenty-four is paid for
twenty-four and marked unverified. That is a real check on a real lie, and it is
not the same thing as verifying the arithmetic. The distinction is carried in the
data rather than smoothed over: every entry says which it is, and `balances()`
reports verified credit separately.
"""

from __future__ import annotations

import math
import statistics
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from daemon.models.profiler import DTYPE_BYTES
from daemon.scheduler.rates import RATE_CAP
from daemon.utils.logging import audit

if TYPE_CHECKING:
    from daemon.scheduler.jobs import Job
    from daemon.scheduler.topology import Plan

# Forward is 2 FLOPs per parameter per token (a multiply and an add), backward is
# about twice the forward. The standard 6ND estimate for dense transformer
# training, and it is an estimate: it counts the matmuls and ignores attention's
# quadratic term, normalisation and activations. Named so nobody reads the 6 as
# exact.
FLOPS_PER_PARAM_PER_TOKEN = 6.0

# One credit is one PFLOP of finished work. Chosen so a real run produces a
# number a person can read: the 1.7B two-laptop run is a few of these, not
# 3.7e15 of anything.
FLOPS_PER_CREDIT = 1e15


@dataclass(frozen=True)
class CreditEntry:
    """One node's side of one job. Positive earns, negative pays."""

    job_id: str
    node_id: str
    kind: str                # "earned" | "spent"
    flops: float
    microbatches: int
    credits: float
    verified: bool
    at: float
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])

    def as_json(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id, "job_id": self.job_id, "node_id": self.node_id,
            "kind": self.kind, "flops": self.flops, "microbatches": self.microbatches,
            "credits": round(self.credits, 6), "verified": self.verified, "at": self.at,
        }


def stage_params(job: Job, layer_start: int, layer_end: int) -> float:
    """Parameters a stage holds, from the bytes the planner sized it at.

    Back out of bytes rather than re-deriving from the config: the planner's
    per-layer byte figures are what the job was actually admitted against, and a
    second derivation here could disagree with the plan that was made.
    """
    per_param = DTYPE_BYTES.get(job.dtype, 2)
    layers = sum(job.profile.per_layer_bytes[layer_start:layer_end])
    return layers / per_param


# The prefix `admit` puts on a refusal for credit, and the only thing the API
# matches to answer 402 rather than 200-with-a-rejection. One constant, read by
# both sides, because a status code keyed off a prose string that only one of
# them owns is the drift this project keeps paying for.
INSUFFICIENT_CREDIT = "insufficient credit"

# D22. How far a submitter may go into debt before admission refuses them.
#
# 50 rather than a round small number, because the floor has to be worth
# something measured. A 1000-step run of a 362M model across two groups costs
# **46.4 credits** by the arithmetic above, and the 600-step run before it cost
# 27.8. A floor of 10 would refuse every real job this pool has run - which is
# strict prepay wearing an overdraft's name, and strict prepay is the option
# that leaves a new student unable to run anything until somebody grants them
# credit. 50 buys one complete small pre-training run, or several exploratory
# ones, before they have earned a thing.
MAX_OVERDRAFT_CREDITS = 50.0


def estimate_credits(job: Job, plan: Plan) -> float:
    """What this job will cost its submitter, in the meter's own arithmetic.

    Deliberately the same expression `meter` charges - `6 x params x tokens`,
    summed over every stage of every group - evaluated against the plan instead
    of against reported progress. An estimate derived some other way would drift
    from the bill, and then a job admitted as affordable would settle as
    unaffordable.

    Two factors are easy to leave out and both are large:

    **Micro-batches.** A step is `batch x seq_len x microbatches` tokens, not
    `batch x seq_len`. The trainer reports `tokens_per_step` and it is the
    product of all three - measured 12,288 on a run with `batch 3`, `seq 1024`,
    `microbatches 4`.

    **Groups.** The submitter pays every stage of every group, because `G` groups
    of one stage do `G` times the work in the same number of steps. Estimating
    one group's cost understates a two-group job by half.

    Together they understated a live 1000-step run by **7x**: 6.7 credits against
    the 46.4 the meter charged.
    """
    tokens_per_step = job.batch * job.seq_len * job.microbatches
    params = sum(
        stage_params(job, s.layer_start, s.layer_end)
        for g in plan.groups for s in g.stages
    )
    flops = FLOPS_PER_PARAM_PER_TOKEN * params * job.steps * tokens_per_step
    return flops / FLOPS_PER_CREDIT


def ran(stage: Any) -> int:
    """Steps this stage ran: from its first reported step to its last.

    Not `step + 1`, and not the `steps` a finished trainer reports, which is
    the job's target: both count from step 0, so a stage resumed at step R -
    every group admitted mid-run, every job woken from a night - was paid for
    R steps it never ran (the 2026-09-30 pilot rehearsal paid one laptop 157
    microbatches for about 45 steps). A stage with no step events at all
    (generation) is paid what it reported, as before.
    """
    first = int(getattr(stage, "first_step", -1))
    last = int(stage.step)
    if first >= 0 and last >= first:
        return last - first + 1
    return max(0, int(stage.steps) if stage.steps is not None else last + 1)


def corroborated_steps(job: Job) -> dict[str, tuple[int, bool]]:
    """Per node: the steps its group agrees it ran, and whether it agreed.

    Stages of one pipeline group advance in lockstep, so a claim far from its
    peers is a claim about work nobody else saw. The median is used rather than
    the minimum so one crashed stage does not zero the whole group's earnings,
    and the lower median: of two claims the median is their mean, and a stage
    claiming step 1,000,000 beside an honest one at 24 had both paid 500,012
    steps (review, 2026-11-08).
    """
    by_group: dict[int, list[Any]] = {}
    for s in job.progress.stages.values():
        by_group.setdefault(s.group_id, []).append(s)

    out: dict[str, tuple[int, bool]] = {}
    for stages in by_group.values():
        # Agreement is over what each stage said; pay is never past the job's
        # own steps. A stage's step numbers are its own word, and a jump from
        # 0 to 10**9 was paid as a billion steps (review, 2026-11-08).
        said = [ran(s) for s in stages]
        claims = [min(c, max(0, job.steps)) for c in said]
        agreed = int(statistics.median_low(claims)) if claims else 0
        for s, claim, raw in zip(stages, claims, said, strict=True):
            out[s.node_id] = (min(claim, agreed), raw == agreed)
    return out


def corroborated_extra(job: Job) -> dict[str, int]:
    """Per node: the optimizer updates beyond one a step that its group agrees on.

    D35 runs a faster group at more than one update per step, and every stage of
    a group runs the same number, so this is corroborated exactly as the step
    count is: a stage is credited no more than its group's median.
    """
    by_group: dict[int, list[Any]] = {}
    for s in job.progress.stages.values():
        by_group.setdefault(s.group_id, []).append(s)
    out: dict[str, int] = {}
    for stages in by_group.values():
        claims = [max(0, int(getattr(s, "updates_extra", 0))) for s in stages]
        agreed = int(statistics.median_low(claims)) if claims else 0
        for s, claim in zip(stages, claims, strict=True):
            out[s.node_id] = min(claim, agreed)
    return out


def spot_checked(
    results: dict[str, dict[str, int]] | None,
) -> dict[str, bool | None]:
    """Per node: did its arithmetic hold, as far as anyone looked? (#33)

    Three answers, and the third is the common one:

    - **True**  - claims were recomputed and they held
    - **False** - at least one did not
    - **None**  - nobody checked, which is not the same as passing

    That last distinction is the whole reason this returns `None` rather than
    defaulting to True. A ledger that marks unexamined work verified is the
    ledger D14 already had, with an extra step.
    """
    out: dict[str, bool | None] = {}
    for node_id, got in (results or {}).items():
        if got.get("checked", 0) <= 0:
            out[node_id] = None
        else:
            out[node_id] = got.get("passed", 0) == got["checked"]
    return out


def meter(
    job: Job, at: float,
    checks: dict[str, dict[str, int]] | None = None,
    only: set[str] | None = None,
) -> list[CreditEntry]:
    """What each stage of this job earned, and what the submitter owes.

    Returns an empty list for a job with no plan or no reported work, rather than
    a set of zero entries: an empty ledger says nothing happened, and a ledger
    full of zeroes says something happened and was worthless.

    `only` restricts the payout to named stages, for the one case where a machine
    has to be paid before the job ends: it is leaving, and the rows this reads -
    its stage progress and its layer range - are about to be deleted. The group
    median is still taken over the whole group, because what the departing stage
    claimed is corroborated by the peers it ran beside, not by itself.
    """
    if job.plan is None:
        return []
    agreed = corroborated_steps(job)
    extra = corroborated_extra(job)
    # What the arithmetic spot-checks found, where any were run (#33). Absent
    # for a job nobody sampled, which is every job before this existed and every
    # job on a pool that has not turned commitments on.
    arithmetic = spot_checked(checks)
    layers_of = {
        s.node_id: (s.layer_start, s.layer_end)
        for g in job.plan.groups for s in g.stages
    }

    per_step = max(1, job.batch) * max(1, job.seq_len) * max(1, job.microbatches)
    entries: list[CreditEntry] = []
    total_flops = 0.0
    for sp in job.progress.stages.values():
        if only is not None and sp.node_id not in only:
            continue
        steps, matched = agreed.get(sp.node_id, (0, False))
        # `tokens_per_step` above zero is the stage having said it was ready.
        if steps <= 0 or sp.tokens_per_step <= 0:
            continue
        start, end = layers_of.get(sp.node_id, (0, 0))
        # Updates, not steps: a step is one update's worth of tokens (D35), and
        # a group takes at most the rate cap of them a step.
        updates = steps + min(extra.get(sp.node_id, 0), steps * (math.ceil(RATE_CAP) - 1))
        # The job's own sizes, which the assignment handed the trainer. The
        # ones the trainer reports back were the worker's word, and a laptop
        # saying 2**62 was paid 2.9e18 credits its submitter owed (review,
        # 2026-11-08).
        tokens = updates * per_step
        flops = FLOPS_PER_PARAM_PER_TOKEN * stage_params(job, start, end) * tokens
        total_flops += flops
        # A stage whose recomputed arithmetic did not match what it committed to
        # is not paid (#33). Not "paid and flagged": D14 meters *verified* work,
        # and paying for work a spot-check says was not done is the thing this
        # decision exists to refuse.
        #
        # Unchecked work is still paid. Nobody looked at it, and refusing to pay
        # for what nobody examined would make credit depend on the orchestrator's
        # sampling rate rather than on the work.
        if arithmetic.get(sp.node_id) is False:
            audit().error(
                "credit refused: a spot-check failed",
                job_id=job.job_id, node_id=sp.node_id,
                would_have_earned=round(flops / FLOPS_PER_CREDIT, 6),
                steps=steps, checks=checks.get(sp.node_id) if checks else None,
            )
            total_flops -= flops
            entries.append(CreditEntry(
                job_id=job.job_id, node_id=sp.node_id, kind="rejected",
                flops=0.0, microbatches=updates * max(1, job.microbatches),
                credits=0.0, verified=False, at=at,
            ))
            continue
        entries.append(CreditEntry(
            job_id=job.job_id, node_id=sp.node_id, kind="earned", flops=flops,
            microbatches=updates * max(1, job.microbatches),
            # Both, and the arithmetic wins where it spoke. A step count
            # matching its group's median says the stage ran as many steps as
            # its peers; a recomputed microbatch says it did the work. The
            # second is the stronger claim, so a stage whose counts disagreed is
            # still unverified however well its arithmetic checked out.
            credits=flops / FLOPS_PER_CREDIT,
            verified=matched,
            at=at,
        ))

    if job.submitter_id and total_flops > 0:
        # The submitter pays exactly what the pool did, so the ledger sums to
        # zero. A spread would be a policy decision, and there is no policy yet.
        entries.append(CreditEntry(
            job_id=job.job_id, node_id=job.submitter_id, kind="spent", flops=-total_flops,
            microbatches=0, credits=-total_flops / FLOPS_PER_CREDIT,
            verified=all(e.verified for e in entries if e.kind == "earned"),
            at=at,
        ))
    return entries
