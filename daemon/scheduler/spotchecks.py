"""spotchecks: JobQueue methods moved out of jobs.py (W25).

Each is a function of the queue, called through a thin method on `JobQueue`
that holds its lock, or directly by another function here that already does.
"""

from __future__ import annotations

import json
import random
import time
from typing import Any

from daemon.accounting.commit import (
    CommitError,
    Commitment,
    Evidence,
    Verdict,
    check_against,
)
from daemon.models.adapter import AdapterError
from daemon.scheduler.jobs import (  # noqa: E402
    TERMINAL,
    Job,
    JobQueue,
    log,
)
from daemon.utils.logging import audit


def record_commitment(
    q: JobQueue, job: Job, node_id: str, payload: dict[str, Any],
    at: float | None = None,
) -> Commitment:
    """Take one claim about one microbatch.

    The node comes from the authenticated request rather than the payload:
    a stage must not be able to commit as another stage, since a false
    commitment attributed elsewhere is a way to have somebody else's credit
    marked unverified.
    """
    if q.store is None:
        raise AdapterError("this orchestrator has no store; nothing can be checked")
    if node_id not in job.progress.stages:
        raise AdapterError(f"{node_id} is not a stage of job {job.job_id}")
    claim = Commitment.from_json({**payload, "job_id": job.job_id}, node_id=node_id)
    # D92: each (step, microbatch) is a row here and in every replica, so
    # only work the job asks for is taken.
    if not (0 <= claim.step < job.steps and 0 <= claim.microbatch < job.microbatches):
        raise CommitError(
            f"step {claim.step}, microbatch {claim.microbatch} is not in this job "
            f"({job.steps} steps of {job.microbatches} microbatches)"
        )
    q.store.put_commitment(
        job.job_id, node_id, claim.step, claim.microbatch,
        json.dumps(claim.as_json()),
        at if at is not None else time.time(),
    )
    return claim

def challenges(q: JobQueue, job: Job, limit: int = 4, seed: int = 0) -> list[dict[str, Any]]:
    """Which commitments to have recomputed, and what a verifier needs.

    Sampled rather than exhaustive - that is the whole design; checking
    everything doubles the cost of the pool. Sampled *pseudo-randomly from a
    seed* so the same question asked twice gets the same answer, which makes
    this testable and makes a challenge idempotent if a verifier retries.

    **Only steps whose weights still exist can be challenged**, and that is
    a real constraint rather than a simplification. A LoRA adapter changes
    every step, so recomputing step 7 needs the weights as they were at step
    7; the pool keeps a checkpoint every 20 steps or more (T14b) and an outer sync every 20,
    not one per step. A commitment at a step nobody can reconstruct is a
    claim nobody can check, so it is not offered as a challenge and is not
    counted as unverified either - it is simply not evidence.
    """
    if q.store is None:
        return []
    rows = [
        r for r in q.store.commitments(job.job_id, unchecked_only=True)
        if _reconstructable(q, job, int(r["step"]))
    ]
    if not rows:
        return []
    rng = random.Random(f"{job.job_id}:{seed}")
    rng.shuffle(rows)
    out = []
    for row in rows[:limit]:
        claim = json.loads(row["claim"])
        stage = job.progress.stages.get(row["node_id"])
        out.append({
            "job_id": job.job_id,
            "node_id": row["node_id"],
            "step": int(row["step"]),
            "microbatch": int(row["microbatch"]),
            "layers": claim["layers"],
            "dtype": claim["dtype"],
            # The positions to look at, and **not** the values there.
            # A challenge carrying the committed values would let a verifier
            # echo them back and pass everything without computing anything,
            # which is the cheapest possible way to be a useless verifier.
            "indices": claim["indices"],
            "count": claim["count"],
            # The windows the claim says it read, which the verifier reads
            # too rather than rebuilding a stream a lease made (D20).
            "windows": claim.get("windows", []),
            "corpus": claim.get("corpus", ""),
            "width": claim.get("width", 0),
            # What weights to load. The verifier fetches this checkpoint
            # rather than guessing, because "the current adapter" is a
            # different model from the one that produced the claim.
            "weights_at": _checkpoint_at(q, job, int(row["step"])),
            # Which shard the tokens come from. Groups train disjoint slices
            # of the corpus (#31), so a verifier reading the wrong group's
            # shard recomputes a different microbatch and condemns honest
            # work.
            "group_id": stage.group_id if stage else 0,
            "groups": job.plan.num_groups if job.plan else 1,
            "model_name": job.model_name,
            "microbatches": job.microbatches,
            "batch": job.batch,
            "seq_len": job.seq_len,
            # Parsed, and None when there is none - the same shape the
            # assignment uses. Handing the raw string across would send
            # `--dataset ""` to a verifier, which then tries to parse an
            # empty spec instead of falling back to the smoke corpus the
            # claimant actually trained on.
            "dataset": json.loads(job.dataset) if job.dataset else None,
            # The job's, which a verifier must build the same adapter with
            # to reproduce the claim (T9).
            "lora_rank": job.lora_rank,
            "lora_alpha": job.lora_alpha,
        })
    return out

def _reconstructable(q: JobQueue, job: Job, step: int) -> bool:
    return _checkpoint_at(q, job, step) >= 0

def _checkpoint_at(q: JobQueue, job: Job, step: int) -> int:
    """The weights `step` ran on, by the step the pool holds them under, or -1.

    Only those, exactly (D20): recomputed on any other weights an honest
    stage's activation differs, the check fails and its credit is refused.
    An outer sync's step is the next to run, and so is a frozen
    checkpoint's since T18, so either at `step` is what `step` ran on. One
    further back is a model the weights have moved on from, and a claim
    with neither is not challenged. A file frozen before T18 is labelled
    with the step done, so its claim goes unchallenged rather than wrongly
    challenged, which is the safe side.

    The frozen step is read without its file, which is the whole model for
    a full-weight job, once per unchecked commitment and under the lock.
    """
    if q.store is None:
        return -1
    if job.sync_every > 0 and step > 0 and step % job.sync_every == 0:
        state = q.store.sync_meta(job.job_id)
        if state is not None and int(state["outer_step"]) * job.sync_every == step:
            return step
    if q.store.resume_step(job.job_id, "adapter") == step:
        return step
    return -1

def record_verdict(
    q: JobQueue, job: Job, node_id: str, step: int, microbatch: int,
    got: Evidence, by: str = "",
) -> Verdict:
    """Check what a verifier reported against what was claimed, and store it."""
    if q.store is None:
        raise AdapterError("this orchestrator has no store; nothing can be checked")
    rows = [
        r for r in q.store.commitments(job.job_id, node_id)
        if int(r["step"]) == step and int(r["microbatch"]) == microbatch
    ]
    if not rows:
        raise AdapterError(
            f"no commitment from {node_id} for step {step} microbatch {microbatch}"
        )
    claim = Commitment.from_json(json.loads(rows[0]["claim"]), node_id=node_id)
    verdict = check_against(claim, got)
    q.store.record_verdict(
        job.job_id, node_id, step, microbatch, verdict.ok, verdict.reason
    )
    audit().info(
        "arithmetic spot-check",
        job_id=job.job_id, node_id=node_id, step=step, microbatch=microbatch,
        ok=verdict.ok, checked_by=by, reason=verdict.reason,
        layers=[claim.layer_start, claim.layer_end],
    )
    if not verdict.ok:
        log.warning(
            "a stage's arithmetic did not check out",
            job_id=job.job_id, node_id=node_id, step=step,
            microbatch=microbatch, reason=verdict.reason,
        )
    return verdict

def spot_check_results(q: JobQueue, job: Job) -> dict[str, dict[str, int]]:
    """Per node: how many of its claims were checked, and how many held.

    Three states per commitment and this keeps them apart. A node with no
    checked commitments is not a node that failed - it is a node nobody
    looked at, and a ledger that cannot tell those apart is the one D14
    already had.
    """
    if q.store is None:
        return {}
    out: dict[str, dict[str, int]] = {}
    for row in q.store.commitments(job.job_id):
        got = out.setdefault(
            row["node_id"], {"claimed": 0, "checked": 0, "passed": 0}
        )
        got["claimed"] += 1
        if row["checked"] is None:
            continue
        got["checked"] += 1
        got["passed"] += int(row["checked"])
    return out

def verification_work(q: JobQueue, limit: int = 1, seed: int = 0) -> list[dict[str, Any]]:
    """Challenges across every running job, for an idle anchor to pick up.

    Pool-wide rather than per job, because a verifier does not know which
    jobs exist and should not have to ask about each one. Terminal jobs are
    skipped: their credit is already settled, and re-litigating a payment
    made an hour ago is a different feature from spot-checking a run.
    """
    out: list[dict[str, Any]] = []
    for job in reversed(list(q._jobs.values())):
        if job.state in TERMINAL:
            continue
        for one in challenges(q, job, limit, seed):
            out.append(one)
            if len(out) >= limit:
                return out
    return out
