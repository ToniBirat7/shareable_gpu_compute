"""job_evals: JobQueue methods moved out of jobs.py (W25).

Each is a function of the queue, called through a thin method on `JobQueue`
that holds its lock, or directly by another function here that already does.
"""

from __future__ import annotations

import time
from typing import Any

from daemon.evals.evaluator import MicroEvalReport, evaluate_problem
from daemon.scheduler.failure import NodeHealth
from daemon.scheduler.jobs import (  # noqa: E402
    Job,
    JobNotDoneError,
    JobQueue,
    JobState,
    NotJobMemberError,
    eval_bytes,
    log,
)


def record_eval(
    q: JobQueue,
    job_id: str,
    node_id: str,
    *,
    eval_loss: float | None = None,
    perplexity: float | None = None,
    benchmarks: dict[str, Any] | None = None,
    micro_eval: MicroEvalReport | None = None,
    diverged: bool = False,
) -> Job:
    """Record post-training evaluation metrics from a participant worker."""
    job = q._jobs.get(job_id)
    if job is None:
        raise KeyError(f"no job {job_id}")
    if not job.is_member(node_id):
        raise NotJobMemberError(f"{node_id} was not a member of job {job_id}")
    if job.state is not JobState.DONE:
        raise JobNotDoneError(f"job {job_id} is in state {job.state}, must be done to record eval")
    if job.evaluator != node_id:
        # As `report_eval_failure`: any member wrote the job's evaluation,
        # and could again after the real one (input review, 2026-11-09).
        raise NotJobMemberError(f"{node_id} is not the designated evaluator for job {job_id}")

    benchmarks = benchmarks or {}
    accuracy: float | None = None
    if "micro_eval" in benchmarks and isinstance(benchmarks["micro_eval"], dict):
        accuracy = benchmarks["micro_eval"].get("accuracy")
    elif "accuracy" in benchmarks and isinstance(benchmarks["accuracy"], (int, float)):
        accuracy = float(benchmarks["accuracy"])

    job.eval_loss = eval_loss
    job.eval_perplexity = perplexity
    job.eval_accuracy = accuracy
    job.eval_benchmarks = benchmarks
    job.evaluator = None
    job.eval_candidates = []

    prob = evaluate_problem(
        eval_loss=eval_loss,
        perplexity=perplexity,
        micro_eval=micro_eval,
        diverged=diverged,
    )
    if prob:
        job.problem = {"reason": job.reason, **prob}
        if prob["code"] not in job.warnings:
            job.warnings = (*job.warnings, prob["code"])

    q._persist(job)
    return job

# ───────────────────────── evaluation runner ─────────────────────────

def evaluators(q: JobQueue) -> set[str]:
    """Nodes currently acting as post-training evaluators for finished jobs."""
    out: set[str] = set()
    for job in q._jobs.values():
        if job.state is JobState.DONE:
            _check_evaluator_health(q, job)
            if job.evaluator and not job.eval_benchmarks and not job.eval_unavailable:
                out.add(job.evaluator)
    return out

def _select_eval_candidates(q: JobQueue, job: Job) -> list[str]:
    """Candidate nodes among job members, sorted Tier 1 first, fitting forward memory."""
    member_nodes = sorted(list(job.progress.stages.keys()))
    if not member_nodes:
        return []

    total_eval_bytes = eval_bytes(job)

    eligible: list[tuple[int, str]] = []
    for nid in member_nodes:
        rep = q.registry.report(nid)
        if rep is None:
            continue
        if (job.tier1_only or job.dataset_privacy != "public") and rep.tier != 1:
            continue
        # Fit by total VRAM: free VRAM right after a job is still the trainer's.
        total_vram = rep.vram_total_gb if (rep.vram_total_gb and rep.vram_total_gb > 0) else rep.vram_free_gb
        if total_vram * 1e9 < total_eval_bytes:
            continue
        eligible.append((rep.tier, nid))

    eligible.sort(key=lambda x: (x[0], x[1]))
    return [nid for _, nid in eligible[:2]]

def _eval_deadline_seconds(q: JobQueue, job: Job, node_id: str) -> float:
    """Deadline computed from work (items x choices + held-out windows at measured rate with floor)."""
    from daemon.evals.evaluator import load_micro_eval_questions

    questions = load_micro_eval_questions()
    benchmark_forwards = sum(len(q.get("choices", ())) for q in questions)
    work_items = benchmark_forwards + max(1, job.eval_batches)
    sp = job.progress.stages.get(node_id)
    step_s = (sp.ms / 1000.0) if (sp is not None and sp.ms > 0) else 0.1
    forward_s = max(0.01, step_s / 3.0)
    compute_s = work_items * forward_s * 3.0
    load_budget_s = 120.0
    return max(180.0, compute_s + load_budget_s)

def _init_job_eval(q: JobQueue, job: Job, now: float | None = None) -> None:
    """Select up to two candidates for post-training evaluation and assign the first."""
    if job.eval_benchmarks or job.eval_unavailable:
        return
    t = time.time() if now is None else now
    candidates = _select_eval_candidates(q, job)
    if not candidates:
        job.eval_unavailable = "no machine could finish the evaluation"
        job.evaluator = None
        job.eval_candidates = []
        q._persist(job)
        return

    job.eval_candidates = candidates
    job.evaluator = candidates[0]
    job.evaluator_assigned_at = t
    job.eval_deadline = t + _eval_deadline_seconds(q, job, candidates[0])
    log.info(
        "evaluator assigned",
        job_id=job.job_id,
        evaluator=job.evaluator,
        candidates=job.eval_candidates,
        deadline_s=round(job.eval_deadline - t, 1),
    )
    q._persist(job)

def _check_evaluator_health(q: JobQueue, job: Job) -> None:
    """Check evidence of evaluator failure and advance to the next candidate."""
    if job.state is not JobState.DONE or not job.evaluator or job.eval_benchmarks or job.eval_unavailable:
        return
    t = time.time()

    failed = False
    reason = ""

    rep = q.registry.report(job.evaluator)
    if rep is None:
        failed = True
        reason = f"{job.evaluator} departed registry"
    elif q.registry.detector.status(job.evaluator) is NodeHealth.DRAINING:
        failed = True
        reason = f"{job.evaluator} heartbeat draining"
    elif job.eval_deadline > 0 and t > job.eval_deadline:
        failed = True
        reason = f"{job.evaluator} exceeded deadline"

    if failed:
        log.warning("evaluator failed", job_id=job.job_id, node_id=job.evaluator, reason=reason)
        remaining = [c for c in job.eval_candidates if c != job.evaluator]
        if remaining:
            job.eval_candidates = remaining
            job.evaluator = remaining[0]
            job.evaluator_assigned_at = t
            job.eval_deadline = t + _eval_deadline_seconds(q, job, remaining[0])
            log.info("advanced to fallback evaluator", job_id=job.job_id, evaluator=job.evaluator)
            q._persist(job)
        else:
            job.evaluator = None
            job.eval_candidates = []
            job.eval_unavailable = "no machine could finish the evaluation"
            log.warning("all eval candidates failed", job_id=job.job_id)
            q._persist(job)

def report_eval_failure(q: JobQueue, job_id: str, node_id: str, reason: str) -> Job:
    """Worker reported an evaluation failure; advance to next candidate or mark unavailable."""
    job = q._jobs.get(job_id)
    if job is None:
        raise KeyError(job_id)
    if job.state is not JobState.DONE:
        raise JobNotDoneError(f"job {job_id} is in state {job.state.value}, not done")
    if job.evaluator != node_id:
        raise NotJobMemberError(f"{node_id} is not the designated evaluator for job {job_id}")

    log.warning("evaluator reported failure", job_id=job.job_id, node_id=node_id, reason=reason)
    remaining = [c for c in job.eval_candidates if c != node_id]
    t = time.time()
    if remaining:
        job.eval_candidates = remaining
        job.evaluator = remaining[0]
        job.evaluator_assigned_at = t
        job.eval_deadline = t + _eval_deadline_seconds(q, job, remaining[0])
        log.info("advanced to fallback evaluator", job_id=job.job_id, evaluator=job.evaluator)
        q._persist(job)
    else:
        job.evaluator = None
        job.eval_candidates = []
        job.eval_unavailable = "no machine could finish the evaluation"
        log.warning("all eval candidates failed", job_id=job.job_id)
        q._persist(job)
    return job

def eval_unavailable(q: JobQueue, job: Job, why: str) -> None:
    """No machine can evaluate `job`, and `why`. Under the lock and through
    `_persist`, which the route that found out did by hand outside it (D19)."""
    job.evaluator = None
    job.eval_candidates = []
    job.eval_unavailable = why
    q._persist(job)

def eval_assignment_for(q: JobQueue, node_id: str) -> Job | None:
    """The job for which node_id is currently the designated evaluator."""
    for job in reversed(list(q._jobs.values())):
        if job.state is JobState.DONE:
            _check_evaluator_health(q, job)
            if job.evaluator == node_id and not job.eval_benchmarks and not job.eval_unavailable:
                return job
    return None
