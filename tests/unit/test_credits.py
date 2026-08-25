"""Tests for D14 credit metering.

D14 is a decision about incentives before it is one about arithmetic: a node that
joins a group and leaves mid-step stalled everyone else in it, so per-second
accrual pays exactly the behaviour that hurts the pool most. Accrual here is per
unit of work that finished.

The other thing worth pinning is what "verified" is allowed to mean. Nothing
recomputes a microbatch, so nothing can check the arithmetic. What can be checked
is whether a stage's claim matches the group that ran beside it, and the two must
not be confused in the data.
"""

from __future__ import annotations

from daemon.accounting.credits import (
    FLOPS_PER_CREDIT,
    FLOPS_PER_PARAM_PER_TOKEN,
    corroborated_steps,
    meter,
    stage_params,
)
from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import JobQueue, JobState
from daemon.scheduler.topology import ModelProfile

GB = 1_000_000_000


def model(layers: int = 16, layer_gb: float = 1.8) -> ModelProfile:
    """Heavy enough to need every stage of a four-machine pool.

    16 x 1.8 GB is 28.8 GB against 30 GB of usable VRAM across four 8 GB peers.
    The weight used not to matter: the solver floored every plan at four stages
    whatever the model. Now the size is what decides the depth, and everything
    in this file is about behaviour across several stages.
    """
    n = int(layer_gb * GB)
    return ModelProfile(
        name="test-model", hidden_size=2048,
        per_layer_bytes=tuple([n] * layers), per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0, lm_head_bytes=0,
    )


def pool(n: int = 4, upto: float = 300.0) -> WorkerRegistry:
    reg = WorkerRegistry()
    ids = [f"lab{i}" for i in range(n)]
    for i, node in enumerate(ids):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{10 + i}"),
            at=0.0,
        )
    t = 0.0
    while t < upto:
        t += 30.0
        for node in ids:
            reg.heartbeat(node, at=t)
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, 25.0)
    return reg


def run(steps: int = 24, tokens_per_step: int = 1024, submitter: str | None = "lab0"):
    reg = pool()
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model(), submitter_id=submitter), now=300.0)
    nodes = [s.node_id for s in job.progress.stages.values()]
    for n in nodes:
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 2, "tokens_per_step": tokens_per_step},
            {"event": "done", "steps": steps},
        ], at=300.0)
    return q, job, nodes


# ───────────────────────── the meter ─────────────────────────


def test_credit_follows_finished_work_not_time_attached():
    q, job, nodes = run(steps=24)
    earned = [e for e in q.credit_entries(job.job_id) if e.kind == "earned"]
    assert len(earned) == len(nodes)
    assert all(e.credits > 0 for e in earned)
    assert all(e.microbatches == 24 * 2 for e in earned)


def test_twice_the_steps_is_twice_the_credit():
    """The unit is work, so it has to be linear in work."""
    a = sum(e.credits for e in run(steps=10)[0].credit_entries() if e.kind == "earned")
    b = sum(e.credits for e in run(steps=20)[0].credit_entries() if e.kind == "earned")
    assert b == 2 * a


def test_a_stage_holding_more_layers_earns_more():
    """FLOPs, not GPU-seconds. A stage holding twice the parameters did twice the
    arithmetic for the same wall clock."""
    q, job, _ = run()
    by_node = {e.node_id: e for e in q.credit_entries(job.job_id) if e.kind == "earned"}
    spans = {s.node_id: s.num_layers for g in job.plan.groups for s in g.stages}
    big = max(spans, key=lambda n: spans[n])
    small = min(spans, key=lambda n: spans[n])
    if spans[big] != spans[small]:
        assert by_node[big].credits > by_node[small].credits


def test_the_arithmetic_is_the_documented_6nd():
    q, job, _ = run(steps=10, tokens_per_step=512)
    e = next(x for x in q.credit_entries(job.job_id) if x.kind == "earned")
    span = next(
        (s.layer_start, s.layer_end)
        for g in job.plan.groups for s in g.stages if s.node_id == e.node_id
    )
    expect = FLOPS_PER_PARAM_PER_TOKEN * stage_params(job, *span) * 10 * 512
    assert e.flops == expect
    assert e.credits == expect / FLOPS_PER_CREDIT


def test_a_job_nobody_worked_on_produces_no_entries():
    """An empty ledger says nothing happened. A ledger of zeroes says something
    happened and was worthless, which is a different and false claim."""
    reg = pool()
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=300.0)
    assert q.settle(job, at=1.0) == []


# ───────────────────────── what verified means ─────────────────────────


def test_a_stage_is_credited_for_what_its_group_corroborates():
    q, job, nodes = run(steps=24)
    liar = job.progress.stages[nodes[1]]
    liar.steps = 500
    entries = meter(job, at=1.0)
    by_node = {e.node_id: e for e in entries if e.kind == "earned"}
    assert by_node[nodes[1]].microbatches == 24 * liar.microbatches
    assert by_node[nodes[1]].verified is False
    assert by_node[nodes[0]].verified is True


def test_one_crashed_stage_does_not_zero_its_group():
    """The median, not the minimum. A stage that died at step 2 must not wipe
    out the earnings of the three that ran to the end beside it."""
    q, job, nodes = run(steps=24)
    job.progress.stages[nodes[0]].steps = 2
    agreed = corroborated_steps(job)
    assert agreed[nodes[-1]][0] == 24
    assert agreed[nodes[0]] == (2, False)


def test_the_ledger_sums_to_zero_when_there_is_a_submitter():
    """Every job debits its submitter exactly what it credited the pool. A
    non-zero total means an entry was written without its counterpart."""
    q, job, _ = run()
    assert sum(e.credits for e in q.credit_entries(job.job_id)) == 0.0


def test_a_job_with_no_submitter_still_credits_the_workers():
    q, job, nodes = run(submitter=None)
    entries = q.credit_entries(job.job_id)
    assert {e.kind for e in entries} == {"earned"}
    assert len(entries) == len(nodes)


# ───────────────────────── settlement ─────────────────────────


def test_settlement_runs_once_however_often_it_is_asked():
    q, job, _ = run()
    before = len(q.credit_entries(job.job_id))
    q.settle(job, at=2.0)
    q.settle(job, at=3.0)
    assert len(q.credit_entries(job.job_id)) == before


def test_a_failed_run_is_still_paid_for_the_steps_it_finished():
    """D14 meters completed micro-batches. Twenty of twenty-four steps is twenty
    steps of real work, however the run ended."""
    reg = pool()
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0)
    for n in [s.node_id for s in job.progress.stages.values()]:
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 256},
            {"event": "step", "step": 19},
        ], at=300.0)
    q.mark_failed(job, "a stage stopped reporting")
    assert job.state is JobState.FAILED
    earned = [e for e in q.credit_entries(job.job_id) if e.kind == "earned"]
    assert earned and all(e.microbatches == 20 for e in earned)


def test_balances_report_verified_credit_separately():
    """They answer different questions. The balance is what the pool owes; the
    verified share is how much of it another machine corroborated."""
    q, job, nodes = run()
    rows = {r["node_id"]: r for r in q.balances()}
    assert rows[nodes[2]]["balance"] == rows[nodes[2]]["verified_credits"]
