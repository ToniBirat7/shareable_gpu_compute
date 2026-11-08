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

import dataclasses

import pytest

from daemon.accounting.credits import (
    FLOPS_PER_CREDIT,
    FLOPS_PER_PARAM_PER_TOKEN,
    INSUFFICIENT_CREDIT,
    MAX_OVERDRAFT_CREDITS,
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


def sized(job, microbatches: int = 2, tokens_per_step: int = 1024):
    """Give `job` the sizes its stages report: the meter pays the job's own."""
    job.batch, job.microbatches, job.seq_len = 1, microbatches, tokens_per_step // microbatches
    return job


def run(steps: int = 24, tokens_per_step: int = 1024, submitter: str | None = "lab0"):
    reg = pool()
    q = JobQueue(reg)
    job = sized(q.plan(q.submit("m", model(), submitter_id=submitter), now=300.0), 2, tokens_per_step)
    job.steps = max(job.steps, steps)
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


def test_a_step_of_several_updates_is_paid_as_several():
    """D35. A fast group takes more than one optimizer update a step, each on
    its own batch, so a step is that many steps' worth of tokens. Corroborated
    like the step count: no stage is paid for more than its group's median."""
    reg = pool()
    q = JobQueue(reg)
    job = sized(q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0))
    nodes = [s.node_id for s in job.progress.stages.values()]
    for i, n in enumerate(nodes):
        # Ten steps at three updates each; one stage claims four a step.
        per_step = 4 if i == 0 else 3
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 2, "tokens_per_step": 1024},
            *[{"event": "step", "step": s, "ms": 90.0, "updates": per_step} for s in range(10)],
            {"event": "done", "steps": 10},
        ], at=300.0)
    earned = {e.node_id: e for e in q.credit_entries(job.job_id) if e.kind == "earned"}
    assert all(e.microbatches == 30 * 2 for e in earned.values()), earned
    base = sum(e.credits for e in run(steps=10)[0].credit_entries() if e.kind == "earned")
    assert sum(e.credits for e in earned.values()) == pytest.approx(3 * base)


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
        # Every step, as a trainer reports them: what a stage ran is counted
        # from its first report to its last.
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 256},
            *({"event": "step", "step": k} for k in range(20)),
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


# ───────────────── the ledger across a restart (#5) ─────────────────


def _settled_run(store, steps: int = 24):
    """One job, worked on and settled, against a real store."""
    q = JobQueue(pool(), store)
    job = q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0)
    for n in [s.node_id for s in job.progress.stages.values()]:
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 2, "tokens_per_step": 1024},
            {"event": "done", "steps": steps},
        ], at=300.0)
    q.settle(job)
    return q, job


def test_the_ledger_survives_an_orchestrator_restart(tmp_path):
    """A wallet nobody can restart is a receipt, not a wallet.

    Entries reach the store as they are settled, and `_restore` reads them back -
    but every reader goes through `JobQueue.balances()`, which sums
    `self._credits` in memory. If the restore ever stopped populating that list
    the endpoints would report an empty pool with a full `credits` table behind
    them, and the first sign would be a node saying it had not been paid.
    """
    from daemon.store.sqlite import Store

    db = tmp_path / "o.db"
    before, job = _settled_run(Store(db))
    assert before.balances(), "the fixture settled nothing"

    # A new process against the same file.
    after = JobQueue(pool(), Store(db))
    assert after.balances() == before.balances()
    assert len(after.credit_entries()) == len(before.credit_entries())


def test_a_restart_does_not_pay_a_finished_job_twice(tmp_path):
    """`settled` is not persisted as a column - it is derived on restore from
    whether the job has entries against it. Losing that derivation pays every
    finished job again on every restart, which is the one arithmetic error in a
    ledger that compounds."""
    from daemon.store.sqlite import Store

    db = tmp_path / "o.db"
    before, job = _settled_run(Store(db))
    paid = before.balances()

    after = JobQueue(pool(), Store(db))
    restored = after.get(job.job_id)
    assert restored is not None and restored.settled, "the job came back unsettled"

    assert after.settle(restored) == [], "settlement ran a second time"
    assert after.balances() == paid


def test_the_two_ways_of_asking_for_a_balance_agree(tmp_path):
    """`Store.balances()` sums the table in SQL; `JobQueue.balances()` sums the
    same entries in Python, and every caller uses the second. Two
    implementations of one number with nothing comparing them is the shape this
    project keeps finding at the wrong moment - the pool's own reachability
    matrix and the connection pool against uvicorn's keep-alive were both this.

    They are allowed to differ in rounding, and in nothing else.
    """
    from daemon.store.sqlite import Store

    db = tmp_path / "o.db"
    q, _ = _settled_run(Store(db))

    in_memory = {r["node_id"]: r for r in q.balances()}
    assert q.store is not None
    in_sql = {r["node_id"]: r for r in q.store.balances()}

    assert set(in_memory) == set(in_sql), "the two disagree about who was paid"
    for node, mem in in_memory.items():
        sql = in_sql[node]
        assert mem["entries"] == sql["entries"], node
        assert mem["microbatches"] == sql["microbatches"], node
        assert mem["balance"] == round(float(sql["balance"]), 6), node
        assert mem["verified_credits"] == round(float(sql["verified_credits"]), 6), node
        assert mem["refused"] == sql["refused"], node


def test_a_refused_stage_is_counted_in_both_balances(tmp_path):
    """A stage whose arithmetic spot-check failed is paid nothing (#33), and
    its balance row read like a machine with nothing to verify: 0 of 0, drawn
    "all" verified, beside a refusal it never mentioned (U32). Both sums count
    the refusals, and agree on them."""
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(tmp_path / "o.db"))
    job = q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0)
    nodes = [s.node_id for s in job.progress.stages.values()]
    # Before the reports: the last one finishes the run, which settles it.
    q.spot_check_results = lambda _job: {nodes[0]: {"claimed": 1, "checked": 1, "passed": 0}}
    for n in nodes:
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 2, "tokens_per_step": 1024},
            {"event": "done", "steps": 24},
        ], at=300.0)
    q.settle(job)

    assert q.store is not None
    in_memory = {r["node_id"]: r for r in q.balances()}
    in_sql = {r["node_id"]: r for r in q.store.balances()}
    assert in_memory[nodes[0]]["refused"] == in_sql[nodes[0]]["refused"] == 1
    assert in_memory[nodes[1]]["refused"] == in_sql[nodes[1]]["refused"] == 0


# ───────────────── D22: the overdraft floor ─────────────────


def test_the_estimate_is_the_same_arithmetic_the_meter_charges():
    """An estimate derived any other way drifts from the bill, and then a job
    admitted as affordable settles as unaffordable.

    Two factors are easy to leave out of `6ND` and both are large. A step is
    `batch x seq_len x microbatches` tokens, not `batch x seq_len` - the trainer
    reports 12,288 on a run with `batch 3`, `seq 1024`, `microbatches 4`. And the
    submitter pays every stage of *every group*, because G groups do G times the
    work in the same number of steps. Together they understated a live 1000-step
    run sevenfold: 6.7 credits against the 46.4 the meter charged.
    """
    from daemon.accounting.credits import estimate_credits

    reg = pool()
    q = JobQueue(reg)
    job = q.plan(
        q.submit("m", model(), submitter_id="lab0",
                 steps=24, batch=2, seq_len=512, microbatches=2),
        now=300.0,
    )
    assert job.plan is not None
    predicted = estimate_credits(job, job.plan)

    # The trainer's `tokens_per_step` is the product of the three, which is what
    # makes the estimate and the bill the same arithmetic on the same run.
    for n in [s.node_id for s in job.progress.stages.values()]:
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": job.microbatches,
             "tokens_per_step": job.batch * job.seq_len * job.microbatches},
            {"event": "done", "steps": job.steps},
        ], at=300.0)

    spent = [e for e in q.credit_entries(job.job_id) if e.kind == "spent"]
    assert spent, "the job debited nobody"
    assert predicted == -spent[0].credits


def test_micro_batches_and_groups_both_multiply_the_bill():
    """The two the proposed formula omitted, asserted separately so a
    regression says which one came back."""
    from daemon.accounting.credits import estimate_credits

    _, job, _ = run()
    assert job.plan is not None
    job.steps, job.batch, job.seq_len, job.microbatches = 100, 2, 512, 1
    base = estimate_credits(job, job.plan)

    job.microbatches = 4
    assert estimate_credits(job, job.plan) == base * 4

    job.microbatches = 1
    if len(job.plan.groups) > 1:
        narrower = dataclasses.replace(job.plan, groups=job.plan.groups[:1])
        assert estimate_credits(job, job.plan) > estimate_credits(job, narrower)


def test_a_submitter_past_the_overdraft_floor_is_refused():
    """The wallet's whole point. Credits were metered, recorded, restored and
    displayed, and nothing ever declined a job - the ledger sums to zero with a
    submitter, so the debit was always recorded and never enforced."""
    reg = pool()
    q = JobQueue(reg, max_overdraft=1.0)
    job = q.plan(q.submit("m", model(), submitter_id="broke"), now=300.0)
    assert job.state is JobState.REJECTED
    assert INSUFFICIENT_CREDIT in job.reason
    assert "overdraft floor" in job.reason


def test_the_floor_is_an_overdraft_not_a_prepay():
    """A new submitter has no entries at all and must still be able to run
    something. Strict prepay is the option that leaves a student unable to run
    anything until somebody grants them credit; the floor exists so the first
    job does not need a grant."""
    reg = pool()
    q = JobQueue(reg, max_overdraft=MAX_OVERDRAFT_CREDITS)
    assert q.balance_of("newcomer") == 0.0
    job = q.plan(q.submit("m", model(), submitter_id="newcomer"), now=300.0)
    assert job.state is JobState.PLANNED, job.reason


def test_an_anonymous_job_is_unmetered_and_so_unguarded():
    """`meter` debits nobody without a `submitter_id`, so there is no balance to
    check. Refusing one would block the smoke tests and lab infrastructure that
    run without an identity, for a debt that is never incurred."""
    reg = pool()
    q = JobQueue(reg, max_overdraft=0.0)
    job = q.plan(q.submit("m", model(), submitter_id=None), now=300.0)
    assert job.state is JobState.PLANNED, job.reason


# ───────────── what a stage ran, not where it stopped (2026-09-30) ─────────────


def test_a_stage_that_resumed_is_paid_for_the_steps_it_ran():
    """The pilot rehearsal paid a laptop 157 microbatches for about 45 steps:
    credit counted from step 0, and the laptop had joined at step 110."""
    reg = pool()
    q = JobQueue(reg)
    job = sized(q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0), 1, 256)
    job.steps = 200
    for n in [s.node_id for s in job.progress.stages.values()]:
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 256},
            *({"event": "step", "step": k} for k in range(110, 155)),
        ], at=300.0)
    q.mark_failed(job, "stopped")
    earned = [e for e in q.credit_entries(job.job_id) if e.kind == "earned"]
    assert earned and all(e.microbatches == 45 for e in earned)


def test_a_re_plan_pays_the_stages_it_replaces(tmp_path):
    """Every morning wake re-plans the job, and the stages it replaced were
    never paid: a laptop that trained through two rehearsal days earned
    nothing. They are paid for what they ran, once, and a restart does not
    bring them back to be paid again."""
    from daemon.store.sqlite import Store

    reg = pool()
    store = Store(tmp_path / "c.db")
    q = JobQueue(reg, store)
    job = sized(q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0), 1, 256)
    job.steps = 100
    first = [s.node_id for s in job.progress.stages.values()]
    for n in first:
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 256},
            *({"event": "step", "step": k} for k in range(30)),
        ], at=300.0)
    q.plan(job, now=310.0)                       # what a wake does
    paid = {e.node_id: e.microbatches for e in q.credit_entries(job.job_id)
            if e.kind == "earned"}
    assert paid == {n: 30 for n in first}
    assert all(s.first_step < 0 for s in job.progress.stages.values()), "fresh stages"
    rows = {r["node_id"] for r in store._db.execute(
        "SELECT node_id FROM stages WHERE job_id = ?", (job.job_id,)).fetchall()}
    assert rows <= set(job.progress.stages), "a paid stage would come back after a restart"


def test_a_restart_does_not_call_a_running_job_paid_for_a_machine_that_left(tmp_path):
    """`settled` was derived from any entry against the job, and a running
    job is paid for each machine that leaves it: after a restart its final
    settlement paid nobody and charged nobody (review, 2026-11-08)."""
    from daemon.store.sqlite import Store

    db = tmp_path / "o.db"
    q = JobQueue(pool(), Store(db))
    job = q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0)
    nodes = sorted(job.progress.stages)
    for n in nodes:
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 2, "tokens_per_step": 1024},
            {"event": "step", "step": 9},
        ], at=300.0)
    assert q.settle_departed(job, [nodes[0]], at=300.0)
    assert not job.settled

    restored = JobQueue(pool(), Store(db)).get(job.job_id)
    assert restored is not None and not restored.settled


# ───────────────── what a worker cannot claim (review, 2026-11-08) ─────────────────


def _worked(q, job, said):
    """Every stage reports `said(node, index)`."""
    for i, n in enumerate([s.node_id for s in job.progress.stages.values()]):
        q.record_progress(job, n, said(n, i), at=300.0)


def test_a_stage_is_paid_at_the_rate_the_job_sets_not_the_one_it_reports():
    """`tokens_per_step` and `microbatches` came from the trainer's own `ready`
    event: a laptop saying 2**62 was paid 2.9e18 credits and its submitter
    sent to -2.9e18, refused every job after. The coordinator knows both."""
    q = JobQueue(pool())
    job = q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0)
    _worked(q, job, lambda n, i: [
        {"event": "ready", "microbatches": 2**62 if i == 0 else job.microbatches,
         "tokens_per_step": 2**62 if i == 0 else 1},
        {"event": "done", "steps": 10},
    ])
    earned = {e.node_id: e for e in q.credit_entries(job.job_id) if e.kind == "earned"}
    per_step = job.batch * job.seq_len * job.microbatches
    for e in earned.values():
        span = next((s.layer_start, s.layer_end) for g in job.plan.groups
                    for s in g.stages if s.node_id == e.node_id)
        assert e.flops == FLOPS_PER_PARAM_PER_TOKEN * stage_params(job, *span) * 10 * per_step
        assert e.microbatches == 10 * job.microbatches


def test_no_stage_is_paid_past_the_jobs_own_steps_or_its_update_rate():
    """A one-stage group's median is its own claim, and a jump from step 0 to
    10**9 with 10**9 updates was paid two billion updates on a 24-step job."""
    q = JobQueue(pool())
    job = q.plan(q.submit("m", model(), submitter_id="lab0", steps=24), now=300.0)
    _worked(q, job, lambda n, i: [
        {"event": "ready", "tokens_per_step": 1},
        {"event": "step", "step": 0, "ms": 90.0},
        {"event": "step", "step": 10**9, "ms": 90.0, "updates": 10**9},
    ])
    from daemon.scheduler.rates import RATE_CAP

    entries = meter(job, at=1.0)
    assert entries
    for e in entries:
        if e.kind == "earned":
            assert e.microbatches <= 24 * RATE_CAP * job.microbatches, e


def test_a_two_stage_group_is_paid_what_both_stages_ran():
    """The median of two claims is their mean: a liar at step 1,000,000 beside
    an honest stage at 24 had both paid 500,012 steps."""
    q, job, nodes = run(steps=24)
    first, second = nodes[0], nodes[1]
    for n in nodes[2:]:
        del job.progress.stages[n]
    for sp in job.progress.stages.values():
        sp.group_id = 0
    job.steps = 2_000_000
    job.progress.stages[second].steps = 1_000_000
    agreed = corroborated_steps(job)
    assert agreed[first] == (24, True)
    assert agreed[second] == (24, False)


def test_a_settlement_the_store_did_not_take_is_not_marked_paid(tmp_path):
    """`settled` was set and the entries kept in memory before the store write:
    one that raised left a job paid in memory and unpaid on disk, and after a
    restart nothing settled it again (review, 2026-11-08)."""
    from daemon.store.sqlite import Store

    store = Store(tmp_path / "o.db")
    q = JobQueue(pool(), store)
    job = q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0)

    def full(_entries):
        raise OSError("database or disk is full")

    real = store.add_credit_entries
    store.add_credit_entries = full
    # The last stage's `done` finishes the job, and finishing settles it.
    with pytest.raises(OSError):
        _worked(q, job, lambda n, i: [{"event": "ready", "tokens_per_step": 1},
                                      {"event": "done", "steps": 5}])
    assert job.state is JobState.DONE
    assert not job.settled and not q.credit_entries(job.job_id)
    store.add_credit_entries = real
    # And the restart that follows pays it, where nothing used to again.
    again = JobQueue(pool(), store)
    assert again.get(job.job_id).settled
    assert {e.kind for e in again.credit_entries(job.job_id)} == {"earned", "spent"}
