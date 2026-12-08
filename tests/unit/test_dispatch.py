"""Tests for the dispatcher loop.

The question that shapes this file is when a plan may be moved. Re-planning a
job nobody has picked up costs nothing. Re-planning one whose worker is already
loading weights strands that worker on layers no one will send activations to,
and it will not complain, because a stage loading a model reports nothing for a
cold minute either way.
"""

from __future__ import annotations

import time

import pytest

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.dispatch import Dispatcher, _at_a_sync_boundary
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


def beat(reg: WorkerRegistry, ids: list[str], upto: float, start: float = 0.0,
         vram_free_gb: float | None = None) -> None:
    """Heartbeats every 30 s. `vram_free_gb` for a machine whose card changed:
    one back in the morning reports all of it, its trainer stopped overnight."""
    t = start
    while t < upto:
        t += 30.0
        for n in ids:
            reg.heartbeat(n, vram_free_gb=vram_free_gb, at=t)


def pool(n: int = 4, upto: float = 300.0) -> tuple[WorkerRegistry, list[str]]:
    reg = WorkerRegistry()
    ids = [f"lab{i}" for i in range(n)]
    for i, node in enumerate(ids):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{10 + i}"),
            at=0.0,
        )
    beat(reg, ids, upto)
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, 25.0)
    return reg, ids


def planned(now: float = 300.0):
    reg, ids = pool(upto=now)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=now)
    assert job.state is JobState.PLANNED
    return Dispatcher(reg, q), q, job, reg, ids


# ───────────────────────── planning what can be planned ─────────────────────


def test_an_idle_pass_reports_that_it_did_nothing():
    d, _, _, _, _ = planned()
    assert d.tick(now=300.0).acted is False


def test_a_job_admitted_but_never_planned_is_planned_when_it_can_be():
    """Admission proved it fits Tier 1. Planning it onto the wider pool later is
    acceleration, not the queuing in hope that D16 forbids."""
    reg, ids = pool(upto=300.0)
    q = JobQueue(reg)
    job = q.submit("m", model())
    q.admit(job, now=300.0)
    assert job.state is JobState.ADMITTED
    report = Dispatcher(reg, q).tick(now=300.0)
    assert report.planned == [job.job_id]
    assert job.state is JobState.PLANNED


def test_a_job_that_cannot_be_admitted_is_not_kept_around_hoping():
    """D16. A job only feasible when volunteers happen to be online is a gang
    scheduling problem under churn, and it fails at the worst moment."""
    reg = WorkerRegistry()
    q = JobQueue(reg)
    job = q.submit("m", model())
    Dispatcher(reg, q).tick(now=300.0)
    assert job.state is JobState.REJECTED


# ───────────────────────── when a plan may move ─────────────────────────


def test_a_plan_nobody_fetched_is_replanned_when_a_worker_goes_quiet():
    d, q, job, reg, ids = planned()
    before = {s.node_id for s in job.plan.groups[0].stages}
    # A replacement joins, so there is somewhere for the work to go.
    reg.register(WorkerReport(node_id="lab4", tier=1, vram_free_gb=8.0,
                              tflops=12.7, host="192.168.10.99"), at=300.0)
    # Everyone keeps beating except one, which drops out of the dispatchable set.
    beat(reg, [n for n in ids if n != ids[0]] + ["lab4"], upto=900.0, start=300.0)
    for a in [*ids, "lab4"]:
        for b in [*ids, "lab4"]:
            if a != b:
                reg.record_link(a, b, 25.0)
    report = d.tick(now=900.0)
    assert report.replanned == [job.job_id]
    assert {s.node_id for s in job.plan.groups[0].stages} != before


def test_a_plan_a_worker_has_already_fetched_is_left_alone():
    """That worker is loading weights, which is a cold minute of silence, and
    moving the plan would leave it computing layers nobody feeds."""
    d, q, job, reg, ids = planned()
    q.assignment_for(ids[0], reg, at=300.0)   # a worker picks the job up
    before = {s.node_id for s in job.plan.groups[0].stages}
    beat(reg, [n for n in ids if n != ids[1]], upto=600.0, start=300.0)
    d.tick(now=600.0)
    assert {s.node_id for s in job.plan.groups[0].stages} == before
    assert job.state is JobState.PLANNED


def test_a_worker_that_took_a_job_and_never_started_it_fails_the_job():
    """The machines are answering throughout, which is what makes this the
    worker's fault rather than the room's. Without the heartbeats the pool is
    empty by the time the budget expires, and an empty pool is a different
    thing entirely (D23) - see the hibernation test below."""
    d, q, job, reg, ids = planned()
    q.assignment_for(ids[0], reg, at=300.0)
    at = 300.0 + d.start_within_s + 1
    beat(reg, ids, upto=at, start=300.0)
    d.tick(now=at)
    assert job.state is JobState.FAILED
    assert "never" in job.reason or "no stage reported" in job.reason


def test_a_plan_nobody_could_pick_up_because_nobody_is_there_waits_instead(
):
    """D23. The same elapsed time, and the opposite answer, because the pool is
    empty rather than unresponsive. Failing here is what used to end every job
    submitted late in the afternoon."""
    d, q, job, reg, ids = planned()
    q.assignment_for(ids[0], reg, at=300.0)
    # No further heartbeats: everyone went home.
    d.tick(now=300.0 + d.start_within_s + 1)
    assert job.state is JobState.HIBERNATING
    assert job.restarts == 0


# ───────────────────────── noticing a run that died ─────────────────────────


def test_a_running_job_that_goes_quiet_is_failed_and_says_which_stage():
    """Not recovered. D13 puts recovery on warm standbys with shards already
    paged in, and there are none, so saying so beats showing `running` forever.

    The heartbeats run to the tick, which is the whole point: every machine is
    answering and the stages are not, so this is a run that died rather than a
    room that emptied.
    """
    d, q, job, reg, ids = planned()
    nodes = [s.node_id for s in job.progress.stages.values()]
    q.record_progress(job, nodes[0], [{"event": "step", "step": 0}], at=300.0)
    assert job.state is JobState.RUNNING
    at = 300.0 + d.stall_after_s + 1
    beat(reg, ids, upto=at, start=300.0)
    report = d.tick(now=at)
    assert job.state is JobState.FAILED
    assert report.failed[0][0] == job.job_id
    assert nodes[1] in job.reason


def test_a_running_job_that_is_still_reporting_is_left_alone():
    d, q, job, reg, ids = planned()
    nodes = [s.node_id for s in job.progress.stages.values()]
    q.record_progress(job, nodes[0], [{"event": "step", "step": 0}], at=300.0)
    assert d.tick(now=300.0 + 1).acted is False
    assert job.state is JobState.RUNNING


def test_a_finished_job_is_never_touched_again():
    d, q, job, reg, ids = planned()
    for n in [s.node_id for s in job.progress.stages.values()]:
        q.record_progress(job, n, [{"event": "done", "steps": 4}])
    assert job.state is JobState.DONE
    assert d.tick(now=1e9).acted is False
    assert job.state is JobState.DONE


def test_one_bad_job_does_not_stop_the_loop_seeing_the_others():
    """A tick raising would leave every other job unwatched, which is the
    failure that matters: nobody notices the pool has died."""
    d, q, job, reg, ids = planned()
    job.plan = None                        # a shape tick() has to survive
    assert d.tick(now=300.0) is not None


def test_a_job_that_raises_leaves_the_jobs_after_it_tended():
    """A planner crash on one job (a `ZeroDivisionError` on a pinned plan)
    raised out of the pass, and every job after it in the list went untended
    on every tick (review, 2026-11-08)."""
    reg, ids = pool(upto=300.0)
    q = JobQueue(reg)
    bad, good = q.submit("m", model()), q.submit("m", model())
    for j in (bad, good):
        q.admit(j, now=300.0)
    planning = q.plan

    def plan(job, **kw):
        if job is bad:
            raise ZeroDivisionError("float division by zero")
        return planning(job, **kw)

    q.plan = plan  # type: ignore[method-assign]
    report = Dispatcher(reg, q).tick(now=300.0)
    assert report.planned == [good.job_id]


def test_a_job_planned_on_tier_1_alone_still_syncs_its_groups():
    """The Tier 1 fallback returned before the sync was set: two groups on
    four lab machines trained apart with `sync_every == 0`, and the job could
    never take a group on (review, 2026-11-08)."""
    from daemon.scheduler.jobs import DEFAULT_SYNC_EVERY
    from daemon.scheduler.topology import TopologyError

    reg, ids = pool(4, upto=300.0)
    laptops = [f"laptop{i}" for i in range(4)]
    for i, node in enumerate(laptops):
        reg.register(WorkerReport(node_id=node, tier=2, vram_free_gb=1.0, tflops=12.7,
                                  host=f"192.168.10.{40 + i}"), at=0.0)
    beat(reg, laptops, 300.0)
    everyone = ids + laptops
    for a in everyone:
        for b in everyone:
            if a != b:
                reg.record_link(a, b, 25.0)
    q = JobQueue(reg)
    fast_enough = q._fast_enough

    def wide_pool_fails(job, peers, *a, **kw):
        # However the wider pool fails, the fallback is what is under test.
        if any(p.node_id.startswith("laptop") for p in peers):
            raise TopologyError("the wider pool cannot hold this job")
        return fast_enough(job, peers, *a, **kw)

    q._fast_enough = wide_pool_fails  # type: ignore[method-assign]
    job = q.plan(q.submit("m", model(12, 1.0)), now=300.0)
    assert job.state is JobState.PLANNED
    assert any("Tier 1 alone" in w for w in job.warnings), job.warnings
    assert job.plan.num_groups > 1
    assert job.sync_every == DEFAULT_SYNC_EVERY


# ───────────────────────── recovery (D13) ─────────────────────────


def shard(layers) -> bytes:
    from daemon.models.adapter import Tensor, write

    return write([
        Tensor(name=f"base_model.model.model.layers.{i}.self_attn.{t}.lora_{ab}.weight",
               dtype="F32", shape=(2, 4), data=b"\x01" * 32)
        for i in layers for t in ("q_proj", "v_proj") for ab in ("A", "B")
    ])


# Where a job resumes from the fixture's shards at step 40: a shard is
# written after its step ran, so a resume runs the next one (T18).
RESUMES_AT = 41


def running(
    spare: int = 1, checkpoint_at: int | None = 40, now: float = 300.0,
    tokens_per_step: int = 0, serve: bool = False,
):
    """A running job, optionally with a checkpoint and a spare machine.

    `tokens_per_step` makes the run *meterable*: D14 pays for
    `steps x tokens_per_step`, so a stage that never reported a `ready` event
    earns nothing however far it got. Default 0, which is what every test here
    did before, so nothing that does not ask for it changes. It is sent before
    the steps because that is the order a trainer sends them, and because a
    `ready` arriving after a `step` puts the stage back into `ready`, which the
    dispatcher correctly reads as still loading its model.

    `serve` makes it a served model (`mode=generate`, `serve=true`): its stages
    say they are connected and then answer requests, and never step.
    """
    from daemon.store.sqlite import Store

    reg, ids = pool(n=4 + spare, upto=now)
    q = JobQueue(reg, Store())
    kind = {"mode": "generate", "generate": SERVED} if serve else {}
    job = q.plan(q.submit("m", model(), **kind), now=now)
    nodes = sorted(job.progress.stages)
    # A worker reports the VRAM that is free *while it trains*, so a machine
    # holding a stage of this job reports what is left over. The fixture used to
    # leave every peer at its idle 8 GB whatever it was running, which made a
    # re-plan look as though the pool had room it did not have - and hid the
    # opposite bug in production, where re-planning a running job asked whether
    # it would fit alongside itself and was told no.
    held = {s.node_id: s.bytes_required for g in job.plan.groups for s in g.stages}
    for n in nodes:
        report = reg.report(n)
        assert report is not None
        reg.heartbeat(n, vram_free_gb=report.vram_free_gb - held[n] / GB, at=now)
    for n in nodes:
        if tokens_per_step:
            q.record_progress(job, n, [{
                "event": "ready", "microbatches": 2,
                "tokens_per_step": tokens_per_step,
            }], at=now)
        q.record_progress(job, n, [
            {"event": "connected"} if serve else {"event": "step", "step": 10}], at=now)
    if checkpoint_at is not None:
        spans = {s.node_id: range(s.layer_start, s.layer_end)
                 for g in job.plan.groups for s in g.stages}
        for n in nodes:
            q.record_adapter(job, n, shard(spans[n]), rank=8, alpha=16,
                             targets="q_proj,v_proj", step=checkpoint_at, at=now)
    return Dispatcher(reg, q), q, job, reg, ids, nodes


SERVED = '{"prompts": [], "max_new_tokens": 256, "temperature": 0.8, "serve": true, ' \
    '"slots": 2, "context": 256}'


def silence(reg, ids, gone, upto: float, start: float = 300.0) -> None:
    beat(reg, [n for n in ids if n != gone], upto=upto, start=start)


def test_a_machine_that_stops_answering_is_noticed_without_waiting_for_silence():
    """The registry already knows. Waiting two minutes for a report that is
    never coming ignores an answer sitting right there, and it is the only
    signal that works while the rest of the pipeline is still reporting."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    # One pass while everyone is answering, which is what a dispatcher that has
    # been up as long as the job has would have done. Absence only means death
    # for a machine this dispatcher has watched answer: after a restart the
    # registry is empty for a whole heartbeat interval, and a restored job would
    # otherwise be failed inside it.
    d.tick(now=300.0)
    silence(reg, ids, gone=nodes[0], upto=900.0)
    # Everyone else is still reporting, so the stall clock never fires.
    for n in nodes[1:]:
        q.record_progress(job, n, [{"event": "step", "step": 50}], at=900.0)
    report = d.tick(now=900.0)
    assert job.state is JobState.PLANNED
    assert report.recovered
    assert nodes[0] in report.recovered[0][1]


def test_a_dead_trainer_under_a_live_machine_says_so():
    """Same remedy, different cause. An operator sent to check a network that
    is fine has been sent to the wrong place."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=None)
    beat(reg, ids, upto=900.0, start=300.0)      # every machine still answering
    d.tick(now=900.0)
    assert job.state is JobState.FAILED
    assert "every machine is answering" in job.reason


def test_a_resume_from_a_shard_runs_the_step_after_it():
    """T18. A shard is labelled with the step it ran, and a resume at that
    label ran the step again: the same batch twice, and a stage paid for it
    twice. Where a job resumes is the next step, as at a sync."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)
    assert job.resume_step == 41
    blob, at = q.resume_checkpoint(job, at_most=job.resume_step)
    assert blob and at == 41


def test_a_lost_machine_restarts_the_job_from_its_checkpoint(client=None):
    """D13 puts recovery ahead of detection. A closed laptop lid should cost the
    steps since the last checkpoint, not the whole run."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    silence(reg, ids, gone=nodes[0], upto=900.0)
    report = d.tick(now=900.0)
    assert job.state is JobState.PLANNED
    assert job.restarts == 1
    assert job.resume_step == RESUMES_AT
    assert report.recovered and report.recovered[0][0] == job.job_id
    assert nodes[0] not in job.progress.stages


def test_the_loss_curve_survives_a_restart():
    """The curve belongs to the job, not the machines holding it. Wiping it
    would make a recovered job look like a new one."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    q.record_progress(job, nodes[-1], [{"event": "step", "step": 11, "loss": 0.7}], at=300.0)
    before = list(job.progress.losses[0].points)
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)
    assert job.progress.losses[0].points == before


def test_without_a_checkpoint_it_fails_rather_than_silently_starting_over():
    """Re-planning with nothing to resume from would restart at step zero under
    a job that says it has been training for an hour. The failure is visible;
    that would not be."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=None)
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)
    assert job.state is JobState.FAILED
    assert job.restarts == 0


def test_a_served_model_is_placed_again_when_a_machine_leaves():
    """A served model has no checkpoint and needs none: its stages hold the
    base weights, which is exactly where a new placement starts. It was failed
    like a training run with nothing to resume, so one closed lid ended the
    service until somebody submitted it again (I3)."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=None, serve=True)
    assert job.state is JobState.RUNNING
    silence(reg, ids, gone=nodes[0], upto=900.0)
    report = d.tick(now=900.0)
    assert job.state is JobState.PLANNED, job.reason
    assert job.resume_step == -1
    assert nodes[0] not in job.progress.stages
    assert report.recovered and report.recovered[0][0] == job.job_id


def test_a_served_model_whose_stage_fails_is_placed_again_without_it():
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=None, serve=True)
    q.record_progress(job, nodes[0], [{"event": "error", "error": "CUDA out of memory"}],
                      at=300.0)
    assert job.state is JobState.RUNNING, "failed before the dispatcher could place it again"
    beat(reg, ids, upto=330.0, start=300.0)
    d.tick(now=330.0)
    assert job.state is JobState.PLANNED, job.reason
    assert nodes[0] not in job.progress.stages


def test_a_served_model_hits_the_restart_cap_only_in_a_crash_loop():
    """The cap stops a placement that keeps dying. A model kept warm for a week
    is moved every time a laptop leaves, and three of those used to end it."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=None, serve=True)
    job.restarts = d.max_restarts                # long ago, by the dispatcher's clock
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)
    assert job.state is JobState.PLANNED, job.reason
    assert job.restarts == 1

    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=None, serve=True)
    job.restarts = d.max_restarts
    d.served_recovered_at[job.job_id] = 850.0    # and the last one a minute ago
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)
    assert job.state is JobState.FAILED


def test_a_checkpoint_only_some_stages_reached_is_not_a_checkpoint():
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=None)
    spans = {s.node_id: range(s.layer_start, s.layer_end)
             for g in job.plan.groups for s in g.stages}
    q.record_adapter(job, nodes[0], shard(spans[nodes[0]]), rank=8, alpha=16,
                     targets="q_proj,v_proj", step=40, at=300.0)
    assert q.checkpoint_step(job) == -1


def test_the_resume_point_is_the_lowest_step_every_stage_reached():
    """Not the highest. Stages checkpoint independently, so one may be a step
    ahead, and resuming there would replay the others from a point they never
    reached."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    spans = {s.node_id: range(s.layer_start, s.layer_end)
             for g in job.plan.groups for s in g.stages}
    q.record_adapter(job, nodes[1], shard(spans[nodes[1]]), rank=8, alpha=16,
                     targets="q_proj,v_proj", step=60, at=300.0)
    assert q.checkpoint_step(job) == RESUMES_AT


def test_with_nowhere_else_to_put_the_work_the_job_ends():
    """Four stages and one machine gone leaves three. There is nowhere for the
    work to go, and the solver's own reason is more useful than the stall."""
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)
    assert job.state is JobState.REJECTED
    assert "nothing left" in job.reason
    assert job.restarts == 0


def test_a_job_rejected_by_recovery_still_pays_for_what_it_did():
    """The only terminal state that did not settle.

    `mark_failed` settles and `cancel` settles, because D14 meters completed
    micro-batches rather than outcomes. `_reject` did not, and recovery is one
    of its three callers: a run that trained for hours and then lost the room it
    was running in paid its contributors nothing, permanently, while the same
    run failing any other way paid them correctly.
    """
    d, q, job, reg, ids, nodes = running(
        spare=0, checkpoint_at=40, tokens_per_step=1024,
    )
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)

    assert job.state is JobState.REJECTED
    assert job.settled
    earned = [e for e in q.credit_entries(job.job_id) if e.credits > 0]
    assert earned, "ten steps of verified work on four machines paid nobody"


def test_the_dispatcher_reports_a_job_it_rejected_rather_than_going_quiet():
    """`_recover` returns True for "handled", which is what stops the job also
    being failed. It also meant the report went back empty while the job went
    terminal underneath it, so `GET /dispatcher` said the pass did nothing."""
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    silence(reg, ids, gone=nodes[0], upto=900.0)
    report = d.tick(now=900.0)

    assert job.state is JobState.REJECTED
    assert report.acted, "a pass that ended a job reported that it did nothing"
    assert [j for j, _ in report.failed] == [job.job_id]
    assert "nothing left" in dict(report.failed)[job.job_id]


def test_a_job_rejected_after_a_stage_error_records_the_error():
    """G6, 2026-11-07: a 7B was refused by one stage for its attention (I18),
    recovery re-planned it onto the one machine left, and the job's record
    said "the pool offers only 11.65 GB across 1 peers". The cause was in the
    log's `why` alone (I22)."""
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    d.tick(now=300.0)
    beat(reg, ids, upto=400.0, start=300.0)
    q.record_progress(job, nodes[0],
                      [{"event": "error", "error": "GenerateError: sliding-window"}], at=400.0)
    report = d.tick(now=400.0)

    assert job.state is JobState.REJECTED, (job.state, job.reason)
    assert "nothing left" in job.reason and "GenerateError: sliding-window" in job.reason
    assert "GenerateError: sliding-window" in dict(report.failed)[job.job_id]


def test_restarts_are_bounded():
    """A pool that keeps losing machines is telling you something, and a job
    that restarts forever burns GPUs making the same progress over and over."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    job.restarts = d.max_restarts
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)
    assert job.state is JobState.FAILED


def test_the_replacement_is_told_where_to_pick_up():
    from daemon.scheduler.assignments import assignments_for_plan

    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)
    assert all(a.resume_step == RESUMES_AT for a in assignments_for_plan(job, reg))


def test_the_resume_point_is_set_before_the_job_becomes_assignable():
    """A worker polling between the re-plan and the resume point being recorded
    gets an assignment saying "start from scratch" and quietly retrains from
    zero. Caught live: a replacement took over at step 0 of a job the
    orchestrator had already resumed at step 99."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    silence(reg, ids, gone=nodes[0], upto=900.0)

    seen: list[int] = []
    real = q.plan

    def watched(j, now=None, avoid=None, soft=False):
        # Whatever a poll would have seen at the moment the job became
        # assignable again.
        seen.append(j.resume_step)
        return real(j, now=now, avoid=avoid, soft=soft)

    q.plan = watched  # type: ignore[method-assign]
    d.tick(now=900.0)
    assert seen and all(v == RESUMES_AT for v in seen), seen


def test_the_checkpoint_is_frozen_before_the_stage_set_changes():
    """The shards belong to the stages running now, and recovery replaces them.
    A replacement that asked for its checkpoint after the re-plan got a 409,
    because it was itself a stage that had uploaded nothing, and started the job
    again from zero. Found live."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)

    blob, step = q.resume_checkpoint(job)
    assert step == RESUMES_AT
    from daemon.models.adapter import read
    assert {t.layer for t in read(blob)[0]} == set(range(job.profile.num_layers))
    # And the shards are gone, so the new stage set cannot merge with a split
    # that has moved under it.
    assert q.store.adapter_shards(job.job_id) == {}


def test_a_job_that_never_checkpointed_has_nothing_to_resume_from():
    from daemon.models.adapter import AdapterError

    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=None)
    with pytest.raises(AdapterError):
        q.resume_checkpoint(job)


def test_a_replan_that_changes_nothing_leaves_the_job_recoverable():
    """Freezing and clearing in one step meant a re-plan that put the job back
    on the same machines had still destroyed the shards, so the next attempt
    found no checkpoint and the job could never be recovered at all."""
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    assert q.checkpoint_step(job) == RESUMES_AT
    q.freeze_checkpoint(job, at=300.0)
    assert q.checkpoint_step(job) == RESUMES_AT, "freezing must not consume the shards"


def test_a_recovery_back_onto_the_same_machines_keeps_their_checkpoint_interval(monkeypatch):
    """The re-plan sizes the launch's interval, and a recovery the solver put
    back on the same machines leaves their trainers running on the one they
    were given. A stage fetching its assignment again got the new one, the
    group's stages checkpointed on two intervals, and the two shards the
    store keeps of each could share no step (review, 2026-11-08)."""
    from daemon.scheduler.dispatch import DispatchReport

    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    given = job.checkpoint_every

    def resize(j, plan, readings):
        j.checkpoint_every = given * 4

    monkeypatch.setattr(q, "_size_checkpoints", resize)
    assert d._recover(job, 300.0, DispatchReport(), "a stall") is False   # noqa: SLF001
    assert job.state is JobState.RUNNING
    assert job.checkpoint_every == given


def test_a_restored_job_is_not_failed_before_its_machines_can_re_register():
    """Workers are never told the orchestrator restarted.

    They heartbeat on their own clock and learn only from the 409 that follows,
    so for a whole heartbeat interval after a restart the registry is empty and
    every restored job names stages that look abandoned. `_tend_running` checks
    liveness before anything else, so the job was failed and settled about ten
    seconds after boot - and `JobQueue._restore` claims in as many words that a
    run continues across a restart.
    """
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    # What `_restore` actually hands back: the stage set, and no timestamps.
    # Both are on the monotonic clock and are deliberately not persisted,
    # because a reading from before a restart means nothing after it.
    job.handed_out_at = None
    job.last_report_at = None
    for n in ids:
        reg.drop(n)
    # A fresh dispatcher, as after a restart: it has watched nobody answer.
    fresh = Dispatcher(reg, q)

    report = fresh.tick(now=900.0)

    assert job.state is JobState.RUNNING, job.reason
    assert not report.failed
    # And the stall clock starts now rather than being judged retroactively.
    assert job.last_report_at == 900.0


def test_a_stage_that_reports_an_error_is_recovered_not_buried():
    """The failure every real failure arrives as, and it reached nothing.

    `worker/trainer.py` catches each exception and forwards `event: error`
    before re-raising, so CUDA OOM, a peer socket closing, a bad tensor and a
    disk error all arrive here. `record_progress` failed the job on the spot and
    `tick` skips terminal jobs, so `freeze_checkpoint`, the re-plan and
    `resume_step` were unreachable for all of them. What was left firing is a
    machine going silent without its supervisor forwarding anything, which is a
    closed laptop lid.

    Reproduced before the fix with exactly this setup: `restarts` stayed at 0
    and three ticks recovered nothing, while a spare machine sat idle.
    """
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    d.tick(now=300.0)
    beat(reg, ids, upto=400.0, start=300.0)

    q.record_progress(job, nodes[0],
                      [{"event": "error", "error": "CUDA out of memory"}], at=400.0)

    assert job.state is JobState.RUNNING, "an error with a checkpoint is not terminal"
    report = d.tick(now=400.0)

    assert report.recovered, job.reason
    assert job.state is JobState.PLANNED
    assert job.restarts == 1
    assert job.resume_step == RESUMES_AT
    assert "CUDA out of memory" in report.recovered[0][1]


def test_a_link_that_drops_puts_the_job_to_sleep_rather_than_ending_it():
    """node-b's cable was pulled for 90 s under a two-machine pipeline
    (2026-11-09): its stage reported `ChannelClosed`, the re-plan left node-b
    out, node-a alone could not hold the model, and the job was **rejected**
    at step 26 with a checkpoint, while node-b heartbeat on over Wi-Fi the
    whole time. A machine that errored and still answers is a pool to wait
    for, as a silent trainer's is: the job sleeps on its frozen checkpoint and
    wakes when its machines ask again."""
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    d.tick(now=300.0)
    beat(reg, ids, upto=400.0, start=300.0)

    q.record_progress(job, nodes[0], [{
        "event": "error",
        "error": "ChannelClosed: channel failed: ConnectionAbortedError(10053)",
        "fault": "link",
    }], at=400.0)
    report = d.tick(now=400.0)

    assert job.state is JobState.HIBERNATING, job.reason
    assert not report.failed and not job.settled
    assert job.resume_step == RESUMES_AT
    assert "ChannelClosed" in job.reason

    for n in nodes:
        q.assignment_for(n, reg, at=405.0)
    beat(reg, ids, upto=410.0, start=400.0, vram_free_gb=8.0)
    d.tick(now=410.0)
    assert job.state is JobState.PLANNED, job.reason
    assert job.resume_step == RESUMES_AT


def test_an_error_from_the_launch_before_is_not_held_against_the_next():
    """node-b's cable was pulled under a two-machine pretrain (2026-11-09,
    f8254fb299e8): node-b's stage errored, the job was re-planned onto node-a
    alone, and node-a's stage of the old launch, still blocked on the dead
    socket, timed out a minute later. Its error arrived six seconds before
    node-a fetched its new assignment, was read as the new launch failing
    "before starting", spent a second restart and moved the job to the slower
    card. A machine that held a stage of the launch before speaks for the new
    one only once it has been handed it (D102)."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    q.record_progress(job, nodes[0], [{"event": "error", "error": "ChannelClosed: aborted"}],
                      at=400.0)
    beat(reg, ids, upto=410.0, start=300.0)
    d.tick(now=410.0)
    assert job.state is JobState.PLANNED and job.restarts == 1, (job.state, job.reason)
    stayed = sorted(set(job.progress.stages) & set(nodes))
    assert stayed, job.progress.stages
    late = stayed[0]

    with pytest.raises(KeyError):
        q.record_progress(job, late, [{"event": "error", "error": "ChannelClosed: timed out"}],
                          at=415.0)
    beat(reg, ids, upto=420.0, start=410.0)
    d.tick(now=420.0)
    assert job.state is JobState.PLANNED and job.restarts == 1, (job.state, job.reason)

    # Handed its new stage, it speaks for it again.
    assert q.assignment_for(late, reg, at=421.0) is not None
    assert q.record_progress(job, late, [{"event": "ready", "microbatches": 2}], at=422.0) == 1


def test_an_error_with_nothing_to_resume_from_still_fails_at_once():
    """Deferring is only honest while there is a checkpoint.

    Without one, re-planning would restart from zero under a job that says it
    has been training for an hour, and `_recover` refuses for that reason. There
    is nothing to wait for, so the job fails on the report rather than two
    minutes later on the stall clock.
    """
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=None)

    q.record_progress(job, nodes[0], [{"event": "error", "error": "boom"}], at=400.0)

    assert job.state is JobState.FAILED
    assert "boom" in job.reason


def test_a_stage_still_loading_its_model_is_not_a_stalled_job():
    """Loading is silent, and it is the longest silence in a normal run.

    One stage reports `ready` and then blocks in accept or dial while its peer
    loads the same model - minutes for 8 GB off a slow disk, well past the 120 s
    stall clock. Measured against that clock the job is failed for starting up.
    It happened twice on the real pool, to runs whose stages both went on to
    train correctly to the last step, and it read as "every machine is answering
    but no stage has reported".
    """
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=None)
    d.tick(now=300.0)
    beat(reg, ids, upto=700.0, start=300.0)
    # One stage up and waiting, the other still loading and silent.
    for n in nodes:
        job.progress.stages[n].state = "ready"
        job.progress.stages[n].step = -1
    job.last_report_at = 300.0

    report = d.tick(now=400.0)      # 100s of silence, well past stall_after_s

    assert job.state is JobState.RUNNING, job.reason
    assert not report.failed

    # Once every stage has connected, the ordinary stall clock applies again.
    for n in nodes:
        job.progress.stages[n].state = "running"
    assert d.tick(now=600.0).failed, "a genuinely quiet run must still be caught"


def test_a_stage_waiting_at_the_outer_sync_is_not_a_stalled_job(monkeypatch):
    """The barrier is the longest a healthy stage is ever deliberately idle.

    A group that has uploaded for the current outer step waits on the others and
    reports nothing while it waits, bounded only by the trainer's
    `--sync-timeout` of 600 s - five times the stall clock. The first outer sync
    that ever actually ran on the real pool was failed this way, with all three
    groups healthy and every one of them holding at step 19.
    """
    from daemon.scheduler.jobs import JobQueue

    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=None)
    d.tick(now=300.0)
    # All the way to the last tick this test makes, and that matters: it stopped
    # at 700 and then asserted a *failure* at 901, by which point nobody was
    # answering at all. That is an empty pool, which D23 says is a state and not
    # a failure, so the test was passing for a reason its own docstring
    # contradicts - the barrier shield was blocking hibernation, and the job
    # reached `_fail` because the right path was closed rather than because a
    # stage had died. Keep them answering, and the claim is the one it makes.
    beat(reg, ids, upto=1000.0, start=300.0)
    for n in nodes:
        job.progress.stages[n].state = "running"
    job.last_report_at = 300.0

    # Somebody has arrived and somebody has not, which is what an open barrier
    # is. Nobody arrived means the groups are still training toward it, and the
    # ordinary clock is the right judge of that.
    monkeypatch.setattr(JobQueue, "sync_open", lambda self, j: True)
    assert not d.tick(now=400.0).failed
    assert job.state is JobState.RUNNING, job.reason

    # A stage that really did die at the barrier is still caught: the budget is
    # the sync timeout, not forever. The machines are answering throughout, so
    # this is a dead trainer and not a room that emptied.
    assert d.tick(now=300.0 + d.start_within_s + 1).failed
    assert "every machine is answering" in job.reason


# ───────────────────────── what the loop leaves behind ─────────────────────


def test_a_change_of_opinion_about_a_node_is_logged_once(caplog):
    """D13's middle state exists to be acted on, and nothing recorded that it
    had ever fired. Once, not once per pass: the loop runs every ten seconds."""
    import logging

    d, _, _, reg, ids = planned(now=300.0)
    with caplog.at_level(logging.INFO, logger="daemon.scheduler.dispatch"):
        d.tick(now=300.0)                     # everyone healthy, and joining is not a change
        assert not [r for r in caplog.records if r.getMessage() == "node health changed"]

        # Far enough past the last heartbeat that phi accuses them.
        d.tick(now=900.0)
        d.tick(now=901.0)

    changed = [r for r in caplog.records if r.getMessage() == "node health changed"]
    assert len(changed) == len(ids), [r.dscp_fields for r in changed]
    assert {r.dscp_fields["node_id"] for r in changed} == set(ids)
    assert all(r.dscp_fields["was"] == "healthy" for r in changed)
    assert all(r.dscp_fields["now"] != "healthy" for r in changed)


def test_a_failing_tick_is_logged_with_its_traceback(caplog):
    """It used to go to stdout with no level and no traceback, so under a
    systemd unit the one event worth paging on looked like a banner."""
    import logging

    d, q, _, _, _ = planned()

    def boom(now=None):
        raise RuntimeError("a malformed job")

    d.tick = boom                             # type: ignore[method-assign]
    d.interval_s = 0.01
    with caplog.at_level(logging.ERROR, logger="daemon.scheduler.dispatch"):
        d.start()
        try:
            deadline = time.monotonic() + 2.0
            while not caplog.records and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            d.stop()

    failed = [r for r in caplog.records if r.getMessage() == "dispatcher tick failed"]
    assert failed, "the loop swallowed the exception without a trace"
    assert "RuntimeError: a malformed job" in failed[0].dscp_fields["error"]
    assert failed[0].exc_info is not None


def test_a_loop_that_is_not_getting_round_is_wedged_and_a_stopped_one_is_not():
    d, _, _, _, _ = planned()
    assert d.is_wedged() is False              # never started: not claiming to run

    d.interval_s = 3600.0
    d.start()
    try:
        assert d.is_wedged() is False
        d.started_at = time.monotonic() - 4 * d.interval_s
        assert d.is_wedged() is True
    finally:
        d.stop()
    assert d.is_wedged() is False


def test_a_running_job_is_replanned_against_the_memory_it_is_itself_using():
    """Recovery used to be impossible on the machines already running the job.

    `vram_free_gb` is what a worker reports *while it trains*, so a machine
    holding a stage offers what is left over. Re-planning against that asks
    whether the job would fit alongside itself. On the live pool the answer was
    `stage 1 on node-a needs 2.27 GB but only 1.80 GB is usable` - on the machine
    that was at that moment running stage 1 - so a healthy two-group run was
    rejected instead of re-planned, and the node it had cut then got 409 on every
    sync fetch while both stages went on training.

    The re-plan tears the current stages down, so that memory really is released.
    The credit comes from the plan's own `bytes_required`: the planner gives back
    exactly what it charged.
    """
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    holding = [n for n in nodes if n != nodes[0]]
    # Each survivor is down to what a machine running a 7.2 GB stage has left.
    for n in holding:
        report = reg.report(n)
        assert report is not None
        assert report.vram_free_gb < 1.0, "the fixture is not modelling the load"

    silence(reg, ids, gone=nodes[0], upto=900.0)
    d.tick(now=900.0)

    assert job.state is JobState.PLANNED, job.reason
    placed = {s.node_id for g in job.plan.groups for s in g.stages}
    assert placed & set(holding), (
        "recovery refused every machine that was already running the job"
    )


def test_a_machine_that_yielded_is_given_its_hysteresis_before_being_called_dead():
    """D18 working is not a failure.

    A yielded worker is not `dispatchable`, so it fell out of the live set and
    was condemned on the very next tick - an emergency re-plan for a machine that
    had deliberately stepped aside and would come back on its own. Its guard has
    to see the signal clear for `RELEASE_HOLD` (60 s) before releasing, so
    condemning it inside that window races the thing it is waiting for.

    Bounded, though: a guard that never clears has to end the job eventually, and
    the ordinary stall clock cannot - it is reset by whichever groups are still
    reporting, so on a G>1 job it never fires while one group runs.
    """
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    d.tick(now=330.0)                      # everyone answering; they count as seen
    beat(reg, ids, upto=900.0, start=300.0)

    # The other stages keep training, which is the whole point: one machine
    # stepping aside must not stop the job. Without this the *stall* clock fires
    # instead, correctly, and the yield gate is never reached.
    def keep_reporting(at: float, step: int) -> None:
        for n in nodes[1:]:
            q.record_progress(job, n, [{"event": "step", "step": step}], at=at)

    keep_reporting(880.0, 50)
    reg.set_yielded(nodes[0], True, reason="thermal")

    d.tick(now=900.0)
    assert job.state is JobState.RUNNING, f"condemned mid-yield: {job.reason}"
    assert job.restarts == 0

    # Still yielded once the grace is spent, and now it is treated as gone -
    # the stall clock cannot do this for us, because the surviving stages are
    # still reporting and keep resetting it.
    later = 900.0 + d.yield_grace_s + 30.0
    beat(reg, ids, upto=later + 30.0, start=900.0)
    keep_reporting(later - 5.0, 60)
    reg.set_yielded(nodes[0], True, reason="thermal")
    d.tick(now=later)
    assert job.restarts > 0 or job.state is not JobState.RUNNING, (
        "a machine yielded past its grace must be acted on"
    )


def test_the_stall_clock_allows_the_whole_sync_exchange_not_just_the_barrier():
    """`sync_open` goes false when the last group arrives, and the averaging and
    the per-stage download come after that. Both stages then sit silent at
    `k * sync_every - 1` while the orchestrator does the most expensive thing it
    ever does, which on a machine that is also a worker is exactly when it is
    least able to answer.

    Measured: both stages parked at step 299 of a `sync_every` of 150 for four
    minutes, the 120 s stall clock fired, and the re-plan came back `no peers
    offered` - the orchestrator had been too busy to service anyone's heartbeat,
    including its own machine's, so the detector had dropped the entire pool.
    """
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    job.sync_every = 150
    d.tick(now=330.0)
    beat(reg, ids, upto=900.0, start=300.0)

    # Everyone reports the last step of an interval and then goes quiet, which is
    # what waiting for the averaged weights looks like from here.
    for n in nodes:
        q.record_progress(job, n, [{"event": "step", "step": 299}], at=400.0)

    d.tick(now=400.0 + d.stall_after_s + 30.0)
    assert job.state is JobState.RUNNING, f"stalled out mid-exchange: {job.reason}"
    assert job.restarts == 0

    # And the wider budget is still a budget: past `start_within_s` it fires.
    d.tick(now=400.0 + d.start_within_s + 30.0)
    assert job.state is not JobState.RUNNING or job.restarts > 0, (
        "an exchange that never finishes must still be caught"
    )


# ───────────────────── D23: an empty pool is a state ─────────────────────
#
# The requirement is ten to twenty student machines present about five hours a
# day. That is not only churn: it is that for the other nineteen hours there is
# nobody, every day, and the run has to still be there in the morning. Before
# these, the longest clock governing a running job was ten minutes.


def evening(spare: int = 0, checkpoint_at: int | None = 40):
    """A job that has been running, watched by a dispatcher, and then abandoned.

    The first tick is what makes the difference between "these machines went
    away" and "this dispatcher has never seen anybody": absence is only evidence
    about a machine it has watched answer.
    """
    d, q, job, reg, ids, nodes = running(spare=spare, checkpoint_at=checkpoint_at)
    d.tick(now=300.0)
    return d, q, job, reg, ids, nodes


def test_the_room_emptying_puts_the_job_to_sleep_rather_than_ending_it():
    d, q, job, reg, ids, nodes = evening()

    report = d.tick(now=300.0 + d.stall_after_s + 1)

    assert job.state is JobState.HIBERNATING
    assert not report.failed, "an empty pool is not a failure"
    assert [j for j, _ in report.hibernated] == [job.job_id]
    assert "no machine in the pool is answering" in job.reason


def test_a_room_that_empties_mid_interval_still_sleeps(monkeypatch):
    """The shield over an open outer step had no duration, and both halves of it
    are permanent once the room is gone.

    `sync_open` stays true while a group that will never upload is outstanding,
    and `_at_a_sync_boundary` reads a step count only a report can move. So a
    room emptying mid-interval - which is how a room empties, since nobody waits
    for a boundary to close a laptop - left `_room` declining on every tick until
    the stall budget ran out, and the job was **rejected**. D23 exists to stop
    exactly that, and the guard meant to protect a barrier was what reached the
    opposite outcome.

    Measured on hardware: three workers killed at step 59 with outer step 2
    open, ten minutes of "not condemning a machine while the outer step is
    open", then `every machine is answering but no stage has reported for 600s`
    with `live=0` in the same log line, and the job rejected at step 60.
    """
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    job.sync_every = 20
    for n in nodes:
        q.record_progress(job, n, [{"event": "step", "step": 19}], at=300.0)
    assert _at_a_sync_boundary(job), "the fixture is not parked at a boundary"
    d.tick(now=300.0)

    # Everybody goes home mid-interval. Nothing reports, nothing heartbeats, and
    # nothing is left to close the barrier either.
    report = d.tick(now=300.0 + d.start_within_s + 1)

    assert job.state is JobState.HIBERNATING, job.reason
    assert not report.failed, "an empty pool is not a failure, open barrier or not"
    assert job.restarts == 0
    assert not job.settled


def test_an_open_barrier_still_protects_a_job_that_is_merely_slow():
    """The shield expiring must not make it useless. Inside the barrier's own
    deadline an exchange really can be in flight - the orchestrator streams a
    shard per group in and a slice per stage back out, 2.9 GB at 360M - and a
    heartbeat it was too busy to service is not evidence anybody died."""
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    job.sync_every = 20
    for n in nodes:
        q.record_progress(job, n, [{"event": "step", "step": 19}], at=300.0)
    d.tick(now=300.0)

    # Past the ordinary stall clock, inside the barrier's budget.
    report = d.tick(now=300.0 + d.stall_after_s + 1)
    assert job.state is JobState.RUNNING, job.reason
    assert not report.failed and not report.hibernated


def test_hibernating_spends_no_restart_and_settles_nothing():
    """A run that sleeps every night for a fortnight would otherwise exhaust a
    budget of three on its second evening, and a settled job is a closed one."""
    d, q, job, reg, ids, nodes = evening()
    d.tick(now=300.0 + d.stall_after_s + 1)

    assert job.state is JobState.HIBERNATING
    assert job.restarts == 0
    assert not job.settled, "a sleeping job has not finished and must not be paid out"
    assert not q.credit_entries(job.job_id)


def test_the_resume_point_is_frozen_before_the_job_sleeps():
    """The shards belong to tonight's stage set. Freezing on waking would be too
    late: the re-plan replaces the stages first, and there would be nothing left
    to assemble a resume point out of."""
    d, q, job, reg, ids, nodes = evening(checkpoint_at=40)
    d.tick(now=300.0 + d.stall_after_s + 1)

    assert job.resume_step == RESUMES_AT
    assert f"hibernating at step {RESUMES_AT}" in job.reason


def test_a_job_sleeps_through_a_night_without_any_clock_firing():
    """Nineteen hours of ticks, which is what a Tuesday looks like."""
    d, q, job, reg, ids, nodes = evening()
    t = 300.0 + d.stall_after_s + 1
    d.tick(now=t)
    assert job.state is JobState.HIBERNATING

    for _ in range(int(19 * 3600 / d.interval_s)):
        t += d.interval_s
        report = d.tick(now=t)
        assert not report.failed, f"a clock fired after {t - 300.0:.0f}s asleep"

    assert job.state is JobState.HIBERNATING
    assert job.restarts == 0
    assert job.last_report_at is None, "a stall clock was left running overnight"
    assert job.handed_out_at is None


def test_morning_wakes_the_job_where_it_left_off():
    d, q, job, reg, ids, nodes = evening()
    night = 300.0 + d.stall_after_s + 1
    d.tick(now=night)
    assert job.state is JobState.HIBERNATING

    morning = night + 19 * 3600
    # Back with the whole card: the trainers stopped for the night.
    beat(reg, ids, upto=morning, start=morning - 300.0, vram_free_gb=8.0)
    report = d.tick(now=morning)

    assert job.state is JobState.PLANNED
    assert job.resume_step == RESUMES_AT, "it must not start the night's work again"
    assert job.restarts == 0, "waking is not a recovery"
    assert [j for j, _ in report.woke] == [job.job_id]


def _rejected_by_an_empty_pool(checkpoint_at: int | None = 40):
    """The pilot week's evening (D24): a recovery planned onto a pool with
    nobody answering, froze the resume point, and rejected the job."""
    from daemon.scheduler.dispatch import DispatchReport

    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=checkpoint_at)
    for n in nodes:                               # a day's metered work
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 45, "loss": 1.4},
        ], at=300.0)
    d.tick(now=300.0)
    night = 300.0 + d.stall_after_s + 1
    assert d._recover(job, night, DispatchReport(), "gone")   # noqa: SLF001
    assert job.state is JobState.REJECTED, job.reason
    return d, q, job, reg, ids, night


NO_CUDA = (
    "no usable CUDA device: torch.cuda.is_available() is False. torch reports "
    "1 device(s), so if that is not zero the card is present but unusable"
)


def _woke_onto_a_broken_card(spare: int):
    """The pilot, 2026-11-05: a job that slept at a frozen resume point woke
    in the morning, and one of the machines it woke onto had a card that needed
    a reset. Its trainer died in a second, said so, and the agent asked again."""
    d, q, job, reg, ids, nodes = evening(spare=spare)
    night = 300.0 + d.stall_after_s + 1
    d.tick(now=night)
    assert job.state is JobState.HIBERNATING and job.resume_step == RESUMES_AT

    morning = night + 19 * 3600
    beat(reg, ids, upto=morning, start=morning - 300.0)
    for n in ids:                         # a night off: every card is free again
        reg.heartbeat(n, vram_free_gb=8.0, at=morning)
    d.tick(now=morning)
    assert job.state is JobState.PLANNED
    woke = sorted(job.progress.stages)
    bad = woke[0]
    for n in woke:
        assert q.assignment_for(n, reg, at=morning) is not None
    q.record_progress(job, bad, [{"event": "error", "error": NO_CUDA, "fault": "machine"}], at=morning + 1)
    # Five seconds later it polls again, as the agent does after a failed job.
    q.assignment_for(bad, reg, at=morning + 5)
    return d, q, job, reg, ids, bad, morning + 6


def test_a_broken_card_the_job_woke_onto_puts_it_back_to_sleep_not_to_failed():
    """Nothing else could hold it, so it waits for a machine that can, at the
    step it already froze. It was failed instead: the stage's error was never
    seen, and ten minutes of hand-outs later the start clock ended the week."""
    d, q, job, reg, ids, bad, t = _woke_onto_a_broken_card(spare=0)
    report = d.tick(now=t)

    assert job.state is JobState.HIBERNATING, job.reason
    assert not report.failed, report.failed
    assert job.resume_step == RESUMES_AT, "the night's checkpoint is still the one to resume"
    assert "CUDA" in job.reason and bad in job.reason
    assert not job.settled


def test_a_fresh_job_on_a_broken_card_waits_rather_than_failing():
    """No checkpoint, and none needed: nobody trained on the plan, so nothing
    is lost by placing it again. It used to fail on the first report, though a
    machine that can run it might arrive a minute later."""
    d, q, job, reg, ids = planned()
    for n in sorted(job.progress.stages):
        q.assignment_for(n, reg, at=300.0)
    bad = sorted(job.progress.stages)[0]
    q.record_progress(job, bad, [{"event": "error", "error": NO_CUDA, "fault": "machine"}], at=301.0)
    assert job.state is JobState.PLANNED, job.reason

    report = d.tick(now=302.0)
    assert job.state is JobState.HIBERNATING, job.reason
    assert not report.failed and not job.settled
    assert "CUDA" in job.reason


def test_a_plan_a_machine_never_collects_does_not_wait_on_it_forever():
    """The pilot, 2026-11-04: node-c's trainer hung in the driver, so its agent
    never asked for work again while its heartbeats went on. The job was
    planned onto it and sat `planned` for 8 h 17 min, since nothing times a plan
    nobody fetched, with the laptop idle beside it (BACKLOG D27)."""
    reg, ids = pool(n=1)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model(layers=4)), now=300.0)
    assert job.state is JobState.PLANNED and set(job.progress.stages) == {"lab0"}
    d = Dispatcher(reg, q)
    d.tick(now=300.0)

    later = 300.0 + d.start_within_s + 30.0
    beat(reg, ids, upto=later, start=300.0)       # heartbeats, and never an ask
    report = d.tick(now=later)

    assert job.state is JobState.HIBERNATING, job.reason
    assert not report.failed and not job.settled
    assert "lab0" not in {p.node_id for p in reg.dispatchable_peers(later)}
    assert "asked" in reg.held_out("lab0")

    # The machine asks again, as an agent does once whatever held it is over,
    # and is a candidate again from that moment.
    q.assignment_for("lab0", reg, at=later + 5)
    assert reg.held_out("lab0") == ""
    assert "lab0" in {p.node_id for p in reg.dispatchable_peers(later + 5)}


def test_a_trainer_that_goes_silent_on_the_only_machine_puts_the_job_to_sleep():
    """Round 7's first GPU run of chaos scenario 11 (2026-11-07): one machine,
    its trainer stopped mid-run while its agent heartbeat on. The stall clock
    re-planned, the solver could only return the same machine, and the job was
    **failed** at step 29 with a checkpoint at 19. Every machine answering is
    what says the trainers are stuck, not the machines gone, so they are held
    out and the job sleeps on its frozen checkpoint until one asks again."""
    d, q, job, reg, ids, nodes = evening(spare=0)
    later = 300.0 + d.stall_after_s + 1
    beat(reg, ids, upto=later, start=300.0)       # heartbeats, and no reports
    report = d.tick(now=later)

    assert job.state is JobState.HIBERNATING, job.reason
    assert not report.failed and not job.settled
    assert job.resume_step == RESUMES_AT
    assert all(reg.held_out(n) for n in nodes)
    assert not {p.node_id for p in reg.dispatchable_peers(later)} & set(nodes)

    # Its agent's keepalive still arrives, and is not a sign of life: it woke
    # the job on round 7's second run, so the agent was never told to stop the
    # trainer, and the job would have stalled and slept again for good.
    q.record_progress(job, nodes[0], [], at=later + 1)
    assert job.state is JobState.HIBERNATING, "a keepalive woke a sleeping job"

    # Its agent stops the silent trainer (it is told the job sleeps) and asks
    # again; the job wakes onto it at the step it froze.
    for n in nodes:
        q.assignment_for(n, reg, at=later + 5)
    beat(reg, ids, upto=later + 10, start=later, vram_free_gb=8.0)
    d.tick(now=later + 10)
    assert job.state is JobState.PLANNED, job.reason
    assert job.resume_step == RESUMES_AT


def test_a_silent_trainer_s_job_goes_on_without_its_machine_when_a_spare_can():
    d, q, job, reg, ids, nodes = evening(spare=0)
    # Four more machines, arrived after the plan, so the job has somewhere to go.
    spares = [f"late{i}" for i in range(4)]
    for i, n in enumerate(spares):
        reg.register(WorkerReport(node_id=n, tier=1, vram_free_gb=8.0, tflops=12.7,
                                  host=f"192.168.10.{60 + i}"), at=300.0)
    for a in ids + spares:
        for b in ids + spares:
            if a != b:
                reg.record_link(a, b, 25.0)
    later = 300.0 + d.stall_after_s + 1
    beat(reg, ids + spares, upto=later, start=300.0)
    report = d.tick(now=later)

    assert job.state is JobState.PLANNED, job.reason
    assert not report.failed
    assert not set(job.progress.stages) & set(nodes), "planned back onto the silent machines"
    assert all(reg.held_out(n) for n in nodes)


def test_a_machine_that_collected_its_stage_and_is_still_loading_is_not_held_out():
    """A laptop fetching a model over a slow link asks once and then says
    nothing for as long as the download takes; that is the start clock's to
    judge, not a machine that stopped asking."""
    reg, ids = pool(n=1)
    q = JobQueue(reg)
    q.plan(q.submit("m", model(layers=4)), now=300.0)
    assert q.assignment_for("lab0", reg, at=300.0) is not None
    d = Dispatcher(reg, q)
    d.tick(now=301.0)

    later = 300.0 + d.start_within_s + 30.0
    beat(reg, ids, upto=later, start=300.0)
    d.tick(now=later)

    assert reg.held_out("lab0") == ""


def test_a_broken_card_the_job_woke_onto_is_planned_around_when_a_spare_can():
    d, q, job, reg, ids, bad, t = _woke_onto_a_broken_card(spare=1)
    report = d.tick(now=t)

    assert job.state is JobState.PLANNED, job.reason
    assert not report.failed, report.failed
    assert bad not in job.progress.stages
    assert job.resume_step == RESUMES_AT


def test_a_job_rejected_for_an_empty_pool_is_revived_and_wakes_where_it_left_off():
    """The operator's way back from D24: the job sleeps at its frozen resume
    point, wakes on the ordinary morning path, and nothing the rejection paid
    is paid again, while what it trains after is paid at its end."""
    d, q, job, reg, ids, night = _rejected_by_an_empty_pool()
    paid = q.credit_entries(job.job_id)
    assert paid and job.settled and job.resume_step == RESUMES_AT

    assert q.revive(job, "revived by the operator") is None
    assert job.state is JobState.HIBERNATING and not job.settled
    assert f"hibernating at step {RESUMES_AT}" in job.reason and not job.problem

    # Each machine's agent was started again this morning with nothing
    # loaded, so it offers its whole card. A job that kept its plan is given
    # back what it held (`credit_own_footprint`); a rejected one has no plan.
    morning = night + 19 * 3600
    beat(reg, ids, upto=morning, start=morning - 300.0)
    for n in ids:
        reg.heartbeat(n, vram_free_gb=reg.report(n).vram_total_gb or 12.0, at=morning)
    report = d.tick(now=morning)
    assert job.state is JobState.PLANNED, job.reason
    assert [j for j, _ in report.woke] == [job.job_id]
    assert job.resume_step == RESUMES_AT and job.restarts == 0
    assert q.credit_entries(job.job_id) == paid, "the rejection's pay is not paid again"

    for n in list(job.progress.stages):
        q.assignment_for(n, reg)
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 60, "loss": 1.2},
        ])
    later = q.settle(job)
    assert later, "the work after the wake is paid"
    assert len(q.credit_entries(job.job_id)) == len(paid) + len(later)


def test_only_a_rejected_job_with_a_frozen_point_is_revived():
    d, q, job, reg, ids, night = _rejected_by_an_empty_pool()
    assert q.revive(job, "once") is None
    assert "only a rejected or failed job" in (q.revive(job, "twice") or "")

    # Without a checkpoint a recovery refuses rather than rejects; this one
    # was rejected some other way, with nothing to wake from.
    _, q2, bare, *_ = running(spare=0, checkpoint_at=None)
    q2._reject(bare, "nothing left that can hold this job: no peers offered")  # noqa: SLF001
    assert "no frozen checkpoint" in (q2.revive(bare, "x") or "")
    assert bare.state is JobState.REJECTED


def test_a_job_failed_by_its_start_clock_after_waking_is_revived_at_its_frozen_point():
    """The pilot's week, 2026-11-05 07:13: it woke at its frozen resume point
    onto a card that needed a reset, nothing reported, and the start clock
    failed it. The card is fixed by a reboot; the operator brings the run back
    to where it slept, as for a rejection (D24)."""
    d, q, job, reg, ids, nodes = evening()
    night = 300.0 + d.stall_after_s + 1
    d.tick(now=night)
    morning = night + 19 * 3600
    beat(reg, ids, upto=morning, start=morning - 300.0)
    for n in ids:
        reg.heartbeat(n, vram_free_gb=8.0, at=morning)
    d.tick(now=morning)
    for n in sorted(job.progress.stages):
        q.assignment_for(n, reg, at=morning)
    late = morning + d.start_within_s + 1
    beat(reg, ids, upto=late, start=morning)
    d.tick(now=late)
    assert job.state is JobState.FAILED, job.reason
    assert "no stage reported" in job.reason

    assert q.revivable(job) is True
    assert q.revive(job, "its card was reset") is None
    assert job.state is JobState.HIBERNATING and not job.settled
    assert job.resume_step == RESUMES_AT and f"hibernating at step {RESUMES_AT}" in job.reason


def test_a_job_says_whether_it_can_be_revived_before_anyone_tries():
    """What the dashboard draws a Revive button from: true exactly when
    `revive` would act, so the button is never offered to be refused (F1)."""
    d, q, job, reg, ids, night = _rejected_by_an_empty_pool()
    assert q.revivable(job) is True
    assert q.revive(job, "once") is None
    assert q.revivable(job) is False                  # asleep now, not rejected

    _, q2, bare, *_ = running(spare=0, checkpoint_at=None)
    assert q2.revivable(bare) is False                # running
    q2._reject(bare, "nothing left that can hold this job: no peers offered")  # noqa: SLF001
    assert q2.revivable(bare) is False                # rejected, nothing frozen


def test_one_laptop_arriving_early_puts_the_job_back_to_sleep():
    """Not enough to hold it is a fact about eight in the morning, not a verdict
    on the job. Rejecting would settle it and make it terminal, so a night's
    work would be closed out because somebody arrived early."""
    d, q, job, reg, ids, nodes = evening()
    night = 300.0 + d.stall_after_s + 1
    d.tick(now=night)

    morning = night + 19 * 3600
    beat(reg, [ids[0]], upto=morning, start=morning - 300.0)
    report = d.tick(now=morning)

    assert job.state is JobState.HIBERNATING
    assert not report.woke
    assert not job.settled
    assert not q.credit_entries(job.job_id)


def test_a_restored_job_can_sleep_and_wake_across_an_orchestrator_restart(tmp_path):
    from daemon.store.sqlite import Store

    db = str(tmp_path / "orch.db")
    reg, ids = pool(n=4, upto=300.0)
    q = JobQueue(reg, Store(db))
    job = q.plan(q.submit("m", model()), now=300.0)
    for n in sorted(job.progress.stages):
        q.record_progress(job, n, [{"event": "step", "step": 10}], at=300.0)
    d = Dispatcher(reg, q)
    d.tick(now=300.0)
    before = time.time()
    d.tick(now=300.0 + d.stall_after_s + 1)
    assert job.state is JobState.HIBERNATING
    assert before <= job.asleep_since <= time.time(), "when it went to sleep, on the wall clock"
    q.store.close()

    back = JobQueue(WorkerRegistry(), Store(db))
    restored = back.get(job.job_id)
    assert restored is not None
    assert restored.state is JobState.HIBERNATING
    assert restored.restarts == 0
    assert restored.last_report_at is None, "a restored sleeper must not be judged"
    # The page says "asleep since" after a night that outlasted the coordinator.
    assert restored.asleep_since == job.asleep_since


# ───────────────────── D23: a room emptying, not N crashes ─────────────────────


def test_a_stage_that_dies_before_it_starts_is_not_left_planned_forever():
    """`record_progress` leaves an errored job alone while a checkpoint exists,
    and the dispatcher only read errors on a job it thought was running, so a
    job sat `planned` with a dead stage and nothing ever looked. Waking a
    hibernating job puts it back into exactly this state, which is how it was
    found."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    d.tick(now=300.0)
    job.state = JobState.PLANNED                       # as a wake leaves it
    q.record_progress(job, nodes[0], [
        {"event": "error", "error": "CUDA out of memory"},
    ], at=310.0)
    assert job.state is JobState.PLANNED, "the fixture must reproduce the state"

    beat(reg, ids, upto=320.0, start=300.0)
    report = d.tick(now=320.0)

    # A successful recovery ends in `planned` again, on different machines. What
    # must not happen is the pass going by with nothing recorded and the dead
    # stage still holding the job.
    assert [j for j, _ in report.recovered] == [job.job_id]
    assert job.restarts == 1
    assert "before starting" in job.reason
    assert nodes[0] not in job.progress.stages, "it was handed back to the dead machine"


def test_a_plan_whose_pool_vanished_before_anyone_fetched_it_waits():
    """Found on hardware. A job submitted while the one machine was between
    heartbeats was re-planned against an empty pool, which can only reject it,
    and it went from `planned` to `rejected` in forty seconds. The same D23
    mistake as the running path, one branch over."""
    d, q, job, reg, ids = planned()
    assert job.state is JobState.PLANNED

    d.tick(now=300.0 + 200.0)          # everyone quiet; nobody ever fetched

    assert job.state is JobState.HIBERNATING
    assert job.state is not JobState.REJECTED
    assert not job.settled


def test_a_majority_leaving_at_once_is_an_evacuation_and_nothing_is_spent():
    """Machines fail independently, so three failing inside a minute is the
    product of three small numbers. People leave together, because a class ends,
    and the two want opposite remedies."""
    d, q, job, reg, ids, nodes = evening(spare=4)
    staying, leaving = nodes[0], nodes[1:]
    at = 400.0
    beat(reg, [staying, *ids[len(nodes):]], upto=at, start=300.0)
    q.record_progress(job, staying, [{"event": "step", "step": 50}], at=at)

    report = d.tick(now=at)

    assert job.state is JobState.DRAINING
    assert job.restarts == 0, "a restart spent on a room that is emptying is wasted"
    assert not report.recovered and not report.failed
    assert [j for j, _ in report.draining] == [job.job_id]
    assert str(len(leaving)) in job.reason


def test_one_machine_leaving_is_not_an_evacuation():
    """Half is not a majority, and one laptop closing is the ordinary case D13
    was built for. Draining here would delay every real recovery by ten
    minutes."""
    d, q, job, reg, ids, nodes = evening(spare=4)
    at = 400.0
    beat(reg, [n for n in ids if n != nodes[0]], upto=at, start=300.0)
    for n in nodes[1:]:
        q.record_progress(job, n, [{"event": "step", "step": 50}], at=at)

    report = d.tick(now=at)

    assert job.state is not JobState.DRAINING
    assert report.recovered, "an ordinary loss must still be recovered"


def test_a_draining_job_that_fills_up_again_goes_back_to_training():
    d, q, job, reg, ids, nodes = evening(spare=4)
    at = 400.0
    beat(reg, [nodes[0], *ids[len(nodes):]], upto=at, start=300.0)
    q.record_progress(job, nodes[0], [{"event": "step", "step": 50}], at=at)
    d.tick(now=at)
    assert job.state is JobState.DRAINING

    back = at + 60.0
    beat(reg, ids, upto=back, start=at)
    d.tick(now=back)

    assert job.state is JobState.RUNNING
    assert "came back" in job.reason
    assert job.restarts == 0


def test_a_draining_job_whose_last_machine_leaves_sleeps():
    d, q, job, reg, ids, nodes = evening(spare=4)
    at = 400.0
    beat(reg, [nodes[0], *ids[len(nodes):]], upto=at, start=300.0)
    q.record_progress(job, nodes[0], [{"event": "step", "step": 50}], at=at)
    d.tick(now=at)
    assert job.state is JobState.DRAINING

    d.tick(now=at + 400.0)

    assert job.state is JobState.HIBERNATING
    assert job.restarts == 0


def test_a_drain_that_goes_on_too_long_becomes_an_ordinary_recovery():
    """Draining is a guess. This is what it costs to be wrong: the survivors
    keep training throughout, and an ordinary recovery is delayed by the wait
    and by nothing else."""
    from daemon.scheduler.dispatch import EVACUATION_PATIENCE_S

    d, q, job, reg, ids, nodes = evening(spare=4)
    at = 400.0
    alive = [nodes[0], *ids[len(nodes):]]
    beat(reg, alive, upto=at, start=300.0)
    q.record_progress(job, nodes[0], [{"event": "step", "step": 50}], at=at)
    d.tick(now=at)
    assert job.state is JobState.DRAINING

    later = at + EVACUATION_PATIENCE_S + 1
    beat(reg, alive, upto=later, start=at)
    q.record_progress(job, nodes[0], [{"event": "step", "step": 60}], at=later)
    report = d.tick(now=later)

    assert job.state is not JobState.DRAINING
    assert report.recovered or report.failed, "the wait has to end in a decision"


# ───────────────────── D23: the orchestrator's own network ─────────────────────


def test_nobody_is_condemned_while_the_orchestrator_is_off_the_network():
    """The same silence, and the orchestrator is the one causing it. Four
    separate paths here have already read "the orchestrator was busy" as "the
    machine is dead"; this is that error with the whole pool as its blast
    radius."""
    d, q, job, reg, ids, nodes = evening()
    d.check_network = lambda: False        # type: ignore[method-assign]

    report = d.tick(now=300.0 + d.stall_after_s + 1)

    assert job.state is JobState.RUNNING, "it decided something on its own outage"
    assert not report.failed and not report.hibernated
    assert job.restarts == 0


def test_the_canary_is_asked_once_and_only_when_something_looks_wrong():
    d, q, job, reg, ids, nodes = evening()
    asked = []
    d.check_network = lambda: (asked.append(1), True)[1]  # type: ignore[method-assign]

    beat(reg, ids, upto=400.0, start=300.0)
    for n in nodes:
        q.record_progress(job, n, [{"event": "step", "step": 50}], at=400.0)
    d.tick(now=400.0)
    assert asked == [], "a pool with nothing wrong probed its own network"

    d.tick(now=400.0 + d.stall_after_s + 1)
    d.tick(now=400.0 + d.stall_after_s + 2)
    assert len(asked) == 1, "the answer is cached; one probe serves the pass"


def test_the_canary_proves_absence_and_never_presence(monkeypatch):
    """It answers False only when the kernel says there is no route, and it must
    never raise: an exception here would take down the pass it guards.

    A real routing failure cannot be arranged portably - inside a container
    almost every address routes through the bridge - so the failure is injected
    at the one place it can come from.
    """
    from daemon.scheduler import dispatch

    # No address means no opinion. A canary that cannot see is not a fire.
    assert dispatch.network_is_up(None) is True
    # A machine with a route says so, without sending anything.
    assert dispatch.network_is_up("192.0.2.1") is True

    class NoRoute:
        def __init__(self, *a, **k): pass
        def connect(self, _): raise OSError(101, "Network is unreachable")
        def close(self): pass

    monkeypatch.setattr(dispatch.socket, "socket", NoRoute)
    assert dispatch.network_is_up("192.0.2.1") is False


def test_the_default_gateway_is_read_rather_than_shelled_out_for():
    """A subprocess per probe is not something to put in a loop that fires every
    ten seconds, and a machine with no default route disables the check rather
    than failing it."""
    from daemon.scheduler.dispatch import default_gateway

    found = default_gateway()
    assert found is None or found.count(".") == 3


def test_a_finished_stage_is_not_parked_at_a_boundary():
    """A job of 40 steps syncing every 10 ends at step 39, which is a boundary
    step: every finished stage read as mid-exchange, for good (the 2026-09-30
    cable-pull drill)."""
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    job.sync_every = 10
    for n in nodes:
        q.record_progress(job, n, [{"event": "step", "step": 39}], at=300.0)
    assert _at_a_sync_boundary(job)
    for n in nodes:
        job.progress.stages[n].state = "done"
    assert not _at_a_sync_boundary(job)


def test_a_machine_silent_at_a_boundary_past_the_grace_is_not_waiting():
    """The drill: a machine left the switch at step 29 of a sync every 10. Its
    last report stays at a boundary forever, so without a bound it was never
    condemned and the job never finished."""
    from daemon.scheduler.dispatch import BOUNDARY_GRACE_S

    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    job.sync_every = 10
    q.record_progress(job, nodes[0], [{"event": "step", "step": 29}], at=300.0)
    for n in nodes[1:]:
        q.record_progress(job, n, [{"event": "step", "step": 39}], at=300.0)
        job.progress.stages[n].state = "done"
    quiet = {nodes[0]: 1000.0}
    assert _at_a_sync_boundary(job, quiet, 1000.0 + BOUNDARY_GRACE_S - 1)
    assert not _at_a_sync_boundary(job, quiet, 1000.0 + BOUNDARY_GRACE_S + 1)
    # With nobody quiet, a stage at a boundary is still read as waiting there.
    assert _at_a_sync_boundary(job, {}, 1e9)


def test_a_room_that_says_goodbye_at_a_boundary_sleeps_at_once():
    """The 2026-09-30 pilot rehearsal: every machine detached at the end of
    the day, the night fell on a sync boundary, and the barrier's shield held
    the job for ten minutes before it hibernated. A goodbye is not silence."""
    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    job.sync_every = 20
    for n in nodes:
        q.record_progress(job, n, [{"event": "step", "step": 19}], at=300.0)
    assert _at_a_sync_boundary(job)
    d.tick(now=300.0)
    for n in ids:
        reg.drop(n)
    d.tick(now=330.0)
    assert job.state is JobState.HIBERNATING, job.reason
    assert job.restarts == 0


def test_a_goodbye_is_forgotten_when_the_machine_registers_again():
    from daemon.node.workers import WorkerReport

    d, q, job, reg, ids, nodes = running(spare=0, checkpoint_at=40)
    reg.drop(ids[0])
    assert reg.said_goodbye(ids[0])
    reg.register(WorkerReport(node_id=ids[0], tier=1, vram_free_gb=8.0, tflops=12.7))
    assert not reg.said_goodbye(ids[0])


def test_a_recovery_that_needs_another_job_s_machine_sleeps_until_it_is_free():
    """A machine is in one job at a time (BACKLOG D25). The spare a recovery
    would take is another job's, so the first sleeps on its checkpoint rather
    than taking it or being refused, and wakes once the other is done."""
    d, q, job, reg, ids, nodes = running(spare=1, checkpoint_at=40)
    spare = next(n for n in ids if n not in nodes)
    other = q.plan(q.submit("small", model(layers=2, layer_gb=1.0)), now=300.0)
    assert other.state is JobState.PLANNED
    assert set(other.progress.stages) == {spare}
    q.record_progress(other, spare, [{"event": "step", "step": 1}], at=300.0)

    silence(reg, ids, gone=nodes[0], upto=900.0)
    q.record_progress(other, spare, [{"event": "step", "step": 2}], at=900.0)
    report = d.tick(now=900.0)
    assert job.state is JobState.HIBERNATING, job.reason
    assert job.resume_step == RESUMES_AT
    assert spare in job.reason
    assert other.state is JobState.RUNNING
    assert [j for j, _ in report.hibernated] == [job.job_id]

    q.cancel(other, why="done with it")
    # The sleeping job's trainers stopped, and the other's machine is free: its
    # agent registers again once the trainer has gone, as every agent does after
    # a job, which is what says its card is back (D115).
    reg.register(reg.report(spare), at=900.0)
    beat(reg, [n for n in ids if n != nodes[0]], upto=960.0, start=900.0, vram_free_gb=8.0)
    d.tick(now=960.0)
    assert job.state is JobState.PLANNED, job.reason
    assert spare in job.progress.stages and nodes[0] not in job.progress.stages


# ───────────── a review of recovery, sleep and wake (2026-11-08) ─────────────


def _slept_and_woken():
    d, q, job, reg, ids, nodes = evening()
    night = 300.0 + d.stall_after_s + 1
    d.tick(now=night)
    assert job.state is JobState.HIBERNATING
    return d, q, job, reg, ids, nodes, night + 19 * 3600


def test_a_wake_starts_every_group_afresh_not_as_last_night_s_groups_were():
    """A whole-job plan numbers its groups from 0, and kept `excused_groups`:
    a group excused the evening before was born excused, its syncs counted as
    missed and the job ended at the other group's last step."""
    d, q, job, reg, ids, nodes, morning = _slept_and_woken()
    job.excused_groups = {0}
    job.group_missed_syncs = {0: 1}
    job.group_rates = {0: 2.0}
    job.group_restarts = {0: 2}
    job.group_rollbacks = {0: 3}
    beat(reg, ids, upto=morning, start=morning - 300.0, vram_free_gb=8.0)
    d.tick(now=morning)
    assert job.state is JobState.PLANNED
    assert (job.excused_groups, job.group_missed_syncs, job.group_rates,
            job.group_restarts, job.group_rollbacks) == (set(), {}, {}, {}, {})


def test_a_wake_onto_the_same_machines_forgets_last_night_s_sync_uploads():
    """Kept, one sent at step 19 before a sleep that resumes at 41's rewind
    closed the morning's first outer step with weights from a run the resume
    went back past, and held the barrier open from the first second."""
    d, q, job, reg, ids, nodes, morning = _slept_and_woken()
    job.sync_every = 20
    q.store.put_adapter(job.job_id, nodes[0], b"x", tensors=1, rank=8, alpha=16,
                        targets="q", at=0.0, step=0, kind="sync")
    beat(reg, ids, upto=morning, start=morning - 300.0, vram_free_gb=8.0)
    d.tick(now=morning)
    assert set(job.progress.stages) == set(nodes), "the fixture woke elsewhere"
    assert q.store.adapter_meta(job.job_id, kind="sync") == []
    assert not q.sync_open(job)


def test_a_sleeping_job_gives_back_no_memory_it_no_longer_holds():
    """Its trainers stopped for the night (D28), so what the machines report
    is free; crediting the stages' footprint again placed 4 GB on 3 GB."""
    from daemon.scheduler.jobs import credit_own_footprint

    d, q, job, reg, ids, nodes, morning = _slept_and_woken()
    beat(reg, ids, upto=morning, start=morning - 300.0)
    peers = reg.dispatchable_peers(morning)
    assert peers and credit_own_footprint(job, peers) == peers


def test_the_frozen_resume_point_is_a_checkpoint_until_the_new_stages_write_one():
    """After a recovery or a wake cleared the shards, `checkpoint_step` said
    -1 with the resume file at 41 standing: the next error failed the job and
    the next departure was refused a recovery. With a sync, the boundary at 20
    was taken over the frozen 41."""
    d, q, job, reg, ids, nodes = running(checkpoint_at=40)
    assert q.freeze_checkpoint(job) == RESUMES_AT
    q.clear_shards(job)
    assert q.checkpoint_step(job) == RESUMES_AT
    assert q.freeze_checkpoint(job) == RESUMES_AT
    job.sync_every = 20
    q.store.put_sync(job.job_id, outer_step=1, weights=b"w" * 64, momentum=b"m" * 16,
                     drift=0.0, groups=[0], at=0.0)
    assert q.checkpoint_step(job) == RESUMES_AT
    assert q.checkpoint_step(job, before=30) == 20


def test_a_job_whose_resume_point_is_its_last_outer_sync_can_be_revived():
    """`revivable` asked only for a frozen file, and a job with outer sync
    resumes at its last boundary from the global weights, which `/resume`
    serves, with no file frozen (review, 2026-11-08)."""
    _, q, job, *_ = running(spare=0, checkpoint_at=None)
    job.sync_every = 20
    q.store.put_sync(job.job_id, outer_step=2, weights=b"w" * 64, momentum=b"m" * 16,
                     drift=0.0, groups=[0], at=0.0)
    job.resume_step = 40
    q._reject(job, "nothing left that can hold this job: no peers offered")  # noqa: SLF001
    assert q.revivable(job) is True
    assert q.revive(job, "the room was only closed") is None
    assert job.state is JobState.HIBERNATING


def test_a_failed_job_revived_is_not_paid_again_for_the_run_that_failed():
    """A failure settles and keeps the plan, unlike a rejection, so the wake's
    `_settle_outgoing` paid the same stages again (review, 2026-11-08)."""
    d, q, job, reg, ids, nodes = evening()
    night = 300.0 + d.stall_after_s + 1
    d.tick(now=night)
    morning = night + 19 * 3600
    beat(reg, ids, upto=morning, start=morning - 300.0, vram_free_gb=8.0)
    d.tick(now=morning)
    for n in sorted(job.progress.stages):
        q.assignment_for(n, reg, at=morning)
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 100, "loss": 1.4},
        ], at=morning)
    q.mark_failed(job, "its card needed a reset")
    paid = len(q.credit_entries(job.job_id))
    assert paid > 0
    assert q.revive(job, "the card was reset") is None
    later = morning + 3600
    beat(reg, ids, upto=later, start=later - 300.0, vram_free_gb=8.0)
    d.tick(now=later)
    assert job.state is JobState.PLANNED, job.reason
    assert len(q.credit_entries(job.job_id)) == paid
