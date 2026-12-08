"""The data-parallel group as the failure domain, not the job (#32).

Recovery used to restart the whole job with a replacement set. That is the
industry baseline rather than a deficit - TorchElastic kills every surviving
worker on a membership change, and Determined and Ray Train both restart from a
checkpoint - but TorchFT does better on exactly this topology, and for a reason
that applies here: pipeline stages live *inside* a data-parallel group, so a
stage death is confined to its group.

Meta measured 82.3% step efficiency at a failure every 60 seconds over 1100
failures. What makes it reachable for us is #31: groups exchange **adapters, not
activations**, so a replacement group has no peer waiting on a tensor from the
one it replaced. It only has to be present at the next outer sync.

The tests below are mostly about what must *not* move. A group failure that
disturbed the surviving groups - their machines, their step counts, their shards
- would be a whole-job restart wearing a different name, and the interesting
failures all look like that.
"""

from __future__ import annotations

import pytest

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.dispatch import Dispatcher
from daemon.scheduler.jobs import DEFAULT_SYNC_EVERY, JobQueue, JobState
from daemon.scheduler.outer import accept_sync
from daemon.scheduler.topology import ModelProfile
from daemon.store.sqlite import Store

GB = 1_000_000_000


def model(layers: int = 8, layer_gb: float = 1.2) -> ModelProfile:
    """Small enough that a group is one or two machines, so an eight-machine
    pool plans several groups and still has spares to recover onto."""
    n = int(layer_gb * GB)
    return ModelProfile(
        name="test-model", hidden_size=2048,
        per_layer_bytes=tuple([n] * layers), per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0, lm_head_bytes=0,
    )


def beat(reg: WorkerRegistry, ids: list[str], upto: float, start: float = 0.0) -> None:
    t = start
    while t < upto:
        t += 30.0
        for n in ids:
            reg.heartbeat(n, at=t)


def pool(n: int, upto: float = 300.0) -> tuple[WorkerRegistry, list[str]]:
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


def adapter_bytes(layers) -> bytes:
    """A shard shaped like a real one, so the sync path can actually run."""
    from array import array

    from daemon.models.adapter import Tensor, write
    from daemon.models.diloco import from_floats

    return write([
        Tensor(
            name=f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight",
            dtype="F32", shape=(1, 2),
            data=from_floats(array("f", [1.0, 1.0]), "F32"),
        )
        for i in layers for ab in ("A", "B")
    ])


@pytest.fixture
def running(tmp_path):
    """A G>1 job that has completed one outer sync, on a pool with spares.

    Two things the first version of this got wrong, both of which are facts
    about the system rather than about the test.

    **The planner consumes the whole pool.** `n_groups = len(peers) //
    stages_per_group`, so eight machines and a two-stage model give four groups
    of two and nothing spare - and a group failure on a fully committed pool has
    nowhere to go. The spares are registered *after* planning, which is also
    what recovery looks like in reality: a machine that was busy becomes free,
    or a laptop joins.

    **The clock has to keep running.** `dispatchable_peers` asks who has
    heartbeated recently, so ticking at 400 s against a registry last beaten at
    300 s finds an empty pool and refuses every recovery for the wrong reason.
    """
    reg, ids = pool(8)
    store = Store(tmp_path / "o.db")
    q = JobQueue(reg, store)
    job = q.plan(q.submit("m", model()), now=300.0)
    assert job.state is JobState.PLANNED
    if job.plan.num_groups < 2:
        pytest.skip("this pool planned one group")
    assert job.sync_every == DEFAULT_SYNC_EVERY

    spares = [f"spare{i}" for i in range(4)]
    for i, node in enumerate(spares):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{40 + i}"),
            at=300.0,
        )
    everyone = ids + spares
    for a in everyone:
        for b in everyone:
            if a != b:
                reg.record_link(a, b, 25.0)
    beat(reg, everyone, upto=420.0, start=300.0)

    # A worker reports the VRAM free *while it trains*, so a machine holding a
    # stage of this job reports what is left over. Leaving every peer at its idle
    # figure makes a re-plan look as though the pool has room it does not have,
    # and it hid the opposite bug in production: re-planning a running job asked
    # whether it would fit alongside itself and was told no.
    held = {s.node_id: s.bytes_required for g in job.plan.groups for s in g.stages}
    for node, taken in held.items():
        report = reg.report(node)
        assert report is not None
        reg.heartbeat(node, vram_free_gb=report.vram_free_gb - taken / 1e9, at=420.0)

    # Every stage reports and then contributes to outer step 0, so the job is
    # RUNNING and there are global weights to recover onto.
    for node in list(job.progress.stages):
        q.record_progress(job, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 20, "loss": 1.5},
        ])
    for group_id, nodes in q.groups(job).items():
        for node in nodes:
            span = next(
                (s.layer_start, s.layer_end)
                for g in job.plan.groups if g.group_id == group_id
                for s in g.stages if s.node_id == node
            )
            accept_sync(q, job, node, adapter_bytes(range(*span)), 0, at=1.0)
    assert q.sync_step(job) == 1, "the fixture needs one completed outer step"
    return Dispatcher(reg, q), q, job, reg, everyone, store


def test_averaging_happens_with_the_orchestrator_lock_released(running, monkeypatch):
    """The barrier must not freeze the pool while it does its arithmetic.

    Every method on `JobQueue` holds one shared RLock. Averaging is far too slow
    to hold it through: 13.7 s measured on a 33.4M-parameter model across three
    groups in bf16, and it is linear in parameters - about a minute at 135M,
    several at 1B. Nothing else moves meanwhile: no heartbeat, no progress
    report, no assignment poll, no dispatcher tick.

    On the live three-GPU run the fourth outer step held it long enough that
    every worker's heartbeat timed out, the phi-accrual detector marked all
    three unhealthy at once, recovery re-planned, and the re-plan found no
    dispatchable peers. A job whose three stages were training at step 59 was
    rejected by its own coordinator, and the heartbeats were 200 OK a second
    later.

    Asserted as a shape rather than a duration: another thread can take the lock
    at the moment the arithmetic runs. `acquire(blocking=False)` on the calling
    thread cannot answer this - an RLock is reentrant - so the probe is a thread.
    """
    import threading

    from daemon.models import diloco as diloco_mod

    _d, q, job, _reg, _everyone, _store = running
    free_during: list[bool] = []
    real = diloco_mod.apply

    def probe(*args, **kwargs):
        box: list[bool] = []

        def take() -> None:
            # Acquired and released in the same thread: an RLock belongs to
            # whoever took it, and releasing from another raises.
            got = q.lock.acquire(timeout=0.5)
            box.append(got)
            if got:
                q.lock.release()

        t = threading.Thread(target=take)
        t.start()
        t.join()
        free_during.append(bool(box and box[0]))
        return real(*args, **kwargs)

    monkeypatch.setattr(diloco_mod, "apply", probe)

    # The second outer step: the first was seeded by the fixture, so this one
    # goes through `apply` rather than `seed`.
    for group_id, nodes in q.groups(job).items():
        for node in nodes:
            span = next(
                (s.layer_start, s.layer_end)
                for g in job.plan.groups if g.group_id == group_id
                for s in g.stages if s.node_id == node
            )
            accept_sync(q, job, node, adapter_bytes(range(*span)), 1, at=2.0)

    assert free_during, "the outer step never closed, so nothing was measured"
    assert all(free_during), (
        "the orchestrator lock was held while averaging; every heartbeat, "
        "progress report and assignment poll blocks behind it"
    )
    assert q.sync_step(job) == 2


def test_the_barrier_streams_when_the_shards_are_on_disk(running, monkeypatch):
    """The whole point of the shards being files. `diloco.apply` parses every
    group's model, the previous global weights and the momentum at once -
    measured at 9.1x the model, so 2.4 GB at 135M and about 18 GB at 1-2B, on an
    orchestrator with 7 GB.

    Asserted as which function ran, because the memory itself is not observable
    from a test: `apply` must not be reached once there are files to stream.
    """
    from daemon.models import diloco as diloco_mod

    _d, q, job, _reg, _everyone, store = running
    took: list[str] = []
    real_mem, real_disk = diloco_mod.apply, diloco_mod.apply_to
    monkeypatch.setattr(diloco_mod, "apply",
                        lambda *a, **k: (took.append("memory"), real_mem(*a, **k))[1])
    monkeypatch.setattr(diloco_mod, "apply_to",
                        lambda *a, **k: (took.append("disk"), real_disk(*a, **k))[1])

    # The fixture seeded outer step 0 with in-memory blobs, so put this step's
    # shards where a real upload puts them. The last one goes through
    # `accept_sync`, which is what closes the step.
    def stage_span(group_id, node):
        return next(
            (s.layer_start, s.layer_end)
            for g in job.plan.groups if g.group_id == group_id
            for s in g.stages if s.node_id == node
        )

    arriving = [(g, n) for g, nodes in q.groups(job).items() for n in nodes]
    for group_id, node in arriving:
        blob = adapter_bytes(range(*stage_span(group_id, node)))
        where = store.scratch(job.job_id, f"sync-{node}.safetensors")
        assert where is not None
        where.write_bytes(blob)
        if (group_id, node) == arriving[-1]:
            accept_sync(q, job, node, b"", 1, at=2.0,
                        path=str(where), size=len(blob))
        else:
            store.put_adapter(
                job.job_id, node, tensors=0, rank=0, alpha=0, targets="",
                at=2.0, step=1, kind="sync", path=str(where), size=len(blob),
            )

    assert took == ["disk"], took
    assert q.sync_step(job) == 2
    # And the result is on disk, not in the row.
    row = next(iter(store._db.execute(
        "SELECT weights, weights_path FROM sync WHERE job_id = ?", (job.job_id,))))
    assert row["weights"] == b"" and row["weights_path"]


def group_nodes(q, job):
    return {g: set(n) for g, n in q.groups(job).items()}


# ─────────────────── one group dies, the others do not ───────────────────


def test_a_dead_stage_replaces_its_group_and_leaves_the_others_alone(running):
    d, q, job, reg, ids, _ = running
    before = group_nodes(q, job)
    victim_group = sorted(before)[0]
    survivor = sorted(before)[1]
    victim = sorted(before[victim_group])[0]

    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    report = d.tick(now=400.0)

    assert job.state is JobState.RUNNING, "the surviving groups never stopped"
    assert job.job_id in [j for j, _ in report.recovered]
    after = group_nodes(q, job)
    assert after[survivor] == before[survivor], "a healthy group was disturbed"
    assert after[victim_group] != before[victim_group]
    assert victim not in after[victim_group], "handed back to the machine that died"


def test_the_surviving_group_keeps_its_progress(running):
    """Its step count and loss curve are live data that the credit basis is
    computed from. A group failure that reset them would charge the pool for
    work it then threw away."""
    d, q, job, reg, ids, _ = running
    before = group_nodes(q, job)
    survivor = sorted(before)[1]
    kept = {n: job.progress.stages[n].step for n in before[survivor]}

    victim = sorted(before[sorted(before)[0]])[0]
    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    d.tick(now=400.0)

    for node, step in kept.items():
        assert node in job.progress.stages, f"{node} was dropped"
        assert job.progress.stages[node].step == step


def test_the_surviving_group_keeps_its_shards(running):
    """They are what lets an outer sync still happen while one group is being
    rebuilt. Clearing every shard - which is what whole-job recovery does - would
    turn a group failure into a job-wide loss of exactly that state."""
    d, q, job, reg, ids, store = running
    before = group_nodes(q, job)
    victim_group, survivor = sorted(before)[0], sorted(before)[1]
    victim = sorted(before[victim_group])[0]

    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    d.tick(now=400.0)

    left = set(store.adapter_shards(job.job_id, kind="sync"))
    assert before[survivor] <= left, "the healthy group's shards were dropped"
    assert victim not in left, "the dead machine's shards were kept"


def test_the_replacement_resumes_at_the_last_outer_sync(running):
    """Not at the job's own resume point and not at zero. The global weights it
    is about to load are the state at that boundary, so starting anywhere else
    would train from weights it does not have."""
    d, q, job, reg, ids, _ = running
    victim_group = sorted(group_nodes(q, job))[0]
    victim = sorted(group_nodes(q, job)[victim_group])[0]

    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    d.tick(now=400.0)

    assert job.group_resume[victim_group] == q.sync_step(job) * job.sync_every
    # And the assignment the replacement fetches carries it, while the
    # untouched group's assignment does not.
    from daemon.scheduler.assignments import assignments_for_plan

    by_group = {}
    for a in assignments_for_plan(job, reg):
        by_group.setdefault(a.group_id, set()).add(a.resume_step)
    assert by_group[victim_group] == {job.group_resume[victim_group]}
    for g, steps in by_group.items():
        if g != victim_group:
            assert steps == {job.resume_step}


def test_the_replacement_group_is_counted_separately(running):
    """One flaky machine in one group must not spend the whole job's restart
    budget - which is what a single job-wide counter would let it do."""
    d, q, job, reg, ids, _ = running
    victim_group = sorted(group_nodes(q, job))[0]
    victim = sorted(group_nodes(q, job)[victim_group])[0]

    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    d.tick(now=400.0)

    assert job.group_restarts[victim_group] == 1
    assert job.restarts == 0, "a group replacement is not a job restart"


# ──────────────── when the whole-job path is still right ────────────────


def test_a_job_with_no_outer_sync_falls_back_to_restarting_everything(tmp_path):
    """Before the first sync there is nothing every group has agreed on, so a
    replacement would start from the base model and drag the average back toward
    it at the next outer step. Restarting the job is the honest answer."""
    reg, ids = pool(8)
    store = Store(tmp_path / "o.db")
    q = JobQueue(reg, store)
    job = q.plan(q.submit("m", model()), now=300.0)
    if job.plan.num_groups < 2:
        pytest.skip("this pool planned one group")
    for node in list(job.progress.stages):
        q.record_progress(job, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 20, "loss": 1.5},
        ])
    assert q.sync_step(job) == 0

    beat(reg, ids, upto=420.0, start=300.0)
    victim = sorted(job.progress.stages)[0]
    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    d = Dispatcher(reg, q)
    d.tick(now=400.0)

    assert not job.group_restarts, "a group was replaced with nothing to rejoin"
    assert job.state in (JobState.RUNNING, JobState.PLANNED, JobState.FAILED)


def _two_groups_one_training(tmp_path):
    """A G>1 job before any checkpoint or outer sync, one group stepping and
    the rest never started: 6a96f0b0b5ee on 2026-11-09, where node-b's group
    could not load its weights (D113) while node-a's had run 7 steps."""
    reg, ids = pool(8)
    q = JobQueue(reg, Store(tmp_path / "o.db"))
    job = q.plan(q.submit("m", model()), now=300.0)
    if job.plan.num_groups < 2:
        pytest.skip("this pool planned one group")
    groups = group_nodes(q, job)
    training, *others = sorted(groups)
    for node in groups[training]:
        q.record_progress(job, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 7, "loss": 2.0},
        ])
    assert q.checkpoint_step(job) < 0 and q.sync_step(job) == 0
    return q, job, groups, training, others


def test_a_group_that_never_started_is_dropped_and_the_job_goes_on(tmp_path):
    """D114 (D43): its failure used to fail the job, the healthy group's seven
    steps with it."""
    q, job, groups, training, others = _two_groups_one_training(tmp_path)
    broken = others[0]
    victim = sorted(groups[broken])[0]
    q.record_progress(job, victim, [{"event": "error", "error": "no weights in models/m"}])

    assert job.state is JobState.RUNNING, job.reason
    assert broken not in group_nodes(q, job), "the group that never started is still in the plan"
    assert group_nodes(q, job)[training] == groups[training], "the healthy group was disturbed"
    assert victim not in job.progress.stages


def test_a_group_that_had_trained_is_not_dropped_this_way(tmp_path):
    """Only a group that never stepped: one that trained and then broke is a
    group failure, which recovery or the job's own failure answers."""
    q, job, groups, training, _ = _two_groups_one_training(tmp_path)
    victim = sorted(groups[training])[0]
    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    assert training in group_nodes(q, job)
    assert job.state is JobState.FAILED


def test_a_group_that_fails_while_the_other_is_still_loading_is_dropped(tmp_path):
    """Chaos scenario 13: a broken copy of the weights fails in seconds, before
    the healthy group's first step, and that failed the job whole."""
    reg, ids = pool(8)
    q = JobQueue(reg, Store(tmp_path / "o.db"))
    job = q.plan(q.submit("m", model()), now=300.0)
    if job.plan.num_groups < 2:
        pytest.skip("this pool planned one group")
    groups = group_nodes(q, job)
    healthy, broken, *_ = sorted(groups)
    for node in groups[healthy]:
        q.record_progress(job, node, [{"event": "ready", "microbatches": 1}])
    q.record_progress(job, sorted(groups[broken])[0], [{"event": "error", "error": "no weights"}])
    assert job.state is not JobState.FAILED
    assert not set(groups[broken]) & set(job.progress.stages)


def test_when_every_group_has_failed_the_job_still_fails(tmp_path):
    reg, ids = pool(8)
    q = JobQueue(reg, Store(tmp_path / "o.db"))
    job = q.plan(q.submit("m", model()), now=300.0)
    if job.plan.num_groups < 2:
        pytest.skip("this pool planned one group")
    for nodes in group_nodes(q, job).values():
        q.record_progress(job, sorted(nodes)[0], [{"event": "error", "error": "no weights"}])
    assert job.state is JobState.FAILED


def test_a_single_group_job_is_not_a_group_failure(tmp_path):
    """Replacing the only group is a whole-job restart wearing a different name,
    and the whole-job path already does that correctly - including freezing a
    checkpoint first."""
    reg, ids = pool(1)
    store = Store(tmp_path / "o.db")
    q = JobQueue(reg, store)
    job = q.plan(q.submit("m", model(layers=4, layer_gb=1.0)), now=300.0)
    assert job.plan.num_groups == 1, "one machine is one group"

    victim = sorted(job.progress.stages)[0]
    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    Dispatcher(reg, q).tick(now=400.0)
    assert not job.group_restarts


def test_a_group_that_cannot_be_replaced_does_not_take_the_job_with_it(running):
    """Every spare is already in the job, so there is nothing to move to. The
    job must not silently continue as if the group were still there."""
    d, q, job, reg, ids, _ = running
    before = group_nodes(q, job)
    victim_group = sorted(before)[0]
    # Everything not already in this job stops answering, so nothing is spare.
    in_job = {n for nodes in before.values() for n in nodes}
    for node in ids:
        if node not in in_job:
            reg.drop(node)

    victim = sorted(before[victim_group])[0]
    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    d.tick(now=400.0)

    assert victim_group not in job.group_restarts, "replaced onto nothing"
    assert job.state is not JobState.RUNNING or job.reason, (
        "a job that lost a group should say so"
    )


def test_the_per_group_cap_stops_an_endless_replacement(running):
    """A group whose replacement keeps dying has to stop somewhere, or a flaky
    corner of the lab burns the pool's time forever."""
    d, q, job, reg, ids, _ = running
    victim_group = sorted(group_nodes(q, job))[0]
    job.group_restarts[victim_group] = d.max_restarts

    victim = sorted(group_nodes(q, job)[victim_group])[0]
    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    d.tick(now=400.0)

    assert job.group_restarts[victim_group] == d.max_restarts, "the cap was ignored"


# ──────────────── what the replacement is allowed to look like ────────────────


def test_a_replacement_group_may_have_a_different_shape(running):
    """Deliberate, and it is the payoff for averaging by parameter name.

    A group has to come back on whatever is spare, not only on machines shaped
    like the ones that died. Groups meet at the outer sync and nowhere else, and
    `diloco.average` keys on the PEFT name, so two groups that split the model
    differently still average correctly.
    """
    d, q, job, reg, ids, _ = running
    before = group_nodes(q, job)
    victim_group = sorted(before)[0]
    victim = sorted(before[victim_group])[0]

    q.record_progress(job, victim, [{"event": "error", "error": "CUDA OOM"}])
    d.tick(now=400.0)

    plan_groups = {g.group_id: g for g in job.plan.groups}
    replaced = plan_groups[victim_group]
    # Whatever shape it came back as, it still covers the whole model - a group
    # holding a hole would produce an adapter that loads as the base for those
    # layers.
    covered = set()
    for s in replaced.stages:
        covered |= set(range(s.layer_start, s.layer_end))
    assert covered == set(range(job.profile.num_layers))


def test_the_global_weights_are_what_a_recovering_group_is_given(running):
    """`/resume` hands back the last outer sync rather than an older frozen
    checkpoint, because that is the state the surviving groups went on training
    from."""
    d, q, job, reg, ids, store = running
    blob, step = q.resume_checkpoint(job, "adapter")
    assert step == q.sync_step(job) * job.sync_every
    assert blob == bytes(store.get_sync(job.job_id)["weights"])


def test_a_machine_is_not_condemned_while_the_outer_step_is_open(running, monkeypatch):
    """The last way a healthy two-group run tore itself down.

    Both groups reached step 149, the barrier closed correctly - outer step 1,
    drift 0, which is right for a first step that seeds from the mean - and
    node-a was dropped *during the averaging*. It came back for its averaged
    slice and got `409 node-a is not a stage of job ...`, because the re-plan had
    already removed it. The sync had worked; the pool tore itself down after it.

    During a barrier the orchestrator is deliberately busy - a shard per group in
    and a slice per stage back out, 2.9 GB at 360M across two groups - so a
    heartbeat it was too busy to service is not evidence the sender died. The
    stall clock already reasons this way about silence; this is the same rule for
    liveness. A machine that really did die is still caught by that stall clock,
    which allows the full `start_within_s` while a barrier is open.
    """
    d, q, job, reg, ids, _ = running
    before = group_nodes(q, job)
    lost = sorted(before[sorted(before)[0]])[0]

    # The machine stops heartbeating, so the detector drops it from the pool.
    # Silence, not a goodbye: a goodbye is not shielded (2026-09-30).
    reg.drop(lost, said_goodbye=False)

    monkeypatch.setattr(type(q), "sync_open", lambda self, job: True)
    report = d.tick(now=400.0)
    assert job.job_id not in [j for j, _ in report.recovered], (
        "a machine was condemned while the outer step was open"
    )
    assert group_nodes(q, job) == before, "the plan changed mid-barrier"

    # The barrier closes the instant the last group arrives, and what follows -
    # averaging, then a slice served to every stage - is busier still. A stage
    # that has just finished an interval sits at `k * sync_every - 1` until it
    # has the averaged weights, and that whole window is protected too.
    monkeypatch.setattr(type(q), "sync_open", lambda self, job: False)
    for sp in job.progress.stages.values():
        sp.step = job.sync_every - 1
    d._seen_live |= set(job.progress.stages)
    report = d.tick(now=410.0)
    assert job.job_id not in [j for j, _ in report.recovered], (
        "a machine was condemned while it was fetching its averaged slice"
    )

    # And the gate is specific to the exchange: once the stages report past the
    # boundary, the same missing machine is acted on as before. `_seen_live` is
    # restored because each tick above consumed it - only a machine this
    # dispatcher has watched answer can be said to have stopped answering.
    for sp in job.progress.stages.values():
        sp.step = job.sync_every + 5
    d._seen_live |= set(job.progress.stages)
    report = d.tick(now=420.0)
    assert job.job_id in [j for j, _ in report.recovered], (
        "a genuinely absent machine must still be caught"
    )


# ───────────── a group lost at the end (the 2026-09-30 cable-pull drill) ─────────────


def _no_spares(reg, ids, job):
    """Nothing to replace a group onto, so a lost group is excused."""
    in_job = set(job.progress.stages)
    for node in ids:
        if node not in in_job:
            reg.drop(node)


def test_a_group_lost_after_the_others_finished_ends_the_job_without_a_restart(running):
    """The drill: two groups finished, the third's machine had left, and the job
    waited for it until the stall clock restarted the whole thing. The pilot
    counts restarts, so the job has to end here, done, with none."""
    d, q, job, reg, ids, _ = running
    _no_spares(reg, ids, job)
    groups = group_nodes(q, job)
    victim_group = sorted(groups)[-1]
    for g, nodes in groups.items():
        if g != victim_group:
            for n in nodes:
                q.record_progress(job, n, [{"event": "done"}])
    assert job.state is JobState.RUNNING, "one group is still out"

    victim = sorted(groups[victim_group])[0]
    q.record_progress(job, victim, [{"event": "error", "error": "the machine left"}])
    d.tick(now=400.0)

    assert job.state is JobState.DONE, job.reason
    assert job.restarts == 0
    assert "left before the end" in job.reason
    assert victim_group not in q.groups(job)
    assert job.settled


def test_the_others_finishing_after_a_group_was_excused_ends_the_job(running):
    """The same from the other side: a group excused in the last interval has
    no outer close left to drop it at, so the others' last report must be
    enough."""
    d, q, job, reg, ids, _ = running
    groups = group_nodes(q, job)
    victim_group = sorted(groups)[-1]
    assert q.excuse_group(job, victim_group, why="left")
    for g, nodes in groups.items():
        if g != victim_group:
            for n in nodes:
                q.record_progress(job, n, [{"event": "done"}])
    assert job.state is JobState.DONE, job.reason
    assert job.restarts == 0
    assert victim_group not in q.groups(job)


def test_a_quiet_machine_the_step_is_waiting_for_is_let_go_after_three_heartbeats(running):
    """The pilot rehearsal: a laptop's lid closed, and every other group sat at
    the barrier for 616 s, two deadlines, because the machine the step was
    waiting for was shielded like one the orchestrator was too busy to hear.
    Nothing averages until it arrives, so after 90 s of silence its group is
    excused and the step closes over the groups that are there."""
    from daemon.scheduler.dispatch import BARRIER_QUIET_S
    from daemon.scheduler.outer import close_stalled_sync

    d, q, job, reg, ids, _ = running
    _no_spares(reg, ids, job)
    groups = group_nodes(q, job)
    lost_group, *others = sorted(groups)
    step = q.sync_step(job)
    for g in others:
        for n in groups[g]:
            span = next((s.layer_start, s.layer_end) for grp in job.plan.groups
                        if grp.group_id == g for s in grp.stages if s.node_id == n)
            accept_sync(q, job, n, adapter_bytes(range(*span)), step, at=2.0)
    assert q.owed_to_open_step(job) == groups[lost_group]
    d.tick(now=420.0)                             # everyone seen alive once

    for n in groups[lost_group]:
        reg.drop(n, said_goodbye=False)          # a lid, not a goodbye
    t0 = 430.0
    beat(reg, [n for n in ids if n not in groups[lost_group] and reg.report(n)], t0 + 200, start=t0)
    d.tick(now=t0)
    assert lost_group not in job.excused_groups, "spared inside the grace"
    d.tick(now=t0 + BARRIER_QUIET_S + 1)
    assert lost_group in job.excused_groups, job.reason
    assert job.restarts == 0

    answer = close_stalled_sync(q, job, step, at=3.0)
    assert answer is not None and answer["closed"], "the others should not wait out the deadline"
    assert q.sync_step(job) == step + 1


def test_a_machine_that_never_came_back_to_a_new_coordinator_is_let_go(running):
    """The takeover rehearsal (U5, 2026-10-07): the stand-in's dispatcher had
    never watched the old coordinator's own machine answer, so nothing called
    it gone, and outer steps 4 and 5 each waited on its group until the
    trainers gave up and trained on alone."""
    from daemon.scheduler.dispatch import ABSENT_AFTER_START_S
    from daemon.scheduler.outer import close_stalled_sync

    _, q, job, reg, ids, _ = running
    _no_spares(reg, ids, job)
    groups = group_nodes(q, job)
    lost_group, *others = sorted(groups)
    step = q.sync_step(job)
    for g in others:
        for n in groups[g]:
            span = next((s.layer_start, s.layer_end) for grp in job.plan.groups
                        if grp.group_id == g for s in grp.stages if s.node_id == n)
            accept_sync(q, job, n, adapter_bytes(range(*span)), step, at=2.0)
    for n in groups[lost_group]:
        reg.drop(n, said_goodbye=False)
    # A new coordinator: this dispatcher has seen none of them.
    d = Dispatcher(reg, q)
    t0 = 430.0
    beat(reg, [n for n in ids if reg.report(n)], t0 + 400, start=t0)
    d.tick(now=t0)
    d.tick(now=t0 + ABSENT_AFTER_START_S - 1)
    assert lost_group not in job.excused_groups, "a machine following the new coordinator has time to"
    d.tick(now=t0 + ABSENT_AFTER_START_S + 1)
    assert lost_group in job.excused_groups, job.reason
    assert job.restarts == 0

    answer = close_stalled_sync(q, job, step, at=3.0)
    assert answer is not None and answer["closed"]
    assert q.sync_step(job) == step + 1


# ───────────── the room empties a group at a time (the 2026-10-01 rehearsal) ─────────────


def _leave_in_turn(d, q, job, reg, ids, leave):
    """Each group goes, ten seconds after the one before, with a tick between."""
    _no_spares(reg, ids, job)
    groups = group_nodes(q, job)
    order = sorted(groups)
    d.tick(now=420.0)                             # everyone seen alive once
    t = 430.0
    for i, g in enumerate(order):
        leave(g, groups[g])
        beat(reg, [n for h in order[i + 1:] for n in groups[h]], t, start=t - 30.0)
        d.tick(now=t)
        t += 10.0
    return order


def test_a_room_that_leaves_one_group_at_a_time_still_sleeps(running):
    """The rehearsal's first night after the stand-aside events: three machines
    said goodbye ten seconds apart, each group was excused in turn, and the
    last was excused as well, "healthy" being the two already gone. Nobody was
    left to condemn and no pool to call empty, so the job sat until the stall
    clock rejected it: `nothing left that can hold this job`, at five o'clock.
    A stage of an excused group is spared condemnation; it is not in the room."""
    d, q, job, reg, ids, _ = running

    def goodbye(_group, nodes):
        for n in nodes:
            reg.drop(n)

    order = _leave_in_turn(d, q, job, reg, ids, goodbye)
    assert job.state is JobState.HIBERNATING, (job.state, job.reason)
    assert job.restarts == 0
    assert order[-1] not in job.excused_groups, "the last group out is the room, not a loss"


def test_a_room_that_empties_while_the_step_waits_on_a_silent_group_sleeps(running):
    """The pilot week's third evening (2026-11-03 22:00 NPT): an outer step was
    open, node-c had uploaded and said goodbye, and node-a, whose upload was
    still going, was stopped without one. It was spared while the step was
    open, then condemned once quiet past `BARRIER_QUIET_S` and owed to the
    step; `_room` declined, since a report had come inside the barrier's
    deadline, and the recovery planned onto an empty pool and rejected the
    week's job. An empty room is never a machine that died."""
    from daemon.scheduler.dispatch import BARRIER_QUIET_S, SYNC_DEADLINE_S

    d, q, job, reg, ids, _ = running
    _no_spares(reg, ids, job)
    groups = group_nodes(q, job)
    *uploaded, owing = sorted(groups)
    step = q.sync_step(job)
    for g in uploaded:
        for n in groups[g]:
            span = next((s.layer_start, s.layer_end) for grp in job.plan.groups
                        if grp.group_id == g for s in grp.stages if s.node_id == n)
            accept_sync(q, job, n, adapter_bytes(range(*span)), step, at=2.0)
    assert q.owed_to_open_step(job) == groups[owing]
    d.tick(now=420.0)                             # everyone seen alive once

    t0 = 430.0
    # The last report came moments before, on the dispatcher's clock: node-a's
    # step lines until it was stopped.
    job.last_report_at = t0 - 5.0
    for n in groups[owing]:
        reg.drop(n, said_goodbye=False)           # stopped mid-upload: no goodbye
    for g in uploaded:
        for n in groups[g]:
            reg.drop(n)                           # the evening's goodbyes
    t = t0
    while t <= t0 + BARRIER_QUIET_S + SYNC_DEADLINE_S + 60:
        d.tick(now=t)
        assert job.state is not JobState.REJECTED, job.reason
        t += 10.0
    assert job.state is JobState.HIBERNATING, (job.state, job.reason)
    assert job.restarts == 0


def test_the_last_group_is_never_excused_in_favour_of_ones_already_gone(running):
    """The same shape by the other door: every group's trainer dies in turn.
    An excused group is not training, so it cannot be the healthy rest that
    lets the last one be excused; that is the whole job, and the whole-job
    path owns it."""
    d, q, job, reg, ids, _ = running

    def die(_group, nodes):
        q.record_progress(job, sorted(nodes)[0], [{"event": "error", "error": "it died"}])

    order = _leave_in_turn(d, q, job, reg, ids, die)
    assert set(job.excused_groups) != set(order), "every group excused, nobody training"


def test_an_unpinned_hub_dataset_spread_over_groups_is_warned_of():
    """Each group's first stage may build the corpus, and a Hub dataset with no
    revision is whatever the Hub serves that day: two builds a commit apart give
    different windows at the same positions (T27, data review, 2026-11-08)."""
    import json

    from daemon.scheduler.jobs import JobQueue

    for spec, warned in (({"source": "hf:org/corpus"}, True),
                         ({"source": "hf:org/corpus", "revision": "abc123"}, False)):
        q = JobQueue(pool(4)[0])
        job = q.plan(q.submit("m", model(layers=8, layer_gb=0.4), dataset=json.dumps(spec)),
                     now=300.0)
        assert job.plan is not None and job.plan.num_groups > 1, (job.state, job.reason)
        assert any("names no revision" in w for w in job.warnings) is warned, job.warnings


def test_the_first_commit_a_worker_built_from_pins_the_job():
    """A group that joins hours later, or restarts after the Hub moved, built
    from the newer commit and trained the same positions on other windows (T27).
    The first stage to report a commit pins the job, and every later assignment
    carries it; a second commit does not move the pin."""
    import json

    from daemon.scheduler.jobs import JobQueue

    q = JobQueue(pool(4)[0])
    job = q.submit("m", model(layers=8, layer_gb=0.4), dataset=json.dumps({"source": "hf:org/corpus"}))
    q.note_corpus(job, {"windows": 120, "revision": "a1b2c3", "corpus": "k.bin"})
    assert json.loads(job.dataset)["revision"] == "a1b2c3"
    q.note_corpus(job, {"windows": 120, "revision": "ffff00", "corpus": "k.bin"})
    assert json.loads(job.dataset)["revision"] == "a1b2c3"
    # A submitter's own revision is never rewritten.
    named = q.submit("m", model(layers=8, layer_gb=0.4),
                     dataset=json.dumps({"source": "hf:org/corpus", "revision": "v1"}))
    q.note_corpus(named, {"windows": 120, "revision": "a1b2c3", "corpus": "k.bin"})
    assert json.loads(named.dataset)["revision"] == "v1"
