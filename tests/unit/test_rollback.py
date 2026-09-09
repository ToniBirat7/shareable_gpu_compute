"""Loss-spike rollback and batch skip (D21, step 3).

PaLM's mitigation, and the reason it works is the finding underneath it: the
same batches from a *different, earlier* checkpoint did not spike. So the rewind
is what fixes a spike and the skip is insurance.
"""

from __future__ import annotations

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import MAX_ROLLBACKS, JobQueue
from daemon.scheduler.spike import SpikeDetector
from daemon.scheduler.topology import ModelProfile

GB = 1_000_000_000


def model(layers: int = 16, layer_gb: float = 1.8) -> ModelProfile:
    """Heavy enough to need every stage of the pool below."""
    n = int(layer_gb * GB)
    return ModelProfile(
        name="test-model", hidden_size=2048,
        per_layer_bytes=tuple([n] * layers), per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0, lm_head_bytes=0,
    )


def pool(n: int = 4) -> WorkerRegistry:
    reg = WorkerRegistry()
    ids = [f"lab{i}" for i in range(n)]
    for i, node in enumerate(ids):
        reg.register(WorkerReport(
            node_id=node, tier=1, vram_free_gb=8.0, vram_total_gb=8.0,
            tflops=30.0, host=f"10.0.0.{i}", port=47600,
        ), at=0.0)
    t = 0.0
    while t < 300.0:
        t += 30.0
        for node in ids:
            reg.heartbeat(node, at=t)
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, 25.0)
    return reg


def _job(q: JobQueue):
    return q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0)


def _at(step: int):
    """A stubbed `checkpoint_step` that honours the `before` bound.

    The bound is the whole of the rollback fix, so a stub that ignored it would
    let a rewind-forwards pass every test in this file - which is exactly what
    happened while these were plain constants.
    """
    def checkpoint_step(self, job, before=None):
        return step if before is None or step <= before else -1
    return checkpoint_step


def _spike(q, job, node, step, reason="above threshold", loss=99.0):
    q.record_progress(job, node, [{
        "event": "step", "step": step, "loss": loss,
        "spike": {"step": step, "loss": loss, "ema": 2.0, "reason": reason},
    }], at=300.0)


def test_a_spike_is_recorded_as_evidence_not_acted_on_by_progress():
    """The trainer reports; the orchestrator decides. Recording must not itself
    rewind anything."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    _spike(q, job, node, 40)
    assert len(job.progress.spikes) == 1
    assert job.progress.spikes[0].step == 40
    assert job.progress.stages[node].spikes == 1
    assert job.group_resume == {}, "progress rewound something on its own"


def test_a_null_loss_still_counts_as_a_step():
    """`loss: null` is what the trainer emits for a NaN, because json.dumps
    writes a bare NaN token that a strict parser refuses."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    q.record_progress(job, node, [{
        "event": "step", "step": 7, "loss": None,
        "spike": {"step": 7, "loss": None, "ema": 1.5, "reason": "not finite"},
    }], at=300.0)
    assert job.progress.stages[node].step == 7
    assert job.progress.spikes[0].reason == "not finite"


def test_a_spike_with_no_checkpoint_is_refused_rather_than_restarting_the_run():
    """Rewinding to -1 is not a rollback, it is starting over, and doing that
    under the name 'rollback' would throw away a healthy job's whole run."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    _spike(q, job, node, 40)
    assert q.checkpoint_step(job) < 0
    assert q.rollback_spiked_groups(job) == []
    assert job.group_resume == {}


def test_a_group_rewinds_to_its_checkpoint_and_is_told_to_skip(monkeypatch):
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(20))

    _spike(q, job, node, 44)
    done = q.rollback_spiked_groups(job, skip_steps=200)

    assert len(done) == 1
    assert done[0]["group"] == gid
    assert done[0]["rewound_to"] == 20
    assert done[0]["spike_step"] == 44
    assert job.group_resume[gid] == 20
    assert job.group_skip[gid] == 200
    assert job.group_rollbacks[gid] == 1


def test_only_the_spiked_group_rewinds(monkeypatch):
    """One group diverging is not a reason to rewind groups that are
    converging. Groups meet only at the outer sync."""
    q = JobQueue(pool(8))
    job = _job(q)
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(10))
    groups = {s.group_id for s in job.progress.stages.values()}
    if len(groups) < 2:
        return                      # this pool planned one group; nothing to prove
    bad = min(groups)
    node = next(n for n, s in job.progress.stages.items() if s.group_id == bad)
    _spike(q, job, node, 30)
    done = q.rollback_spiked_groups(job)
    assert [d["group"] for d in done] == [bad]
    assert set(job.group_resume) == {bad}


def test_the_same_spike_does_not_rewind_twice(monkeypatch):
    """Without this a job rediscovers the spike it already rolled back from and
    rewinds to the same place forever."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(20))
    _spike(q, job, node, 44)
    assert len(q.rollback_spiked_groups(job)) == 1
    assert q.rollback_spiked_groups(job) == [], "rewound on the same evidence"
    assert job.group_rollbacks[gid] == 1


def test_a_later_spike_rewinds_again_and_the_skip_accumulates(monkeypatch):
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(20))
    _spike(q, job, node, 44)
    q.rollback_spiked_groups(job, skip_steps=100)
    _spike(q, job, node, 60)
    assert len(q.rollback_spiked_groups(job, skip_steps=100)) == 1
    assert job.group_skip[gid] == 200
    assert job.group_rollbacks[gid] == 2


def test_a_group_that_keeps_rewinding_is_left_to_fail(monkeypatch):
    """A run that rewinds to the same step repeatedly is diverging, and rolling
    back will not fix it. OPT-175B took 35+ restarts with a team watching; an
    unattended pool needs a number."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(20))
    for i in range(MAX_ROLLBACKS + 3):
        _spike(q, job, node, 100 + i * 10)
        q.rollback_spiked_groups(job)
    assert job.group_rollbacks[gid] == MAX_ROLLBACKS


def test_the_corpus_size_comes_from_the_worker():
    """The orchestrator cannot compute it: the window count depends on the
    tokeniser, which lives in the runtime."""
    q = JobQueue(pool())
    job = _job(q)
    q.note_corpus(job, {"windows": 9000, "seed": 77})
    assert job.corpus_windows == 9000 and job.corpus_seed == 77


def test_two_stages_disagreeing_about_the_corpus_is_refused():
    """Two different corpora make every position mean two things."""
    q = JobQueue(pool())
    job = _job(q)
    q.note_corpus(job, {"windows": 9000, "seed": 1})
    q.note_corpus(job, {"windows": 4000, "seed": 1})
    assert job.corpus_windows == 9000, "the second report won"


def test_a_rollback_retires_the_windows_it_skipped(monkeypatch):
    """Bookkeeping, not control - the worker skips because its assignment says
    so - but without it the corpus accounting disagrees with what was trained."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(10))
    q.note_corpus(job, {"windows": 100_000, "seed": 5})
    _spike(q, job, node, 30)
    q.rollback_spiked_groups(job, skip_steps=50)

    sched = q._schedules[job.job_id]
    per_step = max(1, job.microbatches * job.batch)
    assert sched.done() == 50 * per_step
    assert sched.count == 100_000 and sched.seed == 5


def test_a_spike_before_the_corpus_is_known_still_rewinds(monkeypatch):
    """The rewind is the part that fixes it. Not knowing which windows to retire
    must not stop the run being rescued."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(10))
    _spike(q, job, node, 30)
    assert len(q.rollback_spiked_groups(job)) == 1
    assert job.job_id not in q._schedules


def test_the_detector_and_the_orchestrator_agree_on_what_a_spike_is():
    """Both sides run `SpikeDetector`, so a worker that reports one and an
    orchestrator that acts on it are applying the same rule."""
    d = SpikeDetector(warmup=5)
    for i in range(20):
        assert d.observe(i, 2.0) is None
    got = d.observe(20, 20.0)
    assert got is not None
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    q.record_progress(job, node, [{
        "event": "step", "step": got.step, "loss": got.loss,
        "spike": got.as_json(),
    }], at=300.0)
    assert job.progress.spikes[0].step == got.step
    assert job.progress.spikes[0].reason == "above threshold"


# ───────────── the dispatcher acts on it (D21, step 3 wiring) ─────────────


def _dispatcher(q, reg):
    from daemon.scheduler.dispatch import Dispatcher

    return Dispatcher(reg, q)


def test_a_tick_rewinds_a_spiked_group(monkeypatch):
    """The decision and the doing are separate: a running trainer does not
    re-read its assignment, so the group has to be re-planned to pick up the new
    resume point."""
    reg = pool()
    q = JobQueue(reg)
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(20))
    for n in job.progress.stages:
        q.record_progress(job, n, [{"event": "ready"}], at=300.0)
    _spike(q, job, node, 44)

    report = _dispatcher(q, reg).tick(now=400.0)
    assert [j for j, _ in report.rolled_back] == [job.job_id]
    assert report.acted
    assert job.group_resume[gid] == 20
    assert "loss spike" in job.reason
    # And the stage is told to restart, on the channel it is already using.
    assert q.restart_at(job, node) == 20


def test_a_healthy_job_is_not_rolled_back():
    reg = pool()
    q = JobQueue(reg)
    job = _job(q)
    for n in job.progress.stages:
        q.record_progress(job, n, [
            {"event": "ready"}, {"event": "step", "step": 1, "loss": 2.0},
        ], at=300.0)
    report = _dispatcher(q, reg).tick(now=400.0)
    assert report.rolled_back == []


def test_a_rollback_is_reported_apart_from_a_recovery(monkeypatch):
    """Nothing broke. Conflating the two would report a healthy pool as failing
    hardware, which is the wrong thing to page an operator about."""
    reg = pool()
    q = JobQueue(reg)
    job = _job(q)
    node = next(iter(job.progress.stages))
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(20))
    for n in job.progress.stages:
        q.record_progress(job, n, [{"event": "ready"}], at=300.0)
    _spike(q, job, node, 44)
    report = _dispatcher(q, reg).tick(now=400.0)
    assert report.rolled_back and not report.recovered and not report.failed


# ───────────── the rollback survives a restart ─────────────


def test_rollback_state_survives_an_orchestrator_restart(tmp_path, monkeypatch):
    """Without persisting the cap, a restart hands a diverging job a fresh
    budget every time and it rewinds forever."""
    from daemon.store.sqlite import Store

    db = tmp_path / "o.db"
    store = Store(str(db))
    reg = pool()
    q = JobQueue(reg, store)
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(20))
    q.note_corpus(job, {"windows": 50_000, "seed": 9})
    _spike(q, job, node, 44)
    q.rollback_spiked_groups(job, skip_steps=150)
    store.save_job(job)

    back = JobQueue(pool(), Store(str(db)))
    restored = back.get(job.job_id)
    assert restored is not None
    assert restored.group_resume[gid] == 20
    assert restored.group_skip[gid] == 150
    assert restored.group_rollbacks[gid] == 1
    assert restored.group_spiked_at[gid] == 44
    assert restored.corpus_windows == 50_000 and restored.corpus_seed == 9


def test_a_restored_job_does_not_rediscover_the_spike_it_handled(tmp_path, monkeypatch):
    """The watermark is what stops it, and it only works if it is persisted."""
    from daemon.store.sqlite import Store

    db = tmp_path / "o.db"
    store = Store(str(db))
    reg = pool()
    q = JobQueue(reg, store)
    job = _job(q)
    node = next(iter(job.progress.stages))
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(20))
    _spike(q, job, node, 44)
    q.rollback_spiked_groups(job)
    store.save_job(job)
    store.save_progress(job)

    back = JobQueue(pool(), Store(str(db)))
    restored = back.get(job.job_id)
    assert restored is not None
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(20))
    assert back.rollback_spiked_groups(restored) == []


def test_a_database_written_before_these_columns_still_loads(tmp_path):
    """The migration adds them; a job written by the older build must come back
    with the defaults rather than raising and losing every job."""
    from daemon.store.sqlite import Store

    db = tmp_path / "o.db"
    store = Store(str(db))
    reg = pool()
    q = JobQueue(reg, store)
    job = _job(q)
    store.save_job(job)
    with store._db as conn:      # simulate the pre-migration shape
        conn.execute("UPDATE jobs SET group_skip='{}', group_rollbacks='{}'")
    back = JobQueue(pool(), Store(str(db)))
    restored = back.get(job.job_id)
    assert restored is not None
    assert restored.group_skip == {} and restored.group_rollbacks == {}


def test_a_rollback_never_rewinds_forwards_into_the_spike(tmp_path):
    """The defect a live run found, and the one the stubs above could not.

    `checkpoint_step(job)` returns the *latest* checkpoint, and checkpoints land
    on their own schedule - so the newest one is routinely **after** the step
    that spiked. Rewinding to it puts the group back into the weights that
    spiked, which it re-detects at once, and the loop runs until the rollback
    budget is spent going nowhere.

    Measured on a 135M FineWeb-Edu run:
    `group 0 rewound to step 119 after a loss spike at 101`. It rewound
    forwards. PaLM's rationale - that re-running the same batches from an
    **earlier** checkpoint does not spike - is exactly the part that stops being
    true, and it is the only reason the mitigation works at all.

    **And there is nowhere earlier to go**: `put_adapter` is `INSERT OR REPLACE`
    keyed by `(job_id, node_id, kind)`, so a stage keeps exactly one checkpoint
    and each one destroys the last. Refusing is therefore the whole of the fix
    available without checkpoint history - it hands the dispatcher's ordinary
    failure path instead of burning three rollbacks re-entering the same
    weights. Keeping history is a separate decision with a disk cost, recorded
    rather than taken here.

    Nothing is stubbed. Every other test in this file replaces `checkpoint_step`
    with a constant, which is precisely why a bug in *choosing* the checkpoint
    survived them all.
    """
    from daemon.models.adapter import Tensor, write
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(str(tmp_path / "o.db")))
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    peers = [n for n, sp in job.progress.stages.items() if sp.group_id == gid]

    blob = write([
        Tensor(name=f"base_model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight",
               dtype="F32", shape=(2, 2), data=b"\x01" * 16)
        for i in range(job.profile.num_layers) for ab in ("A", "B")
    ])
    for peer in peers:
        q.record_adapter(job, peer, blob, rank=8, alpha=16, targets="q",
                         step=50, at=300.0)
    for peer in peers:
        q.record_adapter(job, peer, blob, rank=8, alpha=16, targets="q",
                         step=119, at=300.0)
    # The 50 is gone: one row per stage, replaced.
    assert q.checkpoint_step(job) == 119
    assert q.checkpoint_step(job, before=101) == -1

    _spike(q, job, node, 101)
    assert q.rollback_spiked_groups(job, skip_steps=200) == [], (
        "rewound forwards, into the weights that spiked"
    )
    assert job.group_resume == {}
    # The budget is not spent on a rewind that could not help.
    assert job.group_rollbacks == {}


def test_a_spike_before_every_checkpoint_is_refused_rather_than_rewound_forwards(tmp_path):
    """The honest failure, and the one the old code turned into a loop.

    A group that spikes before anything was checkpointed has nowhere earlier to
    go. Saying so gives the dispatcher's ordinary failure path; rewinding to a
    later checkpoint spends the rollback budget re-entering the same weights.
    """
    from daemon.models.adapter import Tensor, write
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(str(tmp_path / "o.db")))
    job = _job(q)
    node = next(iter(job.progress.stages))

    gid = job.progress.stages[node].group_id
    blob = write([
        Tensor(name=f"base_model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight",
               dtype="F32", shape=(2, 2), data=b"\x01" * 16)
        for i in range(job.profile.num_layers) for ab in ("A", "B")
    ])
    for peer in [n for n, sp in job.progress.stages.items() if sp.group_id == gid]:
        q.record_adapter(job, peer, blob, rank=8, alpha=16, targets="q",
                         step=80, at=300.0)

    _spike(q, job, node, 40)
    assert q.checkpoint_step(job) == 80
    assert q.rollback_spiked_groups(job) == []
    assert job.group_resume == {}
