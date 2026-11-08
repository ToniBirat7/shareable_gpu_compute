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


def _rewindable(monkeypatch, step: int) -> None:
    """Stub the checkpoint choice, and the freeze that serves it.

    These tests are about the decision - which group, how far, how often.
    Whether the chosen weights are what a rewound stage is then served is
    `test_a_rollback_serves_the_weights_it_rewound_to`, with nothing stubbed.
    """
    monkeypatch.setattr(JobQueue, "checkpoint_step", _at(step))
    monkeypatch.setattr(JobQueue, "_group_resume_point",
                        lambda self, job, group_id, before: step if step <= before else -1)
    monkeypatch.setattr(JobQueue, "freeze_for_rollback",
                        lambda self, job, group_id, at_step, at=None: at_step == step)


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
    _rewindable(monkeypatch, 20)

    _spike(q, job, node, 44)
    done = q.rollback_spiked_groups(job, skip_steps=200)

    assert len(done) == 1
    assert done[0]["group"] == gid
    assert done[0]["rewound_to"] == 20
    assert done[0]["spike_step"] == 44
    assert job.group_resume[gid] == 20
    assert job.group_skip[gid] == 200
    assert job.group_rollbacks[gid] == 1


def test_several_spikes_rewind_to_before_the_first_of_them(monkeypatch):
    """Two spikes seen together, at 44 and 50, with checkpoints at 20 and 47.
    Bounded by the newest spike the rewind took 47, three steps after the first
    bad one: weights that had already taken the bad update. A non-finite update
    makes those weights NaN on every stage that applied it, so the group spiked
    again on resume until its rollbacks ran out."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id

    def resume_point(self, job, group_id, before):
        kept = [c for c in (20, 47) if c <= before]
        return max(kept) if kept else -1

    monkeypatch.setattr(JobQueue, "_group_resume_point", resume_point)
    monkeypatch.setattr(JobQueue, "freeze_for_rollback",
                        lambda self, job, group_id, at_step, at=None: True)

    _spike(q, job, node, 44)
    _spike(q, job, node, 50)
    done = q.rollback_spiked_groups(job, skip_steps=200)

    assert done[0]["rewound_to"] == 20
    assert job.group_resume[gid] == 20


def test_only_the_spiked_group_rewinds(monkeypatch):
    """One group diverging is not a reason to rewind groups that are
    converging. Groups meet only at the outer sync."""
    q = JobQueue(pool(8))
    job = _job(q)
    _rewindable(monkeypatch, 10)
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
    _rewindable(monkeypatch, 20)
    _spike(q, job, node, 44)
    assert len(q.rollback_spiked_groups(job)) == 1
    assert q.rollback_spiked_groups(job) == [], "rewound on the same evidence"
    assert job.group_rollbacks[gid] == 1


def test_a_later_spike_rewinds_again_and_the_skip_accumulates(monkeypatch):
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    _rewindable(monkeypatch, 20)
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
    _rewindable(monkeypatch, 20)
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
    _rewindable(monkeypatch, 10)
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
    _rewindable(monkeypatch, 10)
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
    _rewindable(monkeypatch, 20)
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


def test_a_rewound_stage_that_restarts_is_not_told_to_restart_again(monkeypatch):
    """The pilot's loop (job 15955223842d, 2026-11-03): every relaunched trainer
    was stopped at its first report, because the stage's step still read the
    pre-rollback 14 and `restart_at` is "past the resume point". Seven restarts
    a spike, until something else reset the stage."""
    reg = pool()
    q = JobQueue(reg)
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    group = sorted(n for n, s in job.progress.stages.items() if s.group_id == gid)
    _rewindable(monkeypatch, 8)
    for n in job.progress.stages:
        q.record_progress(job, n, [{"event": "ready"}], at=300.0)
    for n in group:
        if n != node:
            q.record_progress(job, n, [{"event": "step", "step": 14}], at=300.0)
    _spike(q, job, node, 14)
    _dispatcher(q, reg).tick(now=400.0)
    assert all(q.restart_at(job, n) == 8 for n in group)

    # Each stage's trainer stops and its agent asks again: the rewound start.
    for n in group:
        a = q.assignment_for(n, reg, at=400.0)
        assert a is not None and a.resume_step == 8
        assert q.restart_at(job, n) == -1, "the restarted trainer would be stopped at once"

    # The new trainers report from the rewound point, and are heard.
    for n in group:
        q.record_progress(job, n, [{"event": "ready"}] + [
            {"event": "step", "step": k, "loss": 2.0} for k in range(8, 14)
        ], at=410.0)
        assert job.progress.stages[n].step == 13
        assert q.restart_at(job, n) == -1

    # And a later death rejoins from what it can fetch, not the old rewind.
    assert gid not in job.group_resume


def test_the_curve_shows_what_a_rollback_trained_not_the_spike_it_undid(monkeypatch):
    """`LossSeries.add` drops a step it has seen, so after a rewind the curve
    kept the spiked values the rollback had undone, and every step trained
    again was dropped as a resend (T18). Handed its resume point, the group's
    curve forgets from there; and a `done` event's losses land on their own
    steps, not from step 0."""
    reg = pool()
    q = JobQueue(reg)
    job = _job(q)
    node = next(iter(job.progress.stages))
    gid = job.progress.stages[node].group_id
    group = sorted(n for n, s in job.progress.stages.items() if s.group_id == gid)
    _rewindable(monkeypatch, 8)
    for n in job.progress.stages:
        q.record_progress(job, n, [{"event": "ready"}], at=300.0)
    for n in group:
        q.record_progress(job, n, [{"event": "step", "step": k, "loss": 2.0} for k in range(14)], at=300.0)
    _spike(q, job, node, 14)
    _dispatcher(q, reg).tick(now=400.0)
    for n in group:
        assert q.assignment_for(n, reg, at=400.0).resume_step == 8
    for n in group:
        q.record_progress(job, n, [{"event": "ready"}] + [
            {"event": "step", "step": k, "loss": 1.5} for k in range(8, 12)
        ], at=410.0)
    curve = dict(job.progress.losses[gid].points)
    assert [curve[k] for k in range(8)] == [2.0] * 8
    assert [curve[k] for k in range(8, 12)] == [1.5] * 4, curve
    assert 14 not in curve and 13 not in curve, "the spike outlived its rollback"

    last = max(group, key=lambda n: job.progress.stages[n].stage_index)
    q.record_progress(job, last, [{"event": "done", "steps": 6, "first_step": 8,
                                   "losses": [1.5, 1.5, 1.5, 1.5, 1.25, 1.0]}], at=420.0)
    curve = dict(job.progress.losses[gid].points)
    assert (curve[12], curve[13]) == (1.25, 1.0) and curve[0] == 2.0


def test_a_rewound_curve_is_stored_as_it_reads(tmp_path):
    """The store appended only past what it had written, so the points trained
    again after a rewind were never stored, and the stored curve kept the old."""
    from daemon.scheduler.progress import LossSeries
    from daemon.store.sqlite import Store

    store = Store(tmp_path / "s.db")
    reg = pool()
    q = JobQueue(reg, store)
    job = _job(q)
    gid = next(iter(job.progress.stages.values())).group_id
    series = job.progress.losses.setdefault(gid, LossSeries())
    for k in range(10):
        series.add(k, 2.0)
    store.save_progress(job)
    assert series.rewind(6)
    for k in range(6, 8):
        series.add(k, 1.0)
    store.save_progress(job)
    rows = store._db.execute(
        "SELECT step, loss FROM losses WHERE job_id = ? AND group_id = ? AND kind = 'train' ORDER BY step",
        (job.job_id, gid)).fetchall()
    assert [(r["step"], r["loss"]) for r in rows] == [(k, 2.0) for k in range(6)] + [(6, 1.0), (7, 1.0)]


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
    _rewindable(monkeypatch, 20)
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
    _rewindable(monkeypatch, 20)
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
    _rewindable(monkeypatch, 20)
    _spike(q, job, node, 44)
    q.rollback_spiked_groups(job)
    store.save_job(job)
    store.save_progress(job)

    back = JobQueue(pool(), Store(str(db)))
    restored = back.get(job.job_id)
    assert restored is not None
    _rewindable(monkeypatch, 20)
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


def _blob(job, fill: int, node: str | None = None) -> bytes:
    """An adapter whose every byte is `fill`, so a served checkpoint says which
    step it came from. Only `node`'s layers when named, so shards merge."""
    from daemon.models.adapter import Tensor, write

    layers = range(job.profile.num_layers)
    if node is not None:
        s = next(s for g in job.plan.groups for s in g.stages if s.node_id == node)
        layers = range(s.layer_start, s.layer_end)
    return write([
        Tensor(name=f"base_model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight",
               dtype="F32", shape=(2, 2), data=bytes([fill]) * 16)
        for i in layers for ab in ("A", "B")
    ])


def _group(job, node):
    gid = job.progress.stages[node].group_id
    return gid, [n for n, sp in job.progress.stages.items() if sp.group_id == gid]


def test_a_rollback_never_rewinds_forwards_into_the_spike(tmp_path):
    """The defect a live run found, and the one the stubs above could not.

    `checkpoint_step(job)` returns the *latest* checkpoint, and checkpoints land
    on their own schedule - so the newest one is routinely **after** the step
    that spiked. Measured on a 135M FineWeb-Edu run:
    `group 0 rewound to step 119 after a loss spike at 101`. It rewound
    forwards, into the weights that spiked.

    Until 2026-09-28 the only fix available was to refuse, because `put_adapter`
    kept one checkpoint per stage and each destroyed the last. Each stage now
    keeps the one before too, so the rewind goes to 50, which is the whole of
    PaLM's mitigation: the same batches from an earlier checkpoint.
    """
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(str(tmp_path / "o.db")))
    job = _job(q)
    node = next(iter(job.progress.stages))
    _, peers = _group(job, node)
    for step, fill in ((50, 1), (119, 2)):
        for peer in peers:
            q.record_adapter(job, peer, _blob(job, fill, peer), rank=8, alpha=16,
                             targets="q", step=step, at=300.0)
    assert q.checkpoint_step(job) == 120
    assert q.checkpoint_step(job, before=101) == 51

    _spike(q, job, node, 101)
    [done] = q.rollback_spiked_groups(job, skip_steps=200)
    assert done["rewound_to"] == 51


def test_a_rollback_serves_the_weights_it_rewound_to(tmp_path):
    """The rollback used to record a step and freeze nothing, so a rewound stage
    fetched whatever the resume point already was - here, nothing: a 409, and
    the worker started from fresh weights while reporting step 50."""
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(str(tmp_path / "o.db")))
    job = _job(q)
    node = next(iter(job.progress.stages))
    _, peers = _group(job, node)
    for step, fill in ((50, 1), (119, 2)):
        for peer in peers:
            q.record_adapter(job, peer, _blob(job, fill, peer), rank=8, alpha=16,
                             targets="q", step=step, at=300.0)
    _spike(q, job, node, 101)
    q.rollback_spiked_groups(job)

    blob, step = q.resume_checkpoint(job, at_most=51)
    assert step == 51
    assert bytes([1]) * 16 in blob
    assert bytes([2]) * 16 not in blob, "served the weights from after the spike"


def test_nothing_newer_than_the_resume_step_is_served(tmp_path):
    from daemon.models.adapter import AdapterError
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(str(tmp_path / "o.db")))
    job = _job(q)
    q.store.put_resume(job.job_id, b"weights", 119, 300.0)
    q.store.put_resume(job.job_id, b"moments", 119, 300.0, kind="optimizer")
    assert q.resume_checkpoint(job) == (b"weights", 119)          # an older worker
    assert q.resume_checkpoint(job, at_most=119) == (b"weights", 119)
    import pytest

    with pytest.raises(AdapterError):
        q.resume_checkpoint(job, at_most=50)
    # Moments only from exactly the step the weights are from.
    with pytest.raises(AdapterError):
        q.resume_checkpoint(job, "optimizer", at_most=120)


def test_a_stage_keeps_two_checkpoints_and_deletes_the_third(tmp_path):
    """Two is the whole disk cost: the file that falls off is removed."""
    from daemon.store.sqlite import Store

    store = Store(str(tmp_path / "o.db"))
    files = []
    for step in (20, 40, 60):
        f = tmp_path / f"adapter-n-{step}.safetensors"
        f.write_bytes(b"x")
        files.append(f)
        store.put_adapter("j", "n", tensors=1, rank=8, alpha=16, targets="q", at=0.0,
                          step=step, path=str(f), size=1)
    assert [int(r["step"]) for r in store.adapter_history("j")["n"]] == [60, 40]
    assert [f.exists() for f in files] == [False, True, True]


def test_a_rewound_stage_overwrites_the_future_it_abandoned(tmp_path):
    """After rewinding to 40 the stage trains again and checkpoints at 60. The
    old 60 and 80 are the weights that spiked; neither may stay as history."""
    from daemon.store.sqlite import Store

    store = Store(str(tmp_path / "o.db"))
    paths = {}
    for step in (40, 60, 80, 60):
        f = tmp_path / f"adapter-n-{step}-{len(paths)}.safetensors"
        f.write_bytes(b"x")
        paths[len(paths)] = f
        store.put_adapter("j", "n", tensors=1, rank=8, alpha=16, targets="q", at=0.0,
                          step=step, path=str(f), size=1)
    assert [int(r["step"]) for r in store.adapter_history("j")["n"]] == [60]
    assert not paths[2].exists() and not paths[1].exists()
    assert paths[3].exists()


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
    assert q.checkpoint_step(job) == 81
    assert q.rollback_spiked_groups(job) == []
    assert job.group_resume == {}


def test_a_checkpoint_whose_file_is_gone_is_absent_not_empty(tmp_path):
    """Found 2026-09-28: a job left running in an old database was handed out
    again, its global-weights file had been deleted, and `/resume` answered 200
    with an empty body. The trainer died on "header too small", twice. Missing
    has to read as missing - a 409 the worker already handles."""
    import pytest

    from daemon.models.adapter import AdapterError
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(str(tmp_path / "o.db")))
    job = _job(q)
    job.sync_every = 50
    q.store.put_sync(job.job_id, outer_step=2, weights=b"w" * 64, momentum=b"m" * 16,
                     drift=0.0, groups=[0], at=0.0)
    q.store.put_resume(job.job_id, b"", 40, 0.0, path=str(tmp_path / "gone.safetensors"))
    weights, _ = q.store.sync_paths(job.job_id)
    weights.unlink()

    with pytest.raises(AdapterError):
        q.resume_checkpoint(job)


def _leased(monkeypatch):
    """A job with a corpus and a lease for each of its groups (D25)."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    group = job.progress.stages[node].group_id
    _rewindable(monkeypatch, 10)
    q.note_corpus(job, {"windows": 100_000, "seed": 5})
    if job.sync_every <= 0:
        job.sync_every = 20
    lease = q.lease_for(job, group, node, at=300.0)
    assert lease is not None
    return q, job, node, group, lease


def test_a_leased_rollback_retires_windows_inside_its_lease_only(monkeypatch):
    """The trainer skips no further than its lease's end, so the windows
    recorded as skipped are the lease's, not the run's from step 0 (T6b)."""
    q, job, node, group, lease = _leased(monkeypatch)
    _spike(q, job, node, 30)
    q.rollback_spiked_groups(job, skip_steps=5000)

    sched = q._schedules[job.job_id]
    assert 0 < sched.done() <= lease.end - lease.start


def test_a_leased_rollback_s_skip_goes_with_its_lease(monkeypatch):
    """A skip is an offset into the lease it was set in, and it was never
    cleared: every later resume stepped past the head of whatever lease the
    group then held (T6b)."""
    q, job, node, group, lease = _leased(monkeypatch)
    _spike(q, job, node, 30)
    q.rollback_spiked_groups(job, skip_steps=50)
    assert job.group_skip == {group: 50}

    q.renew_leases_for_completed_groups(job, [group], at=400.0)
    assert group not in job.group_skip

    _spike(q, job, node, 45)
    q.rollback_spiked_groups(job, skip_steps=50)
    assert job.group_skip == {group: 50}
    q.release_lease(job, group)
    assert group not in job.group_skip


def test_a_rollback_never_resumes_from_a_shard_taken_at_the_spike(tmp_path):
    """T18. A shard is written after its step ran, so one at the spike's own
    step already took the spiked update; the rewind goes to the one before,
    and resumes at the step after it, not at a step it already ran."""
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(str(tmp_path / "o.db")))
    job = _job(q)
    node = next(iter(job.progress.stages))
    _, peers = _group(job, node)
    for step, fill in ((50, 1), (101, 2)):
        for peer in peers:
            q.record_adapter(job, peer, _blob(job, fill, peer), rank=8, alpha=16,
                             targets="q", step=step, at=300.0)
    assert q.checkpoint_step(job, before=101) == 51
    _spike(q, job, node, 101)
    [done] = q.rollback_spiked_groups(job, skip_steps=200)
    assert done["rewound_to"] == 51
    blob, step = q.resume_checkpoint(job, at_most=51)
    assert step == 51 and bytes([1]) * 16 in blob


def _shards(q, job, peers, steps_fills):
    for step, fill in steps_fills:
        for peer in peers:
            q.record_adapter(job, peer, _blob(job, fill, peer), rank=8, alpha=16,
                             targets="q", step=step, at=300.0)


def test_a_rollback_leaves_no_checkpoint_from_the_future_it_abandoned(tmp_path):
    """The shards after the rewind stayed live: a freeze before every stage
    checkpointed again made a model of the spiked weights at 80, and after one
    stage's replay sent 79, of its new 79 beside the others' old (review,
    2026-11-08)."""
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(str(tmp_path / "o.db")))
    job = _job(q)
    node = next(iter(job.progress.stages))
    _, peers = _group(job, node)
    _shards(q, job, peers, ((59, 1), (79, 2)))
    _spike(q, job, node, 70)
    [done] = q.rollback_spiked_groups(job)
    assert done["rewound_to"] == 60
    assert all(int(r["step"]) < 60 for rows in q.store.adapter_history(job.job_id).values()
               for r in rows)
    assert q.checkpoint_step(job) == 60
    q.record_adapter(job, peers[0], _blob(job, 3, peers[0]), rank=8, alpha=16,
                     targets="q", step=79, at=300.0)
    assert q.checkpoint_step(job) == 60, "one stage's replay beside the others' old run"


def test_a_spike_in_the_replay_after_a_rollback_rolls_back_again(tmp_path):
    """A step watermark at the spike rewound from (75) filtered out a spike at
    65 in the replay from 60 (review, 2026-11-08)."""
    from daemon.store.sqlite import Store

    q = JobQueue(pool(), Store(str(tmp_path / "o.db")))
    job = _job(q)
    node = next(iter(job.progress.stages))
    _, peers = _group(job, node)
    _shards(q, job, peers, ((39, 1), (59, 2)))
    _spike(q, job, node, 75)
    assert [d["rewound_to"] for d in q.rollback_spiked_groups(job)] == [60]
    job.progress.stages[node].step = 59
    _spike(q, job, node, 65)
    assert [d["rewound_to"] for d in q.rollback_spiked_groups(job)] == [60]


def test_a_second_rollback_retires_every_window_the_trainer_steps_past(monkeypatch):
    """The trainer is told the skip so far, and only the new part was recorded:
    two rollbacks of 50 skipped 100 steps' windows and retired 50 (review,
    2026-11-08)."""
    q = JobQueue(pool())
    job = _job(q)
    node = next(iter(job.progress.stages))
    _rewindable(monkeypatch, 10)
    q.note_corpus(job, {"windows": 100_000, "seed": 5})
    _spike(q, job, node, 30)
    q.rollback_spiked_groups(job, skip_steps=50)
    _spike(q, job, node, 31)
    q.rollback_spiked_groups(job, skip_steps=50)
    per_step = max(1, job.microbatches * job.batch)
    assert q._schedules[job.job_id].done() == 100 * per_step
