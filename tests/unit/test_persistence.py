"""Tests for the SQLite store and what it deliberately does not remember.

The interesting cases are all about the boundary between what survives a restart
and what must not. A job that ran is a fact about the past and has to come back.
A worker that was online is a claim about the present, and a database is the one
thing that cannot check it.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import JobQueue, JobState
from daemon.scheduler.topology import ModelProfile
from daemon.store.sqlite import Store, plan_from_json, plan_to_json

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


def pool(reg: WorkerRegistry, n: int = 4, now: float = 300.0) -> WorkerRegistry:
    ids = [f"lab{i}" for i in range(n)]
    for i, node in enumerate(ids):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{10 + i}"),
            at=0.0,
        )
    t = 0.0
    while t < now:
        t += 30.0
        for node in ids:
            reg.heartbeat(node, at=t)
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, 25.0)
    return reg


@pytest.fixture
def db(tmp_path: Path) -> str:
    return str(tmp_path / "orch.db")


def running_job(store: Store, now: float = 300.0):
    reg = pool(WorkerRegistry(), now=now)
    q = JobQueue(reg, store)
    job = q.plan(q.submit("m", model(), submitter_id="lab0"), now=now)
    nodes = [s.node_id for s in job.progress.stages.values()]
    for i, n in enumerate(nodes):
        # Only the last stage computes a loss, exactly as the trainer does.
        step: dict = {"event": "step", "step": 0}
        if i == len(nodes) - 1:
            step["loss"] = 1.5
        q.record_progress(job, n, [
            {"event": "ready", "microbatches": 2, "tokens_per_step": 1024}, step,
        ])
    return q, job, nodes


# ───────────────────────── round trips ─────────────────────────


def test_a_plan_survives_being_written_and_read_back():
    reg = pool(WorkerRegistry())
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=300.0)
    assert plan_from_json(plan_to_json(job.plan)) == job.plan


def test_a_reason_says_when_it_was_said_and_keeps_that_across_a_restart(db):
    """`reason` is the latest word on a job, not a current one: the pilot's job
    said "group 1 rewound to step 2920" for hours of training after it. The
    time it was said changes when the words do, and only then."""
    store = Store(db)
    q, job, _ = running_job(store)
    job.reason = "group 1 rewound to step 2920 after a loss spike at 2920"
    q._persist(job)
    said = job.reason_at
    assert said > 0
    q._persist(job)
    assert job.reason_at == said, "persisted again with the same words is not said again"
    store.close()

    back = JobQueue(WorkerRegistry(), Store(db))
    restored = back.get(job.job_id)
    assert restored is not None
    assert restored.reason_at == said
    back._persist(restored)
    assert restored.reason_at == said, "a restored reason is not a new one"
    restored.reason = "enough machines came back; still training"
    back._persist(restored)
    assert restored.reason_at > said


def test_a_job_and_its_curve_come_back_after_a_restart(db):
    store = Store(db)
    q, job, nodes = running_job(store)
    last = nodes[-1]
    q.record_progress(job, last, [
        {"event": "step", "step": s, "loss": 1.0 - s * 0.1} for s in range(1, 5)
    ])
    store.close()

    back = JobQueue(WorkerRegistry(), Store(db))
    restored = back.get(job.job_id)
    assert restored is not None
    assert restored.model_name == job.model_name
    assert restored.profile == job.profile
    assert restored.plan == job.plan
    assert [s.node_id for s in restored.progress.stages.values()] == \
        [s.node_id for s in job.progress.stages.values()]
    assert [p[1] for p in restored.progress.losses[0].points] == \
        [p[1] for p in job.progress.losses[0].points]


def test_a_restart_does_not_kill_a_run_that_is_still_going(db):
    """The data plane is peer to peer. Stages talk to each other over their own
    sockets and only report here, so a run genuinely continues across an
    orchestrator restart and its next report must land on a job that knows it."""
    store = Store(db)
    q, job, nodes = running_job(store)
    assert job.state is JobState.RUNNING
    store.close()

    back = JobQueue(WorkerRegistry(), Store(db))
    restored = back.get(job.job_id)
    assert restored.state is JobState.RUNNING
    assert back.record_progress(restored, nodes[0], [{"event": "step", "step": 9}]) == 1


def test_workers_are_not_persisted(db):
    """A stored worker row is a claim that a machine is present, which is the one
    thing a database cannot check on its behalf. One heartbeat re-establishes it."""
    store = Store(db)
    pool(WorkerRegistry(), n=4)
    JobQueue(WorkerRegistry(), store)
    store.close()

    reg = WorkerRegistry()
    JobQueue(reg, Store(db))
    assert reg.snapshot() == []


def test_a_job_with_no_store_still_works():
    """Persistence is optional. Without it everything behaves as before."""
    q = JobQueue(pool(WorkerRegistry()))
    assert q.plan(q.submit("m", model()), now=300.0).state is JobState.PLANNED


def test_the_curve_is_stored_as_it_is_drawn_not_step_by_step(db):
    """The live series thins itself as a run grows. Storing every step would make
    the table the one place that disagrees with the chart everyone is reading."""
    store = Store(db)
    reg = pool(WorkerRegistry())
    q = JobQueue(reg, store)
    job = q.plan(q.submit("m", model()), now=300.0)
    last = list(job.progress.stages.values())[-1].node_id
    for base in range(0, 4000, 100):
        q.record_progress(job, last, [
            {"event": "step", "step": s, "loss": 1.0 / (s + 1)}
            for s in range(base, base + 100)
        ])
    stored = store.load_jobs()[0]["losses"][0]
    assert len(stored) == len(job.progress.losses[0].points)
    store.close()


def test_the_workload_survives_a_restart(db):
    """`mode` decides what a stage computes and what it writes. A restored job
    that came back as a LoRA run would re-assign its stages to adapt a base it
    was never meant to freeze, and the loss curve would not say so."""
    store = Store(db)
    reg = pool(WorkerRegistry())
    q = JobQueue(reg, store)
    job = q.plan(
        q.submit("m", model(), dtype="bfloat16", mode="pretrain",
                 init="random", optimizer="adamw8bit", boundary_codec="int8",
                 inner_moments="reset", sync_codec="int8"),
        now=300.0,
    )
    store.close()

    back = JobQueue(pool(WorkerRegistry()), Store(db))
    restored = back.get(job.job_id)
    assert restored is not None
    assert restored.mode == "pretrain"
    assert restored.init == "random"
    assert restored.optimizer == "adamw8bit"
    # D32: how the boundaries were rounded is part of how the run was trained.
    assert restored.boundary_codec == "int8"
    # O4: which arm of the experiment this run is.
    assert restored.inner_moments == "reset"
    assert restored.sync_codec == "int8"


def test_a_job_written_before_the_workload_column_restores_as_lora(tmp_path):
    """The default is not a guess: it is what every job did before D21, so a row
    that predates the column comes back running exactly as it ran."""
    import sqlite3

    store = Store(tmp_path / "o.db")
    reg = pool(WorkerRegistry())
    q = JobQueue(reg, store)
    job = q.plan(q.submit("m", model()), now=300.0)
    store.close()

    conn = sqlite3.connect(tmp_path / "o.db")
    conn.execute("UPDATE jobs SET mode='', init='', optimizer=''")
    conn.commit()
    conn.close()

    restored = JobQueue(pool(WorkerRegistry()), Store(tmp_path / "o.db")).get(job.job_id)
    assert restored is not None
    assert restored.mode == "lora" and restored.init == "pretrained"
    assert restored.optimizer == "adamw"


def test_the_global_weights_do_not_live_in_the_database(tmp_path):
    """One outer step of a 33.4M run is 67 MB of weights and 134 MB of float32
    momentum, and `INSERT OR REPLACE` grows the file rather than reusing its
    pages: the database reached 200 MB in three outer steps of a model that
    small. At D21's 1-2B it is gigabytes per step, in a single row."""
    store = Store(tmp_path / "o.db")
    weights, momentum = b"W" * 200_000, b"M" * 400_000
    store.put_sync(
        "j1", outer_step=1, weights=weights, momentum=momentum,
        drift=0.5, groups=[0, 1], at=1.0,
    )

    got = store.get_sync("j1")
    assert got is not None
    assert got["weights"] == weights and got["momentum"] == momentum
    assert got["drift"] == 0.5 and got["groups"] == [0, 1]

    # The row is a pointer and the bytes are beside the database.
    row = next(iter(store._db.execute("SELECT * FROM sync WHERE job_id = 'j1'")))
    assert row["weights"] == b"" and row["momentum"] == b""
    assert Path(row["weights_path"]).read_bytes() == weights
    assert (tmp_path / "o.db").stat().st_size < 200_000
    store.close()


def test_an_in_memory_store_still_keeps_the_global_weights(tmp_path):
    """`:memory:` is a store deliberately keeping nothing, so there is nowhere
    beside it to write. The blob stays in the row, which is what every test that
    builds one expects."""
    store = Store(":memory:")
    store.put_sync("j1", outer_step=1, weights=b"W" * 32, momentum=b"M" * 16,
                   drift=0.0, groups=[0], at=1.0)
    got = store.get_sync("j1")
    assert got is not None and got["weights"] == b"W" * 32
    row = next(iter(store._db.execute("SELECT * FROM sync WHERE job_id = 'j1'")))
    assert row["weights_path"] == "" and row["weights"] == b"W" * 32
    store.close()


def test_a_full_weight_job_too_big_for_the_disk_is_refused(tmp_path, monkeypatch):
    """`MAX_ADAPTER_BYTES` used to be sized by the orchestrator's memory. Now
    that every path streams it is sized by disk, which moves the failure from an
    OOM to a disk-full error partway through a run - after hours of GPU time.
    `provision` refuses a worker below 12 GB free; nothing refused a job."""
    import shutil as shutil_mod
    from collections import namedtuple

    Usage = namedtuple("Usage", "total used free")
    store = Store(tmp_path / "o.db")
    q = JobQueue(pool(WorkerRegistry()), store)

    # A profile that knows its parameter size, which is what makes the estimate
    # possible at all - a hand-built one reports zero and is not judged.
    # Small enough that VRAM is not the binding constraint - otherwise the
    # solver refuses it first and the disk check never runs.
    prof = dataclasses.replace(
        model(layers=4, layer_gb=0.5), weight_bytes_per_param=2.0)

    monkeypatch.setattr(shutil_mod, "disk_usage", lambda p: Usage(0, 0, 1_000_000))
    job = q.plan(q.submit("m", prof, dtype="bfloat16", mode="pretrain"), now=300.0)
    assert job.state is JobState.REJECTED
    assert "orchestrator disk" in job.reason, job.reason

    # The same job on a disk that can hold it is planned.
    monkeypatch.setattr(shutil_mod, "disk_usage", lambda p: Usage(0, 0, 10**13))
    ok = q.plan(q.submit("m", prof, dtype="bfloat16", mode="pretrain"), now=300.0)
    assert ok.state is JobState.PLANNED, ok.reason


def test_a_lora_job_is_not_judged_on_disk(tmp_path, monkeypatch):
    """Its shards are adapters - tens of megabytes against a model - so the
    estimate would be noise and the refusal would be wrong."""
    import shutil as shutil_mod
    from collections import namedtuple

    Usage = namedtuple("Usage", "total used free")
    store = Store(tmp_path / "o.db")
    q = JobQueue(pool(WorkerRegistry()), store)
    prof = dataclasses.replace(
        model(layers=4, layer_gb=0.5), weight_bytes_per_param=2.0)

    monkeypatch.setattr(shutil_mod, "disk_usage", lambda p: Usage(0, 0, 1))
    job = q.plan(q.submit("m", prof, dtype="bfloat16"), now=300.0)
    assert job.state is JobState.PLANNED, job.reason


def test_the_restart_budget_and_the_resume_point_survive_a_restart(db):
    """Neither had a column, so both came back at their dataclass defaults.

    `restarts` at 0 hands a job that has already burned its budget a fresh one,
    every time the orchestrator restarts. `resume_step` at -1 reads as "start
    from the beginning". A run that spans days makes both likely: an
    orchestrator restart overnight is exactly the case they exist for.
    """
    store = Store(db)
    q, job, nodes = running_job(store)
    job.restarts = 2
    job.resume_step = 137
    q.record_progress(job, nodes[0], [{"event": "step", "step": 11}])
    store.close()

    restored = JobQueue(WorkerRegistry(), Store(db)).get(job.job_id)
    assert restored is not None
    assert restored.restarts == 2, "the restart budget came back spent from zero"
    assert restored.resume_step == 137, "the resume point came back as 'from zero'"


def test_a_restored_profile_sizes_a_replan_as_the_first_plan_did():
    """Only the weight coefficient was stored. Activations and logits came back
    as zero, so a recovery after an orchestrator restart planned stages as
    though they stored nothing: the direction that admits a plan and OOMs."""
    import json as _json

    from daemon.models.profiler import profile_config
    from daemon.store.sqlite import profile_from_json, profile_to_json

    cfg = _json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "configs"
                       / "qwen2.5-7b.json").read_text())
    p = profile_config(cfg, dtype="nf4", seq_len=512)
    assert p.activation_bytes_per_token > 0 and p.logit_inference_bytes_per_token > 0
    assert profile_from_json(profile_to_json(p)) == p


def test_the_group_rates_and_the_extra_updates_survive_a_restart(db):
    """D35. A rate that came back as 1 would under-read a fast group's lease,
    and extra updates that came back as 0 would under-pay it."""
    store = Store(db)
    q, job, nodes = running_job(store)
    job.group_rates = {0: 2.82}
    q.record_progress(job, nodes[0], [
        {"event": "step", "step": 1, "ms": 90.0, "updates": 3},
        {"event": "synced", "outer_step": 0, "waited_s": 1.5},
    ])
    store.close()

    restored = JobQueue(WorkerRegistry(), Store(db)).get(job.job_id)
    assert restored is not None
    assert restored.group_rates == {0: 2.82}
    assert restored.progress.stages[nodes[0]].updates_extra == 2
    assert restored.progress.stages[nodes[0]].sync_wait_s == 1.5


def test_where_a_stages_time_went_survives_a_restart(db):
    """D38. The account is the job's report; a report lost with the process is
    one nobody can read the morning after the run."""
    store = Store(db)
    q, job, nodes = running_job(store)
    q.record_progress(job, nodes[0], [
        {"event": "done", "steps": 4, "wall_s": 2.0,
         "account": {"compute_s": 1.5, "wait_s": 0.4, "wall_s": 2.0, "unaccounted_s": 0.1}},
    ])
    store.close()

    restored = JobQueue(WorkerRegistry(), Store(db)).get(job.job_id)
    assert restored is not None
    assert restored.progress.stages[nodes[0]].account == {
        "compute_s": 1.5, "wait_s": 0.4, "wall_s": 2.0, "unaccounted_s": 0.1,
    }


def test_whose_fault_an_error_was_survives_a_restart(db):
    """A machine's fault is planned around and a job's is failed. Lost with
    the process, a restarted coordinator would fail a job whose card merely
    needed a reset (2026-11-05)."""
    store = Store(db)
    reg = pool(WorkerRegistry())
    q = JobQueue(reg, store)
    job = q.plan(q.submit("m", model(), submitter_id="lab0"), now=300.0)
    bad = sorted(job.progress.stages)[0]
    q.record_progress(job, bad, [
        {"event": "error", "error": "no usable CUDA device", "fault": "machine"},
    ])
    store.close()

    restored = JobQueue(WorkerRegistry(), Store(db)).get(job.job_id)
    assert restored is not None
    assert restored.progress.stages[bad].fault == "machine"
    assert restored.progress.machines_at_fault


def test_a_table_keyed_before_kind_joined_its_key_is_rebuilt(tmp_path):
    """node-c's database, 2026-09-29. `kind` was added to `adapters`, `losses`
    and `resume` as a column, and `_migrate` cannot widen a key, so each kept
    one row where the code writes one per kind: a finished job's weights were
    replaced by its optimiser state and the job said nothing was uploaded."""
    import sqlite3

    from daemon.store.sqlite import Store

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    # As node-c's were, from its `sqlite_master`.
    old.executescript(
        """
        CREATE TABLE adapters (
            job_id TEXT NOT NULL, node_id TEXT NOT NULL, blob BLOB NOT NULL,
            tensors INTEGER NOT NULL DEFAULT 0, bytes INTEGER NOT NULL DEFAULT 0,
            rank INTEGER NOT NULL DEFAULT 0, alpha INTEGER NOT NULL DEFAULT 0,
            targets TEXT NOT NULL DEFAULT '', step INTEGER NOT NULL DEFAULT -1,
            at REAL NOT NULL, kind TEXT NOT NULL DEFAULT 'adapter',
            path TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (job_id, node_id));
        CREATE TABLE losses (
            job_id TEXT NOT NULL, group_id INTEGER NOT NULL, step INTEGER NOT NULL,
            loss REAL NOT NULL, kind TEXT NOT NULL DEFAULT 'train',
            PRIMARY KEY (job_id, group_id, step));
        CREATE TABLE resume (
            job_id TEXT PRIMARY KEY, blob BLOB NOT NULL, step INTEGER NOT NULL,
            at REAL NOT NULL, kind TEXT NOT NULL DEFAULT 'adapter',
            path TEXT NOT NULL DEFAULT '');
        INSERT INTO adapters (job_id, node_id, blob, step, at, kind, path)
            VALUES ('j', 'a', x'', 19, 1.0, 'optimizer', '/s/optimizer-a-19');
        INSERT INTO losses VALUES ('j', 0, 19, 7.5, 'train');
        """
    )
    old.commit()
    old.close()

    store = Store(path)
    # The row that was there survived the rebuild.
    assert [dict(r) for r in store._db.execute("SELECT step, kind, path FROM adapters")] == [
        {"step": 19, "kind": "optimizer",
         "path": str((tmp_path / "shards" / "j" / "optimizer-a-19").resolve())}
    ]
    # And the kinds no longer replace each other.
    store.put_adapter("j", "a", b"", tensors=0, rank=8, alpha=16, targets="", at=2.0,
                      step=19, kind="adapter", path="/s/adapter-a-19")
    assert {r["kind"] for r in store._db.execute("SELECT kind FROM adapters")} == {
        "adapter", "optimizer"}
    store._db.execute("INSERT INTO losses VALUES ('j', 0, 19, 7.4, 'eval')")
    assert store._db.execute("SELECT count(*) FROM losses").fetchone()[0] == 2
    store.put_resume("j", b"w", 19, 3.0, kind="adapter")
    store.put_resume("j", b"m", 19, 3.0, kind="optimizer")
    assert store._db.execute("SELECT count(*) FROM resume").fetchone()[0] == 2
    store.close()

    # Once is enough: the second open finds nothing to do.
    again = Store(path)
    assert again._rekey() == []
    again.close()


def test_a_database_predating_a_column_is_migrated_not_broken(tmp_path):
    """`CREATE TABLE IF NOT EXISTS` does nothing to a table that already exists.

    So a column added to SCHEMA reaches new databases and never old ones, and
    the next restore dies on a KeyError for a column the schema plainly
    declares. Adding `steps` and `microbatches` did this to a one-day-old
    orchestrator database, on startup, with no way back but deleting it.
    """
    import sqlite3

    from daemon.store.sqlite import Store

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(
        """
        CREATE TABLE jobs (
            job_id TEXT PRIMARY KEY, model_name TEXT NOT NULL, dtype TEXT NOT NULL,
            seq_len INTEGER NOT NULL, submitter_id TEXT,
            pinned_first_k INTEGER NOT NULL DEFAULT 0, state TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '', warnings TEXT NOT NULL DEFAULT '[]',
            profile TEXT NOT NULL, plan TEXT,
            created_at REAL NOT NULL, updated_at REAL NOT NULL);
        """
    )
    old.execute(
        "INSERT INTO jobs VALUES ('j1','m','nf4',2048,NULL,0,'queued','','[]','{}',NULL,1.0,1.0)"
    )
    old.commit()
    old.close()

    store = Store(path)
    row = next(iter(store._db.execute("SELECT * FROM jobs")))

    assert row["steps"] == 24
    assert row["microbatches"] == 1
    assert row["restarts"] == 0
    assert row["resume_step"] == -1
    assert row["job_id"] == "j1"      # the existing row survived
    store.close()


def test_which_link_each_stage_used_survives_a_restart(db):
    """The evidence that a job crossed a cable is read after it finishes, which
    is often after the orchestrator restarted."""
    store = Store(db)
    q, job, nodes = running_job(store)
    q.record_progress(job, nodes[1], [{"event": "path", "side": "upstream", "role": "dial",
                                       "peer": "[fe80::1%3]:47600", "via": "wired:enp3s0",
                                       "link_local": True}])
    store.close()

    restored = JobQueue(WorkerRegistry(), Store(db)).get(job.job_id)
    assert restored.progress.stages[nodes[1]].links["upstream"]["via"] == "wired:enp3s0"
    assert restored.progress.boundaries()[0]["cable"] is True


def test_dropping_shards_deletes_their_files(tmp_path):
    """Rows went and files stayed: every hibernation froze a checkpoint and
    cleared the shard rows, and the rehearsal's shard directory grew by a set
    of files per machine per night."""
    from daemon.store.sqlite import Store

    store = Store(tmp_path / "s.db")
    paths = []
    for node, kind in (("a", "adapter"), ("a", "optimizer"), ("b", "adapter")):
        f = tmp_path / f"{kind}-{node}.safetensors"
        f.write_bytes(b"x" * 16)
        paths.append(f)
        store.put_adapter("j", node, b"", tensors=0, rank=0, alpha=0, targets="",
                          at=1.0, step=9, kind=kind, path=str(f), size=16)
    store.drop_adapter("j", "a", kind="optimizer")
    assert [p.exists() for p in paths] == [True, False, True]
    store.clear_adapters("j")
    assert not any(p.exists() for p in paths)


@pytest.mark.parametrize("bad", [
    {"event": "step", "step": 1, "loss": float("nan")},
    {"event": "step", "step": float("inf")},
    {"event": "step", "step": 1e19},
    {"event": "step", "step": 1, "ms": float("nan")},
    {"event": "step", "step": 1, "loss": 1.0,
     "spike": {"step": 1, "reason": "not finite", "loss": float("nan"), "ema": float("inf")}},
    {"event": "done", "steps": float("inf"), "wall_s": float("nan")},
])
def test_one_bad_number_from_a_worker_never_stops_the_job_being_saved(db, bad):
    """Python's JSON parser takes `NaN`, `Infinity` and 1e19, and one of them
    in one event made every later save of the job fail: a NaN in `REAL NOT
    NULL`, an int too large for SQLite, or a 500 from `int(inf)` (D5)."""
    import json

    store = Store(db)
    q, job, nodes = running_job(store)
    last = nodes[-1]
    q.record_progress(job, last, [bad])
    q.record_progress(job, last, [{"event": "step", "step": 5, "loss": 0.5}])
    # What the API serves is strict JSON, which has no NaN.
    json.dumps(job.progress.as_json(), allow_nan=False)
    store.close()

    back = JobQueue(WorkerRegistry(), Store(db)).get(job.job_id)
    assert back is not None
    assert back.progress.stages[last].step == 5


def _writes(store: Store) -> list[str]:
    """Every row-writing statement the store's connection runs from now on."""
    seen: list[str] = []
    store._db.set_trace_callback(
        lambda sql: seen.append(sql) if sql.lstrip().split()[0].upper()
        in ("INSERT", "UPDATE", "DELETE", "REPLACE") else None)
    return seen


def test_a_report_writes_what_it_changed_and_no_more(db):
    """Every progress POST, keepalives included, rewrote every stage row, every
    point of every curve and every answer, then committed, under the shared
    lock (D13). At 300 steps a keepalive was more than 300 rows."""
    store = Store(db)
    q, job, nodes = running_job(store)
    last = nodes[-1]
    for step in range(1, 301):
        q.record_progress(job, last, [{"event": "step", "step": step, "loss": 1.0}])
    q.record_progress(job, nodes[0], [
        {"event": "generated", "index": i, "prompt": "p", "text": "x" * 1000}
        for i in range(8)])

    seen = _writes(store)
    q.record_progress(job, last, [])
    assert seen == [], "a keepalive changes nothing"

    q.record_progress(job, last, [{"event": "step", "step": 301, "loss": 0.9}])
    stages = [s for s in seen if "INTO stages" in s]
    points = [s for s in seen if "INTO losses" in s]
    answers = [s for s in seen if "INTO outputs" in s]
    assert len(stages) == 1 and f"'{last}'" in stages[0], stages
    assert len(points) == 1 and answers == [], (points, answers)

    seen.clear()
    q.record_progress(job, nodes[0], [
        {"event": "generated", "index": 8, "prompt": "p", "text": "y"}])
    assert len([s for s in seen if "INTO outputs" in s]) == 1

    # And what was written is the whole of it.
    store._db.set_trace_callback(None)
    back = {r["row"]["job_id"]: r for r in Store(db).load_jobs()}[job.job_id]
    assert [s for s, _ in back["losses"][job.progress.stages[last].group_id]][-1] == 301
    assert len(back["outputs"]) == 9


def test_a_writer_that_fails_part_way_leaves_nothing_for_the_next(db, monkeypatch):
    """Nothing rolled back. A writer that raised part of the way (a full disk)
    left its rows in an open transaction on the one shared connection, and the
    next writer's commit, about something else, committed them (D16)."""
    import json as real_json

    import daemon.store.sqlite as sqlite_store

    store = Store(db)
    q, job, nodes = running_job(store)
    job.progress.stages[nodes[0]].step = 999
    job.progress.stages[nodes[1]].step = 999
    calls = {"n": 0}
    dumps = real_json.dumps

    def failing(*args, **kwargs):
        # The first stage's row is written; the second's fails.
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError(28, "No space left on device")
        return dumps(*args, **kwargs)

    monkeypatch.setattr(sqlite_store.json, "dumps", failing)
    with pytest.raises(OSError):
        store.save_progress(job)
    monkeypatch.undo()
    store.open_session("lab9", at=1.0)          # another writer, which commits
    store.close()
    back = {r["row"]["job_id"]: r for r in Store(db).load_jobs()}[job.job_id]
    steps = {s["node_id"]: s["step"] for s in back["stages"]}
    assert steps[nodes[0]] != 999, "half a write was committed by somebody else's"


def _damaged(tmp_path: Path) -> Path:
    """A database with every page after the first overwritten."""
    path = tmp_path / "orch.db"
    store = Store(path)
    running_job(store)
    store.close()
    raw = bytearray(path.read_bytes())
    raw[4096:] = b"\xff" * (len(raw) - 4096)
    path.write_bytes(bytes(raw))
    return path


def test_a_damaged_file_is_refused_with_what_to_do(tmp_path):
    """A malformed database (the volume dirty after a crash) raised wherever it
    was first read, inside the coordinator's start, and the unit restarted on
    a traceback forever (D16). It is said once, with the copy to restore."""
    from daemon.store.sqlite import StoreDamaged

    path = _damaged(tmp_path)
    copy = tmp_path / "replica-out" / "1-7.db"
    copy.parent.mkdir()
    copy.write_bytes(b"a copy")
    with pytest.raises(StoreDamaged) as said:
        Store(path)
    assert said.value.said["code"] == "store-damaged"
    assert str(path) in said.value.said["sentence"]
    assert str(copy) in said.value.said["remedy"]


def test_the_coordinator_says_so_once_and_stops(tmp_path):
    import os
    import subprocess
    import sys

    path = _damaged(tmp_path)
    r = subprocess.run(
        [sys.executable, "-m", "daemon.coordinator", "--db", str(path), "--port", "18999"],
        capture_output=True, text=True, timeout=120,
        env={**os.environ, "DSCP_HOME": str(tmp_path / "home"), "DSCP_LOAD_MODEL": "0"},
    )
    assert r.returncode == 1, r.stderr[-2000:]
    assert "Traceback" not in r.stderr, r.stderr[-2000:]
    assert "is damaged" in r.stderr and str(path) in r.stderr



def test_a_launch_s_checkpoint_interval_survives_a_restart(db):
    """T14b. One interval for every stage of a launch: a stage that rejoins after
    the orchestrator restarted must be handed the one its group is running, not
    the default, or the group could hold no step in common."""
    store = Store(db)
    q, job, nodes = running_job(store)
    job.checkpoint_every = 320
    q.record_progress(job, nodes[0], [{"event": "step", "step": 11}])
    store.close()

    restored = JobQueue(WorkerRegistry(), Store(db)).get(job.job_id)
    assert restored is not None
    assert restored.checkpoint_every == 320
