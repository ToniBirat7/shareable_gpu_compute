"""What an ended job's files are kept for (D119, decided as D43).

`done` keeps the shards its model is merged from and nothing else; `cancelled`
keeps nothing; `rejected` and `failed` keep everything for a week, the span a
revive is offered in, and then nothing.
"""

from __future__ import annotations

import os
import shutil
import time
from collections import namedtuple
from pathlib import Path

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import KEEP_REVIVABLE_S, JobQueue, JobState, problem_now
from daemon.scheduler.topology import ModelProfile
from daemon.store.sqlite import Store

MB = 1_000_000


def profile(layers: int = 2, layer_mb: int = 100) -> ModelProfile:
    return ModelProfile(
        name="m", hidden_size=512,
        per_layer_bytes=tuple([layer_mb * MB] * layers),
        per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0, lm_head_bytes=0, weight_bytes_per_param=2.0,
    )


def queue(tmp_path: Path) -> tuple[JobQueue, Store]:
    store = Store(tmp_path / "o.db")
    reg = WorkerRegistry()
    reg.register(WorkerReport(node_id="a", tier=1, vram_free_gb=24.0, tflops=10.0), at=0.0)
    for i in range(10):
        reg.heartbeat("a", at=30.0 * (i + 1))
    return JobQueue(reg, store), store


NOW = 300.0


def blob(store: Store, job_id: str, name: str, size: int = 1000) -> str:
    out = store.scratch(job_id, name)
    assert out is not None
    out.write_bytes(b"x" * size)
    return str(out)


def train(q: JobQueue, store: Store, mode: str = "lora") -> str:
    """A job with every kind of file a run leaves behind."""
    job = q.submit("m", profile(), mode=mode)
    jid = job.job_id
    now = time.time()
    for kind in ("adapter", "adapter-prev", "optimizer"):
        store.put_adapter(jid, "a", tensors=1, rank=8, alpha=16, targets="q", at=now,
                          kind=kind, path=blob(store, jid, f"{kind}-a@1.safetensors"))
    store.put_sync(jid, outer_step=1, weights=b"w" * 1000, momentum=b"m" * 1000,
                   drift=0.0, groups=[0], at=now)
    store.put_resume(jid, b"", 1, now, path=blob(store, jid, "resume.safetensors"))
    blob(store, jid, "share-a-1.safetensors")
    blob(store, jid, "global-weights-step1.safetensors")
    return jid


def files(store: Store, jid: str) -> set[str]:
    d = Path(store.path).parent / "shards" / jid
    return {p.name for p in d.rglob("*") if p.is_file()} if d.exists() else set()


def test_a_finished_job_keeps_only_what_its_model_is_merged_from(tmp_path):
    q, store = queue(tmp_path)
    jid = train(q, store)
    job = q.get(jid)
    job.state = JobState.DONE
    q.settle(job)
    assert files(store, jid) == {"adapter-a@1.safetensors"}
    assert set(store.adapter_paths(jid)) == {"a"}
    assert store.adapter_paths(jid, "optimizer") == {}
    assert store.resume_step(jid) is None
    # The outer step stays the job's record; its weights do not.
    sync = store.sync_meta(jid)
    assert sync is not None and sync["outer_step"] == 1 and sync["weights_path"] == ""


def test_a_cancelled_job_keeps_nothing(tmp_path):
    q, store = queue(tmp_path)
    jid = train(q, store)
    q.cancel(q.get(jid))
    assert not (Path(store.path).parent / "shards" / jid).exists()
    assert store.adapter_paths(jid) == {}


def test_a_failed_job_is_revivable_for_a_week_and_then_its_files_go(tmp_path):
    q, store = queue(tmp_path)
    jid = train(q, store)
    job = q.get(jid)
    job.state, job.resume_step, job.reason = JobState.FAILED, 1, "it failed"
    job.sync_every = 1     # revivable from its resume point and from its outer step
    q.settle(job)
    q._persist(job)  # noqa: SLF001 - stamps reason_at, as every ending does
    ended = job.reason_at
    assert q.reclaim_ended(ended + KEEP_REVIVABLE_S - 60) == 0
    assert q.revivable(job)
    assert "resume.safetensors" in files(store, jid)
    assert q.reclaim_ended(ended + KEEP_REVIVABLE_S + 60) > 0
    assert files(store, jid) == set()
    assert not q.revivable(job)


def test_a_file_still_being_written_is_left_to_its_request(tmp_path):
    q, store = queue(tmp_path)
    jid = train(q, store)
    blob(store, jid, "adapter-a@2.safetensors.0123.part")
    stale = blob(store, jid, "adapter-a@3.safetensors.4567.part")
    old = time.time() - 7200
    os.utime(stale, (old, old))
    q.cancel(q.get(jid))
    assert files(store, jid) == {"adapter-a@2.safetensors.0123.part"}


def test_a_late_upload_to_an_ended_job_is_swept(tmp_path):
    q, store = queue(tmp_path)
    jid = train(q, store)
    q.cancel(q.get(jid))
    store.put_adapter(jid, "a", tensors=1, rank=8, alpha=16, targets="q", at=time.time(),
                      kind="optimizer", path=blob(store, jid, "optimizer-a@9.safetensors"))
    assert q.reclaim_ended(time.time()) == 1000
    assert files(store, jid) == set()


def test_the_owner_deletes_an_ended_jobs_files_and_not_a_running_ones(tmp_path):
    q, store = queue(tmp_path)
    jid = train(q, store)
    job = q.get(jid)
    job.state = JobState.RUNNING
    assert q.delete_files(job) is None
    assert "resume.safetensors" in files(store, jid)
    job.state = JobState.FAILED
    assert q.delete_files(job) == 8000
    assert files(store, jid) == set()


Usage = namedtuple("Usage", "total used free")


def test_seven_cancelled_runs_do_not_refuse_the_eighth(tmp_path, monkeypatch):
    """The 2026-11-18 linger hunt: seven cancelled pre-trains held 5.2 GB and
    the eighth was refused for disk. Cancelling now gives the disk back."""
    q, store = queue(tmp_path)
    shards = Path(store.path).parent / "shards"
    room = 3 * 1000 * MB

    def usage(_path: object) -> Usage:
        held = sum(p.stat().st_size for p in shards.rglob("*") if p.is_file()) if shards.exists() else 0
        return Usage(room, held, room - held)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    for _ in range(7):
        job = q.plan(q.submit("m", profile(), dtype="bfloat16", mode="pretrain"), now=NOW)
        assert job.state is JobState.PLANNED, job.reason
        f = store.scratch(job.job_id, "sync-a.safetensors")
        assert f is not None
        with f.open("wb") as out:
            out.truncate(400 * MB)
        q.cancel(job)
    eighth = q.plan(q.submit("m", profile(), dtype="bfloat16", mode="pretrain"), now=NOW)
    assert eighth.state is JobState.PLANNED, eighth.reason


def test_a_full_disk_says_how_much_the_ended_jobs_hold(tmp_path, monkeypatch):
    q, store = queue(tmp_path)
    jid = train(q, store)
    job = q.get(jid)
    job.state = JobState.FAILED
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: Usage(0, 0, 1_000_000))
    refused = q.plan(q.submit("m", profile(), dtype="bfloat16", mode="pretrain"), now=NOW)
    assert refused.state is JobState.REJECTED
    said = problem_now(refused)
    assert said["code"] == "job-no-disk-ended"
    assert "1 job that ended" in said["sentence"]
    assert jid in said["remedy"]


def test_a_freeze_that_lands_after_the_cancel_is_given_back(tmp_path):
    """The merge runs outside the lock (`settle_freezes`); a cancel in between
    deleted the folder, and the commit wrote the resume point back into it."""
    q, store = queue(tmp_path)
    jid = train(q, store)
    q.cancel(q.get(jid))
    out = Path(blob(store, jid, "resume.safetensors"))
    q._commit_freeze(jid, 3, time.time(), {"adapter": (out, 1)}, None, None, {})  # noqa: SLF001
    assert store.resume_step(jid) is None
    assert files(store, jid) == set()


def test_a_shard_recorded_after_the_cancel_is_refused(tmp_path):
    """The route looks before and after the body, and the cancel can land in
    between: the queue refuses it under the lock the cancel takes."""
    import pytest

    q, store = queue(tmp_path)
    job = q.plan(q.submit("m", profile(), mode="lora"), now=NOW)
    node = next(iter(job.progress.stages))
    q.cancel(job)
    path = blob(store, job.job_id, f"adapter-{node}@3.safetensors")
    with pytest.raises(KeyError, match="cancelled"):
        q.record_adapter(job, node, rank=8, alpha=16, targets="q", step=3, path=path, size=1000)
