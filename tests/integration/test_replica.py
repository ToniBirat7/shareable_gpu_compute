"""The pool's state on more than one machine (D37, Sprint U, step 1).

A pool dies with its coordinator while the coordinator's disk is the only
place its state is. The first thing succession needs is therefore a copy:
numbered, so two copies can be told apart and the older one refused; whole, so
a coordinator can be started on it; and without what a holder of a copy should
not have. Who takes over, and by whose word, are later steps.
"""

from __future__ import annotations

import sqlite3
import time
from hashlib import sha256

import httpx
import pytest

from daemon.store.sqlite import Store


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api import orchestrator
    from daemon.config import get_settings

    get_settings.cache_clear()
    orchestrator.reset_state()
    yield
    orchestrator.configure_pool(None)
    orchestrator.reset_state()


@pytest.fixture
async def client():
    from daemon.api.server import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def a_device(store: Store, name: str = "lab-pc") -> None:
    store.upsert_device(name * 4, b"k" * 32, node_id=name, tier=1, at=time.time())


def test_a_copy_is_whole_numbered_and_says_of_itself_which_it_is(tmp_path):
    store = Store(tmp_path / "pool.db")
    a_device(store)
    assert store.replica_state() == (1, 0)
    term, seq, digest = store.snapshot(tmp_path / "copy.db")
    assert (term, seq) == (1, 1)
    assert digest == sha256((tmp_path / "copy.db").read_bytes()).hexdigest()
    # A store opened on the copy is the pool as it was, and knows its number.
    copy = Store(tmp_path / "copy.db")
    assert [d["node_id"] for d in copy.devices()] == ["lab-pc"]
    assert copy.replica_state() == (1, 1)
    assert store.snapshot(tmp_path / "again.db")[:2] == (1, 2)


def test_a_copy_carries_no_join_code_not_even_in_a_page_it_freed(tmp_path):
    store = Store(tmp_path / "pool.db")
    a_device(store)
    for i in range(200):
        store.put_pairing(f"GPU-SECRET-{i:04d}", "lab-pc" * 4, time.time())
    store.snapshot(tmp_path / "copy.db")
    assert b"GPU-SECRET" not in (tmp_path / "copy.db").read_bytes()
    db = sqlite3.connect(tmp_path / "copy.db")
    assert db.execute("SELECT COUNT(*) FROM pairings").fetchone()[0] == 0
    assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    # And the pool itself still has them: the copy was changed, not the pool.
    assert store.claim_pairing("GPU-SECRET-0007", time.time(), 600.0) == "lab-pc" * 4


def test_the_store_knows_whether_anything_was_written_since_the_last_copy(tmp_path):
    store = Store(tmp_path / "pool.db")
    assert store.changed()
    store.snapshot(tmp_path / "copy.db")
    assert not store.changed()
    a_device(store)
    assert store.changed()


async def test_a_machine_is_given_the_copy_and_told_when_it_holds_the_latest(client, tmp_path, monkeypatch):
    from daemon.api import orchestrator

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    a_device(orchestrator._store)
    got = await client.get("/api/v1/replica", params={"node_id": "lab-pc"})
    assert got.status_code == 200
    assert got.headers["x-dscp-sha256"] == sha256(got.content).hexdigest()
    have = f"{got.headers['x-dscp-term']}.{got.headers['x-dscp-seq']}"
    assert have == "1.1"
    (tmp_path / "held.db").write_bytes(got.content)
    assert [d["node_id"] for d in Store(tmp_path / "held.db").devices()] == ["lab-pc"]

    same = await client.get("/api/v1/replica", params={"node_id": "lab-pc", "have": have})
    assert (same.status_code, same.json()) == (202, {"state": "current", "term": 1, "seq": 1})

    # Written to, and asked again at once: a step a second must not be a copy
    # a second, so it is still the one on offer.
    a_device(orchestrator._store, "laptop")
    soon = await client.get("/api/v1/replica", params={"node_id": "lab-pc", "have": have})
    assert soon.status_code == 202
    monkeypatch.setattr(orchestrator, "REPLICA_MIN_S", 0.0)
    later = await client.get("/api/v1/replica", params={"node_id": "lab-pc", "have": have})
    assert (later.status_code, later.headers["x-dscp-seq"]) == (200, "2")
    (tmp_path / "newer.db").write_bytes(later.content)
    assert len(Store(tmp_path / "newer.db").devices()) == 2
    # Nothing written since: asking does not make a third.
    still = await client.get("/api/v1/replica", params={"node_id": "lab-pc", "have": "1.2"})
    assert still.status_code == 202
    # One on offer and the one before it, never a pile.
    assert len(list((tmp_path / "replica-out").glob("*.db"))) <= 2


async def test_a_coordinator_with_no_database_says_there_is_nothing_to_stand_in_with(client):
    got = await client.get("/api/v1/replica", params={"node_id": "lab-pc"})
    assert got.status_code == 404 and "nothing to stand in with" in got.json()["detail"]


async def test_where_the_pool_has_a_sealed_port_its_state_is_given_there_only(client, tmp_path):
    from daemon.api import orchestrator
    from daemon.models.pool import Pool

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    pool = Pool(bytes(range(32)), name="physics lab", port=47615)
    pool.sealed_port = 47616
    orchestrator.configure_pool(pool)
    plain = await client.get("/api/v1/replica", params={"node_id": "lab-pc"})
    assert plain.status_code == 403 and "47616" in plain.json()["detail"]
    async with httpx.AsyncClient(
        transport=client._transport, base_url="https://test"
    ) as sealed:
        assert (await sealed.get("/api/v1/replica", params={"node_id": "lab-pc"})).status_code == 200


# ───────────── the files the database names (step 2) ─────────────


def a_job(monkeypatch, job_id: str = "j1", state: str = "hibernating"):
    """A job the queue holds, as far as these routes look at one."""
    from types import SimpleNamespace

    from daemon.api import orchestrator
    from daemon.scheduler.jobs import JobState

    job = SimpleNamespace(job_id=job_id, state=JobState(state))
    held = {job_id: job}
    monkeypatch.setattr(orchestrator._jobs, "all", lambda: list(held.values()))
    monkeypatch.setattr(orchestrator._jobs, "get", held.get)
    return job


async def mirror(client, into) -> dict:
    """What an agent does: the database, then every file it lacks."""
    got = await client.get("/api/v1/replica", params={"node_id": "lab-pc"})
    into.mkdir(parents=True, exist_ok=True)
    (into / "orchestrator.db").write_bytes(got.content)
    listed = (await client.get("/api/v1/replica/files", params={"node_id": "lab-pc"})).json()
    for f in listed["files"]:
        _, job_id, name = f["path"].split("/")
        body = await client.get(f"/api/v1/replica/files/{job_id}/{name}", params={"node_id": "lab-pc"})
        assert body.status_code == 200 and body.headers["x-dscp-sha256"] == f["sha256"]
        assert sha256(body.content).hexdigest() == f["sha256"] and len(body.content) == f["bytes"]
        (into / f["path"]).parent.mkdir(parents=True, exist_ok=True)
        (into / f["path"]).write_bytes(body.content)
    return listed


async def test_a_coordinator_started_on_a_standbys_copy_finds_every_file_of_a_waiting_job(
    client, tmp_path, monkeypatch,
):
    """The rows name files by the path they were written to, on the machine
    that wrote them. On a standby that path is somebody else's disk."""
    from daemon.api import orchestrator

    orchestrator.reset_state(db_path=str(tmp_path / "pool" / "pool.db"))
    store = orchestrator._store
    a_job(monkeypatch)
    frozen = store.scratch("j1", "resume.safetensors")
    frozen.write_bytes(b"the point the job resumes from" * 100)
    store.put_resume("j1", b"", step=40, at=time.time(), path=str(frozen))
    weights, momentum = tmp_path / "w.tmp", tmp_path / "m.tmp"
    weights.write_bytes(b"global weights at the last close" * 100)
    momentum.write_bytes(b"and the outer momentum" * 100)
    store.put_sync_paths("j1", outer_step=4, weights=weights, momentum=momentum,
                         drift=0.0, groups=[0, 1], at=time.time())
    # A file still being written is not a file yet.
    store.scratch("j1", "upload.partial").write_bytes(b"half")

    listed = await mirror(client, tmp_path / "standby")
    assert sorted(f["path"] for f in listed["files"]) == [
        "shards/j1/global-momentum.bin", "shards/j1/global-weights.safetensors",
        "shards/j1/resume.safetensors",
    ]
    assert listed["left_out"] == []

    # The coordinator's disk is gone, and a store is opened on the copy.
    import shutil

    orchestrator.reset_state()
    shutil.rmtree(tmp_path / "pool")
    standby = Store(tmp_path / "standby" / "orchestrator.db")
    path, step = standby.resume_path("j1")
    assert step == 40 and path == (tmp_path / "standby/shards/j1/resume.safetensors").resolve()
    assert path.read_bytes() == b"the point the job resumes from" * 100
    w, m = standby.sync_paths("j1")
    assert w.read_bytes() == b"global weights at the last close" * 100
    assert m.read_bytes() == b"and the outer momentum" * 100


async def test_a_job_that_is_over_and_a_job_too_large_to_hold_are_not_sent(client, tmp_path, monkeypatch):
    from daemon.api import orchestrator
    from daemon.scheduler.jobs import JobState

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    store = orchestrator._store
    job = a_job(monkeypatch)
    store.scratch("j1", "resume.safetensors").write_bytes(b"x" * 5000)
    ask = {"node_id": "lab-pc"}
    monkeypatch.setattr(orchestrator, "REPLICA_JOB_MAX_BYTES", 4999)
    listed = (await client.get("/api/v1/replica/files", params=ask)).json()
    assert listed == {"files": [], "left_out": [{"job_id": "j1", "bytes": 5000}]}
    monkeypatch.setattr(orchestrator, "REPLICA_JOB_MAX_BYTES", 5000)
    assert len((await client.get("/api/v1/replica/files", params=ask)).json()["files"]) == 1

    job.state = JobState.DONE
    assert (await client.get("/api/v1/replica/files", params=ask)).json() == {"files": [], "left_out": []}
    gone = await client.get("/api/v1/replica/files/j1/resume.safetensors", params=ask)
    assert gone.status_code == 404


async def test_a_name_is_never_a_path_out_of_the_jobs_folder(client, tmp_path, monkeypatch):
    from daemon.api import orchestrator

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    a_job(monkeypatch)
    orchestrator._store.scratch("j1", "resume.safetensors").write_bytes(b"x")
    for name in ("pool.db", "..%2Fpool.db", "%2E%2E%2F%2E%2E%2Fpool.db", "nothing-here"):
        got = await client.get(f"/api/v1/replica/files/j1/{name}", params={"node_id": "lab-pc"})
        assert got.status_code == 404, name
    other = await client.get("/api/v1/replica/files/j2/resume.safetensors", params={"node_id": "lab-pc"})
    assert other.status_code == 404


def test_a_row_whose_file_is_in_neither_place_is_left_to_say_so(tmp_path):
    store = Store(tmp_path / "pool.db")
    store.put_resume("j1", b"", step=3, at=time.time(), path="/somebody/elses/disk/resume.safetensors")
    store.close()
    again = Store(tmp_path / "pool.db")
    assert str(again.resume_path("j1")[0]) == "/somebody/elses/disk/resume.safetensors"
