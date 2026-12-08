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

from daemon.api import transfer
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
    from daemon.coordinator import create_app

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
    monkeypatch.setattr("daemon.api.replica.REPLICA_MIN_S", 0.0)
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

    job = SimpleNamespace(job_id=job_id, state=JobState(state), dataset="",
                          tier1_only=False, dataset_privacy="public")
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
    monkeypatch.setattr("daemon.api.replica.REPLICA_JOB_MAX_BYTES", 4999)
    listed = (await client.get("/api/v1/replica/files", params=ask)).json()
    assert listed == {"files": [], "left_out": [{"job_id": "j1", "bytes": 5000}]}
    monkeypatch.setattr("daemon.api.replica.REPLICA_JOB_MAX_BYTES", 5000)
    assert len((await client.get("/api/v1/replica/files", params=ask)).json()["files"]) == 1

    job.state = JobState.DONE
    assert (await client.get("/api/v1/replica/files", params=ask)).json() == {"files": [], "left_out": []}
    gone = await client.get("/api/v1/replica/files/j1/resume.safetensors", params=ask)
    assert gone.status_code == 404


async def test_a_file_the_pool_replaces_while_it_is_listed_is_left_out_not_an_error(
    client, tmp_path, monkeypatch,
):
    """The store keeps two shards a stage and deletes the older when a newer
    lands. A listing that read the folder just before was answered 500 for
    every file, and the standby held nothing that round (netns_pilot,
    2026-11-08: `optimizer-pilot-a-179` went as 219 was stored)."""
    from daemon.api import orchestrator

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    store = orchestrator._store
    a_job(monkeypatch)
    kept = store.scratch("j1", "optimizer-a-219.safetensors")
    kept.write_bytes(b"the newer shard")
    rotated = store.scratch("j1", "optimizer-a-179.safetensors")
    rotated.write_bytes(b"the older shard")
    listing = transfer._job_files

    def rotating(store, job_id):
        found = listing(store, job_id)
        rotated.unlink(missing_ok=True)
        return found

    monkeypatch.setattr(transfer, "_job_files", rotating)
    ask = {"node_id": "lab-pc"}
    got = await client.get("/api/v1/replica/files", params=ask)
    assert got.status_code == 200
    assert [f["path"] for f in got.json()["files"]] == ["shards/j1/optimizer-a-219.safetensors"]

    rotated.write_bytes(b"the older shard")
    gone = await client.get("/api/v1/replica/files/j1/optimizer-a-179.safetensors", params=ask)
    assert gone.status_code == 404


def test_a_file_replaced_while_the_pool_is_handed_back_is_not_handed(tmp_path, monkeypatch):
    """The same rotation under `_hand_files`: one vanished file stopped the
    whole handover."""
    from daemon.api import handover, orchestrator

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    store = orchestrator._store
    a_job(monkeypatch, state="running")
    store.scratch("j1", "optimizer-a-219.safetensors").write_bytes(b"the newer shard")
    rotated = store.scratch("j1", "optimizer-a-179.safetensors")
    rotated.write_bytes(b"the older shard")
    listing = transfer._job_files

    def rotating(store, job_id):
        found = listing(store, job_id)
        rotated.unlink(missing_ok=True)
        return found

    monkeypatch.setattr(transfer, "_job_files", rotating)
    running, files = handover._hand_files(store, tmp_path / "handover")
    assert running == ["j1"]
    assert sorted(n for _, n in files) == ["optimizer-a-219.safetensors"]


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


async def test_a_standby_holds_the_uploaded_dataset_a_job_reads(client, tmp_path, monkeypatch):
    """U2: a job on `file:<id>` reads a dataset that was on the coordinator's
    disk alone, so a stand-in could resume its weights and lease it nothing."""
    import json

    from daemon.api import orchestrator
    from daemon.scheduler.jobs import JobState

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    job = a_job(monkeypatch)
    data = (tmp_path / "datasets")
    data.mkdir()
    (data / "abc.jsonl").write_text('{"text": "a corpus"}\n')
    (data / "other.jsonl").write_text('{"text": "nobody reads this"}\n')
    job.dataset = json.dumps({"source": "file:abc.jsonl"})
    ask = {"node_id": "lab-pc"}
    listed = (await client.get("/api/v1/replica/files", params=ask)).json()["files"]
    assert [f["path"] for f in listed] == ["datasets/abc.jsonl"]
    got = await client.get("/api/v1/replica/datasets/abc.jsonl", params=ask)
    assert got.status_code == 200 and got.content == b'{"text": "a corpus"}\n'
    assert got.headers["x-dscp-sha256"] == listed[0]["sha256"]
    for name in ("other.jsonl", "..%2Fpool.db"):
        assert (await client.get(f"/api/v1/replica/datasets/{name}", params=ask)).status_code == 404
    job.state = JobState.DONE
    assert (await client.get("/api/v1/replica/files", params=ask)).json()["files"] == []


def test_a_row_whose_file_is_in_neither_place_is_left_to_say_so(tmp_path):
    store = Store(tmp_path / "pool.db")
    store.put_resume("j1", b"", step=3, at=time.time(), path="/somebody/elses/disk/resume.safetensors")
    store.close()
    again = Store(tmp_path / "pool.db")
    # Named where it would be here, never somebody else's path: the routes
    # serve a row's file as it stands (trust review, 2026-11-08).
    assert again.resume_path("j1")[0] == (tmp_path / "shards" / "j1" / "resume.safetensors").resolve()
    assert again.resume_step("j1") is None


# ───────────── who is here, and the order they would coordinate in (step 3) ─────────────


async def a_machine(client, store, name: str, tier: int, wired: bool, battery: bool, free_gb: float):
    """Registered, with a key, and having said what ranks it."""
    from daemon.api import orchestrator
    from daemon.models import identity

    # A real key, and the id it hashes to: the pool signs for nothing else.
    key = name.encode().ljust(32, b".")
    store.upsert_device(identity.device_id(key), key, node_id=name, tier=tier, at=time.time())
    reg = await client.post("/api/v1/workers/register", json={
        "node_id": name, "tier": tier, "vram_free_gb": 8, "vram_total_gb": 8, "tflops": 0,
        "host": f"10.0.0.{len(name)}",
        "endpoints": [{"addr": f"10.0.0.{len(name)}", "kind": "wired" if wired else "wireless", "iface": "x"}],
    })
    assert reg.status_code == 200, reg.text
    beat = await client.post("/api/v1/workers/heartbeat", json={
        "node_id": name, "vram_free_gb": 8,
        "storage": {"free_bytes": int(free_gb * 1e9), "folders": []},
        "standby": {"battery": battery, "boot_at": 1000},
    })
    assert beat.status_code == 200, beat.text
    orchestrator._registry.set_dialable(name, {47600: True})


async def test_the_roster_is_who_is_here_with_a_key_and_ranks_as_the_rule_says(client, tmp_path):
    from daemon.api import orchestrator

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    store = orchestrator._store
    await a_machine(client, store, "laptop", tier=2, wired=False, battery=True, free_gb=80)
    await a_machine(client, store, "lab-pc", tier=1, wired=True, battery=False, free_gb=300)
    await a_machine(client, store, "full-pc", tier=1, wired=True, battery=False, free_gb=1)
    # Enrolled by the shared secret alone: nothing to sign a ballot with.
    await client.post("/api/v1/workers/register", json={
        "node_id": "keyless", "tier": 1, "vram_free_gb": 8, "vram_total_gb": 8, "tflops": 0})

    # Nobody holds a copy yet, and a machine with no copy cannot stand in.
    first = (await client.get("/api/v1/replica/roster", params={"node_id": "lab-pc"})).json()
    assert sorted(e["node_id"] for e in first["roster"]) == ["full-pc", "lab-pc", "laptop"]
    assert first["order"] == []

    # Each fetches its copy and, at its next ask, says which it holds.
    for name in ("laptop", "lab-pc", "full-pc"):
        await client.get("/api/v1/replica", params={"node_id": name})
        await client.get("/api/v1/replica", params={"node_id": name, "have": "1.1"})
    said = (await client.get("/api/v1/replica/roster", params={"node_id": "lab-pc"})).json()
    from daemon.models import identity
    from daemon.models.pool import verify_statement

    dev = {n: identity.device_id(n.encode().ljust(32, b".")) for n in ("lab-pc", "laptop", "full-pc")}
    assert said["order"] == [dev["lab-pc"], dev["laptop"]]
    assert said["unable"] == [dev["full-pc"]]
    lab = next(e for e in said["roster"] if e["node_id"] == "lab-pc")
    # A machine that could stand in holds the pool's word that it may; one
    # that could not holds none.
    verify_statement(orchestrator.get_pool().pool_id, lab["may_coordinate"])
    assert lab["may_coordinate"]["device_id"] == dev["lab-pc"]
    assert "may_coordinate" not in next(e for e in said["roster"] if e["node_id"] == "full-pc")
    assert all("may_coordinate" not in e for e in first["roster"])
    assert (lab["tier"], lab["wired"], lab["battery"], lab["dialable"], lab["free_gb"], lab["replica"],
            lab["boot_at"]) == (1, True, False, True, 300.0, [1, 1], 1000)
    assert lab["public_key"] == b"lab-pc".ljust(32, b".").hex() and lab["addrs"] == ["10.0.0.6"]


async def test_a_copy_carries_the_roster_it_was_made_with(client, tmp_path, monkeypatch):
    from daemon.api import orchestrator

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    monkeypatch.setattr("daemon.api.replica.REPLICA_MIN_S", 0.0)
    await a_machine(client, orchestrator._store, "lab-pc", tier=1, wired=True, battery=False, free_gb=300)
    got = await client.get("/api/v1/replica", params={"node_id": "lab-pc"})
    (tmp_path / "held.db").write_bytes(got.content)
    held = Store(tmp_path / "held.db").roster()
    assert [e["node_id"] for e in held] == ["lab-pc"] and held[0]["tier"] == 1


# ───────────── by how many, and a machine in the pool's place (step 5) ─────────────


async def test_every_machine_holds_the_same_word_for_who_is_in_the_pool(client, tmp_path):
    from daemon.api import orchestrator
    from daemon.models import election

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    store = orchestrator._store
    await a_machine(client, store, "lab-pc", tier=1, wired=True, battery=False, free_gb=300)
    await a_machine(client, store, "laptop", tier=2, wired=False, battery=True, free_gb=80)
    ask = lambda name: client.get("/api/v1/replica/roster", params={"node_id": name})  # noqa: E731
    first = (await ask("lab-pc")).json()
    ids, made = election.verify_roster(orchestrator.get_pool().pool_id, first["word"])
    assert ids == sorted(e["id"] for e in first["roster"]) and len(ids) == 2
    # Asked again by another machine, later: the same word, not a newer one,
    # or each would refuse a claim counted against the other's.
    assert (await ask("laptop")).json()["word"] == first["word"]
    # A machine arrives, and the list is a different list.
    await a_machine(client, store, "new-pc", tier=1, wired=True, battery=False, free_gb=300)
    third = (await ask("laptop")).json()["word"]
    assert len(third["ids"]) == 3 and third["made"] >= made and third != first["word"]


async def test_the_machine_that_made_the_pool_shows_no_claim_and_is_at_term_one(client, tmp_path):
    from daemon.api import orchestrator

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    assert (await client.get("/api/v1/pool")).json()["term"] == 1
    assert (await client.get("/api/v1/pool/claim")).json() == {"claim": None}


async def a_stand_in(client, tmp_path, monkeypatch):
    """A machine in the pool's place, started on the copy it kept, with its
    own key and the pool's words. The coordinator that made the pool is gone."""
    from types import SimpleNamespace

    from daemon.api import orchestrator
    from daemon.models import election, identity
    from daemon.models.pool import Pool

    monkeypatch.setenv("DSCP_OPERATOR_TOKEN", "the-owner")
    from daemon.api import auth

    auth.configure("", "the-owner")
    monkeypatch.setattr("daemon.api.replica.REPLICA_MIN_S", 0.0)
    pool = Pool(bytes(range(32)), name="physics lab")
    orchestrator.configure_pool(pool)
    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    seeds = {"lab-pc": b"\x01" * 32, "laptop": b"\x02" * 32}

    async def join(name: str) -> str:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        key = Ed25519PrivateKey.from_private_bytes(seeds[name]).public_key().public_bytes_raw()
        orchestrator._store.upsert_device(
            identity.device_id(key), key, node_id=name, tier=1, at=time.time())
        reg = await client.post("/api/v1/workers/register", json={
            "node_id": name, "tier": 1, "vram_free_gb": 8, "vram_total_gb": 8, "tflops": 0,
            "endpoints": [{"addr": "10.0.0.5", "kind": "wired", "iface": "x"}]})
        assert reg.status_code == 200, reg.text
        await client.post("/api/v1/workers/heartbeat", json={
            "node_id": name, "vram_free_gb": 8,
            "storage": {"free_bytes": int(300e9), "folders": []},
            "standby": {"battery": False, "boot_at": 1000}})
        orchestrator._registry.set_dialable(name, {47600: True})
        await client.get("/api/v1/replica", params={"node_id": name})
        await client.get("/api/v1/replica", params={"node_id": name, "have": "1.1"})
        return identity.device_id(key)

    lab = await join("lab-pc")
    await join("laptop")
    copy = await client.get("/api/v1/replica", params={"node_id": "lab-pc"})
    (tmp_path / "held.db").write_bytes(copy.content)
    held = (await client.get("/api/v1/replica/roster", params={"node_id": "lab-pc"})).json()
    word = next(e for e in held["roster"] if e["id"] == lab)["may_coordinate"]

    # The coordinator is gone. A person takes the pool over on lab-pc: one
    # ballot of two, which verifies and elects nobody.
    claim = {"term": 2, "statement": word, "roster": held["word"],
             "ballots": [election.ballot(seeds["lab-pc"], pool.pool_id, 2, lab)]}
    regent = election.Regent(seeds["lab-pc"], claim, held["roster"], name="physics lab")
    orchestrator.configure_pool(regent)
    orchestrator.reset_state(db_path=str(tmp_path / "held.db"))
    orchestrator.took_over(regent)
    return SimpleNamespace(pool=pool, regent=regent, held=held, word=word, lab=lab)


async def test_a_machine_in_the_pools_place_shows_its_claim_and_invites_nobody(
    client, tmp_path, monkeypatch,
):
    from daemon.api import orchestrator
    from daemon.models import election, identity

    s = await a_stand_in(client, tmp_path, monkeypatch)
    pool, held, word, lab = s.pool, s.held, s.word, s.lab
    said = (await client.get("/api/v1/pool")).json()
    assert (said["pool_id"], said["term"]) == (pool.pool_id, 2)
    assert said["public_key"] == word["device_key"] != pool.public_key.hex()
    shown = (await client.get("/api/v1/pool/claim")).json()["claim"]
    counted = election.tally(pool.pool_id, shown, not_before=held["word"]["made"])
    assert (counted.device_id, counted.votes, counted.of, counted.elected) == (lab, 1, 2, False)
    # Every machine it knew is still a machine of the pool, by its key.
    assert sorted(d["node_id"] for d in orchestrator._store.devices()) == ["lab-pc", "laptop"]
    # It proves itself with the key the claim names.
    nonce = "ab" * 16
    proof = (await client.post("/api/v1/pool/prove", json={"nonce": nonce})).json()
    assert proof["public_key"] == word["device_key"]
    assert identity.verify(bytes.fromhex(proof["public_key"]), bytes.fromhex(proof["signature"]),
                           f"DSCP-POOL-V1:{nonce}".encode())
    # It invites nobody, and says why.
    refused = await client.post("/api/v1/invites", json={}, headers={"authorization": "Bearer the-owner"})
    assert refused.status_code == 409 and "only that one can invite" in refused.json()["detail"]
    # And the term it took is the term its copies carry from here.
    assert orchestrator._store.replica_state()[0] == 2
    orchestrator._store.raise_term(1)
    assert orchestrator._store.replica_state()[0] == 2


async def test_the_maker_takes_back_every_file_the_stand_in_holds_and_trusts_none_of_its_own(
    client, tmp_path, monkeypatch,
):
    """`coordinator reclaim` (D37). The rows name files by name, so a file
    the maker kept from before the takeover would be taken for the stand-in's
    and a job resumed from the past. The stand-in's files come back under the
    handover's key, against a list inside its sealed state."""
    import io
    import json
    from types import SimpleNamespace

    from daemon import coordinator
    from daemon.api import handover, orchestrator
    from daemon.models import election
    from daemon.models.pool import PoolError
    from daemon.scheduler.jobs import JobState

    s = await a_stand_in(client, tmp_path, monkeypatch)
    store = orchestrator._store
    jobs = {j: SimpleNamespace(job_id=j, state=JobState(st)) for j, st in (("j0", "done"), ("j1", "running"))}
    monkeypatch.setattr(orchestrator._jobs, "all", lambda: list(jobs.values()))
    store.scratch("j1", "global-weights.safetensors").write_bytes(b"outer step 9, at the stand-in" * 999)
    store.scratch("j0", "adapter.safetensors").write_bytes(b"what the finished job made")
    maker = tmp_path / "maker" / "shards"
    for path, data in (("j1/global-weights.safetensors", b"outer step 2, before the takeover"),
                       ("j1/resume.safetensors", b"a point from before the takeover"),
                       ("j0/adapter.safetensors", b"what the finished job made"),
                       ("j0/merged.bin", b"made here after the job was done")):
        (maker / path).parent.mkdir(parents=True, exist_ok=True)
        (maker / path).write_bytes(data)

    asked, mine = election.ask_back(s.pool)
    answer = (await client.post("/api/v1/pool/handover", json=asked)).json()
    counted = election.tally(s.pool.pool_id, s.regent.claim, not_before=s.held["word"]["made"])
    state, key = election.taken_back(s.pool.pool_id, counted, mine, asked, answer)
    (tmp_path / "back.db").write_bytes(state)
    with sqlite3.connect(tmp_path / "back.db") as copy:
        listed = json.loads(copy.execute("SELECT manifest FROM handover").fetchone()[0])
    assert listed["running"] == ["j1"]
    assert [(f["job_id"], f["name"], f["bytes"]) for f in listed["files"]] == [
        ("j0", "adapter.safetensors", 26), ("j1", "global-weights.safetensors", 29 * 999)]

    # While it hands over, it takes in nothing, and answers what keeps the
    # pool's machines from counting it silent.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=coordinator.create_app()),
                                 base_url="http://test") as served:
        assert (await served.get("/api/v1/jobs")).status_code == 503
        assert (await served.post("/api/v1/workers/heartbeat", json={})).status_code != 503
    # The files are the maker's alone: no token, or another, finds nothing.
    route = "/api/v1/pool/handover/files/j1/global-weights.safetensors"
    for token in ("", "0" * 64):
        assert (await client.get(route, headers={"authorization": f"Bearer {token}"})).status_code == 404
    said = {"authorization": f"Bearer {listed['token']}"}
    assert (await client.get("/api/v1/pool/handover/files/j1/..%2Fheld.db", headers=said)).status_code == 404
    sent = {(f["job_id"], f["name"]): (await client.get(
        f"/api/v1/pool/handover/files/{f['job_id']}/{f['name']}", headers=said)).content for f in listed["files"]}
    assert b"outer step 9" not in sent[("j1", "global-weights.safetensors")]

    fetched: list[tuple[str, str]] = []

    def fetch(job_id: str, name: str):
        fetched.append((job_id, name))
        return io.BytesIO(sent[(job_id, name)])

    # One file in another's place does not open.
    with pytest.raises(PoolError, match="changed on the way"):
        coordinator.take_files(listed, maker, key,
                               lambda j, n: io.BytesIO(sent[("j0", "adapter.safetensors")]))
    staged = coordinator.take_files(listed, maker, key, fetch)
    # What the maker holds as listed is not fetched again.
    assert fetched == [("j1", "global-weights.safetensors")]
    assert (maker / "j1/global-weights.safetensors").read_bytes() == b"outer step 2, before the takeover"
    # The token alone travels in the clear, so it does not stop the stand-in:
    # anybody on the path could have, before the maker had its files.
    assert (await client.post("/api/v1/pool/handover/done", headers=said)).status_code == 403
    assert handover.handed_back["done"] is False
    proof = {**said, "x-dscp-done": election.done_proof(key, listed["token"])}
    assert (await client.post("/api/v1/pool/handover/done", headers=proof)).status_code == 200
    assert handover.handed_back["done"] is True

    coordinator.put_files(listed, staged, maker)
    assert (maker / "j1/global-weights.safetensors").read_bytes() == b"outer step 9, at the stand-in" * 999
    assert sorted(p.name for p in (maker / "j1").iterdir()) == ["global-weights.safetensors"]
    aside = tmp_path / "maker" / "shards.before-reclaim" / "j1" / "resume.safetensors"
    assert aside.read_bytes() == b"a point from before the takeover"
    assert sorted(p.name for p in (maker / "j0").iterdir()) == ["adapter.safetensors", "merged.bin"]
    assert not staged.exists()


async def test_a_stand_in_whose_maker_never_said_done_coordinates_again(tmp_path, monkeypatch):
    """A maker that asked and failed half way has not taken the pool: its own
    state was never touched, so the stand-in must not stop for it."""
    import asyncio

    from daemon import coordinator
    from daemon.api import handover

    stopped: list[bool] = []
    monkeypatch.setattr(coordinator, "_stop_serving", lambda: stopped.append(True))
    monkeypatch.setattr("daemon.api.handover.HANDOVER_WAIT_S", 0.0)
    (tmp_path / "handover" / "j1").mkdir(parents=True)
    handover.handed_back.update(at=time.time(), done=False, folder=tmp_path / "handover")
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(coordinator._handed(), timeout=2.0)
    assert handover.handed_back == {} and not (tmp_path / "handover").exists() and not stopped
    # And one that did say so stops it.
    handover.handed_back.update(at=time.time(), done=True)
    await asyncio.wait_for(coordinator._handed(), timeout=5.0)
    assert stopped == [True]


async def test_a_stand_in_asks_whether_the_others_chose_again_and_stands_aside(
    client, tmp_path, monkeypatch,
):
    """A stand-in cut off with a minority while the rest elected another must
    not go on coordinating when the network comes back, any more than the
    machine that made the pool may (D37)."""
    import asyncio

    from daemon import coordinator
    from daemon.api import orchestrator
    from daemon.models import election

    s = await a_stand_in(client, tmp_path, monkeypatch)
    s.regent.port = 47615
    asked: list[int] = []
    later = (election.Tally(term=5, device_id="x", device_key="", votes=2, of=3),
             "http://10.0.0.9:47615")
    monkeypatch.setattr(election, "moved_on", lambda _p, _r, _port, term, **_kw: asked.append(term) or later)
    # At its start: by its claim's term, which its copy may be older than.
    assert coordinator.moved_on(s.regent, str(tmp_path / "held.db")) == later and asked == [2]
    # And while it serves.
    stopped: list[bool] = []
    monkeypatch.setattr(coordinator, "ASK_EVERY_S", 0.0)
    monkeypatch.setattr(coordinator, "_stop_serving", lambda: stopped.append(True))
    monkeypatch.setattr(coordinator, "_moved", None)
    await asyncio.wait_for(coordinator._watch(s.regent, str(tmp_path / "held.db")), timeout=5.0)
    assert coordinator._moved == later and stopped == [True] and asked[-1] == orchestrator.term() == 2
    told = coordinator.said(later, maker=False)
    assert "since term 5" in told and "reclaim" not in told


async def test_a_list_from_the_stand_in_names_no_path(tmp_path):
    from daemon import coordinator
    from daemon.models.pool import PoolError

    for bad in ({"running": ["../x"], "files": []},
                {"running": [], "files": [{"job_id": "j1", "name": "../../pool.key", "bytes": 1, "sha256": ""}]},
                {"running": [], "files": [{"job_id": ".", "name": "x", "bytes": 1, "sha256": ""}]}):
        with pytest.raises(PoolError, match="not a file's name"):
            coordinator.take_files(bad, tmp_path / "shards", b"k" * 32, lambda j, n: None)


def test_what_a_machine_says_of_itself_is_kept_as_its_types_and_nothing_else():
    from daemon.node.workers import WorkerRegistry, WorkerReport

    reg = WorkerRegistry()
    reg.register(WorkerReport(node_id="a", tier=2, vram_free_gb=1.0))
    reg.set_standby("a", {"battery": "yes", "boot_at": "soon", "tier": 1, "dialable": True})
    assert reg.standby_of("a") == {"battery": True, "boot_at": 0}
    reg.set_replica_held("a", 2, 9)
    reg.set_replica_held("nobody", 2, 9)
    assert reg.standby_of("a")["replica"] == (2, 9) and reg.standby_of("nobody") == {}


async def test_a_machine_is_ranked_by_no_copy_newer_than_the_one_on_offer(client, tmp_path):
    """`have` was taken at its word: a machine that said it held a copy no
    coordinator made went first in the succession order, and one past 64 bits
    left every machine's roster unreadable (`Entry.replica` is two u64s), so
    nobody could stand in (review, 2026-11-08)."""
    from daemon.api import orchestrator

    orchestrator.reset_state(db_path=str(tmp_path / "pool.db"))
    store = orchestrator._store
    await a_machine(client, store, "laptop", tier=2, wired=False, battery=True, free_gb=80)
    await a_machine(client, store, "lab-pc", tier=1, wired=True, battery=False, free_gb=300)
    offer = await client.get("/api/v1/replica", params={"node_id": "lab-pc"})
    on_offer = [int(offer.headers["x-dscp-term"]), int(offer.headers["x-dscp-seq"])]
    for have in ("18446744073709551616.0", "9.99999", "1.²"):
        await client.get("/api/v1/replica", params={"node_id": "laptop", "have": have})
    roster = (await client.get("/api/v1/replica/roster", params={"node_id": "lab-pc"})).json()["roster"]
    laptop = next(e for e in roster if e["node_id"] == "laptop")
    assert laptop["replica"] == on_offer, laptop
    assert all(0 <= n < 2**64 for e in roster for n in e["replica"])


async def test_a_request_for_the_pool_is_answered_once(client, tmp_path, monkeypatch):
    """Readable by anybody on the path, a request answered again handed the
    pool over again under a new token, so the maker's own fetch failed, and
    each repeat kept the stand-in from coordinating (review, 2026-11-08). The
    maker asks again with a new request, which is answered."""
    from daemon.models import election

    s = await a_stand_in(client, tmp_path, monkeypatch)
    asked, _ = election.ask_back(s.pool)
    assert (await client.post("/api/v1/pool/handover", json=asked)).status_code == 200
    again = await client.post("/api/v1/pool/handover", json=asked)
    assert again.status_code == 403 and "answered already" in again.text
    fresh, _ = election.ask_back(s.pool)
    assert (await client.post("/api/v1/pool/handover", json=fresh)).status_code == 200
