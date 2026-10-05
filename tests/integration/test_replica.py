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
