"""Taking the pool back when this machine stopped after the stand-in was told.

`reclaim` told the stand-in `done` before it put the state in place. With the
reply lost, or a crash between the two, the stand-in had stopped and set its
state aside, asking again found nobody to take back from, and the maker started
on its own pre-takeover database at the old term, which every machine that had
followed the stand-in refuses (review, 2026-11-08).
"""

from __future__ import annotations

import json

import pytest


def test_asking_again_finishes_a_reclaim_the_stand_in_already_let_go(tmp_path, monkeypatch):
    from daemon import coordinator
    from daemon.store.sqlite import Store

    db = tmp_path / "orchestrator.db"
    Store(db).close()  # this machine's own, from before it went away
    part = db.with_suffix(".reclaimed")
    theirs = Store(part)
    theirs.raise_term(4)
    theirs.close()
    staged = tmp_path / "shards.reclaim"
    (staged / "j1").mkdir(parents=True)
    (staged / "j1" / "adapter-a.safetensors").write_bytes(b"weights")
    db.with_suffix(".reclaimed.json").write_text(json.dumps({
        "listed": {"running": ["j1"], "files": [{"job_id": "j1", "name": "adapter-a.safetensors"}]},
        "staged": str(staged), "term": 4, "at": "http://stand-in",
    }))
    monkeypatch.setattr(coordinator, "moved_on", lambda *a, **k: None)

    assert coordinator.reclaim(None, str(db)) == 5  # type: ignore[arg-type]
    store = Store(db)
    try:
        assert store.replica_state()[0] == 5
    finally:
        store.close()
    assert (tmp_path / "shards" / "j1" / "adapter-a.safetensors").read_bytes() == b"weights"
    assert (tmp_path / "orchestrator.db.before-reclaim").exists()
    assert not db.with_suffix(".reclaimed.json").exists() and not part.exists()


def test_with_nothing_fetched_there_is_still_nothing_to_take_back(tmp_path, monkeypatch):
    from daemon import coordinator
    from daemon.store.sqlite import Store

    db = tmp_path / "orchestrator.db"
    Store(db).close()
    monkeypatch.setattr(coordinator, "moved_on", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="nothing to take back"):
        coordinator.reclaim(None, str(db))  # type: ignore[arg-type]
