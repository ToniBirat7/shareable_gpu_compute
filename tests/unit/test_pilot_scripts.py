"""Tests for the week-long pilot's two scripts (`docs/design/PILOT.md`).

`backup_db.py` is the only copy of the week's record if the orchestrator's
host loses its disk, so what matters is that a copy taken while the database
is in WAL mode holds the transactions still in the log, and that pruning keeps
the newest. `pilot_snapshot.py` is judged against PILOT.md's table, so what
matters is that its summary reads the fields that table names.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "ops" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def backup_db():
    return _load("backup_db")


@pytest.fixture(scope="module")
def snapshot():
    return _load("pilot_snapshot")


def test_a_backup_holds_what_is_still_in_the_write_ahead_log(backup_db, tmp_path):
    """The reason it is not `cp`: with the writer still open, the last commit
    lives in the `-wal` file and the main file does not have it yet."""
    db = tmp_path / "orchestrator.db"
    live = sqlite3.connect(db)
    live.execute("PRAGMA journal_mode=WAL")
    live.execute("PRAGMA wal_autocheckpoint=0")
    live.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY)")
    live.execute("INSERT INTO jobs VALUES ('monday')")
    live.commit()
    assert (tmp_path / "orchestrator.db-wal").stat().st_size > 0

    out = backup_db.backup(db, tmp_path / "backups", keep=7)
    live.close()

    copy = sqlite3.connect(out)
    assert copy.execute("SELECT job_id FROM jobs").fetchall() == [("monday",)]
    copy.close()


def test_only_the_newest_copies_are_kept(backup_db, tmp_path):
    db = tmp_path / "orchestrator.db"
    sqlite3.connect(db).close()
    dest = tmp_path / "backups"
    dest.mkdir()
    for day in ("20260101T000000Z", "20260102T000000Z", "20260103T000000Z"):
        (dest / f"orchestrator-{day}.db").write_bytes(b"")
    (dest / "unrelated.db").write_bytes(b"")

    newest = backup_db.backup(db, dest, keep=2)

    kept = sorted(p.name for p in dest.glob("orchestrator-*.db"))
    assert kept == ["orchestrator-20260103T000000Z.db", newest.name]
    assert (dest / "unrelated.db").exists(), "only its own copies are pruned"


def test_a_copy_of_a_wal_database_is_one_file_and_leaves_nothing_when_pruned(backup_db, tmp_path):
    """The backup API carries WAL mode into the copy, and the read-only check
    cannot remove the `-wal` and `-shm` it opens; pruning by `*.db` then
    orphaned two files a night (node-c, 2026-10-14)."""
    db = tmp_path / "orchestrator.db"
    live = sqlite3.connect(db)
    live.execute("PRAGMA journal_mode=WAL")
    live.execute("CREATE TABLE jobs (job_id TEXT)")
    live.commit()
    dest = tmp_path / "backups"
    dest.mkdir()
    old = dest / "orchestrator-20260101T000000Z.db"
    old.write_bytes(b"")
    for side in ("-wal", "-shm"):
        (dest / f"{old.name}{side}").write_bytes(b"")

    newest = backup_db.backup(db, dest, keep=1)
    live.close()

    assert sorted(p.name for p in dest.iterdir()) == [newest.name]


def test_the_summary_reads_what_the_pilot_is_judged_on(snapshot):
    job = {
        "state": "hibernating", "reason": "the pool emptied", "restarts": 0,
        "sync": {"rates": {"0": 3.3, "1": 1.0}},
        "progress": {
            "stages": [{"group": 0, "step": 540}, {"group": 1, "step": 538}],
            "eval_losses": {
                "0": {"points": [{"step": 499, "loss": 3.1}, {"step": 539, "loss": 3.0}]},
                "1": {"points": []},
            },
        },
    }
    assert snapshot.summarise(job) == {
        "state": "hibernating", "reason": "the pool emptied", "restarts": 0,
        "step": 540, "groups": [0, 1], "rates": {"0": 3.3, "1": 1.0},
        "held_out": {"0": 3.0, "1": None},
    }
    # A job that has not started yet is a summary, not an exception.
    assert snapshot.summarise({"state": "queued"})["step"] == -1


def test_with_no_job_named_every_unfinished_job_is_watched(snapshot):
    """What the timer runs: it cannot know the job id in advance."""
    listing = {"jobs": [
        {"job_id": "a", "state": "running"}, {"job_id": "b", "state": "hibernating"},
        {"job_id": "c", "state": "done"}, {"job_id": "d", "state": "cancelled"},
        {"job_id": "e", "state": "queued"},
    ]}
    assert snapshot.live_jobs(listing) == ["a", "b", "e"]
    assert snapshot.live_jobs([{"job_id": "x", "state": "draining"}]) == ["x"]
    assert snapshot.live_jobs({"error": "URLError"}) == []


def test_memory_is_read_from_the_orchestrator_of_this_data_and_not_a_neighbour(snapshot, tmp_path):
    """node-c, 2026-10-14: the pilot pool's coordinator runs beside the
    standing orchestrator, and every snapshot recorded the standing one's
    memory, 64 MB against the pilot's 88."""
    import subprocess
    import time

    body = "import sys, time\nheld = bytearray(int(sys.argv[1]) << 20)\ntime.sleep(60)\n"
    procs = []
    for name, mb in (("neighbour", 1), ("ours", 80)):
        d = tmp_path / name
        (d / "data").mkdir(parents=True)
        (d / "orchestrator.py").write_text(body)
        procs.append(subprocess.Popen(
            [sys.executable, str(d / "orchestrator.py"), str(mb), "--db", "data/orchestrator.db"], cwd=d))
    try:
        time.sleep(1.5)
        rss = snapshot.orchestrator_rss_mb(tmp_path / "ours" / "data")
        assert rss is not None and rss > 60, rss
        assert snapshot.orchestrator_rss_mb(tmp_path / "nobody" / "data") is None
    finally:
        for p in procs:
            p.kill()
