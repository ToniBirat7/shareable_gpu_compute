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


@pytest.fixture(scope="module")
def verdict():
    return _load("pilot_verdict")


def _week(state="running", restarts=0, curve=(3.0, 2.8, 2.6, 2.5), nights=4, excused=True, rss_end=90.0):
    """Five days of snapshots and the audit lines a passing week writes.

    The coordinator's memory climbs steadily from 80 MB to `rss_end`, which is
    what a leak looks like; one high sample is not (see the pilot's below).
    """
    job = "j1"
    stages = [{"group": 0, "node_id": "gpu-vm", "step": 9}, {"group": 1, "node_id": "tonibirat", "step": 9}]
    snaps = []
    hours = range(0, 5 * 24, 6)
    for h in hours:
        end = h >= 5 * 24 - 6
        rec = {
            "summary": {"state": state if end else "running", "restarts": restarts},
            "job": {"progress": {"stages": stages,
                                 "eval_losses": {"0": {"points": [{"loss": v} for v in curve]}}}},
            "shard_bytes": 400_000_000,
        }
        snaps.append({"at": h * 3600.0, "rec": rec, "rss": 80.0 + (rss_end - 80.0) * h / hours[-1]})
    snaps.append({"at": snaps[-1]["at"] + 600, "rss": 80.0,
                  "rec": {**snaps[-1]["rec"], "summary": {"state": "cancelled", "restarts": restarts}}})

    def ev(event, **kw):
        return {"logger": "dscp.audit", "event": event, "job_id": job, **kw}

    events = [ev("job state changed", was="queued", now="planned"), ev("job state changed", was="planned", now="running")]
    for _ in range(nights):
        events += [ev("job state changed", was="running", now="hibernating"),
                   ev("job state changed", was="hibernating", now="planned"),
                   ev("job state changed", was="planned", now="running")]
    events.append(ev("group admitted", group_id=1))
    if excused:
        events.append(ev("group excused", group_id=1))
    events += [ev("job state changed", was="running", now="cancelled"), ev("job settled"),
               ev("credit settled", node_id="gpu-vm"), ev("credit settled", node_id="tonibirat")]
    return snaps, events


def _failed(rows):
    return {k for k, (ok, _) in rows.items() if ok is False}


def test_a_week_that_did_everything_passes_every_row(verdict):
    rows = verdict.judge(*_week(), nights=4)
    assert not _failed(rows), rows
    assert rows["no human intervention"][0] is None, "a person reads that log, not this"


def test_each_clause_fails_on_its_own(verdict):
    assert _failed(verdict.judge(*_week(restarts=1), nights=4)) == {"no restart of the run"}
    assert _failed(verdict.judge(*_week(curve=(3.0, 2.5, 3.1, 2.9)), nights=4)) == {"it trained"}
    assert _failed(verdict.judge(*_week(nights=3), nights=4)) == {"4 nights of an empty pool"}
    assert _failed(verdict.judge(*_week(excused=False), nights=4)) == {"arrivals and departures"}
    assert _failed(verdict.judge(*_week(rss_end=120.0), nights=4)) == {"nothing grows without bound"}


def test_a_first_day_asleep_and_one_sample_on_an_outer_step_is_not_growth(verdict):
    """The pilot's own record (2026-11-03): the job slept from its first
    evening until the third afternoon, the coordinator idle at 101 MB, then
    trained at 98 to 111 MB, and one hourly sample caught an outer step at 130
    with the process at 102 a minute later. Judged as the end of the first
    day against the last sample, that was a leak."""
    snaps, events = _week()
    for i, s in enumerate(snaps[:-1]):
        asleep = 1 <= i <= 6
        s["rec"] = {**s["rec"], "summary": {**s["rec"]["summary"], "state": "hibernating" if asleep else "running"}}
        s["rss"] = 101.0 if asleep else 104.0
    snaps[-2]["rss"] = 130.0
    rows = verdict.judge(snaps, events, nights=4)
    assert rows["nothing grows without bound"][0] is True, rows["nothing grows without bound"]


def test_a_run_whose_pool_never_empties_leaves_the_nights_row_unchecked(verdict):
    # 2026-10-30: the anchor stayed up, so the row could only fail, and on
    # `--nights 0` it passed on nothing.
    rows = verdict.judge(*_week(nights=0), nights=0)
    assert rows["0 nights of an empty pool"][0] is None
    assert not _failed(rows), rows


def test_a_cancel_before_the_end_is_a_failure_and_friday_s_is_not(verdict):
    snaps, events = _week()
    early = [{**events[1], "now": "cancelled", "was": "running"}] + events
    assert "never failed or rejected, cancelled only at the end" in _failed(verdict.judge(snaps, early, nights=4))


def test_the_files_are_read_as_the_coordinator_writes_them(verdict, tmp_path):
    snaps, events = _week()
    (tmp_path / "snaps").mkdir()
    for i, s in enumerate(snaps):
        body = {"at": s["at"], "jobs": {"j1": s["rec"]}, "orchestrator_rss_mb": s["rss"]}
        (tmp_path / "snaps" / f"2026101{i:03d}.json").write_text(__import__("json").dumps(body))
    audit = tmp_path / "audit.jsonl"
    other = {"logger": "dscp.audit", "event": "group excused", "job_id": "someone-else"}
    audit.write_text("\n".join(__import__("json").dumps(e) for e in [other, *events]) + "\nnot json\n")
    rows = verdict.judge(verdict.load_snapshots(tmp_path / "snaps", "j1"),
                         verdict.load_audit(audit, "j1"), nights=4)
    assert not _failed(rows), rows
