#!/usr/bin/env python3
"""A consistent copy of the orchestrator's database, the last few kept.

The orchestrator is the one coordinator (D26), so over a week-long run
(`docs/design/PILOT.md`) its database is the only record of the week. The
database is in WAL mode, so `cp` can copy a file that misses the transactions
still in the log; SQLite's backup API copies what a reader would see.

    python3 scripts/ops/backup_db.py DB DEST [--keep 7]

Writes DEST/orchestrator-<UTC time>.db, checks the copy opens and passes
`PRAGMA quick_check`, and deletes the oldest past `--keep`. Safe while the
orchestrator runs: the backup reads, it never writes to DB.

Standard library only, so it runs on the orchestrator host's own Python.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

PREFIX = "orchestrator-"


def backup(db: Path, dest: Path, keep: int) -> Path:
    """Copy `db` into `dest`, verify the copy, and prune to `keep` copies."""
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{PREFIX}{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.db"
    src = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    dst = sqlite3.connect(out)
    try:
        src.backup(dst)
        # The copy inherits WAL mode, and the read-only check below cannot
        # remove the `-wal` and `-shm` it would open: make it one file.
        dst.execute("PRAGMA journal_mode=DELETE")
    finally:
        dst.close()
        src.close()

    check = sqlite3.connect(f"file:{out}?mode=ro", uri=True)
    try:
        verdict = check.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        check.close()
    if verdict != "ok":
        raise RuntimeError(f"{out} failed quick_check: {verdict}")

    # Oldest first by name, which is by time: the stamp sorts.
    copies = sorted(dest.glob(f"{PREFIX}*.db"))
    for old in copies[: max(0, len(copies) - keep)]:
        old.unlink()
        for side in ("-wal", "-shm"):
            old.with_name(old.name + side).unlink(missing_ok=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("db", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--keep", type=int, default=7)
    args = ap.parse_args()
    if not args.db.is_file():
        print(f"no database at {args.db}", file=sys.stderr)
        return 1
    out = backup(args.db, args.dest, max(1, args.keep))
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
