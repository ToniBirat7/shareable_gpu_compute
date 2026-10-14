#!/usr/bin/env python3
"""One snapshot of a long run, taken on the orchestrator's host.

`docs/design/PILOT.md` judges a week-long run from the orchestrator's own
record, one snapshot a day and one at every morning wake. This takes one:
the job, who is present, the dispatcher and health from the API, and from the
local disk the space free, the job's shard directory and the orchestrator's
resident memory - the three things that must stay flat all week.

    python3 scripts/ops/pilot_snapshot.py [JOB] --out DIR [--orchestrator URL] [--data DIR]

Without JOB, every job that has not finished, which is what a timer wants
(`packaging/systemd/dscp-snapshot.timer`). Writes DIR/<UTC time>.json and
prints a line per job. Read-only: it only GETs. Sends DSCP_OPERATOR_TOKEN as a
bearer token when it is set.

Standard library only, so it runs on the orchestrator host's own Python.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


def get(base: str, path: str) -> Any:
    req = urllib.request.Request(base.rstrip("/") + path)
    token = os.environ.get("DSCP_OPERATOR_TOKEN", "")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)
    except Exception as exc:  # noqa: BLE001 - one missing field must not lose the rest
        return {"error": f"{type(exc).__name__}: {exc}"}


def tree_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0


def orchestrator_rss_mb(data: Path) -> float | None:
    """Resident memory of the orchestrator whose `--db` is in `data`, from /proc:
    started as `orchestrator.py` from a checkout or as `-m daemon.coordinator` by
    the binary. By its database, because a machine can run two: the pilot pool
    beside the standing one on node-c (2026-10-14)."""
    want = (data / "orchestrator.db").resolve()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (proc / "cmdline").read_bytes().split(b"\0")
            if not any(part.endswith((b"orchestrator.py", b"daemon.coordinator")) for part in cmd):
                continue
            if cmd and cmd[0].endswith(b"uv"):
                continue    # the `uv run` wrapper, not the interpreter under it
            args = [part.decode(errors="replace") for part in cmd]
            db = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--db"), None)
            if db is None or ((proc / "cwd").resolve() / db).resolve() != want:
                continue
            for line in (proc / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
        except OSError:
            continue
    return None


def summarise(job: dict[str, Any]) -> dict[str, Any]:
    """The fields PILOT.md's table is checked against."""
    progress = job.get("progress") or {}
    stages = progress.get("stages") or []
    evals = progress.get("eval_losses") or {}
    return {
        "state": job.get("state"),
        "reason": job.get("reason"),
        "restarts": job.get("restarts"),
        "step": max((s.get("step", -1) for s in stages), default=-1),
        "groups": sorted({s.get("group") for s in stages if s.get("group") is not None}),
        "rates": (job.get("sync") or {}).get("rates"),
        "held_out": {
            g: (v.get("points") or [{}])[-1].get("loss") for g, v in evals.items()
        },
    }


# A job in any of these is over, and has nothing left to watch.
FINISHED = ("done", "failed", "rejected", "cancelled")


def live_jobs(listing: Any) -> list[str]:
    """The ids of every job in `GET /jobs` that has not finished."""
    jobs = listing.get("jobs", listing) if isinstance(listing, dict) else listing
    if not isinstance(jobs, list):
        return []
    return [j["job_id"] for j in jobs if j.get("state") not in FINISHED]


def job_record(base: str, data: Path, job_id: str) -> dict[str, Any]:
    job = get(base, f"/jobs/{job_id}")
    return {
        "summary": summarise(job) if "error" not in job else job,
        "job": job,
        "shard_bytes": tree_bytes(data / "shards" / job_id),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job_id", nargs="?", help="default: every job that has not finished")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--orchestrator", default="http://127.0.0.1:8010")
    ap.add_argument("--data", type=Path, default=Path.home() / ".dscp" / "data",
                    help="the directory beside the orchestrator's --db")
    args = ap.parse_args()

    base = args.orchestrator.rstrip("/") + "/api/v1"
    ids = [args.job_id] if args.job_id else live_jobs(get(base, "/jobs"))
    snap = {
        "at": time.time(),
        "jobs": {j: job_record(base, args.data, j) for j in ids},
        "sessions": get(base, "/sessions"),
        "dispatcher": get(base, "/dispatcher"),
        "health": get(base, "/health"),
        "disk_free_bytes": shutil.disk_usage(args.data).free,
        "orchestrator_rss_mb": orchestrator_rss_mb(args.data),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    (args.out / f"{name}.json").write_text(json.dumps(snap, indent=1))

    rss = snap["orchestrator_rss_mb"]
    print(f"{name} free {snap['disk_free_bytes'] / 1e9:.1f} GB "
          f"rss {'?' if rss is None else f'{rss:.0f} MB'} jobs {len(ids)}")
    for j, rec in snap["jobs"].items():
        s = rec["summary"]
        print(f"  {j} {s.get('state')} step {s.get('step')} restarts {s.get('restarts')} "
              f"held-out {s.get('held_out')} shards {rec['shard_bytes'] / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
