#!/usr/bin/env python3
"""The week's verdict: `docs/design/PILOT.md`'s table, read from the record.

The table says each clause is "checked from the orchestrator's own record, not
from anyone's memory of the week". This is that check, for the real pool, as
`netns_pilot.py` is for the rehearsal: the hourly snapshots
(`pilot_snapshot.py`) and the audit log the coordinator writes.

    python3 scripts/ops/pilot_verdict.py JOB --snapshots DIR --audit FILE [--nights 4] [--json OUT]

`--nights 0` for a run whose pool never empties: that row is then "not checked".

Run it on Friday after the cancel, which is the one planned intervention: the
cancel is what settles everyone's credit, and the job's last state before it is
read from the last snapshot that still had the job live. Prints a line per row,
PASS, FAIL or "not checked" with the numbers it was decided on, and exits 1 if
any row failed.

Standard library only, so it runs on the orchestrator host's own Python.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# PILOT.md: still training on Friday afternoon.
TRAINING = ("running", "draining", "hibernating", "planned")
DAY_S = 86400.0


def load_snapshots(folder: Path, job_id: str) -> list[dict[str, Any]]:
    """Every snapshot that holds the job, oldest first, as (time, record, rss)."""
    out = []
    for path in sorted(folder.glob("*.json")):
        try:
            snap = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        rec = (snap.get("jobs") or {}).get(job_id)
        if not rec or "error" in rec.get("summary", {}):
            continue
        out.append({"at": snap.get("at", 0.0), "rec": rec, "rss": snap.get("orchestrator_rss_mb")})
    return out


def load_audit(path: Path, job_id: str) -> list[dict[str, Any]]:
    """The audit events about the job, in the order they were written."""
    events = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("logger") == "dscp.audit" and e.get("job_id") == job_id:
            events.append(e)
    return events


def judge(snaps: list[dict[str, Any]], events: list[dict[str, Any]], nights: int) -> dict[str, tuple[bool | None, str]]:
    rows: dict[str, tuple[bool | None, str]] = {}
    if not snaps:
        return {"the job is in the snapshots": (False, "no snapshot holds it")}
    states = [(e.get("was"), e.get("now")) for e in events if e.get("event") == "job state changed"]

    # Cancelled only as the last thing that happened to it, which is Friday's.
    bad = [now for _, now in states if now in ("failed", "rejected")]
    early = [i for i, (_, now) in enumerate(states) if now == "cancelled" and i != len(states) - 1]
    rows["never failed or rejected, cancelled only at the end"] = (
        not bad and not early, f"{len(states)} state changes; failed or rejected: {bad or 'none'}")

    live = [s for s in snaps if s["rec"]["summary"].get("state") not in ("cancelled", "done", "failed", "rejected")]
    last = (live or snaps)[-1]["rec"]
    summary = last["summary"]
    rows["still training at the end"] = (
        summary.get("state") in TRAINING, f"last live snapshot: {summary.get('state')}")
    rows["no restart of the run"] = (summary.get("restarts") == 0, f"restarts {summary.get('restarts')}")

    evals = ((last.get("job") or {}).get("progress") or {}).get("eval_losses") or {}
    curves = {g: [p["loss"] for p in (v.get("points") or []) if p.get("loss") is not None] for g, v in evals.items()}
    curve = max(curves.values(), key=len, default=[])
    if len(curve) < 2:
        rows["it trained"] = (False, f"{len(curve)} held-out point(s)")
    else:
        # Below Monday's first, and no reset to it: nothing in the later half
        # of the curve back up at the starting value.
        later = curve[len(curve) // 2:]
        rows["it trained"] = (
            curve[-1] < curve[0] and max(later) < curve[0],
            f"{len(curve)} points, first {curve[0]:.4f}, last {curve[-1]:.4f}, worst of the later half {max(later):.4f}")

    slept = sum(1 for was, now in states if now == "hibernating")
    woke = sum(1 for was, now in states if was == "hibernating" and now in ("planned", "running"))
    # `--nights 0` is a run whose pool never empties (an anchor that stays up):
    # the row is not exercised, which a PASS on zero nights would hide.
    rows[f"{nights} nights of an empty pool"] = (
        (slept >= nights and woke >= nights) if nights else None,
        f"hibernated {slept}, woke {woke}" + ("" if nights else "; none planned (--nights 0)"))

    admitted = sum(1 for e in events if e.get("event") == "group admitted")
    excused = sum(1 for e in events if e.get("event") == "group excused")
    rows["arrivals and departures"] = (admitted >= 1 and excused >= 1, f"admitted {admitted}, excused {excused}")

    rows["no human intervention"] = (None, "the intervention log, read by a person")

    took_part = {str(st["node_id"]) for s in snaps
                 for st in (((s["rec"].get("job") or {}).get("progress") or {}).get("stages") or [])
                 if st.get("node_id")}
    paid = {str(e["node_id"]) for e in events if e.get("event") == "credit settled" and e.get("node_id")}
    settled = any(e.get("event") == "job settled" for e in events)
    rows["everyone is paid"] = (
        settled and took_part <= paid,
        f"took part {sorted(took_part)}, settled {sorted(paid)}" + ("" if settled else "; the job is not settled yet"))

    # Flat from the second day: compared with the end of the first, and read
    # while the job was live, since a cancel frees what the week held.
    week = live or snaps
    start = week[0]["at"]
    day1 = [s for s in week if s["at"] - start <= DAY_S]
    after = [s for s in week if s["at"] - start > DAY_S]
    if not after:
        rows["nothing grows without bound"] = (None, "under a day of snapshots")
    else:
        shard_ref = max(s["rec"].get("shard_bytes", 0) for s in day1)
        shard_end = after[-1]["rec"].get("shard_bytes", 0)
        rss_ref = next((s["rss"] for s in reversed(day1) if s["rss"] is not None), None)
        rss_end = next((s["rss"] for s in reversed(after) if s["rss"] is not None), None)
        rss_ok = rss_ref is not None and rss_end is not None and rss_end <= 1.25 * rss_ref
        rows["nothing grows without bound"] = (
            shard_end <= 1.5 * shard_ref and rss_ok,
            f"shards {shard_ref / 1e9:.2f} GB on day 1, {shard_end / 1e9:.2f} at the end; "
            f"memory {rss_ref} MB at the end of day 1, {rss_end} MB at the end")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job_id")
    ap.add_argument("--snapshots", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--nights", type=int, default=4)
    ap.add_argument("--json", type=Path, help="also write the rows here")
    args = ap.parse_args()

    rows = judge(load_snapshots(args.snapshots, args.job_id), load_audit(args.audit, args.job_id), args.nights)
    for name, (ok, why) in rows.items():
        mark = "not checked" if ok is None else "PASS" if ok else "FAIL"
        print(f"  {mark:<11}  {name}: {why}")
    if args.json:
        args.json.write_text(json.dumps({k: {"pass": v[0], "evidence": v[1]} for k, v in rows.items()}, indent=1))
    return 1 if any(ok is False for ok, _ in rows.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
