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

    # Flat from the second day, read while it trained: the typical level of the
    # first quarter of the training snapshots against the last quarter's (halves
    # let a week-long climb from 80 to 120 MB through at 1.23). The first
    # form compared the end of the first wall-clock day with the last sample,
    # and on the pilot that was an idle coordinator against a training one
    # (the job slept from its first evening until the third afternoon) and one
    # hourly sample that caught an outer step at 130 MB, with the process at
    # 102 a minute later (2026-11-03). A median ignores a sample that lands on
    # an outer step or an upload; a leak moves it. Hibernating snapshots are
    # left out as a cancel's are: the job holds nothing then. The peaks are
    # printed for whoever reads the row.
    week = live or snaps
    trained = [s for s in week if s["rec"]["summary"].get("state") in ("running", "draining")]
    if not week or week[-1]["at"] - week[0]["at"] <= DAY_S or len(trained) < 4:
        rows["nothing grows without bound"] = (None, f"under a day of snapshots, or {len(trained)} while it trained")
    else:
        quarter = len(trained) // 4
        early, late = trained[:quarter], trained[-quarter:]

        def level(snaps_: list[dict[str, Any]], read: Any) -> tuple[float | None, float | None]:
            seen = sorted(v for v in (read(x) for x in snaps_) if v is not None)
            return (seen[len(seen) // 2], seen[-1]) if seen else (None, None)

        def shards(x: dict[str, Any]) -> float:
            return float(x["rec"].get("shard_bytes", 0)) / 1e9

        def rss(x: dict[str, Any]) -> float | None:
            return x["rss"]

        def mb(v: float | None) -> str:
            return "unknown" if v is None else f"{v:.0f}"

        (shard_ref, shard_ref_peak), (shard_end, shard_end_peak) = level(early, shards), level(late, shards)
        (rss_ref, rss_ref_peak), (rss_end, rss_end_peak) = level(early, rss), level(late, rss)
        shard_ok = shard_ref is not None and shard_end is not None and shard_end <= 1.5 * shard_ref
        rss_ok = rss_ref is not None and rss_end is not None and rss_end <= 1.25 * rss_ref
        rows["nothing grows without bound"] = (
            shard_ok and rss_ok,
            f"over {len(trained)} snapshots while training, first quarter then last: "
            f"shards {shard_ref:.2f} then {shard_end:.2f} GB (peaks {shard_ref_peak:.2f}, {shard_end_peak:.2f}); "
            f"memory {mb(rss_ref)} then {mb(rss_end)} MB (peaks {mb(rss_ref_peak)}, {mb(rss_end_peak)})")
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
