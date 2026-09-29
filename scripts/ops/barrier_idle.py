#!/usr/bin/env python3
"""How much of a run each data-parallel group spent waiting at outer-sync barriers.

Sprint I's acceptance (D35): on a pool whose machines differ in speed, the fast
group's barrier wait falls below 10% of wall clock. Each stage's trainer reports
how long it waited for the global weights at every sync (`synced.waited_s`), and
the orchestrator totals it as `sync_wait_s`; this divides it by the stage's own
wall clock.

    uv run scripts/ops/barrier_idle.py JOB_ID [--orchestrator URL]

Standard library only, so it runs on any machine that can reach the orchestrator.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job_id")
    ap.add_argument("--orchestrator", default="http://127.0.0.1:8000")
    args = ap.parse_args()

    url = f"{args.orchestrator.rstrip('/')}/api/v1/jobs/{args.job_id}"
    with urllib.request.urlopen(url, timeout=10) as r:
        job = json.load(r)
    rates = (job.get("sync") or {}).get("rates", {})
    stages = job["progress"]["stages"]
    if not stages:
        print("no stages reported yet")
        return 1

    print(f"job {args.job_id}  state {job['state']}  sync every {(job.get('sync') or {}).get('every')}")
    print(f"{'group':>5}  {'node':<12} {'steps':>6} {'extra':>6} {'rate':>5} "
          f"{'wall s':>8} {'waited s':>9} {'idle':>6}")
    worst: dict[int, float] = {}
    for s in sorted(stages, key=lambda s: (s["group"], s["stage"])):
        wall = float(s.get("wall_s") or 0.0)
        waited = float(s.get("sync_wait_s") or 0.0)
        idle = waited / wall if wall > 0 else float("nan")
        worst[s["group"]] = max(worst.get(s["group"], 0.0), idle)
        print(f"{s['group']:>5}  {s['node_id']:<12} {s['step'] + 1:>6} "
              f"{s.get('updates_extra', 0):>6} {rates.get(str(s['group']), 1.0):>5} "
              f"{wall:>8.1f} {waited:>9.1f} {idle:>6.1%}")
    if any(float(s.get("wall_s") or 0.0) <= 0 for s in stages):
        print("\nwall clock is reported when a stage finishes; run this after the job is done")
    else:
        print("\nper group, the stage that waited most: "
              + ", ".join(f"{g}: {v:.1%}" for g, v in sorted(worst.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
