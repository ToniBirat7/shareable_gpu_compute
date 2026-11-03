#!/usr/bin/env python3
"""Lane A8: does a slow uplink spend its sync on checkpoints, and does holding them help?

On the pilot (2026-11-01) node-a reached node-c through Tailscale's relay, about
5 Mbit/s and 130 ms, and its group waited at the barrier 36 points beyond the
floor (D35's criterion is 10): a LoRA checkpoint with its moments, 54 MB every
20 steps, went up the same link as the outer sync. `claude/sync-uplink` holds a
checkpoint whose sync has just landed instead of sending it.

This runs the pilot's job shape (SmolLM2-1.7B, LoRA, nf4, seq 1024, batch 2) on
two namespaces, node-c the anchor beside the orchestrator and node-a behind a
link shaped like the relay, once per binary, and prints each run's barrier wait
as `barrier_idle.py` reads it. The binaries are measured on the same night on
the same GPU, one after the other; nothing else runs on the card meanwhile.

    uv run scripts/ops/netns_uplink.py --binary master=PATH --binary branch=PATH [--steps 100]

What decides A8: node-a's wait beyond the floor, branch against master. The
branch is merged when it is lower by more than the two runs of one binary
differ; `--repeat 2` measures that spread. GPU: a claimed night window only.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import netns_chaos  # noqa: E402
from netns_chaos import DATA, DATASET, ChaosCluster, sh  # noqa: E402

MODEL = "SmolLM2-1.7B"
# The relay as node-a measured it: each direction half the round trip.
RATE = "5mbit"
DELAY_MS = 65


def shape_both_ways(cluster: ChaosCluster, name: str) -> None:
    """The relay's rate and delay on what `name` sends and on what it receives."""
    pid = cluster.pids[name]
    netem = ("root", "netem", "delay", f"{DELAY_MS}ms", "rate", RATE, "limit", "10000")
    netns_chaos.ns(pid, "tc", "qdisc", "replace", "dev", f"n_{name}", *netem)
    sh("tc", "qdisc", "replace", "dev", f"s_{name}", *netem)


def arm(label: str, binary: Path, steps: int, run_dir: Path) -> dict:
    """One job on one binary; the stages' wall and barrier wait when it is done."""
    netns_chaos.WORKER_BIN = binary
    run_dir.mkdir(parents=True, exist_ok=True)
    cluster = ChaosCluster(run_dir, ["c", "a"])
    try:
        cluster.setup_network()
        shape_both_ways(cluster, "a")
        cluster.start_orchestrator()
        # As high as two 1.7B nf4 trainers on one 6 GB card allow.
        vram = {"DSCP_VRAM_LIMIT_GB": os.environ.get("NETNS_VRAM_GB", "2.8")}
        cluster.start_worker("c", vram, tier=1)
        cluster.start_worker("a", vram, tier=1)
        deadline = time.monotonic() + 60
        while {w["node_id"] for w in cluster.api("/workers").get("workers", [])} != {"node-c", "node-a"}:
            if time.monotonic() > deadline:
                raise SystemExit(f"{label}: both workers did not register")
            time.sleep(1)
        cfg = json.loads((DATA / "dscp/models" / MODEL / "config.json").read_text())
        job = cluster.api("/jobs", {
            "model_name": MODEL, "mode": "lora", "dtype": "nf4", "seq_len": 1024, "batch": 2,
            "recompute": "block", "loss_chunk": 128, "steps": steps, "eval_every": 10_000,
            "eval_batches": 1, "dataset": DATASET, "config": cfg,
        })
        jid = job["job_id"]
        cluster.log(f"{label}: job {jid}, {steps} steps, node-a at {RATE} and {2 * DELAY_MS} ms")
        deadline = time.monotonic() + 3 * 3600
        while True:
            j = cluster.api(f"/jobs/{jid}")
            if j["state"] in ("done", "failed", "rejected", "cancelled"):
                break
            if time.monotonic() > deadline:
                raise SystemExit(f"{label}: job {jid} still {j['state']} after 3 hours")
            time.sleep(15)
        if j["state"] != "done":
            raise SystemExit(f"{label}: job {jid} ended {j['state']}: {j.get('error') or j.get('problem')}")
        subprocess.run([sys.executable, str(Path(__file__).with_name("barrier_idle.py")), jid,
                        "--orchestrator", cluster.orch_url], check=False)
        stages = j["progress"]["stages"]
        floor = min(float(s.get("sync_wait_s") or 0.0) for s in stages)
        return {
            "label": label, "job": jid, "rates": (j.get("sync") or {}).get("rates"),
            "stages": [{
                "node": s["node_id"], "steps": s["step"] + 1, "wall_s": s.get("wall_s"),
                "waited_s": s.get("sync_wait_s"),
                "beyond": (float(s.get("sync_wait_s") or 0.0) - floor) / float(s["wall_s"]),
            } for s in stages],
            "sent_held": _count(run_dir / "worker-a.log", "its outer sync holds the weights"),
        }
    finally:
        cluster.teardown()


def _count(log: Path, text: str) -> int:
    with contextlib.suppress(OSError):
        return log.read_text(errors="replace").count(text)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--binary", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--run-dir", default=str(DATA / "dscp" / "tmp" / f"uplink-{int(time.time())}"))
    args = ap.parse_args()

    if os.environ.get("DSCP_CHAOS_INSIDE") != "1":
        os.environ["DSCP_CHAOS_INSIDE"] = "1"
        return subprocess.call(["unshare", "--user", "--map-root-user", "--net", "--mount",
                                sys.executable, __file__, *sys.argv[1:], "--run-dir", args.run_dir])

    run_dir = Path(args.run_dir)
    results = []
    for n in range(args.repeat):
        for spec in args.binary:
            label, _, path = spec.partition("=")
            results.append(arm(f"{label}#{n + 1}", Path(path), args.steps, run_dir / f"{label}-{n + 1}"))
    print("\nnode-a beyond the floor, per run:")
    for r in results:
        a = next(s for s in r["stages"] if s["node"] == "node-a")
        print(f"  {r['label']:<12} {a['beyond']:6.1%}  (waited {a['waited_s']:.0f} of {a['wall_s']:.0f} s, "
              f"{a['steps']} steps, checkpoints held {r['sent_held']}, rates {r['rates']})")
    (run_dir / "uplink.json").write_text(json.dumps(results, indent=1))
    print(f"\n{run_dir / 'uplink.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
