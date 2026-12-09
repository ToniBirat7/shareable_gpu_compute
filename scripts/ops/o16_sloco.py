#!/usr/bin/env python3
"""O16 (3.3): does SparseLoCo's sync cost this pool's pre-training anything?

    uv run scripts/ops/o16_sloco.py [--arms int8 sloco] [--repeats 2] [--density 0.0312]

O1's harness, unchanged (`o1_momentum.py`: SmolLM2-135M from random init on
FineWeb-Edu, two groups, 500 steps, a sync every 50, `mu = 0`, moments kept),
run on two machines in network namespaces on this laptop's one card, once per
arm and repeat, each on a fresh pool:

- `int8`: the default sync (D34), the control.
- `sloco`: no int8, and the trainer's simulated SparseLoCo (`DSCP_SIM_SPARSELOCO`,
  `worker/trainer.py`): each group's change since the last sync, with error
  feedback, sent as its top k of every 4,096 values at 2 bits.

Held-out loss is the answer, against O1's noise floor (0.0186); each run's
record says whether it is comparable (no excused group, no restart), as O1's do.
The bytes SparseLoCo would have sent are in the workers' logs, one line a sync.

Rootless, like the other namespace harnesses: `unshare --user --net`, one
namespace per machine on a bridge. It refuses to start with anything else on
the card, as O1 does.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/ops"))

import netns_switch as sw  # noqa: E402

# The corpus O1 measured on (RESUME, "The corpus"): the workers read it from
# their homes, since neither has the `datasets` package to build it.
CORPORA = sw.DATA / "o1-a" / "datasets" / "corpora"


def pool(run: Path, pids: dict[str, int], worker: Path, sim: str, vram: str, beta: float):
    """An orchestrator in `hub` and an agent in each other namespace."""
    procs: list[subprocess.Popen] = []
    run.mkdir(parents=True)
    (run / "models").symlink_to(sw.DATA / "dscp" / "models")
    env = dict(os.environ)
    olog = open(run / "orchestrator.log", "w")  # noqa: SIM115 - lives with the process
    procs.append(subprocess.Popen(
        ["nsenter", "-t", str(pids["hub"]), "-n", sys.executable,
         str(REPO / "scripts/ops/orchestrator.py"), "--host", "0.0.0.0",
         "--port", str(sw.PORT), "--db", str(run / "orchestrator.db")],
        stdout=olog, stderr=subprocess.STDOUT, cwd=REPO, env=env))
    sw.until("the orchestrator", lambda: sw.call("/workers") is not None, 60)
    names = [n for n in pids if n != "hub"]
    for n in names:
        home = sw.home(run, n)
        (home / "datasets" / "corpora").mkdir(parents=True, exist_ok=True)
        for f in CORPORA.iterdir():
            (home / "datasets" / "corpora" / f.name).symlink_to(f)
        wenv = {**env, "DSCP_HOME": str(home), "DSCP_NODE_ID": f"o16-{n}",
                "DSCP_ORCHESTRATOR": f"http://{sw.NET}.1:{sw.PORT}", "DSCP_TIER": "1",
                "DSCP_REPO": str(REPO), "DSCP_GUARD": "0",
                "DSCP_WIRED_IFACES": f"n{n}", "DSCP_VRAM_LIMIT_GB": vram}
        if sim:
            wenv["DSCP_SIM_SPARSELOCO"] = sim
            wenv["DSCP_SIM_SPARSELOCO_BETA"] = str(beta)
        log = open(run / f"worker-{n}.log", "w")  # noqa: SIM115
        procs.append(subprocess.Popen(
            ["nsenter", "-t", str(pids[n]), "-n", str(worker), "agent"],
            env=wenv, stdout=log, stderr=subprocess.STDOUT, cwd=REPO))
    sw.until("both workers to register", lambda: {f"o16-{n}" for n in names} <= {
        w["node_id"] for w in sw.call("/workers").get("workers", [])}, 120)
    return procs


def stop(procs: list[subprocess.Popen]) -> None:
    # Agents first, so no trainer is left writing to a pipe nobody reads (RESUME).
    for p in reversed(procs):
        p.terminate()
    for p in reversed(procs):
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()


def sim_bytes(run: Path) -> list[tuple[int, int]]:
    """(SparseLoCo's bytes, the upload's bytes) for every sync the workers logged."""
    got = []
    for log in run.glob("home-*/logs/*.log"):
        for m in re.finditer(r"SparseLoCo would send (\d+) bytes of (\d+)", log.read_text(errors="replace")):
            got.append((int(m.group(1)), int(m.group(2))))
    for log in run.glob("worker-*.log"):
        for m in re.finditer(r"SparseLoCo would send (\d+) bytes of (\d+)", log.read_text(errors="replace")):
            got.append((int(m.group(1)), int(m.group(2))))
    return got


def inside(args: argparse.Namespace) -> int:
    pids = sw.build(["hub", "a", "b"], args.rate)
    sw.sh("ip", "addr", "add", f"{sw.NET}.254/24", "dev", "sw")
    out = Path(args.out)
    results = json.loads(out.read_text()) if out.exists() else []
    stamp = int(time.time())
    for rep in range(args.repeats):
        for arm in args.arms:
            run = sw.DATA / "dscp" / "tmp" / f"o16-{stamp}-{arm}-{rep}"
            sim = f"{args.density}" if arm == "sloco" else ""
            procs = pool(run, pids, Path(args.worker), sim, args.vram, args.beta)
            one = run / "o1.json"
            try:
                cmd = [sys.executable, str(REPO / "scripts/ops/o1_momentum.py"),
                       "--orchestrator", f"http://{sw.NET}.1:{sw.PORT}", "--mu", "0",
                       "--steps", str(args.steps), "--sync-every", str(args.sync_every),
                       "--out", str(one), "--shards", str(run / "shards")]
                # Said either way: int8 is the job's default, and the simulation
                # runs only on a sync that is not int8.
                cmd += ["--sync-codec", "int8" if arm == "int8" else "none"]
                if args.force:
                    cmd.append("--force")
                print(f"o16: {arm}, repeat {rep + 1} of {args.repeats}", flush=True)
                code = subprocess.call(cmd, cwd=REPO)
            finally:
                stop(procs)
            rows = json.loads(one.read_text()) if one.exists() else []
            for r in rows:
                r["arm"] = arm
                r["repeat"] = rep
                if args.force:
                    # Recorded beside the number, as O1 records comparability.
                    r["shared_card"] = sw.sh("nvidia-smi", "--query-compute-apps=pid,used_memory",
                                             "--format=csv,noheader").strip()
                if arm == "sloco":
                    pairs = sim_bytes(run)
                    r["density"] = args.density
                    r["beta"] = args.beta
                    r["syncs_logged"] = len(pairs)
                    r["sloco_bytes_per_sync"] = round(sum(a for a, _ in pairs) / max(len(pairs), 1))
                    r["upload_bytes_per_sync"] = round(sum(b for _, b in pairs) / max(len(pairs), 1))
            results += rows or [{"arm": arm, "repeat": rep, "state": f"o1_momentum exited {code}"}]
            out.write_text(json.dumps(results, indent=1) + "\n")
            print(json.dumps(rows[-1] if rows else {}, indent=1), flush=True)
            if not args.keep_runs:
                # Everything a row needs has been read; a run is 250 MB or more.
                subprocess.call(["rm", "-rf", str(run)])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="+", default=["int8", "sloco"], choices=("int8", "sloco"))
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--density", type=float, default=0.0312)
    ap.add_argument("--beta", type=float, default=0.95, help="the error buffer's decay")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--sync-every", type=int, default=50)
    ap.add_argument("--rate", default="1gbit")
    ap.add_argument("--vram", default="2.6", help="GB each worker offers of the one card")
    ap.add_argument("--worker", default=str(
        sw.DATA / "dscp/target/x86_64-unknown-linux-gnu/release/dscp-worker"))
    ap.add_argument("--out", default=str(REPO / "docs/research/o16-results.json"))
    ap.add_argument("--keep-runs", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="share the card with what is already on it; recorded with each run")
    args = ap.parse_args()
    if os.environ.get("DSCP_O16_INSIDE") == "1":
        return inside(args)
    os.environ["DSCP_O16_INSIDE"] = "1"
    return subprocess.call(["unshare", "--user", "--map-root-user", "--net",
                            sys.executable, __file__, *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
