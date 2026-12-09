#!/usr/bin/env python3
"""O1: is outer momentum worth anything on a real language model?

    uv run scripts/ops/o1_momentum.py --model SmolLM2-360M --steps 500 --sync-every 50

D6 sets plain averaging from Spike 10, which measured the degradation monotonic
in the momentum - 0.0 gave 0.0876 held-out, 0.9 gave 0.1811, and plain averaging
won at every sync interval and every run length tried. **That was a rank-4
linear map**, and `diloco.py` has said so in as many words ever since: the
mechanism offered - that on a data-limited problem the groups converge to
different optima, so the pseudo-gradient is disagreement rather than progress,
and momentum accumulates disagreement - is an explanation, not a measurement.

This runs the same comparison on a language model on real text, which is the
regime DiLoCo was published for.

**It also runs O4** - whether a stage keeps Adam's moments across an ordinary
outer sync - because O4 is the same harness varying one other knob:

    uv run scripts/ops/o1_momentum.py --mu 0 --inner-moments keep reset \
        --out docs/research/o4-results.json

A record without `inner_moments` is `reset`: before D33 every sync dropped them.

**It gates Sprint H.** The staleness rule the external review proposed scores a
late contribution by its cosine similarity to the outer momentum vector, and at
`mu = 0` that vector is identically zero: the score is `0/0`. Building the
gating engine before knowing this answer means building one that divides by zero
under the project's own default.

## What it does, and what it will not do

Submits the same job three times at three momenta and waits for each to finish,
one at a time - never concurrently, because two runs sharing this pool would be
two runs contending for the same cards and the comparison would measure the
contention. Between runs it clears the previous run's shards, because three runs
at 362M do not fit on this disk at once.

It **does not free the GPU for itself**. If somebody else's work is on the card,
this refuses to start rather than competing with it: a run that half-fits
produces a loss curve nobody can attribute.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def api(base: str, path: str, body: dict | None = None, timeout: float = 60.0):
    url = f"{base}/api/v1{path}"
    if body is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.load(r)
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def gpu_is_free() -> tuple[bool, str]:
    """Is anything else on the card?

    Refusing rather than competing. A run that shares a card with somebody
    else's work produces a loss curve that cannot be attributed to the thing
    being varied, which is the only reason this experiment exists.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"could not ask the driver: {exc}"
    if not out:
        return True, "nothing on the card"
    return False, out


def held_out(job: dict) -> dict[str, float]:
    """The last held-out loss per group. The number O1 compares.

    Held-out and not training loss: momentum that overfits faster looks *better*
    on the training curve, which is precisely the failure mode being tested for.
    """
    curves = (job.get("progress") or {}).get("eval_losses") or {}
    out = {}
    for group, series in curves.items():
        points = series.get("points") or []
        if points:
            out[str(group)] = float(points[-1]["loss"])
    return out


def arm(r: dict) -> tuple[float, str]:
    """What a run varied: its outer momentum and its inner-moment policy."""
    return float(r.get("mu", 0)), str(r.get("inner_moments", "reset"))


def run_one(
    base: str, submit: dict, mu: float, moments: str, poll: float, patience: float,
) -> dict:
    body = {**submit, "outer_momentum": mu, "inner_moments": moments}
    job = api(base, "/jobs", body)
    job_id = job["job_id"]
    print(f"  mu={mu} moments={moments}: {job_id} {job['state']} - {job.get('reason', '')}")
    if job["state"] in ("rejected", "failed"):
        return {"mu": mu, "inner_moments": moments, "job_id": job_id,
                "state": job["state"], "reason": job.get("reason", ""), "held_out": {}}

    started = time.time()
    last = ""
    while time.time() - started < patience:
        time.sleep(poll)
        try:
            job = api(base, f"/jobs/{job_id}")
        except (urllib.error.URLError, TimeoutError):
            # The orchestrator is unreachable for the length of an outer step,
            # which O2 measured at 108 s for two groups at 362M. That is the
            # system working, not a reason to give up on the run.
            continue
        state = job["state"]
        stages = (job.get("progress") or {}).get("stages") or []
        steps = [s.get("step", -1) for s in stages]
        line = f"    {state:<11} steps {min(steps) if steps else -1}"
        if line != last:
            print(line, flush=True)
            last = line
        if state in ("done", "failed", "rejected", "cancelled"):
            break

    sync = job.get("sync") or {}
    return {
        "mu": mu, "inner_moments": moments, "job_id": job_id, "state": job["state"],
        "reason": job.get("reason", ""), "held_out": held_out(job),
        "wall_s": round(time.time() - started, 1),
        # **Whether this run is comparable, recorded beside its number.** The
        # first attempt at O1 was measured on a job that had excused a group
        # from four of its ten outer steps and restarted a finished group from
        # random init, and the only place either fact appeared was the
        # orchestrator's log. A held-out loss from a run that averaged half the
        # time is not the same measurement as one from a run that averaged every
        # time, and the difference has to travel with the number.
        "outer_steps": sync.get("outer_step"),
        "excused_groups": job.get("excused_groups") or [],
        "group_restarts": job.get("group_restarts") or {},
        "restarts": job.get("restarts", 0),
        "final_steps": sorted(
            s.get("step", -1) for s in (job.get("progress") or {}).get("stages") or []
        ),
    }


def clear_shards(shard_dir: Path, job_id: str) -> int:
    """Drop a finished run's shards. Returns the megabytes freed.

    **This is the line the docstring above promised and did not have.** Three
    momenta at 135M is about 16 GB of shards - 269 MB per group per outer step,
    accumulating - and the first attempt took this disk from 11 GB free to 5 GB
    in fifteen minutes while a comment two screens up said it was being cleaned.

    After the run rather than before the next one, so a crash between two runs
    does not leave the largest thing on the disk behind.
    """
    target = shard_dir / job_id
    if not target.exists():
        return 0
    freed = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    shutil.rmtree(target, ignore_errors=True)
    return int(freed / 1e6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orchestrator", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="SmolLM2-135M")
    ap.add_argument("--config", default=str(REPO / "tests/fixtures/configs/smollm2-135m.json"))
    ap.add_argument("--mu", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    ap.add_argument("--inner-moments", nargs="+", default=["keep"],
                    choices=("keep", "reset"), help="O4's arms")
    # Sprint H's acceptance: a group two steps late has missed two closes, and
    # at the default of 2 it is dropped before it can arrive.
    ap.add_argument("--max-missed-syncs", type=int, default=0,
                    help="0 leaves the job's default")
    ap.add_argument("--sync-codec", default="", choices=("", "none", "int8"),
                    help="what an outer sync sends (D34); empty leaves the job's default, int8")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--sync-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    # **Four, not one, and it is not a performance setting.** At one microbatch
    # of 1024 tokens the gradient variance on a random init is enormous, so two
    # groups take fifty noisy steps in nearly orthogonal directions and the
    # average of them lands off both. Both spikes in the first attempt were the
    # step immediately after an outer sync - group 1 at 51, group 0 at 101 - so
    # the comparison was measuring the spike detector rather than the momentum.
    # Micro-batches run sequentially, so this costs no VRAM.
    ap.add_argument("--microbatches", type=int, default=4)
    # Linear warmup. A random init at lr 1e-3 with Adam's moments still empty is
    # what warmup is for, and no job could ask for it until today.
    ap.add_argument("--warmup-steps", type=int, default=50)
    # FineWeb-Edu by default, and that is the point of the experiment rather
    # than a convenience: Spike 10 measured momentum on a data-limited problem
    # and the hypothesis is that the result was an artefact of that regime. A
    # 500-step run against 62,133 windows per group uses 0.8% of one epoch.
    ap.add_argument("--dataset", default="")
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--patience", type=float, default=7200.0)
    ap.add_argument("--out", default=str(REPO / "docs/research/o1-results.json"))
    ap.add_argument("--force", action="store_true",
                    help="run even if something else is on the GPU")
    ap.add_argument("--shards", default="",
                    help="the orchestrator's shard directory, cleared between runs")
    ap.add_argument("--keep-shards", action="store_true")
    args = ap.parse_args()

    free, why = gpu_is_free()
    if not free and not args.force:
        print("refusing to start: something else is on the card\n", why, file=sys.stderr)
        print("\nA run sharing a card produces a loss curve that cannot be "
              "attributed to the momentum. Free it, or pass --force.", file=sys.stderr)
        return 1

    config = json.loads(Path(args.config).read_text())
    submit = {
        "model_name": args.model, "config": config,
        "dtype": "bfloat16", "seq_len": args.seq, "batch": args.batch,
        "microbatches": args.microbatches, "steps": args.steps, "mode": "pretrain",
        "warmup_steps": args.warmup_steps,
        "init": "random", "optimizer": "adamw8bit", "recompute": "block",
        "sync_every": args.sync_every, "eval_every": args.eval_every,
        "dataset": json.loads(args.dataset) if args.dataset else {
            "source": "hf:HuggingFaceFW/fineweb-edu", "config": "sample-10BT",
            "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
            "max_documents": 120000, "holdout": 0.1,
        },
        # The comparison is between momenta, so every other knob is held: same
        # corpus, same seed, same schedule. WSD in particular, because cosine
        # would decay differently against a run that took a different number of
        # wall-clock seconds.
        "lr_schedule": "wsd",
    }
    if args.max_missed_syncs:
        submit["max_missed_syncs"] = args.max_missed_syncs
    if args.sync_codec:
        submit["sync_codec"] = args.sync_codec

    print(f"O1: outer momentum on {args.model}, {args.steps} steps, "
          f"sync every {args.sync_every}")
    arms = [(mu, m) for mu in args.mu for m in args.inner_moments]
    print(f"    {len(arms)} runs at (mu, inner moments) = {arms}, one at a time\n")

    # **Merged with what is already there, not replaced.** The three momenta take
    # an hour and a half and a day rarely has one uninterrupted; resuming with
    # `--mu 0.5 0.9` after `mu = 0.0` finished would otherwise write a file
    # containing only the two new runs and silently destroy the measurement it
    # is being compared against.
    out_path = Path(args.out)
    kept: list[dict] = []
    if out_path.exists():
        try:
            prior = json.loads(out_path.read_text())
        except (OSError, ValueError):
            prior = []
        kept = [r for r in prior if arm(r) not in set(arms)]
        if kept:
            print(f"    keeping {len(kept)} earlier run(s) at "
                  f"{[arm(r) for r in kept]}\n")

    results = []
    shard_dir = Path(args.shards) if args.shards else None
    for mu, moments in arms:
        results.append(run_one(args.orchestrator, submit, mu, moments,
                               args.poll, args.patience))
        print(f"    -> {results[-1]['held_out'] or 'no held-out loss recorded'}")
        if results[-1]["excused_groups"] or results[-1]["group_restarts"]:
            print(f"    NOT COMPARABLE: excused {results[-1]['excused_groups']}, "
                  f"restarts {results[-1]['group_restarts']}")
        # Written after every run rather than at the end. Three runs is two and a
        # half hours, and the first attempt lost all of it to a defect found in
        # the last twenty minutes.
        out_path.write_text(json.dumps(
            sorted(kept + results, key=arm), indent=1
        ))
        if shard_dir and not args.keep_shards:
            freed = clear_shards(shard_dir, results[-1]["job_id"])
            print(f"    freed {freed} MB of shards"
                  f"; {shutil.disk_usage(shard_dir).free / 1e9:.1f} GB left")
        print()

    print("\n  mu     moments  state      held-out loss per group")
    for r in sorted(kept + results, key=arm):
        losses = ", ".join(f"g{g}={v:.4f}" for g, v in sorted(r["held_out"].items()))
        print(f"  {r['mu']:<5}  {arm(r)[1]:<7}  {r['state']:<9}  {losses or '-'}")

    print(f"\n  written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
