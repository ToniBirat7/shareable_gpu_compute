#!/usr/bin/env python3
"""Run the same DSCP jobs across two machines over a cable, then over Wi-Fi.

`link_check.py` proves the cable carries bytes. This proves DSCP uses it, and
what that is worth to a real job: it submits a two-stage pipeline pre-train and
a two-stage inference job with the cable plugged in, asks you to pull the cable,
waits until both workers have noticed, and submits exactly the same jobs again.
For each run it reports which path every pipeline boundary took (the trainers'
`path` events, which the orchestrator now keeps: `progress.boundaries`), the
seconds per training step, the bytes each stage moved, and tokens per second.

Run it on the machine with the orchestrator, from the repo root, once both
agents are registered:

    uv run scripts/ops/cable_compare.py --orchestrator http://127.0.0.1:8000

Both agents must be started with `DSCP_VRAM_LIMIT_GB=1.8` (or so). Two laptop
GPUs each hold these small models whole, and a job that fits one machine has
no boundary for a cable to carry; the limit is what makes the planner split it.
`docs/reference/CABLE_TEST.md` has the whole procedure.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PRETRAIN_MODEL = "HuggingFaceTB/SmolLM2-135M"
GENERATE_MODEL = "HuggingFaceTB/SmolLM2-360M"
PROMPTS = [
    "The capital of France is",
    "A pipeline splits a model across",
    "Ethernet is faster than Wi-Fi because",
    "The three laws of motion are",
]


class Api:
    def __init__(self, base: str, secret: str):
        self.base = base.rstrip("/")
        self.secret = secret

    def __call__(self, path: str, body: dict[str, Any] | None = None,
                 timeout: float = 30.0) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.secret:
            headers["Authorization"] = f"Bearer {self.secret}"
        req = urllib.request.Request(
            f"{self.base}/api/v1{path}", headers=headers,
            data=json.dumps(body).encode() if body is not None else None,
            method="POST" if body is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return dict(json.loads(r.read()))
        except urllib.error.HTTPError as exc:
            raise SystemExit(f"{path}: HTTP {exc.code}: {exc.read().decode(errors='replace')}"
                             ) from exc


def model_config(repo: str) -> dict[str, Any]:
    """The Hub's config.json for `repo`: a local copy if there is one, else the Hub."""
    home = Path(os.environ.get("DSCP_HOME", Path.home() / ".dscp"))
    for d in (home / "models" / repo, home / "models" / repo.split("/")[-1]):
        if (d / "config.json").is_file():
            return dict(json.loads((d / "config.json").read_text()))
    url = f"https://huggingface.co/{repo}/resolve/main/config.json"
    with urllib.request.urlopen(url, timeout=30) as r:
        return dict(json.loads(r.read()))


def jobs(steps: int, pretrain_model: str, generate_model: str, int8: bool = False
         ) -> list[tuple[str, dict[str, Any]]]:
    """The model names are Hub ids so that a worker without the weights fetches
    them itself (through the orchestrator's mirror); a name without an
    organisation is only found if it is already in `$DSCP_HOME/models`."""
    pre = {"model_name": pretrain_model, "config": model_config(pretrain_model),
           "dtype": "bfloat16", "microbatches": 2, "batch": 2, "seq_len": 256,
           "steps": steps, "mode": "pretrain", "init": "random", "optimizer": "adamw"}
    # Eight conversations of 2048: decoding is planned without the training
    # activations (Q3), so four of 256 fit one machine and the job was served
    # as two replicas with no boundary on the cable (`netns_pair --scenario
    # compare`, 2026-11-08). The key-value cache, one per conversation sized
    # for the window, is what makes it two stages, as in `netns_pair`'s pipeline.
    gen = {"model_name": generate_model, "config": model_config(generate_model),
           "dtype": "bfloat16", "batch": 8, "seq_len": 2048,
           "recompute": "block", "mode": "generate", "prompts": PROMPTS,
           "max_new_tokens": 48, "temperature": 0.0}
    out = [("pre-train, 2 stages", pre), ("inference, 2 stages", gen)]
    if int8:
        # D32 / O14: the same pre-train with int8 boundaries, so one run says
        # what halving the bytes did to the step time on this link.
        out.insert(1, ("pre-train, 2 stages, int8", {**pre, "boundary_codec": "int8"}))
    return out


def wait(what: str, check: Any, timeout: float, every: float = 3.0) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = check()
        if got:
            return got
        time.sleep(every)
    raise SystemExit(f"timed out after {timeout:.0f} s waiting for {what}")


def pool(api: Api) -> list[dict[str, Any]]:
    return list(api("/workers").get("workers", []))


def wired(w: dict[str, Any]) -> bool:
    return any(e.get("kind") == "wired" for e in w.get("endpoints") or [])


def run_job(api: Api, label: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    job = api("/jobs", body)
    job_id = job["job_id"]
    plan = job.get("plan") or {}
    print(f"  {label}: {job_id} {job['state']}, {plan.get('groups')} group(s) x "
          f"{plan.get('stages_per_group')} stage(s) {job.get('reason', '')}", flush=True)
    if job["state"] in ("rejected", "failed"):
        return {"label": label, "job_id": job_id, "state": job["state"],
                "reason": job.get("reason", "")}
    if plan.get("stages_per_group") != 2:
        print("    this job was not split across the two machines, so no boundary crosses "
              "anything. Start both agents with DSCP_VRAM_LIMIT_GB=1.8 and run this again.")

    def finished() -> dict[str, Any] | None:
        j = api(f"/jobs/{job_id}")
        return j if j["state"] in ("done", "failed", "cancelled", "rejected") else None

    final = wait(f"{label} to finish", finished, timeout, 5)
    prog = final.get("progress") or {}
    stages = prog.get("stages") or []
    bounds = prog.get("boundaries") or []
    steps = max((s.get("steps") or 0 for s in stages), default=0)
    wall = max((s.get("wall_s") or 0.0 for s in stages), default=0.0)
    outputs = prog.get("outputs") or []
    result = {
        "label": label, "job_id": job_id, "state": final["state"],
        "stages": len(stages), "boundaries": bounds,
        "over_cable": bool(bounds) and all(b.get("cable") for b in bounds),
        "via": [b.get("via") for b in bounds],
        "wall_s": wall, "steps": steps,
        "s_per_step": round(wall / steps, 4) if steps and body.get("mode") != "generate" else None,
        "moved_mb": round(sum(s.get("bytes_sent", 0) for s in stages) / 1e6, 1),
        "tok_s": round(statistics.mean(o["tok_s"] for o in outputs), 2) if outputs else None,
        "ttft_ms": round(statistics.mean(o["ttft_ms"] for o in outputs), 1) if outputs else None,
        "texts": [o.get("text", "") for o in outputs],
    }
    path = "the cable" if result["over_cable"] else f"not the cable ({result['via']})"
    print(f"    {final['state']} over {path}; "
          + (f"{result['s_per_step']} s/step, " if result["s_per_step"] else "")
          + (f"{result['tok_s']} tok/s, first token {result['ttft_ms']} ms, "
             if result["tok_s"] else "")
          + f"{result['moved_mb']} MB between stages", flush=True)
    return result


def phase(api: Api, name: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    print(f"\n=== {name} ===", flush=True)
    return [run_job(api, label, body, args.timeout)
            for label, body in jobs(args.steps, args.pretrain_model, args.generate_model,
                                    args.int8)]


def _speedup(ratio: float) -> str:
    if ratio >= 1:
        return f"{ratio:.2f}x faster on the cable"
    return f"the cable was {1 / ratio:.2f}x slower"


def compare(cable: list[dict[str, Any]], wifi: list[dict[str, Any]]) -> list[str]:
    lines = ["", "=== cable vs Wi-Fi, same jobs ==="]
    for c, w in zip(cable, wifi, strict=True):
        lines.append(f"{c['label']}:")
        lines.append(f"  path       cable run: {'cable' if c.get('over_cable') else 'NOT the cable'}"
                     f"; Wi-Fi run: {'cable?!' if w.get('over_cable') else 'Wi-Fi'}")
        if c.get("s_per_step") and w.get("s_per_step"):
            lines.append(f"  s/step     {c['s_per_step']} vs {w['s_per_step']}"
                         f"  ({_speedup(w['s_per_step'] / c['s_per_step'])})")
        if c.get("tok_s") and w.get("tok_s"):
            lines.append(f"  tokens/s   {c['tok_s']} vs {w['tok_s']}"
                         f"  ({_speedup(c['tok_s'] / w['tok_s'])})")
            same = c.get("texts") == w.get("texts")
            lines.append(f"  answers    {'identical' if same else 'DIFFERENT'} on both paths")
        lines.append(f"  moved      {c.get('moved_mb')} MB vs {w.get('moved_mb')} MB between stages")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--orchestrator", default=os.environ.get("DSCP_ORCHESTRATOR",
                                                              "http://127.0.0.1:8000"))
    ap.add_argument("--secret", default=os.environ.get("DSCP_ENROLMENT_SECRET", ""))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--timeout", type=float, default=1800, help="per job, seconds")
    ap.add_argument("--phase", choices=("both", "cable", "wifi"), default="both")
    ap.add_argument("--pretrain-model", default=PRETRAIN_MODEL)
    ap.add_argument("--generate-model", default=GENERATE_MODEL)
    ap.add_argument("--int8", action="store_true",
                    help="also run the pre-train with int8 boundaries (D32, O14); "
                         "pass it to both phases so the runs compare")
    ap.add_argument("--against", help="a cable run's JSON to compare a --phase wifi run with")
    ap.add_argument("--out", default=f"cable-compare-{time.strftime('%Y%m%d-%H%M%S')}.json")
    args = ap.parse_args()
    api = Api(args.orchestrator, args.secret)

    workers = pool(api)
    print(f"{len(workers)} worker(s) registered:")
    for w in workers:
        eps = ", ".join(f"{e.get('kind')} {e.get('iface', '')}".strip()
                        for e in w.get("endpoints") or [])
        print(f"  {w['node_id']}: {eps or 'no endpoints'}")
    if len(workers) < 2:
        print("Two workers are needed, one on each laptop.")
        return 2
    links = api("/workers/links")
    for island in links.get("islands") or []:
        print(f"  wired island: {island}")

    report: dict[str, Any] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                              "orchestrator": args.orchestrator, "workers": workers,
                              "links": links}
    if args.phase in ("both", "cable"):
        if sum(1 for w in workers if wired(w)) < 2:
            print("\nBoth workers must advertise a wired endpoint before the cable run. "
                  "Run `dscp-worker net` on each; see the guide's troubleshooting.")
            return 2
        report["cable"] = phase(api, "with the cable", args)
    if args.phase == "both":
        input("\nNow UNPLUG THE CABLE (either end), then press Enter ... ")
    if args.phase in ("both", "wifi"):
        wait("both workers to re-register without the cable (up to 2 minutes)",
             lambda: not any(wired(w) for w in pool(api)), 150, 5)
        report["wifi"] = phase(api, "without the cable", args)
        if args.against:
            report["cable"] = json.loads(Path(args.against).read_text()).get("cable", [])
    if "cable" in report and "wifi" in report:
        report["summary"] = compare(report["cable"], report["wifi"])
        print("\n".join(report["summary"]))
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nFull result: {Path(args.out).resolve()}")
    ok = all(j.get("state") == "done" and j.get("over_cable") for j in report.get("cable", []))
    return 0 if ok or args.phase == "wifi" else 1


if __name__ == "__main__":
    sys.exit(main())
