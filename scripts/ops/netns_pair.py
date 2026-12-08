#!/usr/bin/env python3
"""Two machines, one cable, one laptop: wire + Wi-Fi end to end, without root.

The wired path needs two machines to test and there is one. So this builds two
out of network namespaces, rootless (`unshare --user --map-root-user --net`):

    top namespace ("the LAN")      br0 10.77.0.1/24, the orchestrator
      ns A  air0 10.77.0.2  ─┐     air0 is each machine's Wi-Fi stand-in:
      ns B  air0 10.77.0.3  ─┴ br0 routed, and the address the orchestrator sees
      ns A  wire0 ══════════ wire0 ns B
                                   the cable: a veth pair with NO IPv4 at all,
                                   only the fe80:: addresses the kernel assigns,
                                   exactly what a bare cable between two laptops
                                   gets with no DHCP server

Then it runs the real thing on it - the orchestrator, two `dscp-worker agent`
processes, and their trainers on this machine's GPU - and checks, from the
outside, what the tests can only check piecewise:

`--scenario pipeline` (orchestrator on the LAN, as a department server would be):

1. each worker advertises the cable's link-local address as `wired`;
2. idle workers probe each other and the orchestrator sees one wired island;
3. a two-stage pre-training job's stages connect over the cable (the `path`
   event names a `wired:` candidate with a zone);
   its artefact and `config.json` load with transformers' `from_pretrained`;
4. the same pre-training job with `boundary_codec: int8` (D32) finishes over
   the cable having moved about half the bytes;
   a two-stage LoRA fine-tune does the same as 3;
5. a two-stage inference job answers its prompts over the cable, and its text
   is exactly what the same model generates on one process;
6. with the cable pulled, the next job falls back to the LAN on its own.

`--scenario sync` (orchestrator on machine A, as it is with two laptops):

7. B finds the orchestrator on the far end of the cable;
8. a two-group data-parallel job's outer-sync shards travel over it, and the
   job finishes having applied every outer step.

`--scenario compare` runs `scripts/ops/cable_compare.py` as a person would on two
laptops: its cable phase, the cable pulled at both ends, its Wi-Fi phase, and
checks its verdict (every job over the cable, then every job off it, the same
answers both times). `--scenario pipeline` also checks that the orchestrator's
record of each job's path (`progress.boundaries`) agrees with the trainers' logs.

`--scenario linger` (BACKLOG D104): a two-stage pre-train, B's end of the cable
pulled while both stages step, `--reps` times. A trainer that has reported its
error and is still running 8 s later is sent SIGABRT, so its threads are in its
worker's log (`PYTHONFAULTHANDLER=1`).

`--scenario reach` (Sprint O's reachability self-test, with a real firewall):

9. both machines ask to be dialled back and are; a two-stage job shows which
   of them the planner makes the listening end;
10. that machine gets a firewall dropping DSCP's ports (`nft`, in its own
    namespace) and is restarted: it says `port-closed` with the command, the
    pool shows the same sentence, and the same job now runs with it dialling;
11. the firewall lifted and the machine restarted, the problem is gone.

**What it does not show is speed.** Both veths run at memory speed. Path choice
is what is under test here. Shaping does work in these namespaces (the kernel
loads `sch_tbf` on demand, checked 2026-09-30), and `netns_switch.py` uses it to
measure the outer step on a gigabit switch; throughput on a real cable is O11's.

Usage (from the repo root; the worker must be built):

    uv run scripts/ops/netns_pair.py [--scenario pipeline|sync|compare] [--steps 12]

Needs: user namespaces (`unshare -Ur true`), `ip`, `nsenter`, the runtime at
`$DATA/dscp/runtime`, SmolLM2-135M in `$DATA/dscp/models`, and two worker homes
(`$DATA/o1-a`, `$DATA/o1-b`, as `docs/RESUME.md` describes for O1).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("DSCP_DATA", "/run/media/tonibirat/New Volume"))
SECRET = "netns-pair-bench"
LAN = "10.77.0"
ORCH = f"http://{LAN}.1:8000"  # rebound when the orchestrator runs on A
NODES = {"A": ("wire-a", DATA / "o1-a", f"{LAN}.2"), "B": ("wire-b", DATA / "o1-b", f"{LAN}.3")}
HANDOVER_S = 360  # longer than any evaluation deadline the eval scenario can get
LINGER_S = 8.0  # how long a trainer may outlive its reported error (D104)
LINGER_WATCH_S = 150.0  # how long after a cut the trainers are watched
DATASET = {
    "source": "hf:HuggingFaceFW/fineweb-edu",
    "config": "sample-10BT",
    "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    "max_documents": 120000,
    "holdout": 0.1,
}


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def ns(pid: int, *cmd: str) -> str:
    return sh("nsenter", "-t", str(pid), "-n", *cmd)


def api(
    path: str, body: dict | None = None, method: str | None = None, timeout: float = 30.0
) -> dict:
    if method is None:
        method = "POST" if body is not None else "GET"
    req = urllib.request.Request(
        f"{ORCH}/api/v1{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {SECRET}"},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait(what: str, check, timeout: float, every: float = 2.0):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        try:
            got = check()
            if got:
                return got
        except Exception as exc:  # noqa: BLE001 - reported if it never clears
            last = exc
        time.sleep(every)
    raise SystemExit(f"timed out waiting for {what}" + (f" (last error: {last})" if last else ""))


def build_network() -> dict[str, int]:
    sh("ip", "link", "set", "lo", "up")
    sh("ip", "link", "add", "br0", "type", "bridge")
    sh("ip", "addr", "add", f"{LAN}.1/24", "dev", "br0")
    sh("ip", "link", "set", "br0", "up")
    pids: dict[str, int] = {}
    for name in NODES:
        p = subprocess.Popen(["unshare", "--net", "sleep", "infinity"])
        pids[name] = p.pid
    time.sleep(0.3)
    for name, (_, _, ip) in NODES.items():
        pid = pids[name]
        sh("ip", "link", "add", f"air{name}", "type", "veth", "peer", "name", f"lan{name}")
        sh("ip", "link", "set", f"air{name}", "netns", str(pid))
        sh("ip", "link", "set", f"lan{name}", "master", "br0", "up")
        ns(pid, "ip", "link", "set", "lo", "up")
        ns(pid, "ip", "link", "set", f"air{name}", "name", "air0")
        ns(pid, "ip", "addr", "add", f"{ip}/24", "dev", "air0")
        ns(pid, "ip", "link", "set", "air0", "up")
        ns(pid, "ip", "route", "add", "default", "via", f"{LAN}.1")
    sh("ip", "link", "add", "wireA", "type", "veth", "peer", "name", "wireB")
    for name in NODES:
        sh("ip", "link", "set", f"wire{name}", "netns", str(pids[name]))
        ns(pids[name], "ip", "link", "set", f"wire{name}", "name", "wire0")
        ns(pids[name], "ip", "link", "set", "wire0", "up")
    # Duplicate address detection holds a new fe80 as `tentative` for about a
    # second, and a tentative address cannot be connected from.
    for name in NODES:
        wait(f"{name}'s cable address",
             lambda n=name: "tentative" not in ns(pids[n], "ip", "-6", "addr", "show", "wire0")
             and "fe80" in ns(pids[n], "ip", "-6", "addr", "show", "wire0"), 15, 0.5)
    return pids


def start(
    procs: list[subprocess.Popen], pids: dict[str, int], run_dir: Path, worker_bin: Path,
    host: str | None = None,
) -> None:
    """The orchestrator, then both workers, appended to `procs` as each starts
    so a failure part-way leaves nothing running that the caller cannot stop.
    `host` names the machine the orchestrator runs on; `None` puts it on the
    LAN itself."""
    global ORCH
    env = {**os.environ, "DSCP_ENROLMENT_SECRET": SECRET, "DSCP_LOAD_MODEL": "0"}
    orch_log = open(run_dir / "orchestrator.log", "w")  # noqa: SIM115 - lives with the process
    where = ["nsenter", "-t", str(pids[host]), "-n"] if host else []
    procs.append(subprocess.Popen(
        [*where, sys.executable, str(REPO / "scripts/ops/orchestrator.py"), "--host", "0.0.0.0",
         "--port", "8000", "--db", str(run_dir / "orchestrator.db")],
        env=env, stdout=orch_log, stderr=subprocess.STDOUT, cwd=REPO,
    ))
    if host:
        ORCH = f"http://{NODES[host][2]}:8000"
    wait("the orchestrator", lambda: api("/workers") is not None, 60)
    for name in NODES:
        procs.append(start_worker(pids, run_dir, worker_bin, name, host))


def start_worker(
    pids: dict[str, int], run_dir: Path, worker_bin: Path, name: str, host: str | None = None,
) -> subprocess.Popen:
    env = {**os.environ, "DSCP_ENROLMENT_SECRET": SECRET, "DSCP_LOAD_MODEL": "0"}
    node_id, home, _ = NODES[name]
    # A worker on the orchestrator's own machine reaches it on loopback;
    # the other reaches it the way it would across a room, over the air.
    base = "http://127.0.0.1:8000" if name == host else ORCH
    wenv = {
        **env,
        "DSCP_HOME": str(home), "DSCP_NODE_ID": node_id, "DSCP_ORCHESTRATOR": base,
        "DSCP_TIER": "1", "DSCP_REPO": str(REPO), "DSCP_GUARD": "0",
        # The veth is not a physical NIC, so it is named as the cable.
        "DSCP_WIRED_IFACES": "wire0",
        # Two workers share one 6 GB card, so each offers part of it - and
        # little enough that a 135M model needs both, which is what makes
        # there be a boundary for the cable to carry.
        "DSCP_VRAM_LIMIT_GB": os.environ.get("NETNS_VRAM_GB", "1.8"),
    }
    # Appended to, so a worker restarted mid-run keeps one log.
    log = open(run_dir / f"worker-{name}.log", "a")  # noqa: SIM115
    return subprocess.Popen(
        ["nsenter", "-t", str(pids[name]), "-n", str(worker_bin), "agent"],
        env=wenv, stdout=log, stderr=subprocess.STDOUT, cwd=REPO,
    )


# Everything an interface carries, as somebody with a port on the same switch
# would record it. Python, because `tcpdump` is not on every machine this runs on.
TAP = """
import socket, sys
s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(3))
s.bind((sys.argv[1], 0))
with open(sys.argv[2], "wb") as out:
    while True:
        out.write(s.recv(65535))
        out.flush()
"""


def tap(pid: int, iface: str, into: Path) -> subprocess.Popen:
    return subprocess.Popen(
        ["nsenter", "-t", str(pid), "-n", sys.executable, "-c", TAP, iface, str(into)])


def paths_in(log: Path, job_id: str) -> list[dict]:
    out = []
    for line in log.read_text(errors="replace").splitlines():
        if '"event": "path"' in line or '"event":"path"' in line:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("job_id") == job_id:
                out.append(ev)
    return out


def run_job(run_dir: Path, body: dict, label: str, timeout: float) -> dict:
    job = api("/jobs", body)
    job_id = job["job_id"]
    plan = job.get("plan") or {}
    print(f"  {label}: job {job_id} {job['state']}"
          f" stages/group={plan.get('stages_per_group')} groups={plan.get('groups')}"
          f" {job.get('reason', '')}", flush=True)
    if job["state"] in ("rejected", "failed"):
        return {"label": label, "job_id": job_id, "state": job["state"],
                "reason": job.get("reason", "")}

    def done():
        j = api(f"/jobs/{job_id}")
        return j if j["state"] in ("done", "failed", "cancelled", "rejected") else None

    final = wait(f"{label} to finish", done, timeout, 5)
    found = []
    for name in NODES:
        found.extend(paths_in(run_dir / f"worker-{name}.log", job_id))
    dialled = [p for p in found if p.get("role") == "dial"]
    bounds = (final.get("progress") or {}).get("boundaries") or []
    result = {
        "label": label, "job_id": job_id, "state": final["state"],
        "stages_per_group": plan.get("stages_per_group"),
        "groups": plan.get("groups"),
        "paths": found,
        "dialled_via": [p.get("via") for p in dialled],
        "over_cable": bool(dialled) and all(
            str(p.get("via", "")).startswith("wired") and p.get("link_local") for p in dialled
        ),
        # What the orchestrator recorded from the same events, which is what a
        # dashboard or `cable_compare.py` reads on two real machines.
        "orchestrator_says_cable": bool(bounds) and all(b.get("cable") for b in bounds),
        # Every end of every link said so, and the orchestrator heard the same.
        "sealed": bool(found) and all(p.get("sealed") for p in found)
        and all(b.get("sealed") for b in bounds),
        "moved_bytes": sum(s.get("bytes_sent", 0)
                           for s in (final.get("progress") or {}).get("stages") or []),
    }
    print(f"    -> {final['state']}; dialled via {result['dialled_via']}", flush=True)
    return result


def inside(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pids = build_network()
    host = "A" if args.scenario in ("sync", "eval") else None
    procs: list[subprocess.Popen] = []
    summary: dict = {"run_dir": str(run_dir), "scenario": args.scenario, "checks": {}}
    if args.scenario == "linger":
        # Inherited by the agents and their trainers: SIGABRT then dumps threads.
        os.environ["PYTHONFAULTHANDLER"] = "1"
    try:
        start(procs, pids, run_dir, Path(args.worker), host)
        ws = wait("both workers", lambda: (w := api("/workers"))["count"] == 2 and w, 90)
        eps = {w["node_id"]: w["endpoints"] for w in ws["workers"]}
        summary["endpoints"] = eps
        summary["checks"]["cable advertised as wired link-local"] = all(
            any(e["kind"] == "wired" and e["addr"].startswith("fe80") for e in v)
            for v in eps.values()
        )
        print(f"  endpoints: {json.dumps(eps)}", flush=True)

        links = wait("a wired island",
                     lambda: (x := api("/workers/links"))["islands"] == [["wire-a", "wire-b"]] and x,
                     180, 5)
        summary["links"] = links["links"]
        summary["checks"]["probes found one wired island"] = True
        for x in links["links"]:
            print(f"  link {x['src']} -> {x['dst']}: {x['mb_s']} MB/s via {x['kind']} {x['via_addr']}")

        if args.scenario == "reach":
            reach(run_dir, args, summary, pids, procs)
        elif args.scenario == "sync":
            summary["jobs"] = [sync_over_cable(run_dir, args, summary)]
        elif args.scenario == "compare":
            compare_over_cable(run_dir, args, summary, pids)
        elif args.scenario == "eval":
            eval_scenarios(run_dir, args, summary, pids, procs)
        elif args.scenario == "linger":
            linger(run_dir, args, summary, pids)
        else:
            pipeline_jobs(run_dir, args, summary, pids)
    finally:
        stop(procs)
        for pid in pids.values():
            os.kill(pid, signal.SIGTERM)
        report(run_dir, summary)
    return 0 if all(summary["checks"].values()) else 1


def trainers_of(home: Path) -> list[int]:
    """The trainer processes a worker home's agent runs, by their environment."""
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes()
            if b"trainer.py" not in cmd:
                continue
            env = (proc / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        if f"DSCP_HOME={home}".encode() in env:
            found.append(int(proc.name))
    return found


def errors_in(log: Path, job_id: str) -> int:
    return sum(1 for line in log.read_text(errors="replace").splitlines()
               if '"event": "error"' in line and job_id in line)


def linger(run_dir: Path, args: argparse.Namespace, summary: dict, pids: dict) -> None:
    """D104: a stage whose link is cut reports its error; does its trainer then exit?

    A two-stage pre-train over the cable, B's end of the cable pulled once both
    stages are stepping. Every trainer is watched from the cut: one that has
    reported an error and still runs `LINGER_S` later is sent SIGABRT, and with
    `PYTHONFAULTHANDLER=1` its threads are in the worker's log. Repeated, since
    on two laptops only one cut in four reproduced it.
    """
    body = {"model_name": "SmolLM2-135M", "dtype": "bfloat16", "microbatches": 2,
            "steps": 2000, "seq_len": 256, "batch": 2, "mode": "pretrain", "init": "random",
            "optimizer": "adamw", "boundary_codec": "none",
            "config": json.loads((DATA / "dscp/models/SmolLM2-135M/config.json").read_text())}
    rounds = []
    for n in range(args.reps):
        job = api("/jobs", body)
        job_id = job["job_id"]
        print(f"  round {n + 1}: job {job_id} {job['state']}", flush=True)

        def stepping(job_id: str = job_id) -> bool:
            st = (api(f"/jobs/{job_id}").get("progress") or {}).get("stages") or []
            return len(st) == 2 and all(s["step"] >= 5 for s in st)

        wait("both stages stepping", stepping, 600, 3)
        before = {name: errors_in(run_dir / f"worker-{name}.log", job_id) for name in NODES}
        ns(pids["B"], "ip", "link", "set", "wire0", "down")
        cut = time.monotonic()
        print("    cable pulled on B", flush=True)
        seen: dict[str, float] = {}
        exited: dict[str, float] = {}
        aborted: list[str] = []
        live = {name: trainers_of(NODES[name][1]) for name in NODES}
        while time.monotonic() - cut < LINGER_WATCH_S and len(exited) < len(NODES):
            now = time.monotonic() - cut
            for name in NODES:
                if name in exited:
                    continue
                if name not in seen and errors_in(run_dir / f"worker-{name}.log", job_id) > before[name]:
                    seen[name] = now
                alive = [p for p in live[name] if Path(f"/proc/{p}").exists()]
                if not alive:
                    exited[name] = now
                elif name in seen and now - seen[name] > LINGER_S and name not in aborted:
                    for p in alive:
                        os.kill(p, signal.SIGABRT)
                    aborted.append(name)
                    print(f"    {name}: alive {now - seen[name]:.0f} s after its error; SIGABRT",
                          flush=True)
            time.sleep(0.5)
        result = {"job_id": job_id, "error_at": seen, "exited_at": exited, "aborted": aborted}
        print(f"    errors at {seen}, trainers gone at {exited}", flush=True)
        rounds.append(result)
        with contextlib.suppress(Exception):
            api(f"/jobs/{job_id}", method="DELETE")
        ns(pids["B"], "ip", "link", "set", "wire0", "up")
        wait("both trainers gone", lambda: not any(trainers_of(NODES[x][1]) for x in NODES), 180, 2)
        # D119: a cancelled job keeps nothing on the coordinator. Within a
        # minute: a freeze merging when it was cancelled writes its file
        # before its commit gives it back.
        shards = run_dir / "shards" / job_id

        def held(shards: Path = shards) -> int:
            return sum(f.stat().st_size for f in shards.rglob("*") if f.is_file()) if shards.exists() else 0

        result["state"] = job["state"]
        settled = time.monotonic() + 60
        while held() and time.monotonic() < settled:
            time.sleep(2)
        result["held_after_cancel"] = held()
        print(f"    {result['held_after_cancel']} bytes of it left on the coordinator", flush=True)
        wait("B's cable back", lambda: any(
            e["kind"] == "wired" for w in api("/workers")["workers"] if w["node_id"] == "wire-b"
            for e in w["endpoints"]), 120, 5)
    summary["linger"] = rounds
    summary["checks"]["a trainer that reported its error was gone within the linger window"] = all(
        not r["aborted"] for r in rounds
    )
    # The 2026-11-18 hunt's eighth round was refused for disk the seven before held.
    summary["checks"]["every round was admitted (D119)"] = all(r["state"] != "rejected" for r in rounds)
    summary["checks"]["a cancelled round left no files on the coordinator (D119)"] = all(
        r["held_after_cancel"] == 0 for r in rounds)


def firewall(pid: int, closed: bool) -> None:
    """Drop incoming connections to DSCP's ports in one machine, or stop doing so."""
    if not closed:
        ns(pid, "nft", "delete", "table", "inet", "dscp")
        return
    ns(pid, "nft", "add", "table", "inet", "dscp")
    ns(pid, "nft", "add", "chain", "inet", "dscp", "input",
       "{ type filter hook input priority 0; policy accept; }")
    ns(pid, "nft", "add", "rule", "inet", "dscp", "input", "tcp", "dport", "47599-47620", "drop")


def reach(run_dir: Path, args: argparse.Namespace, summary: dict, pids: dict,
          procs: list[subprocess.Popen]) -> None:
    """A machine behind a firewall says so, and is made the end that dials."""
    checks = summary["checks"]
    by_id = {node_id: name for name, (node_id, _, _) in NODES.items()}

    def seen(node_id: str) -> dict:
        return next(w for w in api("/workers")["workers"] if w["node_id"] == node_id)

    def said(name: str) -> list[dict]:
        try:
            return json.loads((NODES[name][1] / "status.json").read_text()).get("problems") or []
        except (OSError, ValueError):
            return []

    def restart(name: str) -> None:
        at = 1 + list(NODES).index(name)
        procs[at].terminate()
        procs[at].wait(30)
        procs[at] = start_worker(pids, run_dir, Path(args.worker), name)

    def listeners(job: dict) -> set[str]:
        # A `path` event does not name its machine; the log it is in does.
        return {name for name in NODES
                if any(p.get("role") == "listen"
                       for p in paths_in(run_dir / f"worker-{name}.log", job["job_id"]))}

    body = {"model_name": "SmolLM2-135M", "dtype": "bfloat16", "microbatches": 2,
            "steps": args.steps, "seq_len": 256, "batch": 2, "mode": "pretrain",
            "init": "random", "optimizer": "adamw", "boundary_codec": "none",
            "config": json.loads((DATA / "dscp/models/SmolLM2-135M/config.json").read_text())}

    wait("both machines dialled back",
         lambda: all(seen(n)["dialable"] is True for n in by_id), 60)
    checks["with no firewall both machines are dialled back, and neither has a problem"] = (
        not any(p["code"] == "port-closed" for n in NODES for p in said(n))
    )
    open_job = run_job(run_dir, body, "pre-train, both machines open", 900)
    first = listeners(open_job)
    print(f"  listening end with both open: {sorted(first)}", flush=True)
    checks["the first job finished"] = open_job["state"] == "done" and len(first) == 1
    if len(first) != 1:
        summary["jobs"] = [open_job]
        return
    shut = first.pop()
    other = next(n for n in NODES if n != shut)
    node = NODES[shut][0]

    firewall(pids[shut], closed=True)
    restart(shut)
    wait(f"{shut} to say its port is closed",
         lambda: any(p["code"] == "port-closed" for p in said(shut)), 90)
    mine = next(p for p in said(shut) if p["code"] == "port-closed")
    print(f"  {shut} says: {mine['sentence']}\n    -> {mine['remedy']}", flush=True)
    wait("the pool to show it",
         lambda: any(p["code"] == "port-closed" for p in seen(node)["problems"]), 90)
    theirs = next(p for p in seen(node)["problems"] if p["code"] == "port-closed")
    checks["the machine behind the firewall says its port is closed, with a command"] = (
        "47599" in mine["sentence"] and bool(mine["remedy"])
    )
    checks["the pool shows the same sentence and knows it cannot dial that machine"] = (
        theirs["sentence"] == mine["sentence"] and seen(node)["dialable"] is False
    )
    checks["the other machine is untouched"] = (
        seen(NODES[other][0])["dialable"] is True and not said(other)
    )

    shut_job = run_job(run_dir, body, f"pre-train, {shut} behind a firewall", 900)
    checks["the same job finishes with the firewalled machine dialling"] = (
        shut_job["state"] == "done" and listeners(shut_job) == {other}
    )

    firewall(pids[shut], closed=False)
    restart(shut)
    wait(f"{shut} dialled back again", lambda: seen(node)["dialable"] is True, 90)
    wait("the problem to go from the pool", lambda: not seen(node)["problems"], 90)
    checks["the firewall lifted, the problem is gone from the machine and the pool"] = (
        not any(p["code"] == "port-closed" for p in said(shut))
    )
    summary["jobs"] = [open_job, shut_job]


def pipeline_jobs(run_dir: Path, args: argparse.Namespace, summary: dict, pids: dict) -> None:
    """Two-stage jobs over the cable, then over the LAN once it is pulled."""
    # Shapes chosen so that, at the VRAM each worker offers, both jobs need
    # two stages: a job that fits one machine has no boundary to carry.
    def model(name: str) -> dict:
        return {"model_name": name, "dtype": "bfloat16", "microbatches": 2,
                "steps": args.steps, "seq_len": 256,
                "config": json.loads((DATA / f"dscp/models/{name}/config.json").read_text())}
    # `none` said outright: int8 has been the API's default since O14 closed, and
    # the comparison below is against boundaries that are not coded.
    pretrain = {**model("SmolLM2-135M"), "batch": 2, "mode": "pretrain",
                "init": "random", "optimizer": "adamw", "boundary_codec": "none"}
    finetune = {**model("SmolLM2-360M"), "batch": 4, "mode": "lora", "recompute": "block"}
    jobs = [
        run_job(run_dir, pretrain, "pre-train over the cable", 900),
        run_job(run_dir, finetune, "LoRA fine-tune over the cable", 900),
    ]
    summary["checks"]["pre-train dialled over the cable"] = jobs[0].get("over_cable", False)
    summary["checks"]["pre-train artefact and its config.json load with from_pretrained"] = (
        jobs[0].get("state") == "done" and artefact_loads(run_dir, jobs[0]["job_id"])
    )
    # D32: the same run with int8 boundaries. Same steps, same shapes, so the
    # bytes the stages report are directly comparable.
    packed = run_job(run_dir, {**pretrain, "boundary_codec": "int8"},
                     "pre-train, int8 boundaries", 900)
    plain_b, packed_b = jobs[0].get("moved_bytes", 0), packed.get("moved_bytes", 0)
    print(f"    moved {plain_b / 1e6:.1f} MB plain, {packed_b / 1e6:.1f} MB int8", flush=True)
    summary["checks"]["int8 boundaries carried half the bytes"] = (
        packed.get("state") == "done" and packed.get("over_cable", False)
        and 0 < packed_b < 0.55 * plain_b
    )
    jobs.append(packed)
    summary["checks"]["fine-tune dialled over the cable"] = jobs[1].get("over_cable", False)

    # Inference: the same shape as the fine-tune, so it too needs two stages.
    prompts = ["The capital of France is", "A pipeline splits a model across"]
    # Eight conversations of 2048, not the fine-tune's two of 256: decoding is
    # planned without the training activations, and is charged one sequence of
    # them however many conversations it holds (Q3), so anything smaller fits
    # one worker and there is no boundary. What makes it two stages is the
    # key-value cache, one per conversation, sized for the window.
    infer = {**model("SmolLM2-360M"), "batch": 8, "recompute": "block", "mode": "generate",
             "seq_len": 2048,
             "prompts": prompts, "max_new_tokens": 24, "temperature": 0.0}
    listening = tap(pids["A"], "wire0", run_dir / "cable.cap")
    time.sleep(1)
    served = run_job(run_dir, infer, "inference over the cable", 900)
    listening.terminate()
    listening.wait(10)
    heard = (run_dir / "cable.cap").read_bytes()
    print(f"    a tap on the cable recorded {len(heard) / 1e6:.1f} MB", flush=True)
    # The greeting is not secret and is how the tap is known to have been on
    # the stages' connection. `"op"` is in every message a decoding stage sends
    # the next one, and was readable there until the links were sealed.
    summary["checks"]["a tap on the cable saw the stages connect and could read nothing they said"] = (
        served.get("sealed", False) and b'"nonce"' in heard and b'"op"' not in heard
    )
    outputs = (api(f"/jobs/{served['job_id']}").get("progress") or {}).get("outputs") or []
    served["outputs"] = outputs
    want = reference_text("SmolLM2-360M", prompts, 24)
    served["reference"] = want
    for o in outputs:
        print(f"    [{o['index']}] {o['tokens']} tokens, {o['tok_s']} tok/s, "
              f"first token {o['ttft_ms']} ms: {o['text']!r}")
    summary["checks"]["inference dialled over the cable"] = served.get("over_cable", False)
    summary["checks"]["split inference matches the model on one process"] = (
        [o["text"] for o in outputs] == want
    )
    jobs.append(served)

    # Pull the cable. The heartbeat notices the interface change and
    # registers again; the next job must find the LAN on its own.
    ns(pids["A"], "ip", "link", "set", "wire0", "down")
    print("  cable pulled on A; waiting for the pool to notice", flush=True)
    wait("A to re-advertise without the cable", lambda: not any(
        e["kind"] == "wired" for w in api("/workers")["workers"] if w["node_id"] == "wire-a"
        for e in w["endpoints"]), 120, 5)
    unplugged = run_job(run_dir, finetune, "fine-tune, cable pulled", 900)
    jobs.append(unplugged)
    summary["checks"]["fell back to the LAN when the cable was pulled"] = (
        unplugged.get("state") == "done" and not unplugged.get("over_cable")
        and bool(unplugged.get("dialled_via"))
    )
    summary["checks"]["the orchestrator recorded the path every job took"] = all(
        j.get("orchestrator_says_cable") == j.get("over_cable") for j in jobs
    )
    summary["checks"]["every link of every job was sealed, and the orchestrator says so"] = all(
        j.get("sealed") for j in jobs
    )
    summary["jobs"] = jobs


def compare_over_cable(run_dir: Path, args: argparse.Namespace, summary: dict,
                       pids: dict) -> None:
    """`cable_compare.py` as a person would run it: a cable phase, the cable
    pulled at both ends, a Wi-Fi phase against the first. Checks its verdict,
    not the speeds - both veths run at memory speed here."""
    base = [sys.executable, str(REPO / "scripts/ops/cable_compare.py"), "--orchestrator", ORCH,
            "--secret", SECRET, "--steps", str(args.steps),
            "--pretrain-model", "SmolLM2-135M", "--generate-model", "SmolLM2-360M"]
    env = {**os.environ, "DSCP_HOME": str(DATA / "dscp")}
    cable, wifi = run_dir / "compare-cable.json", run_dir / "compare-wifi.json"
    subprocess.run([*base, "--phase", "cable", "--out", str(cable)], env=env, check=False)
    for name in NODES:
        ns(pids[name], "ip", "link", "set", "wire0", "down")
    subprocess.run([*base, "--phase", "wifi", "--against", str(cable), "--out", str(wifi)],
                   env=env, check=False)
    got = json.loads(wifi.read_text())
    summary["compare"] = got.get("summary")
    summary["checks"]["cable_compare: both jobs over the cable, then both over the LAN"] = (
        all(j.get("state") == "done" and j.get("over_cable") for j in got.get("cable", []))
        and all(j.get("state") == "done" and not j.get("over_cable")
                for j in got.get("wifi", []))
        and len(got.get("cable", [])) == len(got.get("wifi", [])) == 2
    )
    summary["checks"]["cable_compare: inference answers identical on both paths"] = all(
        c.get("texts") == w.get("texts") and c.get("texts")
        for c, w in zip(got.get("cable", []), got.get("wifi", []), strict=True)
        if c.get("tok_s") is not None
    )


def reference_text(name: str, prompts: list[str], new_tokens: int) -> list[str]:
    """What the model generates greedily on one process, with transformers' own
    `generate` - the answer a split pipeline has to reproduce exactly."""
    code = f"""
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
d = {str(DATA / "dscp/models" / name)!r}
tok = AutoTokenizer.from_pretrained(d)
m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
out = []
for p in {prompts!r}:
    ids = tok(p, return_tensors="pt").input_ids.cuda()
    g = m.generate(ids, max_new_tokens={new_tokens}, do_sample=False)
    out.append(tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True))
print(json.dumps(out))
"""
    py = DATA / "dscp/runtime/py312/bin/python"
    got = subprocess.run([str(py), "-c", code], capture_output=True, text=True, check=True)
    return list(json.loads(got.stdout.strip().splitlines()[-1]))


def fetch(path: str) -> bytes:
    req = urllib.request.Request(f"{ORCH}/api/v1{path}",
                                 headers={"Authorization": f"Bearer {SECRET}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return bytes(r.read())


def artefact_loads(run_dir: Path, job_id: str) -> bool:
    """A pre-training job's two files, downloaded as the dashboard offers them,
    load with transformers' own `from_pretrained` and compute a finite loss."""
    d = run_dir / f"model-{job_id}"
    d.mkdir(exist_ok=True)
    (d / "model.safetensors").write_bytes(fetch(f"/jobs/{job_id}/adapter"))
    (d / "config.json").write_bytes(fetch(f"/jobs/{job_id}/adapter/config"))
    code = f"""
import torch
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained({str(d)!r})
ids = torch.arange(1, 33).unsqueeze(0)
loss = m(input_ids=ids, labels=ids).loss
print(float(loss))
"""
    py = DATA / "dscp/runtime/py312/bin/python"
    got = subprocess.run([str(py), "-c", code], capture_output=True, text=True)
    last = (got.stdout.strip().splitlines() or [""])[-1]
    print(f"    artefact from_pretrained: {'loss ' + last if got.returncode == 0 else got.stderr[-400:]}",
          flush=True)
    try:
        return got.returncode == 0 and float(last) < float("inf")
    except ValueError:
        return False


def report(run_dir: Path, summary: dict) -> None:
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== checks ===")
    for name, passed in summary["checks"].items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    print(f"\nsummary: {run_dir / 'summary.json'}")


def sync_over_cable(run_dir: Path, args: argparse.Namespace, summary: dict) -> dict:
    """Two groups, each holding the whole model, averaged every few steps.

    The heavy traffic here is not activations but a model per group per outer
    step, to the orchestrator and back. With the orchestrator on A, B's share
    of it should cross the cable rather than the air.
    """
    body = {
        "model_name": "SmolLM2-135M", "dtype": "bfloat16", "microbatches": 1,
        "steps": args.steps, "seq_len": 256, "batch": 2, "mode": "lora",
        "sync_every": 4,
        "config": json.loads((DATA / "dscp/models/SmolLM2-135M/config.json").read_text()),
    }
    job = run_job(run_dir, body, "two groups, outer sync over the cable", 900)
    log_b = (run_dir / "worker-B.log").read_text(errors="replace")
    applied = log_b.count("outer sync") - log_b.count("never closed")
    summary["checks"]["B found the orchestrator over the cable"] = (
        "heavy transfers  : over the cable" in log_b
    )
    # uvicorn's access log names the client address of every request: B's
    # outer-sync uploads should come from its cable address, not its LAN one.
    orch = (run_dir / "orchestrator.log").read_text(errors="replace")
    sync_lines = [ln for ln in orch.splitlines() if "/sync/" in ln and "wire-b" in ln]
    from_cable = [ln for ln in sync_lines if "fe80:" in ln]
    job["sync_requests_from_b"] = len(sync_lines)
    job["of_which_over_cable"] = len(from_cable)
    job["outer_syncs_applied_on_b"] = applied
    print(f"    B's sync requests: {len(sync_lines)}, over the cable: {len(from_cable)};"
          f" outer syncs applied on B: {applied}")
    summary["checks"]["outer-sync shards crossed the cable"] = (
        job["state"] == "done" and job.get("groups") == 2 and bool(sync_lines)
        and len(from_cable) == len(sync_lines) and applied >= 2
    )
    return job


def eval_scenarios(
    run_dir: Path, args: argparse.Namespace, summary: dict, pids: dict, procs: list[subprocess.Popen]
) -> None:
    """Post-training evaluation runner tests under real paired nodes.

    Case 1: A LoRA job finishes and GET /jobs/{id}/eval has counts, with no hand step.
    Case 2: The named evaluator is killed, and the next candidate finishes it.
    Case 3: All candidates fail, and the job shows eval_unavailable.
    """
    body = {
        "model_name": "SmolLM2-135M",
        "dtype": "bfloat16",
        "microbatches": 1,
        "steps": args.steps,
        "seq_len": 1024,
        "batch": 2,
        "mode": "lora",
        "sync_every": 4,
        "loss_chunk": 128,
        "dataset": DATASET,
        "config": json.loads((DATA / "dscp/models/SmolLM2-135M/config.json").read_text()),
    }

    def wait_eval_launched(worker_name: str, min_count: int, timeout: float = 60.0) -> None:
        log_path = run_dir / f"worker-{worker_name}.log"

        def check() -> bool:
            return log_path.exists() and log_path.read_text(errors="replace").count("launching eval on") >= min_count

        wait(f"eval launched on worker {worker_name} (count >= {min_count})", check, timeout, 0.5)

    # ── Case 1: Automatic evaluation on finished LoRA job ──
    job1 = run_job(run_dir, body, "Case 1: LoRA auto-eval", 900)
    job_id1 = job1["job_id"]

    def eval1_done() -> dict | None:
        e = api(f"/jobs/{job_id1}/eval")
        return e if (e.get("benchmarks") or e.get("micro_eval") or e.get("eval_loss") is not None) else None

    eval1 = wait("evaluation completion for job 1", eval1_done, 300, 5)
    bms1 = eval1.get("benchmarks") or {}
    micro1 = bms1.get("micro_eval") or eval1.get("micro_eval") or {}
    loss1 = eval1.get("eval_loss")
    ppl1 = eval1.get("perplexity")
    print(f"    Case 1 eval recorded: loss={loss1}, perplexity={ppl1}, micro_eval={micro1}")
    summary["checks"]["Case 1: LoRA job auto-evaluates with counts and no hand step"] = (
        job1["state"] == "done"
        and bool(micro1.get("by_benchmark"))
        and loss1 is not None
        and math.isfinite(loss1)
        and ppl1 is not None
        and math.isfinite(ppl1)
    )

    # ── Case 2: Evaluator killed, fallback evaluator completes ──
    job2_raw = api("/jobs", body)
    job_id2 = job2_raw["job_id"]
    print(f"  Case 2: evaluator killed mid-eval: job {job_id2}", flush=True)

    def j2_evaluator() -> dict | None:
        x = api(f"/jobs/{job_id2}")
        return x if (x.get("state") == "done" and x.get("evaluator")) else None

    j2 = wait("evaluator assigned for job 2", j2_evaluator, 900, 0.5)
    ev1 = j2["evaluator"]
    print(f"    Case 2 designated evaluator: {ev1}")
    ev1_name = "A" if ev1 == "wire-a" else "B"
    ev1_idx = 1 if ev1_name == "A" else 2

    # Wait for evaluator to really be mid-eval
    count_ev1 = (run_dir / f"worker-{ev1_name}.log").read_text(errors="replace").count("launching eval on")
    wait_eval_launched(ev1_name, min_count=count_ev1 + 1, timeout=60)

    # SIGKILL first evaluator's worker and trainer (no goodbye, no DELETE /workers)
    for child in _children(procs[ev1_idx].pid):
        with_signal(child, signal.SIGKILL)
    with_signal(procs[ev1_idx].pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
        procs[ev1_idx].wait(5)

    fallback = "wire-b" if ev1 == "wire-a" else "wire-a"

    def j2_fallback() -> dict | None:
        x = api(f"/jobs/{job_id2}")
        return x if x.get("evaluator") == fallback else None

    # Handover comes from the failure detector reaching DRAINING or, when it is slow to
    # (a node it saw quiet before has a wider interval history: case 3's first evaluator
    # was killed in case 2, and was only suspect after 124 s), from the evaluation deadline. That is
    # about 225 s for this model, so the wait has to outlast it.
    wait(f"handover to fallback evaluator {fallback}", j2_fallback, HANDOVER_S, 2)

    def eval2_done() -> dict | None:
        e = api(f"/jobs/{job_id2}/eval")
        return e if (e.get("benchmarks") or e.get("micro_eval") or e.get("eval_loss") is not None) else None

    eval2 = wait("fallback evaluator completes evaluation", eval2_done, 300, 5)
    print(f"    Case 2 fallback eval recorded: {eval2.get('benchmarks')}")
    summary["checks"]["Case 2: killed evaluator hands over to next candidate"] = (
        bool(eval2.get("benchmarks") or eval2.get("micro_eval"))
    )

    # Restart worker that was stopped so we have both nodes for Case 3
    procs[ev1_idx] = start_worker(pids, run_dir, Path(args.worker), ev1_name)

    def both_registered() -> bool:
        w = api("/workers")
        if not w or w.get("dispatchable", 0) < 2:
            return False
        workers = w.get("workers", [])
        return len(workers) >= 2 and all(x.get("health") == "healthy" for x in workers)

    wait("both workers registered again", both_registered, 60, 2)

    # ── Case 3: Both evaluators fail -> eval_unavailable ──
    # Prepare broken models dir omitting tokenizer and vocab files
    broken_models_dir = run_dir / "broken_models"
    broken_smollm_dir = broken_models_dir / "SmolLM2-135M"
    broken_smollm_dir.mkdir(parents=True, exist_ok=True)
    models_src = DATA / "dscp/models/SmolLM2-135M"
    for p in models_src.iterdir():
        if "tokenizer" in p.name or "vocab" in p.name:
            continue
        (broken_smollm_dir / p.name).symlink_to(p)

    job3 = run_job(run_dir, body, "Case 3: both evaluators fail", 900)
    job_id3 = job3["job_id"]

    def j3_evaluator() -> dict | None:
        x = api(f"/jobs/{job_id3}")
        return x if x.get("evaluator") else None

    j3 = wait("evaluator assigned for job 3", j3_evaluator, 60, 0.5)
    ev_a = j3["evaluator"]
    ev_a_name = "A" if ev_a == "wire-a" else "B"
    ev_b_name = "B" if ev_a == "wire-a" else "A"
    ev_a_idx = 1 if ev_a_name == "A" else 2
    ev_b = "wire-b" if ev_a == "wire-a" else "wire-a"

    node_b_models_link = NODES[ev_b_name][1] / "models"
    orig_models_target = node_b_models_link.readlink()

    try:
        # Break tokenizer on fallback evaluator B so its trainer fails for real
        node_b_models_link.unlink()
        node_b_models_link.symlink_to(broken_models_dir)

        # Wait for first evaluator A to really be mid-eval
        count_ev_a = (run_dir / f"worker-{ev_a_name}.log").read_text(errors="replace").count("launching eval on")
        wait_eval_launched(ev_a_name, min_count=count_ev_a + 1, timeout=60)

        # SIGKILL first evaluator's worker and trainer (no goodbye, no DELETE /workers)
        for child in _children(procs[ev_a_idx].pid):
            with_signal(child, signal.SIGKILL)
        with_signal(procs[ev_a_idx].pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            procs[ev_a_idx].wait(5)

        def j3_fallback() -> dict | None:
            x = api(f"/jobs/{job_id3}")
            return x if x.get("evaluator") == ev_b else None

        wait(f"job 3 advances to fallback evaluator {ev_b}", j3_fallback, HANDOVER_S, 2)

        # Fallback evaluator runs trainer.py --eval, fails to load tokenizer, and posts eval/failed
        def j3_unavailable() -> dict | None:
            x = api(f"/jobs/{job_id3}")
            return x if x.get("eval_unavailable") == "no machine could finish the evaluation" else None

        final3 = wait("job 3 marks eval_unavailable", j3_unavailable, 60, 2)
        print(f"    Case 3 eval_unavailable: {final3.get('eval_unavailable')}")
        summary["checks"]["Case 3: both evaluators failing sets eval_unavailable"] = (
            final3.get("eval_unavailable") == "no machine could finish the evaluation"
        )
    finally:
        if orig_models_target is not None and node_b_models_link is not None and (
            node_b_models_link.is_symlink() or node_b_models_link.exists()
        ):
            node_b_models_link.unlink(missing_ok=True)
            node_b_models_link.symlink_to(orig_models_target)

    summary["jobs"] = [job1, {"job_id": job_id2, "state": "done"}, {"job_id": job_id3, "state": "done"}]


def stop(procs: list[subprocess.Popen]) -> None:
    """Trainers first, then supervisors, then the orchestrator. Never SIGKILL a
    trainer: a trainer killed mid-CUDA can wedge the card until reboot."""
    if not procs:
        return
    workers = procs[1:]
    for w in workers:
        for child in _children(w.pid):
            with_signal(child, signal.SIGTERM)
    time.sleep(3)
    for w in workers:
        w.terminate()
    for w in workers:
        try:
            w.wait(30)
        except subprocess.TimeoutExpired:
            w.kill()
    procs[0].terminate()
    procs[0].wait(15)


def _children(pid: int) -> list[int]:
    try:
        out = sh("pgrep", "-P", str(pid))
    except subprocess.CalledProcessError:
        return []
    kids = [int(x) for x in out.split()]
    return kids + [g for k in kids for g in _children(k)]


def with_signal(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, sig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--reps", type=int, default=4, help="cuts, for --scenario linger")
    ap.add_argument("--scenario", choices=("pipeline", "sync", "compare", "reach", "eval", "linger"), default="pipeline")
    ap.add_argument("--worker", default=str(DATA / "dscp/target/debug/dscp-worker"))
    ap.add_argument("--run-dir", default=str(DATA / "dscp/tmp" / f"netns-{int(time.time())}"))
    args = ap.parse_args()
    if os.environ.get("DSCP_NETNS_INSIDE") == "1":
        return inside(args)
    os.environ["DSCP_NETNS_INSIDE"] = "1"
    cmd = ["unshare", "--user", "--map-root-user", "--net", sys.executable, __file__,
           "--steps", str(args.steps), "--worker", args.worker, "--run-dir", args.run_dir,
           "--scenario", args.scenario, "--reps", str(args.reps)]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
