#!/usr/bin/env python3
"""The pilot's dry run, rehearsed in a few compressed days on one laptop.

    uv run scripts/ops/netns_pilot.py [--days 2] [--rate 110mbit]

`docs/design/PILOT.md` runs one job from Monday to Friday on node-c (the Tier 1
anchor) and node-a (a laptop used normally), and judges it from the
orchestrator's own record. This runs the same kind of week in software first,
so the dry run is not what finds the next "a machine that left at a boundary
was never let go" (`docs/reference/INCIDENTS.md`, 2026-09-30).

**The machines.** Three rootless namespaces on a bridge whose every port is
shaped to Wi-Fi-like rates (`netns_switch.build`): `c`, Tier 1, which also runs
the orchestrator, and two Tier 2 laptops, `a` and `b`. One real worker each,
sharing node-a's GPU.

**The job.** A LoRA fine-tune of SmolLM2-135M on the cached FineWeb corpus,
held-out evaluation every few steps, long enough never to finish, with the
API's defaults otherwise (int8 boundaries and syncs, rates on). PILOT's job is
the 1.7B; this one is small so that three fit on one card, and what is under
test is the control plane, not the model.

**Each day**, in order: `b` goes home (its worker stops and says goodbye) and
comes back; `a` closes its lid (its link goes down, no goodbye) and opens it
again; `a`'s owner pauses sharing for a moment; `b` steps aside for longer than
the dispatcher's grace, as a laptop on battery does; the anchor steps aside the
same way, as a lab machine whose card somebody else took, while the laptops
stay; then the night, when everyone goes home, and the morning, when they
return. A machine that steps aside (D18) stays registered and heartbeating,
which is neither a goodbye nor a silence, and it is what node-c and node-a
each did on the day before the dry run.

**The checks** are PILOT.md's table, read from the orchestrator's API and its
audit log: never failed, no restart, one hibernate-and-wake per night, a group
excused and one admitted, the held-out curve never back at its start, shards
and the orchestrator's memory bounded. Then the job is cancelled, the one
planned intervention, and every device must have been paid.

**`--takeover`** runs a different afternoon (U5, D37): the pool made from the
binary as a person makes it, `c` coordinating and every machine joined by an
invitation, then `c`'s coordinator killed in the middle of an interval and its
link gone with it. `a` and `b` must elect one of themselves, the job must go on
training under the stand-in from where the copy left it, and when `c` comes
back its agent must follow the stand-in and its coordinator stand aside.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import netns_switch as sw  # noqa: E402

REPO = sw.REPO
DATA = sw.DATA
TIERS = {"c": 1, "a": 2, "b": 2}
DATASET = {"source": "hf:HuggingFaceFW/fineweb-edu", "config": "sample-10BT",
           "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
           "max_documents": 120000, "holdout": 0.1}


class Pool:
    """The three machines, their workers, and the orchestrator on `c`."""

    def __init__(self, args: argparse.Namespace, run: Path, pids: dict[str, int]):
        self.args, self.run, self.pids = args, run, pids
        self.workers: dict[str, subprocess.Popen] = {}
        self.began = time.time()

    def say(self, text: str) -> None:
        print(f"[{time.time() - self.began:6.0f}s] {text}", flush=True)

    def home(self, name: str) -> Path:
        h = self.run / f"home-{name}"
        if not h.exists():
            for d in ("adapters", "data", "logs", "tmp"):
                (h / d).mkdir(parents=True)
            for d in ("bin", "models", "runtime"):
                (h / d).symlink_to(DATA / "dscp" / d)
            # The cached corpus, shared: content-addressed, so a key that
            # matches is the same bytes (`daemon/data/prepare.py`).
            (h / "datasets").symlink_to(Path(self.args.corpus_home) / "datasets")
        return h

    def start(self, name: str) -> None:
        env = {**os.environ, "DSCP_LOAD_MODEL": "0", "DSCP_HOME": str(self.home(name)),
               "DSCP_NODE_ID": f"pilot-{name}", "DSCP_TIER": str(TIERS[name]),
               "DSCP_ORCHESTRATOR": f"http://{sw.NET}.1:{sw.PORT}", "DSCP_REPO": str(REPO),
               "DSCP_GUARD": "0", "DSCP_VRAM_LIMIT_GB": self.args.vram}
        log = open(self.run / f"worker-{name}.log", "a")  # noqa: SIM115 - lives with the process
        self.workers[name] = subprocess.Popen(
            ["nsenter", "-t", str(self.pids[name]), "-n", self.args.worker, "agent"],
            env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)

    def leave(self, name: str) -> None:
        """Go home: the worker stops its trainer and says goodbye (Sprint B)."""
        proc = self.workers.pop(name, None)
        if proc is not None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=120)

    def lid(self, name: str, up: bool) -> None:
        """Close or open a laptop's lid: the link goes, nothing says goodbye."""
        sw.ns(self.pids[name], "ip", "link", "set", f"n{name}", "up" if up else "down")

    def pause(self, name: str, on: bool) -> None:
        """Step aside, or come back: the owner's pause file, which the guard
        reads even with the sensor guards off, and which the orchestrator sees
        exactly as it sees a battery or a busy card (D18)."""
        f = self.home(name) / "paused"
        if on:
            f.touch()
        else:
            f.unlink(missing_ok=True)

    def job(self, jid: str) -> dict:
        return sw.call(f"/jobs/{jid}")

    def wait(self, what: str, check, timeout: float, every: float = 5.0):
        self.say(f"waiting for {what}")
        got = sw.until(what, check, timeout, every)
        self.say(f"  {what}: yes")
        return got


def audit(run: Path) -> list[str]:
    return [line for line in (run / "orchestrator.log").read_text(errors="replace").splitlines()
            if "dscp.audit" in line]


def rss_mb(pid: int) -> float:
    """What the process holds, resident or swapped out.

    VmRSS alone falls when the kernel swaps an idle process out and rises when
    it comes back: on 2026-11-07, with 15 GB of node-a in swap, the
    orchestrator read 48 MB at night 1 and 72 MB after, and the week failed
    "memory flat" with no growth at all (master's run sat at 90 to 98 MB).
    """
    held = 0
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmSwap:")):
            held += int(line.split()[1])
    return held / 1024


def tree_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6 if path.exists() else 0.0


def rehearse(args: argparse.Namespace) -> int:
    names = ["c", "a", "b"]
    pids = sw.build(names, args.rate)
    sw.sh("ip", "addr", "add", f"{sw.NET}.254/24", "dev", "sw")
    run = DATA / "dscp" / "tmp" / f"pilot-{int(time.time())}"
    run.mkdir(parents=True)
    pool = Pool(args, run, pids)
    # `build` numbers ports from .10 in order, and the orchestrator listens on
    # every address of `c`'s namespace: give it .1 as well, where sw.call looks.
    sw.ns(pids["c"], "ip", "addr", "add", f"{sw.NET}.1/24", "dev", "nc")
    olog = open(run / "orchestrator.log", "w")  # noqa: SIM115
    orch = subprocess.Popen(
        ["nsenter", "-t", str(pids["c"]), "-n", sys.executable,
         str(REPO / "scripts/ops/orchestrator.py"), "--host", "0.0.0.0", "--port", str(sw.PORT),
         "--db", str(run / "orchestrator.db")],
        stdout=olog, stderr=subprocess.STDOUT, cwd=REPO, env={**os.environ, "DSCP_LOAD_MODEL": "0"})
    checks: dict[str, bool] = {}
    samples: list[dict] = []
    try:
        sw.until("the orchestrator", lambda: sw.call("/workers") is not None, 60)
        for n in names:
            pool.start(n)
        pool.wait("three workers", lambda: {f"pilot-{n}" for n in names} <= {
            w["node_id"] for w in sw.call("/workers").get("workers", [])}, 180)

        model = "SmolLM2-135M"
        job = sw.call("/jobs", {
            # 1024 because the cached corpus is keyed by its window (1025),
            # and these namespaces have no internet to build another.
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128,
            "steps": 100000, "sync_every": args.sync_every, "eval_every": 5, "eval_batches": 2,
            "dataset": DATASET,
            "config": json.loads((DATA / f"dscp/models/{model}/config.json").read_text()),
        })
        jid = job["job_id"]
        pool.say(f"job {jid} {job['state']} groups={(job.get('plan') or {}).get('groups')}")

        def state() -> str:
            """The job's state; a job that ended ends the rehearsal at once."""
            j = pool.job(jid)
            if j["state"] in ("failed", "rejected", "cancelled"):
                raise SystemExit(f"the job was {j['state']}: {j.get('reason')}")
            return j["state"]

        def outer() -> int:
            state()
            return int((pool.job(jid).get("sync") or {}).get("outer_step") or 0)

        def sample(label: str) -> None:
            j = pool.job(jid)
            samples.append({"at": round(time.time() - pool.began), "label": label,
                            "state": j["state"], "restarts": j.get("restarts"),
                            "outer_step": (j.get("sync") or {}).get("outer_step"),
                            "groups": sorted({s.get("group") for s in (j.get("progress") or {})
                                              .get("stages", [])}),
                            "shards_mb": round(tree_mb(run / "shards" / jid)),
                            "orchestrator_rss_mb": round(rss_mb(orch.pid))})
            pool.say(f"  sample {samples[-1]}")

        pool.wait("the first outer step", lambda: outer() >= 1, args.timeout)
        sample("started")
        for day in range(1, args.days + 1):
            pool.say(f"--- day {day} ---")
            # A laptop goes home, and the others carry on without it.
            k = outer()
            pool.leave("b")
            pool.wait("two outer steps without b", lambda k=k: outer() >= k + 2, args.timeout)
            sample(f"day {day}: b gone")
            # And comes back, to be admitted at a boundary (Sprint C).
            pool.start("b")
            k = outer()
            pool.wait("two outer steps with b back", lambda k=k: outer() >= k + 2, args.timeout)
            sample(f"day {day}: b back")
            # A lid closes: no goodbye, the link is simply gone.
            pool.lid("a", up=False)
            k = outer()
            pool.wait("two outer steps without a", lambda k=k: outer() >= k + 2, args.timeout)
            pool.lid("a", up=True)
            k = outer()
            pool.wait("two more outer steps with a's lid open",
                      lambda k=k: outer() >= k + 2, args.timeout)
            sample(f"day {day}: a's lid opened")
            # A moment's pause, shorter than the dispatcher's grace: the
            # trainer stops, nobody is condemned, and the machine is back.
            pool.pause("a", True)
            time.sleep(args.blip)
            pool.pause("a", False)
            k = outer()
            pool.wait("two outer steps after a's short pause",
                      lambda k=k: outer() >= k + 2, args.timeout)
            sample(f"day {day}: a paused for {args.blip:.0f} s")
            # Stepping aside for longer than the grace: a laptop on battery
            # first, then the anchor while both laptops stay.
            for n in ("b", "c"):
                pool.pause(n, True)
                k, t0 = outer(), time.time()
                pool.wait(f"two outer steps while {n} stands aside",
                          lambda k=k, t0=t0: outer() >= k + 2 and time.time() - t0 >= args.aside,
                          args.timeout)
                sample(f"day {day}: {n} aside")
                pool.pause(n, False)
                k = outer()
                pool.wait(f"two outer steps with {n} back",
                          lambda k=k: outer() >= k + 2, args.timeout)
                sample(f"day {day}: {n} back from aside")
            # The night: everyone goes home, the anchor last.
            for n in ("a", "b", "c"):
                pool.leave(n)
            pool.wait("the job to hibernate",
                      lambda: state() == "hibernating", args.timeout)
            sample(f"night {day}")
            time.sleep(args.night)
            # The morning.
            for n in ("c", "a", "b"):
                pool.start(n)
            k = outer()
            pool.wait("the job to wake and train",
                      lambda k=k: state() == "running" and outer() >= k + 1, args.timeout)
            sample(f"morning {day + 1}")

        # Friday afternoon: the checks, then the one planned intervention.
        final = pool.job(jid)
        lines = audit(run)
        evals = {g: [p.get("loss") for p in (v.get("points") or [])] for g, v in
                 ((final.get("progress") or {}).get("eval_losses") or {}).items()}
        curve = [x for pts in evals.values() for x in pts if x is not None]
        nights = sum(1 for line in lines if "now=hibernating" in line)
        wakes = sum(1 for line in lines if re.search(r"was=hibernating now=(planned|running)", line))
        checks["never failed, rejected or cancelled"] = not any(
            re.search(r"now=(failed|rejected|cancelled)", line) for line in lines)
        checks["still training at the end"] = final["state"] in ("running", "planned")
        checks["no restart"] = final.get("restarts") == 0
        checks["a hibernate and a wake every night"] = nights == args.days and wakes == args.days
        checks["a group excused"] = any("group excused" in line for line in lines)
        checks["a group admitted at a boundary"] = any("group admitted" in line for line in lines)
        everything = (run / "orchestrator.log").read_text(errors="replace")
        checks["every machine that stood aside was seen to, and seen back"] = (
            everything.count("worker yielded") >= 3 * args.days
            and everything.count("worker released") >= 3 * args.days)
        resumed, missed = moments_missed(everything)
        checks["every stage that resumed had its moments back"] = not missed
        checks["no request answered with a server error"] = not SERVER_ERROR.search(everything)
        checks["it trained: held-out below its first value"] = (
            len(curve) >= 2 and min(curve[len(curve) // 2:]) < curve[0])
        sizes = [s["shards_mb"] for s in samples[1:]]
        checks["shards bounded (last within 1.5x of the day-1 peak)"] = (
            bool(sizes) and sizes[-1] <= 1.5 * max(sizes[: max(1, len(sizes) // 2)]))
        # PILOT.md: flat from the second day. The first samples are a process
        # warming up (imports, the first plan, the first averaging).
        rss = [s["orchestrator_rss_mb"] for s in samples]
        night1 = next((s["orchestrator_rss_mb"] for s in samples if s["label"] == "night 1"), None)
        checks["orchestrator memory flat from day 2 (within 1.25x of night 1)"] = (
            night1 is not None and rss[-1] <= 1.25 * night1)

        urllib_delete(f"/jobs/{jid}")
        pool.wait("the cancel to settle", lambda: pool.job(jid)["state"] == "cancelled", 120)
        settled = [line for line in audit(run) if "credit settled" in line and jid in line]
        paid = {m.group(1) for line in settled for m in [re.search(r"node_id=(\S+)", line)] if m}
        checks["every device that took part was paid"] = {f"pilot-{n}" for n in names} <= paid

        result = {"job_id": jid, "checks": checks, "samples": samples, "nights": nights,
                  "wakes": wakes, "eval_points": len(curve),
                  "moment_resumes": resumed, "moments_missed": missed,
                  "eval_first_last": [curve[0], curve[-1]] if curve else None}
        (run / "result.json").write_text(json.dumps(result, indent=1))
        print("\nchecks:")
        for name, ok in checks.items():
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        print(f"run directory: {run}")
        return 0 if all(checks.values()) else 1
    finally:
        for n in list(pool.workers):
            pool.leave(n)
        orch.terminate()
        try:
            orch.wait(timeout=30)
        except subprocess.TimeoutExpired:
            orch.kill()
        for pid in pids.values():
            os.kill(pid, signal.SIGTERM)


COORD_PORT = 47615
# How old a machine's copy of the pool's state may be: a heartbeat, and the
# coordinator's spacing between copies (`REPLICA_MIN_S`), with room for both.
COPY_LAG_S = 45.0
# A coordinator's interpreter, built once outside the namespaces (they have no
# network) by the binary's own first start, and linked into every home.
COORD_VENV = DATA / "dscp" / "tmp" / "pilot-coordinator"
CAN_SERVE = "import fastapi, uvicorn, pydantic_settings, numpy, cryptography, psutil"
# Nothing a person would not have on a machine that joined by a link.
UNSET = ("DSCP_ORCHESTRATOR", "DSCP_NODE_ID", "DSCP_TIER", "DSCP_ENROLMENT_SECRET",
         "DSCP_OPERATOR_TOKEN", "DSCP_WEB_DIR", "DSCP_TRAINER")


def coordinator_venv(worker: str) -> Path:
    """The coordinator's interpreter, built here with the network if needed."""
    py = COORD_VENV / "coordinator" / "venv" / "bin" / "python3"
    if py.exists() and subprocess.call([str(py), "-c", CAN_SERVE], stderr=subprocess.DEVNULL) == 0:
        return py.parent.parent
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    COORD_VENV.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in UNSET}
    proc = subprocess.Popen([worker, "coordinator", "--host", "127.0.0.1", "--port", str(port)],
                            env={**env, "DSCP_HOME": str(COORD_VENV), "DSCP_LOAD_MODEL": "0"},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        sw.until("the coordinator's interpreter",
                 lambda: py.exists() and subprocess.call(
                     ["curl", "-sf", "-o", "/dev/null", f"http://127.0.0.1:{port}/health"]) == 0, 600, 5)
    finally:
        proc.terminate()
        proc.wait(timeout=60)
    return py.parent.parent


class Pooled(Pool):
    """The same three machines in a pool made from the binary (D36), whose
    coordinator any of them may become (D37)."""

    def __init__(self, args: argparse.Namespace, run: Path, pids: dict[str, int]):
        super().__init__(args, run, pids)
        # As `sw.build` numbers them: the first name is .9 when no hub is first.
        self.addr = {n: f"{sw.NET}.{10 + i - 1}" for i, n in enumerate(["c", "a", "b"])}
        self.coordinator: subprocess.Popen | None = None

    def home(self, name: str) -> Path:
        h = self.run / f"home-{name}"
        if not h.exists():
            super().home(name)
            (h / "coordinator").mkdir()
            (h / "coordinator" / "venv").symlink_to(COORD_VENV / "coordinator" / "venv")
        return h

    def env(self, name: str) -> dict[str, str]:
        base = {k: v for k, v in os.environ.items() if k not in UNSET}
        return {**base, "DSCP_HOME": str(self.home(name)), "DSCP_REPO": str(REPO), "DSCP_GUARD": "0",
                "DSCP_VRAM_LIMIT_GB": self.args.vram, "DSCP_LOAD_MODEL": "0"}

    def binary(self, name: str, *argv: str, timeout: float = 120) -> str:
        out = subprocess.run(["nsenter", "-t", str(self.pids[name]), "-n", self.args.worker, *argv],
                             env=self.env(name), capture_output=True, text=True, timeout=timeout, cwd=REPO)
        if out.returncode != 0:
            raise SystemExit(f"{name}: dscp {' '.join(argv)} failed: {out.stdout}{out.stderr}")
        return out.stdout

    def serve(self) -> None:
        """`c` coordinates the pool it made, on the pool's own port."""
        log = open(self.run / "coordinator-c.log", "a")  # noqa: SIM115 - lives with the process
        self.coordinator = subprocess.Popen(
            ["nsenter", "-t", str(self.pids["c"]), "-n", self.args.worker, "coordinator",
             "--host", "0.0.0.0"], env=self.env("c"), stdout=log, stderr=subprocess.STDOUT, cwd=REPO)

    def start(self, name: str) -> None:
        log = open(self.run / f"worker-{name}.log", "a")  # noqa: SIM115 - lives with the process
        self.workers[name] = subprocess.Popen(
            ["nsenter", "-t", str(self.pids[name]), "-n", self.args.worker, "agent"],
            env=self.env(name), stdout=log, stderr=subprocess.STDOUT, cwd=REPO)

    def terms(self) -> dict[str, int]:
        """The term each machine coordinates at, for those that answer."""
        out = {}
        for n, a in self.addr.items():
            try:
                with urllib.request.urlopen(f"http://{a}:{COORD_PORT}/api/v1/pool", timeout=3) as r:
                    out[n] = int(json.load(r).get("term") or 1)
            except (OSError, ValueError):
                pass
        return out

    def serving(self) -> str | None:
        terms = self.terms()
        return max(terms, key=lambda n: terms[n]) if terms else None

    def call(self, path: str, body: dict | None = None, method: str | None = None) -> dict:
        """The pool's API wherever it is served, as that machine's operator.

        A stand-in makes its own secrets: the maker's operator token is not
        good there, and nothing carries it across."""
        n = self.serving()
        if n is None:
            raise OSError("nobody coordinates the pool")
        token = json.loads((self.home(n) / "coordinator" / "secrets.json").read_text())["operator_token"]
        req = urllib.request.Request(
            f"http://{self.addr[n]}:{COORD_PORT}/api/v1{path}",
            method=method or ("POST" if body is not None else "GET"),
            data=json.dumps(body).encode() if body is not None else None,
            headers={"content-type": "application/json", "authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)

    def job(self, jid: str) -> dict:
        return self.call(f"/jobs/{jid}")

    def word(self, name: str) -> bool:
        """Whether the pool has said this machine may stand in for it."""
        try:
            held = json.loads((self.home(name) / "data/replica/roster.json").read_text())
        except (OSError, ValueError):
            return False
        mine = [e for e in held.get("roster", []) if e.get("node_id") == f"pilot-{name}"]
        return bool(mine) and "may_coordinate" in mine[0] and (self.home(name) / "data/replica/replica.json").exists()


RESUMED = re.compile(r'GET /api/v1/jobs/\S+/resume\?node_id=([^&\s]+)&kind=optimizer&step=(\d+) HTTP/1\.1" (\d+)')
STORED = re.compile(r"shard stored .*node_id=(\S+) kind=optimizer .*step=(\d+)")
SERVER_ERROR = re.compile(r'HTTP/1\.1" 5\d\d ')


def moments_missed(log: str) -> tuple[int, list[str]]:
    """Optimizer resumes by a machine that had uploaded moments from before
    the step it resumes at: how many, and those answered without them.

    Every one of them restarted Adam at zero before D31, and the verdict said
    nothing; only reading the log showed it (2026-11-08)."""
    held: dict[str, list[int]] = {}
    asked, missed = 0, []
    for line in log.splitlines():
        if m := STORED.search(line):
            held.setdefault(m.group(1), []).append(int(m.group(2)))
        elif (m := RESUMED.search(line)) and any(s < int(m.group(2)) for s in held.get(m.group(1), [])):
            asked += 1
            if m.group(3) != "200":
                missed.append(f"{m.group(1)} at {m.group(2)}")
    return asked, missed


def logs(run: Path) -> str:
    return "".join(f.read_text(errors="replace") for f in sorted(run.glob("*.log")))


def takeover(args: argparse.Namespace) -> int:
    names = ["c", "a", "b"]
    pids = sw.build(names, args.rate)
    sw.sh("ip", "addr", "add", f"{sw.NET}.254/24", "dev", "sw")
    run = DATA / "dscp" / "tmp" / f"takeover-{int(time.time())}"
    run.mkdir(parents=True)
    pool = Pooled(args, run, pids)
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {}
    try:
        pool.serve()
        pool.wait("the coordinator", lambda: pool.serving() == "c", 180)
        for n in names:
            inv = pool.binary("c", "coordinator", "invite", *(["--anchor"] if TIERS[n] == 1 else []))
            link = re.search(r"dscp join (http\S+)", inv)
            if link is None:
                raise SystemExit(f"no link in the invitation: {inv}")
            pool.binary(n, "join", link.group(1), "--name", f"pilot-{n}")
        for n in names:
            pool.start(n)
        pool.wait("three workers", lambda: {f"pilot-{n}" for n in names} <= {
            w["node_id"] for w in pool.call("/workers").get("workers", [])}, 180)

        model = "SmolLM2-135M"
        job = pool.call("/jobs", {
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128,
            "steps": 100000, "sync_every": args.sync_every, "eval_every": 5, "eval_batches": 2,
            "dataset": DATASET,
            "config": json.loads((DATA / f"dscp/models/{model}/config.json").read_text()),
        })
        jid = job["job_id"]
        pool.say(f"job {jid} {job['state']} groups={(job.get('plan') or {}).get('groups')}")
        seen = {"outer": 0}
        # (when, outer step) as the coordinator answered, to say what a copy should hold.
        history: list[tuple[float, int]] = []

        def outer() -> int:
            """The job's outer step as whoever coordinates sees it; the last
            one seen while nobody does. A job that ended ends the run."""
            try:
                j = pool.job(jid)
            except OSError:
                return seen["outer"]
            if j["state"] in ("failed", "rejected", "cancelled"):
                raise SystemExit(f"the job was {j['state']}: {j.get('reason')}")
            seen["outer"] = int((j.get("sync") or {}).get("outer_step") or 0)
            history.append((time.time(), seen["outer"]))
            return seen["outer"]

        pool.wait("two outer steps", lambda: outer() >= 2, args.timeout)
        pool.wait("the pool's word for a and b", lambda: pool.word("a") and pool.word("b"), 300)
        # The middle of an interval: one outer step, then half of the next.
        k = outer()
        pool.wait("the next outer step", lambda k=k: outer() >= k + 1, args.timeout)
        time.sleep(args.half)
        at_kill = outer()
        killed_at = time.time()
        notes["outer step at the kill"] = at_kill
        pool.say(f"--- c goes: link down, coordinator killed at outer step {at_kill} ---")
        pool.lid("c", up=False)
        assert pool.coordinator is not None
        pool.coordinator.kill()
        pool.coordinator.wait()
        t0 = time.time()
        stand = pool.wait("a stand-in", lambda: pool.serving() in ("a", "b"), 600)
        notes["stand-in"] = stand
        notes["seconds to a stand-in"] = round(time.time() - t0)
        checks["the machines left elected a stand-in"] = "elected: " in logs(run)
        first = outer()
        notes["outer step the stand-in started from"] = first
        # A machine fetches the copy at each heartbeat, so the stand-in holds
        # the job as it was one heartbeat and the copy's own spacing before the
        # kill. In steps that depends on how long a step takes; here they are
        # seconds, and in the pilot's job minutes.
        owed = max((o for when, o in history if when <= killed_at - COPY_LAG_S), default=0)
        notes["outer step a copy had to hold"] = owed
        checks["the stand-in remembered the job as of a heartbeat before the kill"] = first >= owed
        pool.wait("two outer steps under the stand-in", lambda: outer() >= max(first, at_kill) + 2, args.timeout)
        notes["seconds to train again"] = round(time.time() - t0)
        checks["the job went on training under the stand-in"] = True

        pool.say("--- c comes back ---")
        pool.lid("c", up=True)

        def followed() -> bool:
            try:
                return int(json.loads((pool.home("c") / "pool.json").read_text()).get("term") or 1) >= 2
            except (OSError, ValueError):
                return False

        checks["c's agent followed the stand-in"] = bool(sw.until("c to follow", followed, 300, 5))
        pool.serve()
        try:
            code = pool.coordinator.wait(timeout=300)
        except subprocess.TimeoutExpired:
            code = None
        checks["c's coordinator stood aside (exit 3)"] = code == 3
        k = outer()
        pool.wait("two outer steps with c back", lambda k=k: outer() >= k + 2, args.timeout)
        final = pool.job(jid)
        notes["restarts"] = final.get("restarts")
        notes["groups at the end"] = sorted({s.get("group") for s in (final.get("progress") or {}).get("stages", [])})

        pool.call(f"/jobs/{jid}", method="DELETE")
        pool.wait("the cancel to settle", lambda: pool.job(jid)["state"] == "cancelled", 120)
        everything = logs(run)
        checks["never failed or rejected"] = not re.search(r"now=(failed|rejected)", everything)
        paid = {m.group(1) for line in everything.splitlines() if "credit settled" in line and jid in line
                for m in [re.search(r"node_id=(\S+)", line)] if m}
        checks["every device that took part was paid"] = {f"pilot-{n}" for n in names} <= paid
        notes["paid"] = sorted(paid)
    except SystemExit as e:
        checks["ran to the end"] = False
        notes["stopped"] = str(e)
    finally:
        for n in list(pool.workers):
            pool.leave(n)
        if pool.coordinator is not None and pool.coordinator.poll() is None:
            pool.coordinator.terminate()
            pool.coordinator.wait(timeout=60)
        stop_left_behind(run)
        for pid in pids.values():
            os.kill(pid, signal.SIGTERM)
    (run / "result.json").write_text(json.dumps({"checks": checks, "notes": notes}, indent=1))
    print("\nchecks:")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"notes: {json.dumps(notes)}")
    print(f"run directory: {run}")
    return 0 if checks and all(checks.values()) else 1


def stop_left_behind(run: Path) -> None:
    """Stop what the machines started and their agents leave running on purpose.

    An agent stopped by hand leaves the coordinator it started serving the pool
    (`tests/integration/test_coordinator.sh`), so a stand-in's outlived the
    pilot twice on 2026-10-08, on the pool's port, reparented to the session.
    TERM, as everything here is asked to stop.
    """
    mine = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(str(run).encode() in a for a in args) and b"daemon.coordinator" in args:
            mine.append(int(proc.name))
    for pid in mine:
        print(f"stopping a coordinator left behind: {pid}")
        os.kill(pid, signal.SIGTERM)
    for pid in mine:
        for _ in range(60):
            if not Path(f"/proc/{pid}").exists():
                break
            time.sleep(0.5)


def urllib_delete(path: str) -> dict:
    import urllib.request

    req = urllib.request.Request(f"http://{sw.NET}.1:{sw.PORT}/api/v1{path}", method="DELETE")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--rate", default="110mbit", help="each machine's port; Wi-Fi-like by default")
    ap.add_argument("--sync-every", type=int, default=10)
    ap.add_argument("--night", type=float, default=60.0, help="seconds the pool stays empty")
    ap.add_argument("--blip", type=float, default=20.0, help="seconds of a's short pause")
    ap.add_argument("--aside", type=float, default=150.0,
                    help="seconds a machine stands aside; past the dispatcher's 120 s grace")
    ap.add_argument("--vram", default="2.6")
    ap.add_argument("--timeout", type=float, default=1500)
    ap.add_argument("--corpus-home", default=str(DATA / "o1-a"),
                    help="a worker home whose datasets/corpora holds the FineWeb corpus")
    ap.add_argument("--worker", default=str(DATA / "dscp/target/x86_64-unknown-linux-gnu/release/dscp-worker"))
    ap.add_argument("--takeover", action="store_true",
                    help="kill the coordinator mid-interval and have the pool carry on under a stand-in")
    ap.add_argument("--half", type=float, default=30.0,
                    help="--takeover: seconds into an interval the coordinator is killed")
    args = ap.parse_args()
    if os.environ.get("DSCP_PILOT_INSIDE") == "1":
        return takeover(args) if args.takeover else rehearse(args)
    if args.takeover:
        coordinator_venv(args.worker)
    os.environ["DSCP_PILOT_INSIDE"] = "1"
    return subprocess.call(["unshare", "--user", "--map-root-user", "--net",
                            sys.executable, __file__, *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
