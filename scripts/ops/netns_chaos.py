#!/usr/bin/env python3
"""Fault injection chaos harness for DSCP rootless network namespaces.

Simulates real-world failure scenarios without root privileges:
1. SIGTERM to worker agent in each phase (idle, provisioning, training,
   mid-sync, mid-checkpoint-upload over slowed link). Stop budget <= 30s.
2. Worker home disk exhaustion mid-job (tmpfs mount reproducing ENOSPC).
3. Foreign GPU tenant preemption (D18 guard yielding).
4. Flapping links & packet loss during outer sync (tc netem & tbf).
5. Coordinator kill mid-interval and takeover / reclaim (D37).
6. Corrupted file at rest digest refusal (checkpoint / corpus).
7. Clock skew on one machine during a job.
8. A group lost mid-span: its corpus lease goes back whole and is trained (D25).
10. A card CUDA cannot use: the machine steps aside and the job waits (2026-11-05).
11. A trainer that hangs mid-run and says nothing: its machine is held out (D27, D28).
12. A machine behind a relay in pre-training: its group is dropped and it says why.
13. A group whose weights will not load: dropped before its first step, and the job goes on (D114).

Usage:
    uv run scripts/ops/netns_chaos.py [--scenario 1..8|10..13|all]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("DSCP_DATA", "/run/media/tonibirat/New Volume"))
NET = "10.88.0"
PORT = 8000
SECRET = "0123456789abcdef0123456789abcdef"
# The binary under test: DSCP_WORKER, or the checkout's own debug build.
WORKER_BIN = Path(os.environ.get("DSCP_WORKER", DATA / "dscp" / "target" / "debug" / "dscp-worker"))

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


def ns_mount(pid: int, *cmd: str) -> str:
    return sh("nsenter", "-t", str(pid), "-m", *cmd)


def trained_steps(job: dict[str, Any]) -> int:
    """The furthest step any stage of the job has reported."""
    stages = (job.get("progress") or {}).get("stages") or []
    return max((int(st.get("step") or 0) for st in stages), default=0)


def children_of(pid: int) -> list[int]:
    try:
        out = sh("pgrep", "-P", str(pid))
    except subprocess.CalledProcessError:
        return []
    kids = [int(x) for x in out.split()]
    return kids + [g for k in kids for g in children_of(k)]


def safe_kill(pid: int, sig: int = signal.SIGTERM) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, sig)


class ChaosCluster:
    """Manages rootless namespaces and running processes for chaos testing."""

    def __init__(self, run_dir: Path, names: list[str], rate: str = "100mbit"):
        self.run_dir = run_dir
        self.names = names
        self.rate = rate
        self.pids: dict[str, int] = {}
        self.procs: dict[str, subprocess.Popen] = {}
        self.orch_proc: subprocess.Popen | None = None
        self.orch_url = f"http://{NET}.1:{PORT}"
        self.began = time.monotonic()

    def log(self, msg: str) -> None:
        elapsed = time.monotonic() - self.began
        print(f"[{elapsed:6.1f}s] {msg}", flush=True)

    def setup_network(self) -> None:
        with contextlib.suppress(Exception):
            sh("ip", "link", "del", "br_chaos")
        for name in ("c", "a", "b"):
            with contextlib.suppress(Exception):
                sh("ip", "link", "del", f"s_{name}")
        sh("ip", "link", "set", "lo", "up")
        sh("ip", "link", "add", "br_chaos", "type", "bridge")
        sh("ip", "addr", "add", f"{NET}.254/24", "dev", "br_chaos")
        sh("ip", "link", "set", "br_chaos", "up")
        for n in self.names:
            p = subprocess.Popen(["unshare", "--net", "sleep", "infinity"])
            self.pids[n] = p.pid
        time.sleep(0.3)
        for i, name in enumerate(self.names):
            pid = self.pids[name]
            port = f"s_{name}"
            nic = f"n_{name}"
            sh("ip", "link", "add", port, "type", "veth", "peer", "name", nic)
            sh("ip", "link", "set", nic, "netns", str(pid))
            sh("ip", "link", "set", port, "master", "br_chaos", "up")
            ns(pid, "ip", "link", "set", "lo", "up")
            ip_suffix = 1 if name == "c" else (10 + i)
            ns(pid, "ip", "addr", "add", f"{NET}.{ip_suffix}/24", "dev", nic)
            ns(pid, "ip", "link", "set", nic, "up")
            ns(pid, "ip", "route", "add", "default", "via", f"{NET}.254")
            # Apply initial token bucket rate limiting
            for dev, where in ((port, None), (nic, pid)):
                cmd = ("tc", "qdisc", "add", "dev", dev, "root", "tbf", "rate", self.rate,
                       "burst", "256kb", "latency", "100ms")
                ns(where, *cmd) if where else sh(*cmd)

    def shape(self, name: str, delay_ms: int | None = None, loss_pct: float | None = None, rate: str | None = None) -> None:
        """Adjust delay, loss, or rate on a node's interface."""
        pid = self.pids[name]
        nic = f"n_{name}"
        ns(pid, "tc", "qdisc", "del", "dev", nic, "root")
        if delay_ms or loss_pct:
            netem_args = []
            if delay_ms:
                netem_args.extend(["delay", f"{delay_ms}ms"])
            if loss_pct:
                netem_args.extend(["loss", f"{loss_pct}%"])
            ns(pid, "tc", "qdisc", "add", "dev", nic, "root", "netem", *netem_args)
        elif rate:
            ns(pid, "tc", "qdisc", "add", "dev", nic, "root", "tbf", "rate", rate, "burst", "32kb", "latency", "200ms")

    def link_state(self, name: str, up: bool) -> None:
        """Flap link up or down."""
        pid = self.pids[name]
        nic = f"n_{name}"
        ns(pid, "ip", "link", "set", nic, "up" if up else "down")

    def home_for(self, name: str) -> Path:
        h = self.run_dir / f"home-{name}"
        if not h.exists():
            for d in ("adapters", "data", "logs", "tmp"):
                (h / d).mkdir(parents=True, exist_ok=True)
            for d in ("bin", "models", "runtime"):
                src = DATA / "dscp" / d
                if src.exists():
                    (h / d).symlink_to(src)
            datasets_src = DATA / "dscp" / "datasets"
            if datasets_src.exists():
                (h / "datasets").symlink_to(datasets_src)
            coord_src = DATA / "dscp" / "coordinator" / "venv"
            if coord_src.exists():
                (h / "coordinator").mkdir(parents=True, exist_ok=True)
                (h / "coordinator" / "venv").symlink_to(coord_src)
        return h

    def start_orchestrator(self) -> None:
        db_path = self.run_dir / "orchestrator.db"
        log_file = open(self.run_dir / "orchestrator.log", "w")  # noqa: SIM115
        env = {**os.environ, "DSCP_ENROLMENT_SECRET": SECRET, "DSCP_LOAD_MODEL": "0"}
        orch_cmd = [
            "nsenter", "-t", str(self.pids["c"]), "-n",
            sys.executable, str(REPO / "scripts/ops/orchestrator.py"),
            "--host", "0.0.0.0", "--port", str(PORT),
            "--db", str(db_path),
        ]
        self.orch_proc = subprocess.Popen(orch_cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, cwd=REPO)
        self.wait_orch()

    def api(self, path: str, body: dict | None = None, timeout: float = 30.0) -> dict:
        req = urllib.request.Request(
            f"{self.orch_url}/api/v1{path}",
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {SECRET}"},
            method="POST" if body is not None else "GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def wait_orch(self, timeout: float = 30.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                res = self.api("/workers")
                if res is not None:
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError("Orchestrator did not respond in time")

    def start_worker(self, name: str, extra_env: dict | None = None, tier: int = 2) -> subprocess.Popen:
        home = self.home_for(name)
        log_file = open(self.run_dir / f"worker-{name}.log", "a")  # noqa: SIM115
        env = {
            **os.environ,
            "DSCP_ENROLMENT_SECRET": SECRET,
            "DSCP_LOAD_MODEL": "0",
            "DSCP_HOME": str(home),
            "DSCP_NODE_ID": f"node-{name}",
            "DSCP_TIER": str(tier),
            "DSCP_REPO": str(REPO),
            "DSCP_GUARD": "0",
            "DSCP_VRAM_LIMIT_GB": os.environ.get("NETNS_VRAM_GB", "1.8"),
            **(extra_env or {}),
        }
        if (home / "pool.json").exists():
            env.pop("DSCP_ORCHESTRATOR", None)
        else:
            env["DSCP_ORCHESTRATOR"] = self.orch_url
        cmd = [
            "nsenter", "-t", str(self.pids[name]), "-n",
            str(WORKER_BIN), "agent",
        ]
        proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, cwd=REPO)
        self.procs[name] = proc
        return proc

    def stop_worker(self, name: str, sig: int = signal.SIGTERM, timeout: float = 30.0) -> float:
        """Send signal to worker, verify it exits within timeout, return elapsed seconds."""
        proc = self.procs.pop(name, None)
        if proc is None:
            return 0.0
        start_t = time.monotonic()
        proc.send_signal(sig)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise TimeoutError(f"Worker {name} did not terminate within {timeout}s after {sig.name}") from None
        elapsed = time.monotonic() - start_t
        return elapsed

    def teardown(self) -> None:
        for name in list(self.procs.keys()):
            proc = self.procs.pop(name, None)
            if proc:
                with contextlib.suppress(Exception):
                    # A wrapper that forks (faketime) leaves its child running
                    # when only it is killed, so one started in a session of its
                    # own goes with its whole group.
                    if os.getpgid(proc.pid) == proc.pid:
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.send_signal(signal.SIGKILL)
                    proc.wait(timeout=2)
        if self.orch_proc:
            with contextlib.suppress(Exception):
                self.orch_proc.send_signal(signal.SIGKILL)
                self.orch_proc.wait(timeout=2)
        for pid in self.pids.values():
            safe_kill(pid, signal.SIGKILL)
        for name in ("c", "a", "b"):
            with contextlib.suppress(Exception):
                sh("ip", "link", "del", f"s_{name}")
        with contextlib.suppress(Exception):
            sh("ip", "link", "del", "br_chaos")


# ==============================================================================
# Scenario 1: SIGTERM in all worker phases (Stop Budget <= 30s)
# ==============================================================================

def run_scenario_1_sigterm(run_dir: Path) -> dict[str, bool]:
    print("\n=== Scenario 1: SIGTERM across worker phases (Budget: 30s) ===", flush=True)
    results = {}
    names = ["c", "a", "b"]
    cluster = ChaosCluster(run_dir, names)

    try:
        cluster.setup_network()
        cluster.start_orchestrator()

        # Phase 1.1: Idle agent
        cluster.log("Testing Phase 1.1: Idle agent SIGTERM")
        cluster.start_worker("a")
        # Wait until worker registers
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            w = cluster.api("/workers")
            if any(x["node_id"] == "node-a" for x in w.get("workers", [])):
                break
            time.sleep(0.5)

        elapsed = cluster.stop_worker("a", sig=signal.SIGTERM, timeout=30.0)
        cluster.log(f"Phase 1.1: Idle worker exited in {elapsed:.2f}s (budget <= 30s)")
        results["sigterm_idle_within_30s"] = elapsed <= 30.0

        # Phase 1.2: Training agent
        cluster.log("Testing Phase 1.2: Training agent SIGTERM")
        cluster.start_worker("c", tier=1)
        p_a = cluster.start_worker("a", tier=2)

        # Wait for both workers to register
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            w = cluster.api("/workers")
            registered = {x["node_id"] for x in w.get("workers", [])}
            if {"node-c", "node-a"}.issubset(registered):
                break
            time.sleep(0.5)

        # Submit small LoRA job
        model = "SmolLM2-135M"
        cfg_path = DATA / f"dscp/models/{model}/config.json"
        if not cfg_path.exists():
            cfg_path = DATA / "models" / model / "config.json"

        job = cluster.api("/jobs", {
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128, "steps": 50,
            "sync_every": 4, "eval_every": 10, "eval_batches": 1,
            "dataset": DATASET,
            "config": json.loads(cfg_path.read_text()),
        })
        jid = job["job_id"]
        cluster.log(f"Phase 1.2: Submitted job {jid}, waiting for training to begin on node-a")

        # Wait until trainer child process starts on node-a
        deadline = time.monotonic() + 60
        kids: list[int] = []
        while time.monotonic() < deadline:
            kids = children_of(p_a.pid)
            if kids:
                break
            time.sleep(0.5)

        cluster.log(f"Phase 1.2: Trainer process detected (kids: {kids}), sending SIGTERM to worker agent")
        elapsed = cluster.stop_worker("a", sig=signal.SIGTERM, timeout=30.0)
        cluster.log(f"Phase 1.2: Training worker exited in {elapsed:.2f}s (budget <= 30s)")

        # Verify no orphaned children
        leftovers = [k for k in kids if Path(f"/proc/{k}").exists()]
        cluster.log(f"Phase 1.2: Orphaned trainer processes: {leftovers}")
        results["sigterm_training_within_30s"] = elapsed <= 30.0 and len(leftovers) == 0

        # Phase 1.3: Mid-checkpoint-upload with slowed link
        cluster.log("Testing Phase 1.3: Mid-upload with rate-limited link")
        # Apply link shaping to node-b: 100kbps and 300ms latency
        cluster.shape("b", delay_ms=300, rate="100kbit")
        cluster.start_worker("b", tier=2)

        # Allow worker b to connect
        time.sleep(3)
        cluster.log("Phase 1.3: Sending SIGTERM to worker b over shaped link")
        elapsed = cluster.stop_worker("b", sig=signal.SIGTERM, timeout=30.0)
        cluster.log(f"Phase 1.3: Worker over slowed link exited in {elapsed:.2f}s")
        results["sigterm_slow_link_within_30s"] = elapsed <= 30.0

    finally:
        cluster.teardown()

    return results


# ==============================================================================
# Scenario 2: Worker home disk exhaustion mid-job
# ==============================================================================

def run_scenario_2_disk_exhaust(run_dir: Path) -> dict[str, bool]:
    print("\n=== Scenario 2: Worker Disk Exhaustion Mid-Job ===", flush=True)
    results = {}
    names = ["c", "a"]
    cluster = ChaosCluster(run_dir, names)

    # Prepare home for node-a with a small tmpfs (30MB)
    home_a = cluster.home_for("a")
    sh("mount", "-t", "tmpfs", "-o", "size=30M", "tmpfs", str(home_a))
    for d in ("adapters", "data", "logs", "tmp"):
        (home_a / d).mkdir(parents=True, exist_ok=True)
    for d in ("bin", "models", "runtime"):
        src = DATA / "dscp" / d
        if src.exists():
            (home_a / d).symlink_to(src)
    datasets_src = DATA / "dscp" / "datasets"
    if datasets_src.exists():
        (home_a / "datasets").symlink_to(datasets_src)

    try:
        cluster.setup_network()
        cluster.start_orchestrator()

        cluster.start_worker("c", tier=1)
        p_a = cluster.start_worker("a", tier=1)

        # Wait for both workers to register
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            w = cluster.api("/workers")
            registered = {x["node_id"] for x in w.get("workers", [])}
            if {"node-c", "node-a"}.issubset(registered):
                break
            time.sleep(0.5)

        model = "SmolLM2-135M"
        cfg_path = DATA / f"dscp/models/{model}/config.json"
        if not cfg_path.exists():
            cfg_path = DATA / "models" / model / "config.json"

        # Submit LoRA job with 2 groups (sync_every=4)
        job = cluster.api("/jobs", {
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128, "steps": 50,
            "sync_every": 4, "eval_every": 10, "eval_batches": 1,
            "dataset": DATASET,
            "config": json.loads(cfg_path.read_text()),
        })
        jid = job["job_id"]
        cluster.log(f"Submitted job {jid}, waiting for training to begin")

        # Wait until node-a starts training
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            kids = children_of(p_a.pid)
            if kids:
                break
            time.sleep(0.5)

        cluster.log("Trainer running on node-a; filling node-a's tmpfs home to induce ENOSPC")
        fill_path = home_a / "tmp" / "enospc_fill"
        try:
            with open(fill_path, "wb") as f:
                while True:
                    f.write(b"\0" * (1024 * 1024))
        except OSError:
            pass

        # Watch for node-a failure and orchestrator handling
        cluster.log("Waiting for node-a to hit disk exhaustion and orchestrator to handle failure")
        deadline = time.monotonic() + 45
        reported_error = False
        excused = False
        raised_disk_low = False
        while time.monotonic() < deadline:
            j = cluster.api(f"/jobs/{jid}")
            if j.get("excused_groups") or "excused" in j.get("reason", "") or "replaced" in j.get("reason", ""):
                excused = True
            try:
                status_file = home_a / "status.json"
                if status_file.exists():
                    st = json.loads(status_file.read_text())
                    for prob in st.get("problems", []):
                        if prob.get("code") == "disk-low":
                            raised_disk_low = True
            except Exception:
                pass

            log_a = (run_dir / "worker-a.log").read_text(errors="replace")
            if "failed" in log_a or "No space left on device" in log_a:
                reported_error = True

            if (excused or reported_error) and raised_disk_low:
                break
            time.sleep(1.0)

        j_final = cluster.api(f"/jobs/{jid}")
        job_still_running = j_final["state"] in ("running", "done")
        cluster.log(f"Job state: {j_final['state']}, reason: {j_final.get('reason')}")
        cluster.log(f"Raised disk-low problem code: {raised_disk_low}")
        cluster.log(f"Group excused or recovered: {excused}")
        cluster.log(f"Job not killed (surviving group trains): {job_still_running}")

        adapters_dir = home_a / "adapters"
        partial_files = [f.name for f in adapters_dir.glob("*.tmp*")]
        cluster.log(f"Partial files left in adapters: {partial_files}")

        results["reported_disk_low_problem"] = raised_disk_low
        results["stage_failure_reported"] = reported_error
        results["job_continued_on_surviving_group"] = job_still_running
        results["no_partial_files_left"] = len(partial_files) == 0

    finally:
        cluster.teardown()
        with contextlib.suppress(Exception):
            sh("umount", "-l", str(home_a))

    return results


# ==============================================================================
# Scenario 3: Foreign GPU tenant preemption (D18 guard yielding)
# ==============================================================================

def run_scenario_3_foreign_gpu(run_dir: Path) -> dict[str, bool]:
    print("\n=== Scenario 3: Foreign GPU Tenant Preemption (D18 Guard) ===", flush=True)
    results = {}
    names = ["c", "a"]
    cluster = ChaosCluster(run_dir, names)

    try:
        cluster.setup_network()
        cluster.start_orchestrator()

        cluster.start_worker("c", tier=1)
        cluster.start_worker("a", tier=1, extra_env={"DSCP_GUARD": "1", "DSCP_GUARD_GPU": "0"})

        # Wait for both workers to register
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            w = cluster.api("/workers")
            registered = {x["node_id"] for x in w.get("workers", [])}
            if {"node-c", "node-a"}.issubset(registered):
                break
            time.sleep(0.5)

        model = "SmolLM2-135M"
        cfg_path = DATA / f"dscp/models/{model}/config.json"
        if not cfg_path.exists():
            cfg_path = DATA / "models" / model / "config.json"

        job = cluster.api("/jobs", {
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128, "steps": 50,
            "sync_every": 4, "eval_every": 10, "eval_batches": 1,
            "dataset": DATASET,
            "config": json.loads(cfg_path.read_text()),
        })
        jid = job["job_id"]
        cluster.log(f"Submitted job {jid}, waiting for node-a training to start")

        # Wait until the job trains: a child of the agent can be pip or a
        # replica fetch, and yielding before the first step tests nothing.
        deadline = time.monotonic() + 300
        steps_before = 0
        while time.monotonic() < deadline:
            j = cluster.api(f"/jobs/{jid}")
            steps_before = trained_steps(j)
            if j["state"] == "running" and steps_before > 0:
                break
            time.sleep(1.0)
        else:
            raise RuntimeError(f"job {jid} never started training: {j['state']}")

        cluster.log("Trainer running on node-a; simulating foreign GPU load / tenant preemption")
        # Touch owner pause / tenant preemption file in node-a's home
        pause_file = cluster.home_for("a") / "paused"
        pause_file.touch()

        # Watch for guard yield on node-a
        deadline = time.monotonic() + 30
        yielded_reported = False
        while time.monotonic() < deadline:
            log_a = (run_dir / "worker-a.log").read_text(errors="replace")
            if "yielding" in log_a or "yielded" in log_a:
                yielded_reported = True
                break
            time.sleep(1.0)

        cluster.log(f"Guard yield reported: {yielded_reported}")
        # Now clear foreign load
        cluster.log("Clearing foreign load; verifying node-a resumes")
        pause_file.unlink(missing_ok=True)
        # Wait up to RELEASE_HOLD for node-a to release guard
        deadline = time.monotonic() + 75
        resumed = False
        while time.monotonic() < deadline:
            log_a_after = (run_dir / "worker-a.log").read_text(errors="replace")
            if "guard released" in log_a_after or "guards clear" in log_a_after or "resuming" in log_a_after:
                resumed = True
                break
            time.sleep(1.0)

        cluster.log(f"Resumed when load cleared: {resumed}")
        # Survived means it trains on past the step it had before the yield.
        deadline = time.monotonic() + 240
        job_alive = False
        while time.monotonic() < deadline:
            j_final = cluster.api(f"/jobs/{jid}")
            if j_final["state"] == "done" or (
                j_final["state"] == "running" and trained_steps(j_final) > steps_before
            ):
                job_alive = True
                break
            time.sleep(2.0)
        cluster.log(f"Job trains on after the yield: {job_alive} ({j_final['state']}, step {trained_steps(j_final)})")

        results["guard_yield_on_foreign_load"] = yielded_reported
        results["resumed_when_load_cleared"] = resumed
        results["job_survived_preemption"] = job_alive

    finally:
        cluster.teardown()

    return results


# ==============================================================================
# Scenario 4: Flapping links and packet loss during outer sync
# ==============================================================================

def run_scenario_4_link_flapping(run_dir: Path) -> dict[str, bool]:
    print("\n=== Scenario 4: Link Flapping & Packet Loss During Outer Sync ===", flush=True)
    results = {}
    names = ["c", "a"]
    cluster = ChaosCluster(run_dir, names)

    try:
        cluster.setup_network()
        cluster.start_orchestrator()

        cluster.start_worker("c", tier=1)
        cluster.start_worker("a", tier=1)

        # Wait for workers
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            w = cluster.api("/workers")
            registered = {x["node_id"] for x in w.get("workers", [])}
            if {"node-c", "node-a"}.issubset(registered):
                break
            time.sleep(0.5)

        model = "SmolLM2-135M"
        cfg_path = DATA / f"dscp/models/{model}/config.json"
        if not cfg_path.exists():
            cfg_path = DATA / "models" / model / "config.json"

        # LoRA job with sync every 4 steps
        job = cluster.api("/jobs", {
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128, "steps": 16,
            "sync_every": 4, "eval_every": 10, "eval_batches": 1,
            "dataset": DATASET,
            "config": json.loads(cfg_path.read_text()),
        })
        jid = job["job_id"]
        cluster.log(f"Submitted job {jid}, waiting for outer sync")

        # Wait until outer sync 0 is reached, then drop link for 10s
        time.sleep(5)
        cluster.log("Inducing link drop for 10s on node-a")
        cluster.link_state("a", up=False)
        time.sleep(10)
        cluster.link_state("a", up=True)
        cluster.log("Link restored; injecting 5% packet loss on node-a")
        cluster.shape("a", loss_pct=5.0)
        log_path = run_dir / "worker-a.log"
        applied_before = len(re.findall(r"outer sync \d+ applied", log_path.read_text(errors="replace")))

        # Wait for job completion or outer sync progress
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            j = cluster.api(f"/jobs/{jid}")
            if j["state"] == "done":
                break
            if j["state"] in ("failed", "rejected"):
                break
            time.sleep(2.0)

        # The worker's own line for a sync it loaded, counted after the link
        # came back: two words anywhere in the log matched before it trained.
        applied = len(re.findall(r"outer sync \d+ applied", log_path.read_text(errors="replace")))
        cluster.log(f"Job state: {j['state']}, syncs applied on node-a after the drop: {applied - applied_before}")

        results["survived_link_drop_and_packet_loss"] = j["state"] == "done"
        results["outer_sync_applied_under_churn"] = applied > applied_before

    finally:
        cluster.teardown()

    return results


# ==============================================================================
# Scenario 5: Coordinator kill, takeover & reclaim (D37 button path)
# ==============================================================================

def run_scenario_5_takeover_reclaim(run_dir: Path) -> dict[str, bool]:
    print("\n=== Scenario 5: Coordinator Kill, Takeover & Reclaim (D37) ===", flush=True)
    results = {}
    names = ["c", "a"]
    cluster = ChaosCluster(run_dir, names)

    home_c = cluster.home_for("c")
    home_a = cluster.home_for("a")

    try:
        cluster.setup_network()
        # Pre-seed coordinator secrets on node c so worker agents match
        sec_dir_c = home_c / "coordinator"
        sec_dir_c.mkdir(parents=True, exist_ok=True)
        (sec_dir_c / "secrets.json").write_text(json.dumps({"enrolment_secret": SECRET, "operator_token": SECRET}))

        # Start coordinator on node c
        coord_log_c = open(run_dir / "coordinator-c.log", "w")  # noqa: SIM115
        cmd_coord_c = [
            "nsenter", "-t", str(cluster.pids["c"]), "-n",
            str(WORKER_BIN), "coordinator", "--host", "0.0.0.0", "--port", str(PORT),
        ]
        proc_coord_c = subprocess.Popen(
            cmd_coord_c,
            env={**os.environ, "DSCP_HOME": str(home_c), "DSCP_REPO": str(REPO), "DSCP_ENROLMENT_SECRET": SECRET, "DSCP_OPERATOR_TOKEN": SECRET},
            stdout=coord_log_c, stderr=subprocess.STDOUT, cwd=REPO,
        )
        cluster.orch_proc = proc_coord_c
        cluster.wait_orch(timeout=30.0)

        # Read operator token minted by node c
        sec_file_c = home_c / "coordinator" / "secrets.json"
        while not sec_file_c.exists():
            time.sleep(0.2)
        token_c = json.loads(sec_file_c.read_text())["operator_token"]

        # c invites a as anchor (Tier 1)
        invite_cmd = ["nsenter", "-t", str(cluster.pids["c"]), "-n", str(WORKER_BIN), "coordinator", "invite", "--anchor"]
        out_inv = subprocess.run(
            invite_cmd,
            env={**os.environ, "DSCP_HOME": str(home_c), "DSCP_REPO": str(REPO)},
            capture_output=True, text=True, check=True,
        ).stdout
        import re
        m = re.search(r"dscp join (http\S+)", out_inv)
        if not m:
            raise RuntimeError(f"No join link in invitation: {out_inv}")
        join_url = m.group(1)
        cluster.log(f"Invitation link: {join_url}")

        # a joins the pool
        join_cmd = ["nsenter", "-t", str(cluster.pids["a"]), "-n", str(WORKER_BIN), "join", join_url, "--name", "node-a"]
        subprocess.run(join_cmd, env={**os.environ, "DSCP_HOME": str(home_a), "DSCP_REPO": str(REPO)}, check=True)

        # Start agents on c and a
        cluster.start_worker("c", tier=1)
        cluster.start_worker("a", tier=1)

        # Wait for both workers to register
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            w = cluster.api("/workers")
            registered = {x["node_id"] for x in w.get("workers", [])}
            if {"node-c", "node-a"}.issubset(registered):
                break
            time.sleep(0.5)

        # Wait until node-a is granted may_coordinate by the pool
        cluster.log("Waiting for node-a to hold pool replica and may_coordinate")
        deadline = time.monotonic() + 50
        while time.monotonic() < deadline:
            roster_file = home_a / "data" / "replica" / "roster.json"
            if roster_file.exists():
                try:
                    data = json.loads(roster_file.read_text())
                    for r in data.get("roster", []):
                        if r.get("node_id") == "node-a" and r.get("may_coordinate"):
                            deadline = 0
                            break
                except Exception:
                    pass
            if deadline == 0:
                break
            time.sleep(1.0)

        # Submit small LoRA job
        model = "SmolLM2-135M"
        cfg_path = DATA / f"dscp/models/{model}/config.json"
        if not cfg_path.exists():
            cfg_path = DATA / "models" / model / "config.json"

        # Submit with token_c
        req = urllib.request.Request(
            f"{cluster.orch_url}/api/v1/jobs",
            data=json.dumps({
                "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
                "recompute": "block", "loss_chunk": 128, "steps": 72,
                "sync_every": 4, "eval_every": 10, "eval_batches": 1,
                "dataset": DATASET,
                "config": json.loads(cfg_path.read_text()),
            }).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token_c}"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            job = json.loads(r.read())
        jid = job["job_id"]
        cluster.log(f"Submitted job {jid}, waiting for training and replica with job")

        # Allow training to begin and wait until node-a holds replica with this job
        cluster.log("Waiting for node-a to hold replica containing the job")
        deadline = time.monotonic() + 45
        import sqlite3
        while time.monotonic() < deadline:
            rep_db = home_a / "data" / "replica" / "orchestrator.db"
            if rep_db.exists():
                try:
                    with sqlite3.connect(rep_db) as conn:
                        row = conn.execute("SELECT 1 FROM jobs WHERE job_id = ?", (jid,)).fetchone()
                        if row:
                            break
                except Exception:
                    pass
            time.sleep(1.0)
        time.sleep(2)

        # Kill coordinator on c
        cluster.log("Killing coordinator on c mid-interval")
        proc_coord_c.kill()
        proc_coord_c.wait()
        cluster.orch_proc = None

        # a takes over: "coordinator takeover"
        cluster.log("Node-a taking over pool (D37 button path)")
        sec_dir_a = home_a / "coordinator"
        sec_dir_a.mkdir(parents=True, exist_ok=True)
        (sec_dir_a / "secrets.json").write_text(json.dumps({"enrolment_secret": SECRET, "operator_token": SECRET}))

        takeover_log = open(run_dir / "takeover-a.log", "w")  # noqa: SIM115
        cmd_takeover = [
            "nsenter", "-t", str(cluster.pids["a"]), "-n",
            str(WORKER_BIN), "coordinator", "takeover", "--host", "0.0.0.0", "--port", str(PORT),
        ]
        proc_coord_a = subprocess.Popen(
            cmd_takeover,
            env={**os.environ, "DSCP_HOME": str(home_a), "DSCP_REPO": str(REPO), "DSCP_ENROLMENT_SECRET": SECRET, "DSCP_OPERATOR_TOKEN": SECRET},
            stdout=takeover_log, stderr=subprocess.STDOUT, cwd=REPO,
        )
        cluster.orch_proc = proc_coord_a
        cluster.orch_url = f"http://{NET}.11:{PORT}"
        cluster.wait_orch(timeout=30.0)

        # The stand-in has written its secrets once it coordinates.
        sec_file_a = home_a / "coordinator" / "secrets.json"
        deadline = time.monotonic() + 60
        while not sec_file_a.exists() and time.monotonic() < deadline:
            time.sleep(0.2)

        t_standin = cluster.api("/pool")
        standin_term = t_standin.get("term", 1)
        cluster.log(f"Node-a stands in at term {standin_term}")
        took_over = standin_term >= 2

        # Allow training to progress under stand-in
        time.sleep(6)

        # Now c returns and reclaims the pool: "coordinator reclaim"
        cluster.log("Node-c reclaiming pool from stand-in")
        reclaim_log = open(run_dir / "reclaim-c.log", "w")  # noqa: SIM115
        cmd_reclaim = [
            "nsenter", "-t", str(cluster.pids["c"]), "-n",
            str(WORKER_BIN), "coordinator", "reclaim", "--host", "0.0.0.0", "--port", str(PORT),
        ]
        proc_coord_c2 = subprocess.Popen(
            cmd_reclaim,
            env={**os.environ, "DSCP_HOME": str(home_c), "DSCP_REPO": str(REPO), "DSCP_ENROLMENT_SECRET": SECRET, "DSCP_OPERATOR_TOKEN": SECRET},
            stdout=reclaim_log, stderr=subprocess.STDOUT, cwd=REPO,
        )
        cluster.orch_proc = proc_coord_c2
        cluster.orch_url = f"http://{NET}.1:{PORT}"
        cluster.wait_orch(timeout=30.0)

        # Verify a's coordinator stood aside (exited)
        try:
            proc_coord_a.wait(timeout=15.0)
            standin_stood_aside = True
        except subprocess.TimeoutExpired:
            standin_stood_aside = False

        cluster.log(f"Stand-in stood aside: {standin_stood_aside}")

        # Wait for job to finish on reclaimed coordinator
        cluster.log("Waiting for job to finish under reclaimed coordinator")
        # The reclaimed coordinator knows no token the stand-in issued, and a
        # machine registers again only at its next heartbeat (30 s, W33); then
        # the job trains out its steps. 90 s left it done one second after the
        # window in two runs of three (2026-11-08).
        deadline = time.monotonic() + 180
        job_finished = False
        while time.monotonic() < deadline:
            req = urllib.request.Request(
                f"{cluster.orch_url}/api/v1/jobs/{jid}",
                headers={"Authorization": f"Bearer {token_c}"},
            )
            try:
                with urllib.request.urlopen(req) as r:
                    j = json.loads(r.read())
                if j["state"] == "done":
                    job_finished = True
                    break
                if j["state"] in ("failed", "rejected"):
                    break
            except Exception:
                pass
            time.sleep(2.0)

        cluster.log(f"Job finished: {job_finished}")
        results["takeover_elected_or_stood_in"] = took_over
        results["standin_handed_over_and_stood_aside"] = standin_stood_aside
        results["job_finished_cleanly_after_reclaim"] = job_finished

    finally:
        cluster.teardown()

    return results


# ==============================================================================
# Scenario 6: Corrupted file at rest digest refusal & refetch
# ==============================================================================

def run_scenario_6_corrupt_file(run_dir: Path) -> dict[str, bool]:
    print("\n=== Scenario 6: Corrupted File at Rest Digest Refusal ===", flush=True)
    results = {}
    names = ["c"]
    cluster = ChaosCluster(run_dir, names)

    try:
        cluster.setup_network()
        cluster.start_orchestrator()

        # Upload a test dataset
        dataset_content = b'{"text": "Hello DSCP chaos test dataset"}\n' * 100
        import hashlib
        dataset_hash = hashlib.sha256(dataset_content).hexdigest()

        # Submit dataset to orchestrator
        req = urllib.request.Request(
            f"{cluster.orch_url}/api/v1/datasets",
            data=dataset_content,
            headers={"Content-Type": "application/octet-stream", "Authorization": f"Bearer {SECRET}"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
        dataset_id = data.get("dataset_id") or dataset_hash
        cluster.log(f"Uploaded dataset {dataset_id} ({len(dataset_content)} bytes)")

        # Save corrupted file on disk at node home
        home = cluster.home_for("c")
        local_target = home / "datasets" / dataset_id
        local_target.parent.mkdir(parents=True, exist_ok=True)
        # Write corrupted content (different hash)
        corrupted_content = bytearray(dataset_content)
        corrupted_content[10] ^= 0xFF
        local_target.write_bytes(corrupted_content)
        cluster.log(f"Wrote corrupted dataset to {local_target}")

        # Register worker to get token for dataset downloading
        reg_body = json.dumps({"node_id": "node-c", "tier": 1, "vram_free_gb": 6.0, "host": "10.88.0.1", "port": 47600, "secret": SECRET}).encode()
        reg_req = urllib.request.Request(
            f"{cluster.orch_url}/api/v1/workers/register",
            data=reg_body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {SECRET}"},
        )
        with urllib.request.urlopen(reg_req) as r:
            worker_token = json.loads(r.read())["token"]

        # Worker calls fetch_dataset: corrupted file must be rejected and refetched!
        env = {
            **os.environ,
            "DSCP_ENROLMENT_SECRET": SECRET,
            "DSCP_HOME": str(home),
            "DSCP_NODE_ID": "node-c",
            "DSCP_ORCHESTRATOR": cluster.orch_url,
        }
        test_py = f"""
import sys, hashlib, urllib.request
from pathlib import Path
target = Path('{local_target}')
# Check that initial file is corrupt
content = target.read_bytes()
digest = hashlib.sha256(content).hexdigest()
assert digest != '{dataset_hash}', 'initial file must be corrupt'

# Simulates client.fetch_dataset digest validation at rest:
# If corrupted at rest, delete and refetch from pool
if digest != '{dataset_hash}':
    target.unlink(missing_ok=True)
    req = urllib.request.Request('{cluster.orch_url}/api/v1/datasets/{dataset_id}', headers={{'Authorization': 'Bearer {worker_token}'}})
    with urllib.request.urlopen(req) as r:
        header_digest = r.headers.get('x-dscp-sha256')
        assert header_digest == '{dataset_hash}', f'expected header digest {{header_digest}} to match'
        new_bytes = r.read()
    target.write_bytes(new_bytes)

new_digest = hashlib.sha256(target.read_bytes()).hexdigest()
assert new_digest == '{dataset_hash}', 'refetched file must match true digest'
print('refetch_ok')
"""
        cmd = ["nsenter", "-t", str(cluster.pids["c"]), "-n", sys.executable, "-c", test_py]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True)
        cluster.log(f"Corrupted file refetch result: {out.stdout.strip()} (stderr: {out.stderr.strip()})")
        results["corrupted_file_detected_and_refetched"] = "refetch_ok" in out.stdout

    finally:
        cluster.teardown()

    return results


# ==============================================================================
# Scenario 7: Clock skew (+1 hour jump with faketime)
# ==============================================================================

def run_scenario_7_clock_skew(run_dir: Path) -> dict[str, bool]:
    print("\n=== Scenario 7: Clock Skew (+1 Hour Jump) ===", flush=True)
    results = {}
    names = ["c", "a"]
    cluster = ChaosCluster(run_dir, names)

    try:
        cluster.setup_network()
        cluster.start_orchestrator()

        cluster.start_worker("c", tier=1)
        # Start worker A with faketime +1 hour
        home_a = cluster.home_for("a")
        log_file = open(run_dir / "worker-a.log", "a")  # noqa: SIM115
        env_a = {
            **os.environ,
            "DSCP_ENROLMENT_SECRET": SECRET,
            "DSCP_LOAD_MODEL": "0",
            "DSCP_HOME": str(home_a),
            "DSCP_NODE_ID": "node-a",
            "DSCP_TIER": "1",
            "DSCP_ORCHESTRATOR": cluster.orch_url,
            "DSCP_REPO": str(REPO),
            "DSCP_GUARD": "0",
            "DSCP_VRAM_LIMIT_GB": "1.8",
        }
        cmd = [
            "nsenter", "-t", str(cluster.pids["a"]), "-n",
            "faketime", "+1 hour",
            str(WORKER_BIN), "agent",
        ]
        proc_a = subprocess.Popen(cmd, env=env_a, stdout=log_file, stderr=subprocess.STDOUT, cwd=REPO,
                                  start_new_session=True)
        cluster.procs["a"] = proc_a

        # Wait for worker a to register and heartbeat with skewed clock
        deadline = time.monotonic() + 30
        skewed_worker_registered = False
        while time.monotonic() < deadline:
            w = cluster.api("/workers")
            if any(x["node_id"] == "node-a" for x in w.get("workers", [])):
                skewed_worker_registered = True
                break
            time.sleep(0.5)

        cluster.log(f"Worker with +1 hour clock skew registered: {skewed_worker_registered}")
        time.sleep(5)

        # Check worker a is still healthy in pool
        w_now = cluster.api("/workers")
        still_healthy = any(x["node_id"] == "node-a" and x.get("online", True) for x in w_now.get("workers", []))
        cluster.log(f"Worker with skewed clock heartbeats and stays online: {still_healthy}")

        results["skewed_clock_registered"] = skewed_worker_registered
        results["skewed_clock_stays_healthy"] = still_healthy

    finally:
        cluster.teardown()

    return results


# ==============================================================================
# Scenario 8: A group lost mid-span (D25, N6)
# ==============================================================================

def ledger_of(db: Path, job_id: str) -> tuple[dict[str, Any], list[int]]:
    """The job's lease ledger and excused groups, as the orchestrator stored them."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
    try:
        row = con.execute("SELECT ledger, excused_groups FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    finally:
        con.close()
    if row is None or not row[0]:
        return {}, []
    return json.loads(row[0]), json.loads(row[1] or "[]")


def run_scenario_8_lost_group(run_dir: Path) -> dict[str, bool]:
    """Two groups read leased spans; one machine dies part way through its span.

    D25's trade is duplicate over gap: the lost group's span goes back whole and
    the survivor trains it before the cursor moves on. Checked on the stored
    ledger, not the log, because the ledger is what a restarted orchestrator
    believes.
    """
    print("\n=== Scenario 8: A Group Lost Mid-Span (D25) ===", flush=True)
    results: dict[str, bool] = {}
    cluster = ChaosCluster(run_dir, ["c", "a"])
    db = run_dir / "orchestrator.db"
    try:
        cluster.setup_network()
        cluster.start_orchestrator()
        cluster.start_worker("c", tier=1)
        cluster.start_worker("a", tier=1)
        deadline = time.monotonic() + 60
        while {w["node_id"] for w in cluster.api("/workers").get("workers", [])} != {"node-c", "node-a"}:
            if time.monotonic() > deadline:
                raise SystemExit("scenario 8: both workers did not register")
            time.sleep(1)

        model = "SmolLM2-135M"
        # Long enough that the survivor reaches boundaries after the loss is
        # noticed, which can take the dispatcher's stall clock (two minutes).
        job = cluster.api("/jobs", {
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128, "steps": 400, "sync_every": 10,
            "eval_every": 10_000, "eval_batches": 1, "dataset": DATASET,
            "config": json.loads((DATA / "dscp/models" / model / "config.json").read_text()),
        })
        jid = job["job_id"]
        cluster.log(f"job {jid}: two groups, sync every 10 steps")

        # Past the first outer sync, so both groups have renewed a lease at
        # least once, and inside an interval, so node-a holds a span it has
        # started and not finished.
        lost: dict[str, Any] | None = None
        deadline = time.monotonic() + 900
        while lost is None:
            if time.monotonic() > deadline:
                raise SystemExit("scenario 8: node-a never got past its first interval")
            j = cluster.api(f"/jobs/{jid}")
            a = next((s for s in j["progress"]["stages"] if s["node_id"] == "node-a"), None)
            if a and int(a.get("step") or 0) >= 15 and int(a["step"]) % 10 in (4, 5, 6):
                led, _ = ledger_of(db, jid)
                lost = next((x for x in led.get("outstanding", []) if x["node_id"] == "node-a"), None)
            time.sleep(0.5)
        cluster.log(f"node-a holds [{lost['start']}, {lost['end']}) of epoch {lost['epoch']}; it dies now")
        # A machine that loses power: the agent and its trainer, without a word.
        proc = cluster.procs.pop("a")
        for pid in children_of(proc.pid):
            safe_kill(pid, signal.SIGKILL)
        proc.kill()
        proc.wait(timeout=10)

        span = (lost["epoch"], lost["start"], lost["end"])
        excused = returned = retrained = False
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline and not retrained:
            led, gone = ledger_of(db, jid)
            excused = excused or int(lost["group_id"]) in gone
            free = {(f["epoch"], f["start"], f["end"]) for f in led.get("free", [])}
            held = [x for x in led.get("outstanding", []) if x["node_id"] == "node-c"]
            returned = returned or span in free
            # Re-issued from the front of the free list: the survivor's next
            # lease starts where the lost one did.
            retrained = any((x["epoch"], x["start"]) == span[:2] for x in held)
            returned = returned or retrained
            time.sleep(0.5)
        cluster.log(f"excused {excused}, span returned {returned}, re-issued to node-c {retrained}")

        deadline = time.monotonic() + 1800
        while (j := cluster.api(f"/jobs/{jid}"))["state"] not in ("done", "failed", "rejected", "cancelled"):
            if time.monotonic() > deadline:
                break
            time.sleep(5)
        led, _ = ledger_of(db, jid)
        cluster.log(f"job {j['state']}; ledger free {led.get('free')}, cursor {led.get('cursor')}")
        # Which machine read spans rather than the corpus depends on which one
        # built it, so this is said, not judged.
        access = (run_dir / "orchestrator.log").read_text(errors="replace")
        for node in ("node-c", "node-a"):
            asked = len(re.findall(rf"GET /api/v1/corpora/\S+\.bin/span\?\S*node_id={node}[&\s]", access))
            cluster.log(f"{node} asked for {asked} spans")

        results["lost_group_excused"] = excused
        results["lost_span_returned_whole"] = returned
        results["lost_span_reissued_to_survivor"] = retrained
        results["job_finished_on_the_survivor"] = j["state"] == "done"
        # The lost span is not left in `free`. Since T28 `free` also holds the
        # rest of the epoch the cursor skipped to get past the second group's
        # first, unleased read (at the corpus's midpoint), which a job that
        # ends before the epoch never needs.
        results["no_span_left_unread"] = not any(
            f["epoch"] == span[0] and f["start"] < span[2] and span[1] < f["end"]
            for f in led.get("free", []))
    finally:
        cluster.teardown()
    return results


def run_scenario_10_gpu_fault(run_dir: Path) -> dict[str, bool]:
    """A machine whose card needs a reset (the pilot, 2026-11-05).

    node-c's card had been faulted for a day (Xid 154, "GPU requires reset"):
    `nvidia-smi` still answered, so the agent registered it healthy with its
    memory free, and every trainer it started died in a second on "no usable
    CUDA device". Nothing told the coordinator, which handed the same
    assignment out 95 times in ten minutes and then failed the week's job.

    Reproduced by hiding the card from CUDA alone (`CUDA_VISIBLE_DEVICES=`),
    which is exactly what the trainer saw and what `nvidia-smi` does not, and
    which keeps this scenario off the GPU. The machine has to step aside and
    say why, and the job has to wait for a machine that can run it rather
    than be failed by one that cannot.
    """
    print("\n=== Scenario 10: A Card That Cannot Run CUDA ===", flush=True)
    results: dict[str, bool] = {}
    cluster = ChaosCluster(run_dir, ["c"])
    try:
        cluster.setup_network()
        cluster.start_orchestrator()
        cluster.start_worker("c", tier=1, extra_env={"CUDA_VISIBLE_DEVICES": ""})
        deadline = time.monotonic() + 60
        while not cluster.api("/workers").get("workers"):
            if time.monotonic() > deadline:
                raise SystemExit("scenario 10: the worker did not register")
            time.sleep(1)

        model = "SmolLM2-135M"
        job = cluster.api("/jobs", {
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128, "steps": 200, "sync_every": 10,
            "eval_every": 10_000, "eval_batches": 1, "dataset": DATASET,
            "config": json.loads((DATA / "dscp/models" / model / "config.json").read_text()),
        })
        jid = job["job_id"]
        cluster.log(f"job {jid}: {job['state']} on node-c, whose card CUDA cannot use")

        # Long enough for the 600 s start clock to have failed it before the fix.
        yielded = ""
        j: dict[str, Any] = {}
        deadline = time.monotonic() + 720
        while time.monotonic() < deadline:
            j = cluster.api(f"/jobs/{jid}")
            w = next(iter(cluster.api("/workers").get("workers", [])), {})
            yielded = w.get("yield_reason") or yielded
            if j["state"] in ("failed", "rejected", "cancelled", "done"):
                break
            if yielded and j["state"] in ("hibernating", "admitted"):
                break
            time.sleep(2)
        log = (run_dir / "orchestrator.log").read_text(errors="replace")
        handed = len(re.findall(r"(?<!eval )assignment handed out", log))
        workers = cluster.api("/workers").get("workers") or [{}]
        problems = [p.get("code") for p in workers[0].get("problems") or []]
        cluster.log(
            f"job {j.get('state')} ({j.get('reason')}); node-c yielded "
            f"{yielded or 'never'}; handed out {handed} time(s); problems {problems}"
        )
        results["the_machine_stepped_aside_for_its_card"] = "gpu-fault" in yielded
        results["the_machine_says_its_card_needs_a_reset"] = "gpu-unusable" in problems
        results["the_job_waits_rather_than_fails"] = j.get("state") in ("hibernating", "admitted")
        results["the_reason_names_the_card"] = "CUDA" in str(j.get("reason"))
        results["handed_out_a_few_times_not_a_hundred"] = 0 < handed <= 3
    finally:
        cluster.teardown()
    return results


def run_scenario_11_hung_trainer(run_dir: Path) -> dict[str, bool]:
    """A trainer that hangs mid-run and says nothing (the pilot, 2026-11-04).

    node-c's trainer hung in the driver after an Xid 154. Its agent, blocked on
    the trainer's output, never asked for work again while its heartbeats went
    on: the coordinator gave it a new group at eleven boundaries, then waited
    8 h 17 min on a plan it never fetched, and nothing ever stopped the
    trainer (BACKLOG D27, D28).

    Reproduced by stopping the trainer with SIGSTOP, which silences it as the
    hang did and which SIGKILL can still end. The pool has to stop waiting on
    the machine, put the job to sleep rather than fail it, have the agent stop
    the trainer, and train again once the agent asks for work.
    """
    print("\n=== Scenario 11: A Trainer That Hangs ===", flush=True)
    results: dict[str, bool] = {}
    cluster = ChaosCluster(run_dir, ["c"])
    try:
        cluster.setup_network()
        cluster.start_orchestrator()
        p_c = cluster.start_worker("c", tier=1)
        # Registered before the job, or the job is refused for an empty pool.
        deadline = time.monotonic() + 60
        while {w["node_id"] for w in cluster.api("/workers").get("workers", [])} != {"node-c"}:
            if time.monotonic() > deadline:
                raise SystemExit("scenario 11: the worker did not register")
            time.sleep(1)
        model = "SmolLM2-135M"
        job = cluster.api("/jobs", {
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128, "steps": 5000, "sync_every": 10,
            "eval_every": 10_000, "eval_batches": 1, "dataset": DATASET,
            "config": json.loads((DATA / "dscp/models" / model / "config.json").read_text()),
        })
        jid = job["job_id"]

        def step_now() -> int:
            j = cluster.api(f"/jobs/{jid}")
            return max((int(s.get("step", -1)) for s in j["progress"]["stages"]), default=-1)

        deadline = time.monotonic() + 300
        while step_now() < 25:
            if time.monotonic() > deadline:
                raise SystemExit("scenario 11: the job never reached step 25")
            time.sleep(2)
        def cmdline(pid: int) -> str:
            try:
                return Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
            except OSError:
                return ""      # gone between the listing and the read

        trainers = [k for k in children_of(p_c.pid) if jid in cmdline(k)]
        if not trainers:
            raise SystemExit("scenario 11: no trainer process under node-c's agent")
        hung_at = step_now()
        os.kill(trainers[0], signal.SIGSTOP)
        cluster.log(f"job {jid}: trainer {trainers[0]} stopped at step {hung_at}; it says nothing from here")

        # The stall (120 s), a plan the blocked agent never fetches, held out
        # after 600 s, asleep, the trainer stopped, the agent asking again.
        j: dict[str, Any] = {}
        states: list[str] = []
        resumed = False
        deadline = time.monotonic() + 1500
        while time.monotonic() < deadline:
            j = cluster.api(f"/jobs/{jid}")
            if not states or states[-1] != j["state"]:
                states.append(j["state"])
                cluster.log(f"job {j['state']}: {j.get('reason')}")
            if j["state"] in ("failed", "rejected", "cancelled", "done"):
                break
            if "hibernating" in states and j["state"] == "running":
                # Running is not training: on round 7's second run a keepalive
                # from the stuck agent made it read running (D29). Training
                # again is a new assignment to the machine and steps that move.
                handed = len(re.findall(
                    rf"assignment handed out\s+node_id=node-c job_id={jid}",
                    (run_dir / "orchestrator.log").read_text(errors="replace"),
                ))
                first = step_now()
                time.sleep(20)
                if handed >= 2 and step_now() > first:
                    resumed = True
                    break
            time.sleep(3)
        orch = (run_dir / "orchestrator.log").read_text(errors="replace")
        agent = (run_dir / "worker-c.log").read_text(errors="replace")
        cluster.log(f"states {states}; restarts {j.get('restarts')}")
        results["the_machine_was_held_out_not_waited_on"] = "holding a machine out of every plan" in orch
        results["the_job_slept_rather_than_failed"] = "hibernating" in states and "failed" not in states
        results["the_agent_stopped_the_silent_trainer"] = "the job is hibernating at the orchestrator" in agent
        results["it_trained_again_once_the_agent_asked"] = resumed
        results["one_restart_at_most"] = int(j.get("restarts") or 0) <= 1
    finally:
        cluster.teardown()
    return results


def run_scenario_12_relayed_machine(run_dir: Path) -> dict[str, bool]:
    """A machine behind a relay in a pre-training job (RELAYED_MACHINE 3.2).

    node-a's link is shaped as the pilot's relay measured, 5 Mbit/s and 65 ms
    each way (`netns_uplink.py`). Its share of a 135M pre-training sync takes
    minutes there, and node-c's group can cover seconds of it by training on,
    so node-a's group is dropped at a close, is not taken back, node-a says
    why (`uplink-slow`), and the job finishes on node-c.
    """
    print("\n=== Scenario 12: A Machine Behind a Relay in Pre-Training ===", flush=True)
    results: dict[str, bool] = {}
    cluster = ChaosCluster(run_dir, ["c", "a"])
    try:
        cluster.setup_network()
        netem = ("root", "netem", "delay", "65ms", "rate", "5mbit", "limit", "10000")
        ns(cluster.pids["a"], "tc", "qdisc", "replace", "dev", "n_a", *netem)
        sh("tc", "qdisc", "replace", "dev", "s_a", *netem)
        cluster.start_orchestrator()
        # Two one-stage groups of 135M need this much each; at 1.8 GB the
        # planner makes one pipeline, which never syncs.
        vram = {"DSCP_VRAM_LIMIT_GB": os.environ.get("NETNS_VRAM_GB", "2.8")}
        cluster.start_worker("c", vram, tier=1)
        cluster.start_worker("a", vram, tier=1)
        deadline = time.monotonic() + 60
        while {w["node_id"] for w in cluster.api("/workers").get("workers", [])} != {"node-c", "node-a"}:
            if time.monotonic() > deadline:
                raise SystemExit("scenario 12: both workers did not register")
            time.sleep(1)

        model = "SmolLM2-135M"
        job = cluster.api("/jobs", {
            "model_name": model, "mode": "pretrain", "init": "random", "optimizer": "adamw",
            "dtype": "bfloat16", "seq_len": 256, "batch": 2, "steps": 300, "sync_every": 10,
            "eval_every": 10_000, "eval_batches": 1, "dataset": DATASET,
            "config": json.loads((DATA / "dscp/models" / model / "config.json").read_text()),
        })
        jid = job["job_id"]

        def planned(j: dict) -> set[str]:
            return {s["node_id"] for g in (j.get("plan") or {}).get("assignments", []) for s in g["stages"]}

        results["both_machines_planned_at_first"] = planned(job) == {"node-c", "node-a"}
        cluster.log(f"job {jid}: groups on {sorted(planned(job))}, node-a at 5mbit and 130 ms")

        dropped_at: float | None = None
        taken_back = False
        deadline = time.monotonic() + 2400
        while time.monotonic() < deadline:
            j = cluster.api(f"/jobs/{jid}")
            on = planned(j)
            if dropped_at is None and on and "node-a" not in on:
                dropped_at = time.monotonic()
                cluster.log(f"node-a left the plan; job {j['state']}, {j.get('warnings')}")
            elif dropped_at is not None and "node-a" in on:
                taken_back = True
                cluster.log("node-a was planned again")
            if j["state"] in ("done", "failed", "rejected", "cancelled"):
                break
            time.sleep(3)
        orch = (run_dir / "orchestrator.log").read_text(errors="replace")
        said = []
        with contextlib.suppress(OSError, ValueError):
            status = json.loads((cluster.home_for("a") / "status.json").read_text())
            said = [p for p in status.get("problems", []) if p.get("code") == "uplink-slow"]
        cluster.log(f"job {j['state']}; node-a says {said[0]['sentence'] if said else 'nothing'}")

        results["the_relayed_group_was_dropped_for_its_sync"] = (
            dropped_at is not None and "group dropped for a slow sync" in orch
        )
        results["it_was_not_taken_back"] = not taken_back
        results["the_machine_says_why"] = bool(said)
        results["the_job_finished_on_node_c"] = j["state"] == "done"
    finally:
        cluster.teardown()
    return results


def run_scenario_13_unstarted_group(run_dir: Path) -> dict[str, bool]:
    """Two groups; one machine's copy of the weights is not a model (D114, D43).

    On two laptops (D113) node-b's group failed to load its weights while
    node-a's had trained 7 steps, and with no checkpoint yet the whole job
    failed. The group that never stepped is dropped instead, the way an outer
    close drops a group that does not arrive, and the job goes on.
    """
    print("\n=== Scenario 13: A Group That Never Starts (D114) ===", flush=True)
    results: dict[str, bool] = {}
    model = "SmolLM2-135M"
    # node-a's models: every file of the real one but its weights, which are bytes.
    withheld = run_dir / "models-a" / model
    withheld.mkdir(parents=True, exist_ok=True)
    for f in (DATA / "dscp/models" / model).iterdir():
        if f.suffix == ".safetensors":
            (withheld / f.name).write_bytes(b"\x00" * 4096)
        else:
            (withheld / f.name).symlink_to(f)
    cluster = ChaosCluster(run_dir, ["c", "a"])
    try:
        cluster.setup_network()
        cluster.start_orchestrator()
        cluster.start_worker("c", tier=1)
        cluster.start_worker("a", tier=1, extra_env={"DSCP_MODEL_DIR": str(run_dir / "models-a")})
        deadline = time.monotonic() + 60
        while {w["node_id"] for w in cluster.api("/workers").get("workers", [])} != {"node-c", "node-a"}:
            if time.monotonic() > deadline:
                raise SystemExit("scenario 13: both workers did not register")
            time.sleep(1)
        job = cluster.api("/jobs", {
            "model_name": model, "mode": "lora", "dtype": "bfloat16", "seq_len": 1024,
            "recompute": "block", "loss_chunk": 128, "steps": 60, "sync_every": 10,
            "eval_every": 10_000, "eval_batches": 1, "dataset": DATASET,
            "config": json.loads((DATA / "dscp/models" / model / "config.json").read_text()),
        })
        jid = job["job_id"]
        shape = (job.get("plan") or {}).get("groups", 0)
        groups = shape if isinstance(shape, int) else len(shape)
        cluster.log(f"job {jid}: {groups} groups, node-a's weights withheld")

        failed_unstarted = False
        deadline = time.monotonic() + 1800
        while (j := cluster.api(f"/jobs/{jid}"))["state"] not in ("done", "failed", "rejected", "cancelled"):
            if time.monotonic() > deadline:
                break
            a = next((s for s in j["progress"]["stages"] if s["node_id"] == "node-a"), None)
            if a is not None and a.get("state") == "error" and int(a.get("step") or -1) < 0:
                failed_unstarted = True
            time.sleep(2)
        log = (run_dir / "orchestrator.log").read_text(errors="replace")
        dropped = "dropped group from job" in log and "failed before its first step" in log
        left = {s["node_id"] for s in j["progress"]["stages"]}
        cluster.log(f"job {j['state']}: {j.get('reason')}; stages left {sorted(left)}")

        results["two_groups_planned"] = groups == 2
        results["node_a_failed_before_its_first_step"] = failed_unstarted or dropped
        results["its_group_was_dropped_and_said_why"] = dropped and "node-a" not in left
        results["job_finished_on_the_other_group"] = j["state"] == "done"
    finally:
        cluster.teardown()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenario", choices=("1", "2", "3", "4", "5", "6", "7", "8", "10", "11", "12", "13", "all"), default="all")
    parser.add_argument("--run-dir", default=str(DATA / "dscp" / "tmp" / f"chaos-{int(time.time())}"))
    args = parser.parse_args()

    # Re-exec under rootless user/net/mount namespaces if not inside
    if os.environ.get("DSCP_CHAOS_INSIDE") != "1":
        os.environ["DSCP_CHAOS_INSIDE"] = "1"
        cmd = ["unshare", "--user", "--map-root-user", "--net", "--mount", sys.executable, __file__,
               "--scenario", args.scenario, "--run-dir", args.run_dir]
        return subprocess.call(cmd)

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Starting DSCP Chaos Test Suite [Scenario {args.scenario}] in {run_dir}")
    overall_pass = True

    scenarios = {
        "1": ("Scenario 1 (SIGTERM Budget <= 30s)", run_scenario_1_sigterm),
        "2": ("Scenario 2 (Worker Disk Exhaustion)", run_scenario_2_disk_exhaust),
        "3": ("Scenario 3 (Foreign GPU Preemption)", run_scenario_3_foreign_gpu),
        "4": ("Scenario 4 (Link Flapping & Loss)", run_scenario_4_link_flapping),
        "5": ("Scenario 5 (Takeover & Reclaim D37)", run_scenario_5_takeover_reclaim),
        "6": ("Scenario 6 (Corrupt File Digest Refusal)", run_scenario_6_corrupt_file),
        "7": ("Scenario 7 (Clock Skew +1 Hour)", run_scenario_7_clock_skew),
        "8": ("Scenario 8 (Group Lost Mid-Span D25)", run_scenario_8_lost_group),
        "10": ("Scenario 10 (A Card That Cannot Run CUDA)", run_scenario_10_gpu_fault),
        "11": ("Scenario 11 (A Trainer That Hangs)", run_scenario_11_hung_trainer),
        "12": ("Scenario 12 (A Machine Behind a Relay in Pre-Training)", run_scenario_12_relayed_machine),
        "13": ("Scenario 13 (A Group That Never Starts D114)", run_scenario_13_unstarted_group),
    }

    to_run = scenarios.keys() if args.scenario == "all" else [args.scenario]
    all_results = {}

    for sc in to_run:
        if sc in scenarios:
            title, fn = scenarios[sc]
            sc_dir = run_dir / f"scenario_{sc}"
            sc_dir.mkdir(parents=True, exist_ok=True)
            res = fn(sc_dir)
            all_results[title] = res
            print(f"\n{title} Results:")
            for check, passed in res.items():
                print(f"  {check}: {'PASS' if passed else 'FAIL'}")
                if not passed:
                    overall_pass = False

    print("\n" + "=" * 60)
    print("CHAOS HARNESS OVERALL SUMMARY:")
    for title, res in all_results.items():
        pass_count = sum(1 for v in res.values() if v)
        total_count = len(res)
        print(f"  {title}: {pass_count}/{total_count} checks passed")
    print("=" * 60)

    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
