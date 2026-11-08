#!/usr/bin/env python3
"""A gigabit switch on one laptop: where an outer step's time goes on a wire.

    uv run scripts/ops/netns_switch.py [--groups 2 3 4] [--params 362000000]
                                       [--rate 1gbit] [--codec none|int8]

`research/WIRED_LINKS.md` §5 argues that on a switch the outer step is bounded
by the orchestrator's one port, because every group's shard goes up it and every
group's average comes back down it: `2 x G x shard` bytes through one link,
against `2 x shard x (G-1)/G` per port if the groups averaged among themselves.
ROADMAP gates a peer-to-peer outer sync on a switched bench measuring exactly
that. This is the bench, in software.

**The switch.** A bridge, and one network namespace per machine joined to it by
a veth, rootless (`unshare --user --map-root-user --net`). Each veth is shaped
with `tbf` in both directions, so every machine has a full-duplex port of
`--rate` and the bridge itself is not a limit: what an unmanaged gigabit switch
is. The kernel loads `sch_tbf` for an unprivileged namespace on demand.

**Two measurements, same switch, same bytes.**

- `hub`: the real orchestrator on one machine and G groups on the others, each
  uploading a real-sized shard to the real endpoint at the same moment and then
  fetching its average back, which is what a trainer's supervisor does. The
  window is from the uploads starting to the last download landing, and it
  includes the orchestrator's averaging.
- `peer`: the same G machines exchanging what a reduce-scatter and an
  all-gather would move among themselves - each sends `shard/G` to every other,
  then does it again - with no arithmetic. That is the network half of a peer
  outer sync, measured before one is built.

The shards are written in the layout a trainer uploads (bf16, or int8 with a
bf16 scale per 32 values, D34) and named by the job's layers, so the orchestrator
slices and serves the whole model back. No GPU and no torch.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NET = "10.77.0"
PORT = 8123
PEER_PORT = 47700
LAYERS = 24
PER_TENSOR = 1 << 20      # values per tensor; the count is what the orchestrator loops over


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def ns(pid: int, *cmd: str) -> str:
    return sh("nsenter", "-t", str(pid), "-n", *cmd)


# -- the shard ----------------------------------------------------------------

def write_shard(path: Path, params: int, codec: str) -> int:
    """A shard of about `params` values over `LAYERS` layers, streamed to disk.

    bf16, or what `_recode` sends at int8: each tensor as I8 and `name~scale` in
    bf16, one scale per 32 values (`daemon/net/codec.py`). The values are all
    the same; averaging identical shards costs what averaging different ones
    does, and the bytes are the point.
    """
    per_layer = max(1, params // (LAYERS * PER_TENSOR))
    entries: list[tuple[str, str, int, bytes]] = []
    half = struct.pack("<H", 0x3F00)          # 0.5 in bf16
    for i in range(LAYERS):
        for k in range(per_layer):
            name = f"model.layers.{i}.mlp.w{k}.weight"
            if codec == "int8":
                entries.append((name, "I8", PER_TENSOR, b"\x40"))
                entries.append((name + "~scale", "BF16", PER_TENSOR // 32, half))
            else:
                entries.append((name, "BF16", PER_TENSOR, half))
    entries.sort()
    width = {"BF16": 2, "I8": 1}
    header, offset = {}, 0
    for name, dtype, n, _ in entries:
        header[name] = {"dtype": dtype, "shape": [n],
                        "data_offsets": [offset, offset + n * width[dtype]]}
        offset += n * width[dtype]
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((-len(raw)) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for _, _dtype, n, unit in entries:
            f.write(unit * n)
    return path.stat().st_size


# -- one machine's side, run inside its namespace ------------------------------

def client_hub(args: argparse.Namespace) -> int:
    """Upload this group's shard at `--at`, then poll for its average."""
    base = f"http://{NET}.1:{PORT}/api/v1/jobs/{args.job}/sync/0?node_id={args.node}"
    size = os.path.getsize(args.shard)
    time.sleep(max(0.0, args.at - time.time()))
    t0 = time.time()
    with open(args.shard, "rb") as f:
        req = urllib.request.Request(base, data=f, method="POST")
        req.add_header("content-type", "application/octet-stream")
        req.add_header("content-length", str(size))
        with urllib.request.urlopen(req, timeout=1800) as r:
            r.read()
    up = time.time()
    got = 0
    while True:
        try:
            with urllib.request.urlopen(base, timeout=1800) as r:
                if r.status == 200:
                    while block := r.read(1 << 20):
                        got += len(block)
                    break
        except urllib.error.HTTPError as exc:
            if exc.code != 202:
                raise
        time.sleep(0.25)
    print(json.dumps({"node": args.node, "start": t0, "up": up, "down": time.time(),
                      "sent": size, "got": got}))
    return 0


def client_peer(args: argparse.Namespace) -> int:
    """Send `--chunk` bytes to every other machine, twice, receiving the same.

    Two rounds because a peer outer sync is two: a reduce-scatter (every group
    hands each owner its share) and an all-gather (each owner hands back the
    average of its share). Each round is all-to-all, which on a switch moves
    what a ring does per port in fewer hops.
    """
    me, peers, chunk = args.index, [p for p in range(args.groups) if p != args.index], args.chunk
    srv = socket.create_server((f"{NET}.{10 + me}", PEER_PORT), backlog=args.groups)
    block = b"\0" * (1 << 20)
    marks = {}

    def drain(conn: socket.socket) -> None:
        buf = bytearray(1 << 20)
        left = chunk
        while left:
            n = conn.recv_into(buf, min(len(buf), left))
            if not n:
                raise ConnectionError("short read")
            left -= n
        conn.sendall(b"k")
        conn.close()

    def send(peer: int) -> None:
        for _ in range(100):
            try:
                s = socket.create_connection((f"{NET}.{10 + peer}", PEER_PORT), timeout=60)
                break
            except OSError:
                time.sleep(0.1)
        left = chunk
        while left:
            n = min(len(block), left)
            s.sendall(block[:n])
            left -= n
        s.recv(1)
        s.close()

    time.sleep(max(0.0, args.at - time.time()))
    marks["start"] = time.time()
    for rnd in ("scatter", "gather"):
        threads = [threading.Thread(target=send, args=(p,)) for p in peers]
        for t in threads:
            t.start()
        # Every incoming stream drained at once, as a peer's own port would be.
        for _ in peers:
            conn, _ = srv.accept()
            threads.append(threading.Thread(target=drain, args=(conn,)))
            threads[-1].start()
        for t in threads:
            t.join()
        marks[rnd] = time.time()
    print(json.dumps({"node": me, **marks, "sent": 2 * chunk * len(peers)}))
    return 0


# -- the switch ------------------------------------------------------------------

def build(names: list[str], rate: str) -> dict[str, int]:
    """One namespace per name, each on bridge `sw` through a shaped veth."""
    sh("ip", "link", "set", "lo", "up")
    sh("ip", "link", "add", "sw", "type", "bridge")
    sh("ip", "link", "set", "sw", "up")
    pids = {n: subprocess.Popen(["unshare", "--net", "sleep", "infinity"]).pid for n in names}
    time.sleep(0.3)
    for i, name in enumerate(names):
        pid = pids[name]
        port, nic = f"s{name}", f"n{name}"
        sh("ip", "link", "add", port, "type", "veth", "peer", "name", nic)
        sh("ip", "link", "set", nic, "netns", str(pid))
        sh("ip", "link", "set", port, "master", "sw", "up")
        ns(pid, "ip", "link", "set", "lo", "up")
        ns(pid, "ip", "addr", "add", f"{NET}.{1 if name == 'hub' else 10 + i - 1}/24", "dev", nic)
        ns(pid, "ip", "link", "set", nic, "up")
        # Both directions: the machine's egress on its own end, its ingress as
        # the switch port's egress. `burst` must hold a GSO super-packet.
        for dev, where in ((port, None), (nic, pid)):
            cmd = ("tc", "qdisc", "add", "dev", dev, "root", "tbf", "rate", rate,
                   "burst", "256kb", "latency", "100ms")
            ns(where, *cmd) if where else sh(*cmd)
    return pids


def counters(names: list[str]) -> dict[str, tuple[int, int]]:
    """Bytes each switch port carried: (towards the machine, from it)."""
    # From `ip`, not /sys: sysfs still shows the namespace it was mounted in.
    out = {}
    for n in names:
        stats = json.loads(sh("ip", "-j", "-s", "link", "show", "dev", f"s{n}"))[0]["stats64"]
        out[n] = (stats["tx"]["bytes"], stats["rx"]["bytes"])
    return out


def spawn(pid: int, *extra: str) -> subprocess.Popen:
    return subprocess.Popen(["nsenter", "-t", str(pid), "-n", sys.executable, __file__, *extra],
                            stdout=subprocess.PIPE, text=True, cwd=REPO)


def run_hub(pids: dict[str, int], g: int, shard: Path, work: Path, codec: str) -> dict:
    db = work / f"hub-{g}.db"
    log = open(work / f"orchestrator-{g}.log", "w")  # noqa: SIM115 - closed below
    orch = subprocess.Popen(
        ["nsenter", "-t", str(pids["hub"]), "-n", sys.executable,
         str(REPO / "scripts/ops/orchestrator.py"), "--host", "0.0.0.0", "--port", str(PORT),
         "--db", str(db)],
        stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env={**os.environ, "DSCP_LOAD_MODEL": "0"},
    )
    names = [f"g{i}" for i in range(g)]
    try:
        # The orchestrator is reached from the bridge's own namespace, which has
        # no address on the switch: control goes through the hub's namespace.
        for _ in range(120):
            try:
                ns(pids["hub"], "curl", "-sf", f"http://127.0.0.1:{PORT}/health")
                break
            except subprocess.CalledProcessError:
                time.sleep(0.5)
        def call(path: str, body: dict) -> dict:
            out = ns(pids["hub"], "curl", "-sf", "-H", "content-type: application/json",
                     "-d", json.dumps(body), f"http://127.0.0.1:{PORT}/api/v1{path}")
            return json.loads(out)
        for n in names:
            call("/workers/register", {"node_id": n, "tier": 1, "vram_free_gb": 24.0,
                                       "vram_total_gb": 24.0, "tflops": 30.0})
        job = call("/jobs", {
            "model_name": "bench", "seq_len": 256, "dtype": "bfloat16", "sync_every": 20,
            "sync_codec": codec,
            "config": {"model_type": "llama", "num_hidden_layers": LAYERS, "hidden_size": 512,
                       "intermediate_size": 1024, "num_attention_heads": 8,
                       "num_key_value_heads": 8, "vocab_size": 32000,
                       "max_position_embeddings": 2048, "rms_norm_eps": 1e-5,
                       "torch_dtype": "bfloat16"},
        })["job_id"]
        before = counters(["hub", *names])
        at = time.time() + 2
        procs = [spawn(pids[n], "--client-hub", "--job", job, "--node", n,
                       "--shard", str(shard), "--at", str(at)) for n in names]
        rows = [json.loads(p.communicate()[0].strip().splitlines()[-1]) for p in procs]
        after = counters(["hub", *names])
    finally:
        orch.terminate()
        orch.wait(timeout=30)
        log.close()
        for leftover in work.glob(f"hub-{g}*"):
            shutil.rmtree(leftover) if leftover.is_dir() else leftover.unlink()
    port = {n: (after[n][0] - before[n][0], after[n][1] - before[n][1]) for n in after}
    return {
        "window_s": max(r["down"] for r in rows) - at,
        "uploads_s": max(r["up"] for r in rows) - at,
        "got_mb": sum(r["got"] for r in rows) / 1e6,
        "hub_port_gb": sum(port["hub"]) / 1e9,
        "group_port_gb": max(sum(port[n]) for n in names) / 1e9,
    }


def run_peer(pids: dict[str, int], g: int, shard_bytes: int) -> dict:
    names = [f"g{i}" for i in range(g)]
    chunk = shard_bytes // g
    before = counters(names)
    at = time.time() + 2
    procs = [spawn(pids[n], "--client-peer", "--index", str(i), "--groups", str(g),
                   "--chunk", str(chunk), "--at", str(at)) for i, n in enumerate(names)]
    rows = [json.loads(p.communicate()[0].strip().splitlines()[-1]) for p in procs]
    after = counters(names)
    return {
        "window_s": max(r["gather"] for r in rows) - at,
        "group_port_gb": max(sum(after[n]) - sum(before[n]) for n in names) / 1e9,
    }


def inside(args: argparse.Namespace) -> int:
    names = ["hub", *[f"g{i}" for i in range(max(args.groups))]]
    pids = build(names, args.rate)
    root = Path(args.scratch)
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="switch-", dir=str(root)))
    try:
        shard = work / "shard.safetensors"
        size = write_shard(shard, args.params, args.codec)
        # What the shaping really gives, so every prediction below uses a
        # measured rate rather than the nominal one.
        probe = run_peer(pids, 2, 2 * 256 << 20)
        rate = 2 * (256 << 20) / probe["window_s"] / 1e6
        print(f"switch: {len(names)} ports at {args.rate}; one port carries "
              f"{rate:.0f} MB/s each way, measured")
        print(f"shard: {size / 1e6:.0f} MB ({args.codec}), {args.params / 1e6:.0f}M values\n")
        print("  G   hub window  of which uploads  hub port   predicted bytes-only   "
              "peer window  peer port   hub/peer")
        rows = []
        for g in args.groups:
            hub = run_hub(pids, g, shard, work, args.codec)
            peer = run_peer(pids, g, size)
            predicted = 2 * g * size / (rate * 1e6)
            rows.append({"groups": g, "shard_mb": size / 1e6, "rate_mb_s": rate,
                         "hub": hub, "peer": peer, "hub_bytes_only_s": predicted})
            print(f"  {g}   {hub['window_s']:9.1f}s  {hub['uploads_s']:15.1f}s  "
                  f"{hub['hub_port_gb']:6.2f} GB  {predicted:19.1f}s   "
                  f"{peer['window_s']:9.1f}s  {peer['group_port_gb']:6.2f} GB  "
                  f"{hub['window_s'] / peer['window_s']:7.1f}x")
        print(json.dumps(rows))
        if args.out:
            Path(args.out).write_text(json.dumps(rows, indent=1))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        for pid in pids.values():
            os.kill(pid, signal.SIGTERM)
    return 0


# -- real workers: the peer sync against the hub ---------------------------------

# Where the models, corpora and run directories live: beside the checkout, unless
# DSCP_DATA says otherwise. A worktree sits one level further down
# (`New Volume/dscp-wt/<name>`), where `REPO.parent` holds none of them.
DATA = Path(os.environ.get("DSCP_DATA") or REPO.parent)


def call(path: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    """The orchestrator's API from the switch's own namespace (address .254)."""
    req = urllib.request.Request(
        f"http://{NET}.1:{PORT}/api/v1{path}", method="POST" if body is not None else "GET",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def until(what: str, check, timeout: float, every: float = 2.0):
    end = time.time() + timeout
    while time.time() < end:
        try:
            got = check()
            if got:
                return got
        except OSError:
            pass
        time.sleep(every)
    raise SystemExit(f"timed out waiting for {what}")


def home(run: Path, name: str) -> Path:
    """A throwaway worker home sharing the runtime and the models, copying nothing."""
    h = run / f"home-{name}"
    for d in ("adapters", "data", "datasets", "logs", "tmp"):
        (h / d).mkdir(parents=True, exist_ok=True)
    for d in ("bin", "runtime"):
        (h / d).symlink_to(DATA / "dscp" / d)
    (h / "models").symlink_to(run / "models")
    return h


def shallow(run: Path, base: str, layers: int) -> tuple[str, dict]:
    """`base` cut to its first `layers` layers, in the run's own models directory.

    Three groups of a whole model have to share one 6 GB card, and pre-training
    keeps Adam's two moments beside every weight: SmolLM2-135M needs more than
    a third of it. Everything but `config.json` is a link to the real model.
    """
    src = DATA / "dscp" / "models" / base
    name = f"{base}-L{layers}"
    dst = run / "models" / name
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.name != "config.json" and not f.name.endswith(".safetensors"):
            (dst / f.name).symlink_to(f)
    config = {**json.loads((src / "config.json").read_text()), "num_hidden_layers": layers}
    (dst / "config.json").write_text(json.dumps(config))
    return name, config


def sync_lines(log: Path, job_id: str) -> dict[str, list[float]]:
    """Each outer step this worker carried, by path, with its time where known."""
    peer, hub, fell = [], [], 0
    for line in log.read_text(errors="replace").splitlines():
        if "applied among" in line:
            peer.append(float(line.split(" in ", 1)[1].split("s")[0]))
        elif "outer sync" in line and "applied (" in line:
            hub.append(0.0)
        elif "among peers failed" in line:
            fell += 1
    return {"peer_s": peer, "hub": hub, "fell_back": fell}


def waits(job: dict) -> dict[str, float]:
    """Each stage's total barrier wait, as the trainers reported it (D35)."""
    stages = (job.get("progress") or {}).get("stages") or []
    return {s.get("node_id"): round(float(s.get("sync_wait_s") or 0.0), 1) for s in stages}


def train(args: argparse.Namespace) -> int:
    names = ["hub", *[f"g{i}" for i in range(args.train_groups)]]
    pids = build(names, args.rate)
    sh("ip", "addr", "add", f"{NET}.254/24", "dev", "sw")
    run = DATA / "dscp" / "tmp" / f"switch-train-{int(time.time())}"
    run.mkdir(parents=True)
    procs: list[subprocess.Popen] = []
    worker = Path(args.worker)
    env = {**os.environ, "DSCP_LOAD_MODEL": "0"}
    model, config = shallow(run, "SmolLM2-135M", args.layers)
    try:
        olog = open(run / "orchestrator.log", "w")  # noqa: SIM115 - lives with the process
        procs.append(subprocess.Popen(
            ["nsenter", "-t", str(pids["hub"]), "-n", sys.executable,
             str(REPO / "scripts/ops/orchestrator.py"), "--host", "0.0.0.0",
             "--port", str(PORT), "--db", str(run / "orchestrator.db")],
            stdout=olog, stderr=subprocess.STDOUT, cwd=REPO, env=env))
        until("the orchestrator", lambda: call("/workers") is not None, 60)
        for n in names[1:]:
            wenv = {**env, "DSCP_HOME": str(home(run, n)), "DSCP_NODE_ID": f"sw-{n}",
                    "DSCP_ORCHESTRATOR": f"http://{NET}.1:{PORT}", "DSCP_TIER": "1",
                    "DSCP_REPO": str(REPO), "DSCP_GUARD": "0",
                    # The veth is not a physical NIC, so it is named as the cable.
                    "DSCP_WIRED_IFACES": f"n{n}", "DSCP_VRAM_LIMIT_GB": args.vram}
            log = open(run / f"worker-{n}.log", "w")  # noqa: SIM115
            procs.append(subprocess.Popen(
                ["nsenter", "-t", str(pids[n]), "-n", str(worker), "agent"],
                env=wenv, stdout=log, stderr=subprocess.STDOUT, cwd=REPO))
        nodes = {f"sw-{n}" for n in names[1:]}

        def island() -> bool:
            links = call("/workers/links")["links"]
            fast = {(x["src"], x["dst"]) for x in links if x["mb_s"] >= 60}
            return all((a, b) in fast or (b, a) in fast
                       for a in nodes for b in nodes if a < b)
        until("every worker to register", lambda: nodes <= {
            w["node_id"] for w in call("/workers").get("workers", [])}, 120)
        until("the links to be measured as one island", island, 300, 5)
        print(f"switch: {len(names) - 1} workers on {args.rate}, one wired island", flush=True)

        body = {"model_name": model, "dtype": "bfloat16", "steps": args.steps,
                "seq_len": 256, "batch": 2, "mode": "pretrain", "init": "random",
                "optimizer": "adamw", "sync_every": args.sync_every,
                "config": config}
        results = {}
        for arm in args.arms:
            job = call("/jobs", {**body, "sync_path": arm})
            jid = job["job_id"]
            plan = job.get("plan") or {}
            print(f"  {arm}: job {jid} {job['state']} groups={plan.get('groups')} "
                  f"stages/group={plan.get('stages_per_group')}", flush=True)
            if (plan.get("groups") or 0) < 2:
                # One group has nothing to average: the run would pass while
                # measuring nothing. Offer each worker more of the card.
                raise SystemExit(f"the {arm} job was planned as {plan.get('groups')} group(s); "
                                 "raise --vram so one worker holds the model")
            began = time.time()
            if args.drill:
                # A machine leaves the switch after the first peer step: its
                # cable is pulled, nothing is killed. The next step should fall
                # back to the hub and close over the machines still there.
                def pull(n=names[-1], log=run / f"worker-{names[1]}.log", t0=began) -> None:
                    until("the first peer step", lambda: "applied among" in log.read_text(
                        errors="replace"), args.timeout, 1)
                    ns(pids[n], "ip", "link", "set", f"n{n}", "down")
                    print(f"    pulled {n}'s cable at {time.time() - t0:.0f}s", flush=True)
                threading.Thread(target=pull, daemon=True).start()
            final = until(f"the {arm} job", lambda j=jid: (
                lambda x: x if x["state"] in ("done", "failed", "rejected", "cancelled") else None
            )(call(f"/jobs/{j}")), args.timeout, 5)
            per = {n: sync_lines(run / f"worker-{n}.log", jid) for n in names[1:]}
            results[arm] = {
                "job_id": jid, "state": final["state"], "reason": final.get("reason"),
                "dropped": (final.get("sync") or {}).get("excused_groups"), "wall_s": round(time.time() - began, 1),
                "outer_steps": (final.get("sync") or {}).get("outer_step"),
                "groups": plan.get("groups"), "workers": per, "sync_wait_s": waits(final),
                "held_out": {g: (v.get("points") or [{}])[-1].get("loss") for g, v in
                             ((final.get("progress") or {}).get("eval_losses") or {}).items()},
            }
            peer_steps = [len(v["peer_s"]) for v in per.values()]
            print(f"    {final['state']} in {results[arm]['wall_s']}s, outer steps "
                  f"{results[arm]['outer_steps']}, peer steps per worker {peer_steps}, "
                  f"waits {results[arm]['sync_wait_s']}", flush=True)
        (run / "results.json").write_text(json.dumps(results, indent=1))
        print(json.dumps(results))
        print(f"run directory: {run}")
    finally:
        # Workers first (each stops its trainer on TERM), then the orchestrator,
        # so each can still say goodbye to it.
        for group in (procs[1:], procs[:1]):
            for proc in group:
                proc.terminate()
            for proc in group:
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
        for pid in pids.values():
            os.kill(pid, signal.SIGTERM)
        print(f"switch: {shed(run) / 1e9:.1f} GB of shards removed; logs kept", flush=True)
    return 0


def shed(run: Path) -> int:
    """Delete the run's checkpoints and syncs, keeping its logs and database.

    Two runs left 12.6 GB on the data partition (2026-11-08), and the bytes
    are no evidence: what a run showed is in its logs and `results.json`.
    The homes link the shared runtime and models in, so nothing linked is
    followed or removed.
    """
    freed = 0
    for top, _dirs, files in os.walk(run):
        for f in files:
            p = Path(top) / f
            if p.suffix == ".safetensors" and not p.is_symlink():
                freed += p.stat().st_size
                p.unlink()
    return freed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--params", type=int, default=362_000_000)
    ap.add_argument("--rate", default="1gbit")
    ap.add_argument("--codec", choices=("none", "int8"), default="none")
    ap.add_argument("--out", help="write the rows here as JSON")
    ap.add_argument("--scratch", default=str(DATA / "dscp" / "bench"),
                    help="shards and the database; real storage, not a tmpfs")
    # Real workers and trainers on the switch: the same job through the hub and
    # among peers (`docs/design/PEER_SYNC.md`, build step 4).
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--train-groups", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=["hub", "auto"])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--sync-every", type=int, default=10)
    ap.add_argument("--vram", default="1.9", help="GB each worker offers of the one card")
    ap.add_argument("--layers", type=int, default=8, help="SmolLM2-135M cut to this many layers")
    ap.add_argument("--drill", action="store_true", help="pull the last worker's cable after the first peer step")
    ap.add_argument("--timeout", type=float, default=1800)
    # Release, not debug: a debug build hashes a part at a fraction of a port's
    # speed, which is the number this scenario is for.
    ap.add_argument("--worker", default=str(
        DATA / "dscp/target/x86_64-unknown-linux-gnu/release/dscp-worker"))
    # One machine's side, started by the switch inside that machine's namespace.
    ap.add_argument("--client-hub", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--client-peer", action="store_true", help=argparse.SUPPRESS)
    for flag in ("--job", "--node", "--shard"):
        ap.add_argument(flag, help=argparse.SUPPRESS)
    ap.add_argument("--at", type=float, help=argparse.SUPPRESS)
    ap.add_argument("--index", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--chunk", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.client_hub:
        return client_hub(args)
    if args.client_peer:
        args.groups = args.groups[0] if isinstance(args.groups, list) else args.groups
        return client_peer(args)
    if os.environ.get("DSCP_SWITCH_INSIDE") == "1":
        return train(args) if args.train else inside(args)
    os.environ["DSCP_SWITCH_INSIDE"] = "1"
    return subprocess.call(["unshare", "--user", "--map-root-user", "--net",
                            sys.executable, __file__, *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
