#!/usr/bin/env python3
"""O2: what an outer step costs as the pool grows.

    uv run scripts/ops/bench_sync.py --groups 2 4 8 --params 362000000

**What this measures, and what it does not.** N simulated groups upload a
real-sized shard to the real endpoint and then fetch their averaged slice back,
against an orchestrator started for the purpose. It measures the **closed
window** - from the last upload to the first successful download, which is the
span every worker is blocked for - and the coordinator's resident memory across
it.

It does not measure training, a network, or contention with a real GPU. The
point is the coordinator: two groups at 362M already make it unreachable for one
to two minutes per outer step on a 7 GB machine, and every claim about this pool
scaling past three machines rests on how that number grows.

**No GPUs, and no torch.** The shards are written by `daemon.models.adapter`,
which is the same writer a trainer uses, so the bytes are the shape the real
path handles - and the machine running this needs none of the training stack.

The orchestrator is started by this script rather than assumed, so a run cannot
accidentally measure a coordinator that is also doing something else.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from array import array
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from daemon.models.adapter import Tensor, write  # noqa: E402
from daemon.models.diloco import from_floats  # noqa: E402

# One "layer" of a model, in floats. Real shards are one tensor per parameter
# group; the coordinator's cost is dominated by total bytes and by tensor count,
# so both are reproduced rather than a single enormous blob - `_advance` runs per
# tensor and the header is parsed per tensor.
PER_TENSOR = 262_144


def shard_bytes(params: int, seed: float) -> bytes:
    """A shard of roughly `params` parameters, as float32 safetensors."""
    n = max(1, params // PER_TENSOR)
    values = array("f", [seed] * PER_TENSOR)
    return write([
        Tensor(
            name=f"model.layers.{i}.weight", dtype="F32",
            shape=(PER_TENSOR,), data=from_floats(values, "F32"),
        )
        for i in range(n)
    ])


def rss_mb(pid: int) -> float:
    """The coordinator's resident memory, from the kernel rather than guessed."""
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


class Watcher(threading.Thread):
    """Peak RSS while the step is closing. Sampled, because the peak is inside
    the averaging and asking before and after would miss it entirely.

    `_done` and not `_stop`: `Thread` has a private `_stop()` that `join()`
    calls, and shadowing it with an `Event` makes every join raise
    `'Event' object is not callable` - from inside the standard library, which
    is a confusing place to be sent.
    """

    def __init__(self, pid: int, every: float = 0.25) -> None:
        super().__init__(daemon=True)
        self.pid = pid
        self.every = every
        self.peak = 0.0
        self._done = threading.Event()

    def run(self) -> None:
        while not self._done.wait(self.every):
            self.peak = max(self.peak, rss_mb(self.pid))

    def finish(self) -> float:
        self._done.set()
        self.join(timeout=2.0)
        return self.peak


def post(url: str, body: bytes, content_type: str, timeout: float) -> int:
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("content-type", content_type)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.status)


def get(url: str, timeout: float) -> tuple[int, int]:
    """Status and body length. 202 is the barrier still being open."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return int(r.status), len(r.read())
    except urllib.error.HTTPError as exc:
        return int(exc.code), 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--params", type=int, default=362_000_000)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--keep", action="store_true", help="leave the shards on disk")
    # **Not `/tmp`, and the default says so.** On this machine `/tmp` is a 16 GB
    # tmpfs, so eight groups at 362M would put 11 GB of shards in RAM and
    # measure the coordinator swapping rather than the coordinator averaging.
    # The uploads stream to disk beside the database on purpose; that only helps
    # if the disk is a disk.
    ap.add_argument("--scratch", default=str(REPO.parent / "dscp" / "bench"),
                    help="where shards and the database go; must be real storage")
    args = ap.parse_args()

    root = Path(args.scratch)
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="o2-", dir=str(root)))
    base = f"http://127.0.0.1:{args.port}"
    print(f"O2: outer step cost, {args.params / 1e6:.0f}M parameters per group")
    print(f"    scratch {work}")
    free = shutil.disk_usage(work).free / 1e9
    need = len(args.groups) and max(args.groups) * args.params * 4 * 2 / 1e9
    print(f"    {free:.1f} GB free there; the largest run needs about {need:.1f} GB")
    if free < need:
        print("    not enough room - pass --scratch somewhere with space",
              file=sys.stderr)
        return 1

    blob = shard_bytes(args.params, 0.5)
    print(f"    one shard is {len(blob) / 1e6:.1f} MB "
          f"over {len(blob) // (PER_TENSOR * 4)} tensors\n")

    rows = []
    for n in args.groups:
        db = work / f"o2-{n}.db"
        proc = subprocess.Popen(
            [sys.executable, str(REPO / "scripts/ops/orchestrator.py"),
             "--host", "127.0.0.1", "--port", str(args.port), "--db", str(db)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            cwd=str(REPO), env={**os.environ, "DSCP_LOAD_MODEL": "0"},
        )
        try:
            for _ in range(120):
                try:
                    get(f"{base}/health", 2.0)
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                print("the orchestrator did not come up", file=sys.stderr)
                return 1

            # The pool, and a job the planner gives `n` groups. Built through the
            # API rather than by writing rows, for the reason the rest of this
            # project does: a benchmark that constructs the state it measures
            # says nothing about the path that normally produces it.
            print(f"  {n} groups: ", end="", flush=True)
            nodes = [f"bench{i}" for i in range(n)]
            for node in nodes:
                post(f"{base}/api/v1/workers/register",
                     json.dumps({
                         "node_id": node, "tier": 1, "vram_free_gb": 24.0,
                         "vram_total_gb": 24.0, "tflops": 30.0,
                     }).encode(), "application/json", 30.0)

            job = json.loads(urllib.request.urlopen(urllib.request.Request(
                f"{base}/api/v1/jobs", method="POST",
                data=json.dumps({
                    "model_name": "bench", "config": {
                        "model_type": "llama", "num_hidden_layers": 4,
                        "hidden_size": 512, "intermediate_size": 1024,
                        "num_attention_heads": 8, "num_key_value_heads": 8,
                        "vocab_size": 32000, "max_position_embeddings": 2048,
                        "rms_norm_eps": 1e-5, "torch_dtype": "bfloat16",
                    },
                    "seq_len": 256, "dtype": "bfloat16", "sync_every": 20,
                }).encode(),
                headers={"content-type": "application/json"},
            ), timeout=60).read())
            job_id = job["job_id"]

            watcher = Watcher(proc.pid)
            watcher.start()
            idle = rss_mb(proc.pid)

            # **The averaging is inside the last upload, not after it.**
            # `accept_sync` closes the step on the POST that completes the
            # barrier, so that one request carries the whole outer step and the
            # download afterwards is already served. Timing the uploads as a
            # block hid that entirely - the first measurement said the closed
            # window was 0.0s, which is true and useless.
            #
            # So each upload is timed on its own. The last one is the cost every
            # other group is blocked on, and the difference between it and the
            # others is the averaging.
            per_upload = []
            for node in nodes:
                one = time.perf_counter()
                post(f"{base}/api/v1/jobs/{job_id}/sync/0?node_id={node}",
                     blob, "application/octet-stream", args.timeout)
                per_upload.append(time.perf_counter() - one)
            uploaded = sum(per_upload)
            closer = max(per_upload)
            carrying = closer - (
                sum(per_upload[:-1]) / max(1, len(per_upload) - 1)
            )

            down0 = time.perf_counter()
            first = None
            got = 0
            for node in nodes:
                deadline = time.time() + args.timeout
                while time.time() < deadline:
                    status, size = get(
                        f"{base}/api/v1/jobs/{job_id}/sync/0?node_id={node}", args.timeout
                    )
                    if status == 200:
                        first = first or (time.perf_counter() - down0)
                        got += size
                        break
                    if status != 202:
                        break
                    time.sleep(0.5)
            closed = time.perf_counter() - down0
            peak = watcher.finish()

            rows.append({
                "groups": n, "upload_s": uploaded, "closer_s": closer,
                "averaging_s": carrying, "first_slice_s": first,
                "fetch_s": closed, "idle_mb": idle, "peak_mb": peak,
                "downloaded_mb": got / 1e6,
            })
            print(f"uploads {uploaded:6.1f}s   closer {closer:6.1f}s   "
                  f"averaging ~{carrying:5.1f}s   RSS {idle:5.0f} -> {peak:5.0f} MB")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            # Each N's shards go before the next N's are written. A sweep that
            # kept them all needs the sum of every run at once, which at 362M is
            # the difference between fitting on this disk and not.
            if not args.keep:
                for leftover in (db, db.parent / db.stem):
                    if leftover.is_dir():
                        shutil.rmtree(leftover, ignore_errors=True)
                    elif leftover.exists():
                        leftover.unlink()
                for extra in work.glob(f"{db.stem}*"):
                    if extra.is_dir():
                        shutil.rmtree(extra, ignore_errors=True)
                    else:
                        extra.unlink(missing_ok=True)

    # The closer is the number that matters: it is what every other group waits
    # through, and it is the one the pool feels as "the orchestrator is
    # unreachable for a minute or two".
    print("\n  groups   all uploads   the closer   of which averaging   "
          "fetch   idle MB   peak MB   closer growth")
    first_closer = rows[0]["closer_s"] if rows else 0.0
    for r in rows:
        grow = r["closer_s"] / first_closer if first_closer else 0.0
        print(f"  {r['groups']:>6}   {r['upload_s']:9.1f}s   {r['closer_s']:8.1f}s   "
              f"{r['averaging_s']:17.1f}s   {r['fetch_s']:5.1f}s   "
              f"{r['idle_mb']:7.0f}   {r['peak_mb']:7.0f}   {grow:12.2f}x")

    print(json.dumps(rows))
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
