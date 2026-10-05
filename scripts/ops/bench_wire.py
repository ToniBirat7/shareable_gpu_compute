#!/usr/bin/env python3
"""What one data-plane hop costs, between two processes, and where it goes.

    DSCP_PY=/path/to/runtime/bin/python
    $DSCP_PY scripts/ops/bench_wire.py [--host ::1] [--hidden 960] [--n 3000]

Two processes on this machine, as two stages are, over TCP. `--host` picks the
address they bind, but both ends are local, so the kernel never puts the bytes
on a wire: this measures the protocol, not a link. Between two machines, over a
real cable, `scripts/ops/link_check.py` measures the link with the same frames.
Reports:

- **hop**: the inference round trip - one position's activation down, one token
  id back - through `Channel`, the path `trainer.py` uses, and the same bytes on
  a bare socket as the floor under it.
- **bulk**: one-way throughput of training activations through `Channel`.

The two ends greet each other as stages do, so the link is sealed as theirs is
(`wire.Seal`). `DSCP_SEAL=0` runs the same thing in the clear, and the
difference is what the seal costs.

It needs torch, so run it with the worker runtime's interpreter, not `uv run`.
D30 in `docs/DECISIONS.md` records what it measured and what was decided.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import socket
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

TOKEN = "bench"


def _serve(port_q: mp.Queue, host: str, mode: str, nbytes: int) -> None:
    import torch

    from daemon.net import wire
    from daemon.net.channel import Channel

    srv = socket.create_server((host, 0), family=socket.AF_INET6 if ":" in host else socket.AF_INET)
    port_q.put(srv.getsockname()[1])
    conn, _ = srv.accept()
    wire.harden(conn)
    if mode == "bare":
        while True:
            try:
                wire.recv_exact(conn, nbytes)
            except wire.WireError:
                return
            conn.sendall(b"\0" * 8)
    ch = Channel(conn, seal=wire.hello_listen(conn, TOKEN, "listener")[1])
    try:
        if mode == "hop":
            tok = torch.tensor([1])
            while True:
                ch.recv_tensors("h")
                ch.send_tensors({"tok": tok})
        elif mode == "bulk":
            while True:
                kind, _ = ch.recv()
                if kind == wire.KIND_JSON:
                    ch.send_json({"ok": True})
    except wire.WireError:
        return
    finally:
        ch.close(linger=0.2)


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def _connect(host: str, mode: str, nbytes: int) -> tuple[socket.socket, mp.Process]:
    from daemon.net import wire

    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_serve, args=(q, host, mode, nbytes), daemon=True)
    p.start()
    sock = socket.create_connection((host, q.get(timeout=30)))
    wire.harden(sock)
    return sock, p


def hop(host: str, hidden: int, n: int) -> dict[str, float]:
    import torch

    from daemon.net import wire
    from daemon.net.channel import Channel

    h = torch.randn(1, 1, hidden, dtype=torch.bfloat16)
    # The same bytes the Channel will send, so the bare floor is like for like.
    # `encode_raw` is D30's; a checkout from before it has only safetensors.
    if hasattr(wire, "encode_raw"):
        parts = wire.encode_raw({"h": h, "pos": torch.tensor([7])})
        size = sum(memoryview(x).cast("B").nbytes for x in parts) + wire.HEADER_BYTES
    else:
        size = len(wire.encode_tensors({"h": h, "pos": torch.tensor([7])})) + wire.HEADER_BYTES

    sock, p = _connect(host, "bare", size)
    blob = b"\0" * size
    bare = []
    for i in range(n + 200):
        t = time.perf_counter_ns()
        sock.sendall(blob)
        wire.recv_exact(sock, 8)
        if i >= 200:
            bare.append((time.perf_counter_ns() - t) / 1e3)
    sock.close()
    p.join(5)

    sock, p = _connect(host, "hop", 0)
    ch = Channel(sock, seal=wire.hello_dial(sock, TOKEN, "dialler")[1])
    framed = []
    for i in range(n + 200):
        t = time.perf_counter_ns()
        ch.send_tensors({"h": h, "pos": torch.tensor([i])})
        ch.recv_tensors("tok")
        if i >= 200:
            framed.append((time.perf_counter_ns() - t) / 1e3)
    ch.close(linger=0.2)
    p.join(5)
    return {
        "bytes": size,
        "bare_p50_us": statistics.median(bare), "bare_p99_us": _pct(bare, 0.99),
        "channel_p50_us": statistics.median(framed), "channel_p99_us": _pct(framed, 0.99),
    }


def bulk(host: str, mb: float, frames: int) -> dict[str, float]:
    import torch

    from daemon.net import wire
    from daemon.net.channel import Channel

    x = torch.randn(int(mb * 1e6 / 2), dtype=torch.bfloat16)
    sock, p = _connect(host, "bulk", 0)
    ch = Channel(sock, seal=wire.hello_dial(sock, TOKEN, "dialler")[1])
    for _ in range(3):
        ch.send_tensors({"h": x})
    ch.send_json({"sync": True})
    ch.recv()
    t = time.perf_counter()
    for _ in range(frames):
        ch.send_tensors({"h": x})
    ch.send_json({"sync": True})
    ch.recv()
    took = time.perf_counter() - t
    ch.close(linger=0.2)
    p.join(5)
    return {"frame_mb": x.numel() * 2 / 1e6, "mb_s": frames * x.numel() * 2 / 1e6 / took}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--hidden", type=int, default=960, help="SmolLM2-360M is 960")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--bulk-mb", type=float, nargs="*", default=[4.19, 33.5])
    args = ap.parse_args()
    mp.set_start_method("spawn")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    from daemon.net import wire

    print(f"links: {'sealed, ChaCha20-Poly1305' if wire.can_seal() else 'in the clear'}")
    r = hop(args.host, args.hidden, args.n)
    print(f"hop ({r['bytes']} B down, one token back), {args.n} round trips over {args.host}")
    print(f"  bare socket   p50 {r['bare_p50_us']:7.1f} us   p99 {r['bare_p99_us']:7.1f} us")
    print(f"  Channel       p50 {r['channel_p50_us']:7.1f} us   p99 {r['channel_p99_us']:7.1f} us")
    for mb in args.bulk_mb:
        b = bulk(args.host, mb, frames=max(8, int(400 / mb)))
        print(f"bulk {b['frame_mb']:6.2f} MB frames   {b['mb_s']:8.0f} MB/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
