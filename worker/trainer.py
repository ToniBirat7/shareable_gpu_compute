#!/usr/bin/env python3
"""The Python half of D4: a trainer supervised by the Rust worker.

It owns exactly one responsibility - run a training step - and nothing else. No
networking to peers, no discovery, no lifecycle. Those belong to the supervisor,
which is memory-safe and faces the network.

The supervisor listens first, then spawns this with the port as argv[1]. Frames
are length-prefixed the same way as the peer wire format in spike2b, so there is
one framing convention across the whole system.
"""

from __future__ import annotations

import json
import socket
import struct
import sys
import time

import torch
import torch.nn as nn

MAX_FRAME = 256 * 1024 * 1024


def send(sock: socket.socket, obj: dict) -> None:
    payload = json.dumps(obj).encode()
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def recv(sock: socket.socket) -> dict:
    (n,) = struct.unpack("!Q", _exact(sock, 8))
    if n > MAX_FRAME:
        raise ValueError(f"frame of {n} bytes exceeds limit")
    return json.loads(_exact(sock, n))


def _exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("supervisor closed the connection")
        buf.extend(chunk)
    return bytes(buf)


class Block(nn.Module):
    def __init__(self, hidden: int, heads: int = 4):
        super().__init__()
        self.n1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.n2 = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Linear(hidden * 4, hidden)
        )

    def forward(self, x):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return x + self.mlp(self.n2(x))


def train_step(layers: int, hidden: int) -> dict:
    torch.manual_seed(1234)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab, batch, seq = 512, 2, 32

    model = nn.Sequential(*[Block(hidden) for _ in range(layers)]).to(device)
    embed = nn.Embedding(vocab, hidden).to(device)
    head = nn.Linear(hidden, vocab).to(device)

    g = torch.Generator().manual_seed(99)
    ids = torch.randint(0, vocab, (batch, seq), generator=g).to(device)
    tgt = torch.randint(0, vocab, (batch, seq), generator=g).to(device)

    t0 = time.perf_counter()
    loss = nn.functional.cross_entropy(
        head(model(embed(ids))).view(-1, vocab), tgt.view(-1)
    )
    loss.backward()
    if device == "cuda":
        torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) * 1000

    params = list(model.parameters()) + list(embed.parameters()) + list(head.parameters())
    total = sum(p.numel() for p in params)
    gnorm = torch.sqrt(
        sum((p.grad.detach() ** 2).sum() for p in params if p.grad is not None)
    ).item()

    return {
        "loss": round(loss.item(), 10),
        "grad_norm": round(gnorm, 6),
        "params": total,
        "torch": torch.__version__,
        "device": device,
        "step_ms": round(step_ms, 2),
    }


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 47610
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    print(f"connected to supervisor on :{port}", flush=True)

    while True:
        try:
            req = recv(sock)
        except (ConnectionError, OSError):
            break
        op = req.get("op")
        if op == "shutdown":
            print("shutdown requested", flush=True)
            break
        if op == "train_step":
            print(f"running train_step layers={req['layers']} hidden={req['hidden']}", flush=True)
            try:
                send(sock, train_step(int(req["layers"]), int(req["hidden"])))
            except Exception as exc:  # report failures instead of dying silently
                send(sock, {"error": str(exc), "loss": None, "grad_norm": 0})
        else:
            send(sock, {"error": f"unknown op {op!r}", "loss": None, "grad_norm": 0})

    sock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
