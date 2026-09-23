#!/usr/bin/env python3
"""Spike 2b: autograd across a process boundary AND a real network.

Spike 1 proved two laptops can move bytes. Spike 2 proved a model can be split
across processes with bit-exact gradients. This combines them: the pipeline
boundary is now a TCP socket between two physical machines on Wi-Fi.

    Stage A (this laptop)          Stage B (peer laptop)
    embed + blocks[0:k]            blocks[k:N] + norm + head
        |  h  ------- TCP ------->      |
        |                          forward, loss, backward
        |  <---- dL/dh ---------- |
    h.backward(grad_h)             |
        |  <---- B's grads ------ |
    compare all grads against a single-process baseline

PASS means every parameter gradient is identical to the baseline. That is the
whole architecture in miniature: D6's pipeline stages, over D7's transport.

Run stage B first (it listens), then stage A.

    peer :   python spike2b_network_autograd.py stage-b
    local:   python spike2b_network_autograd.py stage-a <peer-ip>

Both machines need the SAME torch version, CPU float32. See spike2 for why CPU:
CUDA backward is non-deterministic at ~1e-6, which would mask a real bug.
"""

from __future__ import annotations

import contextlib
import io
import socket
import struct
import sys
import time

import torch
import torch.nn as nn

PORT = 47600  # already allowed by the scoped ufw rules from Spike 1
SEED = 1234
VOCAB, HIDDEN, HEADS, LAYERS = 512, 256, 4, 4
BATCH, SEQ = 2, 32
SPLIT_AT = 2


# ───────────────────────── model ─────────────────────────
# Identical construction order + identical seed => identical weights on both
# machines, without shipping a state_dict. Real deployments ship weights; here
# we want the two sides provably in sync with nothing to get wrong.


class Block(nn.Module):
    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.n1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.n2 = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Linear(hidden * 4, hidden)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return x + self.mlp(self.n2(x))


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.blocks = nn.ModuleList([Block(HIDDEN, HEADS) for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, VOCAB)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def build() -> Tiny:
    torch.manual_seed(SEED)
    return Tiny().float()


def fixed_batch() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(99)
    return (torch.randint(0, VOCAB, (BATCH, SEQ), generator=g),
            torch.randint(0, VOCAB, (BATCH, SEQ), generator=g))


# ──────────────────── length-prefixed wire ────────────────────


def dumps(obj) -> bytes:
    if isinstance(obj, torch.Tensor):
        obj = obj.contiguous()
    elif isinstance(obj, dict):
        obj = {k: (v.contiguous() if isinstance(v, torch.Tensor) else v)
               for k, v in obj.items()}
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def send(sock: socket.socket, obj) -> int:
    payload = dumps(obj)
    sock.sendall(struct.pack("!Q", len(payload)) + payload)
    return len(payload)


def recv(sock: socket.socket):
    (n,) = struct.unpack("!Q", _exact(sock, 8))
    return torch.load(io.BytesIO(_exact(sock, n)), weights_only=True), n


def _exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError(f"peer closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


# ───────────────────────── stage B ─────────────────────────


def stage_b() -> None:
    torch.manual_seed(SEED)
    full = Tiny().float()
    blocks = nn.ModuleList(list(full.blocks)[SPLIT_AT:])
    norm, head = full.norm, full.head
    _, tgt = fixed_batch()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", PORT))
    srv.listen(1)
    print(f"STAGE B ready on :{PORT}  (blocks[{SPLIT_AT}:{LAYERS}] + norm + head)", flush=True)

    conn, addr = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print(f"  stage A connected from {addr[0]}", flush=True)

    h, nbytes = recv(conn)
    print(f"  received activation {tuple(h.shape)}  {nbytes/1024:.1f} KB", flush=True)

    # h arrives as a leaf here; requires_grad_ makes autograd deposit dL/dh into
    # h.grad, which is exactly what stage A needs to resume its backward pass.
    h.requires_grad_(True)
    x = h
    for b in blocks:
        x = b(x)
    loss = nn.functional.cross_entropy(head(norm(x)).view(-1, VOCAB), tgt.view(-1))
    loss.backward()
    print(f"  local loss = {loss.item():.10f}", flush=True)

    send(conn, h.grad)
    grads = {f"blocks.{i + SPLIT_AT}.{n}": p.grad
             for i, b in enumerate(blocks) for n, p in b.named_parameters()}
    grads.update({f"norm.{n}": p.grad for n, p in norm.named_parameters()})
    grads.update({f"head.{n}": p.grad for n, p in head.named_parameters()})
    sent = send(conn, grads)
    send(conn, torch.tensor(loss.item(), dtype=torch.float64))
    print(f"  sent dL/dh and {len(grads)} grad tensors ({sent/1024:.1f} KB)", flush=True)
    conn.close()
    srv.close()
    print("STAGE B done.", flush=True)


# ───────────────────────── stage A ─────────────────────────


def baseline() -> tuple[dict, float]:
    model = build()
    ids, tgt = fixed_batch()
    loss = nn.functional.cross_entropy(
        model(ids).view(-1, VOCAB), tgt.view(-1))
    loss.backward()
    return ({n: p.grad.detach().clone() for n, p in model.named_parameters()},
            loss.item())


def stage_a(peer: str) -> int:
    print("=" * 68)
    print("SPIKE 2b — autograd across a process boundary AND a network")
    print("=" * 68)
    print(f"  torch {torch.__version__} | {LAYERS} layers, hidden {HIDDEN}, split at {SPLIT_AT}")
    print(f"  stage A = this machine | stage B = {peer}:{PORT}")
    print()

    print("[1/4] single-process baseline (ground truth, computed locally)")
    ref, ref_loss = baseline()
    print(f"  baseline loss = {ref_loss:.10f}")
    print()

    torch.manual_seed(SEED)
    full = Tiny().float()
    embed = full.embed
    blocks = nn.ModuleList(list(full.blocks)[:SPLIT_AT])
    ids, _ = fixed_batch()

    print("[2/4] forward through stage A, ship activation over TCP")
    sock = socket.create_connection((peer, PORT), timeout=30)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    h = embed(ids)
    for b in blocks:
        h = b(h)

    t0 = time.perf_counter()
    nsent = send(sock, h.detach())  # values only; the graph does not cross
    grad_h, nrecv = recv(sock)
    rtt = time.perf_counter() - t0
    print(f"  sent h {tuple(h.shape)} {nsent/1024:.1f} KB, got dL/dh {nrecv/1024:.1f} KB")
    print(f"  boundary round trip: {rtt*1000:.1f} ms")
    print()

    print("[3/4] resume backward on stage A from the received gradient")
    h.backward(grad_h)
    b_grads, _ = recv(sock)
    b_loss, _ = recv(sock)
    sock.close()
    print(f"  stage B loss = {b_loss.item():.10f}")
    print()

    got = {f"embed.{n}": p.grad for n, p in embed.named_parameters()}
    for i, b in enumerate(blocks):
        got.update({f"blocks.{i}.{n}": p.grad for n, p in b.named_parameters()})
    got.update(b_grads)

    print("[4/4] gradient comparison against the baseline")
    ok = compare(ref, got)
    print()
    print("=" * 68)
    if ok:
        print("  PASS — every parameter gradient is bit-identical to the baseline,")
        print("  with the pipeline boundary crossing a real Wi-Fi TCP connection.")
        print("  D6 (pipeline stages) and D7 (transport) are validated together.")
    else:
        print("  FAIL — gradients diverge. Investigate before building on this.")
    print("=" * 68)
    return 0 if ok else 1


def compare(ref: dict, got: dict) -> bool:
    missing, extra = set(ref) - set(got), set(got) - set(ref)
    if missing or extra:
        print(f"  PARAMETER MISMATCH missing={sorted(missing)[:4]} extra={sorted(extra)[:4]}")
        return False
    worst_name, worst_abs, exact = "", 0.0, 0
    for n, r in ref.items():
        g = got[n]
        if g is None:
            print(f"  {n}: NO GRADIENT")
            return False
        if torch.equal(r, g):
            exact += 1
        d = (r - g).abs().max().item()
        if d > worst_abs:
            worst_name, worst_abs = n, d
    print(f"  tensors compared    : {len(ref)}")
    print(f"  bit-exact identical : {exact}/{len(ref)}")
    print(f"  worst abs difference: {worst_abs:.3e}" + (f"  ({worst_name})" if worst_abs else ""))
    return worst_abs == 0.0


def main() -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(line_buffering=True)
    # DSCP_THREADS=1 pins both sides to a single thread. Float addition is not
    # associative, so differing thread counts produce different reduction trees
    # and therefore different rounding. Pinning isolates that from genuine
    # boundary bugs.
    import os
    if os.environ.get("DSCP_THREADS"):
        torch.set_num_threads(int(os.environ["DSCP_THREADS"]))
    print(f"  [torch threads = {torch.get_num_threads()}]", flush=True)
    if len(sys.argv) < 2 or sys.argv[1] not in ("stage-a", "stage-b"):
        print(__doc__)
        print("ERROR: need 'stage-a <peer-ip>' or 'stage-b'.")
        return 1
    if sys.argv[1] == "stage-b":
        stage_b()
        return 0
    if len(sys.argv) < 3:
        print("usage: spike2b_network_autograd.py stage-a <peer-ip>")
        return 1
    return stage_a(sys.argv[2])


if __name__ == "__main__":
    sys.exit(main())
