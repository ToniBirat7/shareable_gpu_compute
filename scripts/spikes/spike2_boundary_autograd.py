#!/usr/bin/env python3
"""Spike 2: does autograd survive a process boundary?

THE QUESTION
------------
Split a transformer at a layer boundary across two OS processes. Stage A runs
layers [0..k), ships the activation h to stage B as raw bytes. B runs [k..N),
computes the loss, backpropagates to its own input, and ships dL/dh back. A then
continues the backward pass into its own parameters.

Do all parameter gradients match a single-process baseline exactly?

If yes, D1 (PyTorch) and D6 (pipeline topology) stand.
If no, the whole plan changes.

WHY CPU AND WHY TINY
--------------------
The chain rule does not care about hidden size, so a 4-layer h=256 model proves
the same theorem as a 1.7B one, in milliseconds instead of minutes.

CPU matters more than it looks. CUDA backward uses atomic reductions and
autotuned kernels, so two runs of the *same* single-process model can differ by
~1e-6. That is indistinguishable from a real boundary bug. CPU float32 is
bit-exact reproducible, so any mismatch here is a genuine defect.

Processes are spawned, not forked, and tensors cross as explicit bytes. Nothing
is shared in memory: this is a real process boundary, not a thread.

    python spike2_boundary_autograd.py
"""

from __future__ import annotations

import io
import multiprocessing as mp
import sys

import torch
import torch.nn as nn

SEED = 1234
VOCAB, HIDDEN, HEADS, LAYERS = 512, 256, 4, 4
BATCH, SEQ = 2, 32
SPLIT_AT = 2  # stage A holds layers [0,2), stage B holds [2,4)


# ───────────────────────── model ─────────────────────────


class Block(nn.Module):
    """Pre-norm transformer block. Residuals stay inside the block, which is
    precisely why a block boundary is a clean cut (see docs/design/MODEL_SUPPORT.md)."""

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
    ids = torch.randint(0, VOCAB, (BATCH, SEQ), generator=g)
    tgt = torch.randint(0, VOCAB, (BATCH, SEQ), generator=g)
    return ids, tgt


# ─────────────────── tensor wire format ───────────────────
# Explicit bytes. Nothing is shared between processes.


def to_bytes(obj) -> bytes:
    """Serialise a tensor, or a dict of tensors, to raw bytes."""
    if isinstance(obj, torch.Tensor):
        obj = obj.contiguous()
    elif isinstance(obj, dict):
        obj = {k: (v.contiguous() if isinstance(v, torch.Tensor) else v)
               for k, v in obj.items()}
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def from_bytes(b: bytes):
    return torch.load(io.BytesIO(b), weights_only=True)


# ───────────────────────── baseline ─────────────────────────


def baseline() -> dict[str, torch.Tensor]:
    """Single process, ordinary autograd. The ground truth."""
    model = build()
    ids, tgt = fixed_batch()
    logits = model(ids)
    loss = nn.functional.cross_entropy(logits.view(-1, VOCAB), tgt.view(-1))
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    print(f"  baseline loss = {loss.item():.10f}")
    return grads


# ─────────────────── split across processes ───────────────────


def stage_b(conn) -> None:
    """Child process. Holds blocks [SPLIT_AT..LAYERS), the final norm and head."""
    torch.manual_seed(SEED)
    full = Tiny().float()  # same seed -> identical init, so B's slice matches
    blocks = nn.ModuleList(list(full.blocks)[SPLIT_AT:])
    norm, head = full.norm, full.head
    _, tgt = fixed_batch()

    h = from_bytes(conn.recv_bytes())
    # The received activation is a LEAF here. requires_grad_ makes autograd
    # accumulate dL/dh into h.grad, which is the value stage A needs.
    h.requires_grad_(True)

    x = h
    for b in blocks:
        x = b(x)
    loss = nn.functional.cross_entropy(head(norm(x)).view(-1, VOCAB), tgt.view(-1))
    loss.backward()

    conn.send_bytes(to_bytes(h.grad))
    payload = {f"blocks.{i + SPLIT_AT}.{n}": p.grad
               for i, b in enumerate(blocks) for n, p in b.named_parameters()}
    payload.update({f"norm.{n}": p.grad for n, p in norm.named_parameters()})
    payload.update({f"head.{n}": p.grad for n, p in head.named_parameters()})
    conn.send_bytes(to_bytes(payload))
    conn.send_bytes(to_bytes(torch.tensor(loss.item())))
    conn.close()


def split_run() -> tuple[dict[str, torch.Tensor], float]:
    """Parent process is stage A: embedding and blocks [0..SPLIT_AT)."""
    torch.manual_seed(SEED)
    full = Tiny().float()
    embed = full.embed
    blocks = nn.ModuleList(list(full.blocks)[:SPLIT_AT])
    ids, _ = fixed_batch()

    ctx = mp.get_context("spawn")  # fresh interpreter: a real process boundary
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=stage_b, args=(child,))
    proc.start()

    # forward through stage A
    h = embed(ids)
    for b in blocks:
        h = b(h)

    # ship values only; the graph does not cross the boundary
    parent.send_bytes(to_bytes(h.detach()))

    # receive dL/dh and resume the backward pass into A's parameters
    grad_h = from_bytes(parent.recv_bytes())
    h.backward(grad_h)

    b_grads = from_bytes(parent.recv_bytes())
    loss = from_bytes(parent.recv_bytes()).item()
    proc.join(timeout=60)

    grads = {f"embed.{n}": p.grad for n, p in embed.named_parameters()}
    for i, b in enumerate(blocks):
        grads.update({f"blocks.{i}.{n}": p.grad for n, p in b.named_parameters()})
    grads.update(b_grads)
    print(f"  split    loss = {loss:.10f}")
    return grads, loss


# ───────────────────────── compare ─────────────────────────


def compare(ref: dict, got: dict) -> bool:
    missing = set(ref) - set(got)
    extra = set(got) - set(ref)
    if missing or extra:
        print(f"  PARAMETER MISMATCH  missing={sorted(missing)[:4]} extra={sorted(extra)[:4]}")
        return False

    worst_name, worst_abs, worst_rel = "", 0.0, 0.0
    exact = 0
    for n, r in ref.items():
        g = got[n]
        if g is None:
            print(f"  {n}: NO GRADIENT in split run")
            return False
        d = (r - g).abs().max().item()
        scale = r.abs().max().item()
        rel = d / scale if scale > 0 else 0.0
        if torch.equal(r, g):
            exact += 1
        if d > worst_abs:
            worst_name, worst_abs, worst_rel = n, d, rel

    print(f"  tensors compared     : {len(ref)}")
    print(f"  bit-exact identical  : {exact}/{len(ref)}")
    print(f"  worst abs difference : {worst_abs:.3e}  ({worst_name})")
    print(f"  worst rel difference : {worst_rel:.3e}")
    return worst_abs == 0.0


def main() -> int:
    # NOTE: torch.use_deterministic_algorithms(True) hangs on this build with
    # MultiheadAttention. Unnecessary here: the CPU float32 ops used below are
    # already deterministic, which the bit-exact result confirms.
    torch.manual_seed(SEED)
    print("=" * 66)
    print("SPIKE 2 — autograd across a process boundary")
    print("=" * 66)
    print(f"  torch {torch.__version__}  |  {LAYERS} layers, hidden {HIDDEN}, "
          f"split after layer {SPLIT_AT}")
    print(f"  batch {BATCH} x seq {SEQ}  |  float32 on CPU (bit-exact reproducible)")
    print()

    print("[1/3] single-process baseline")
    ref = baseline()
    print()
    print("[2/3] split across two spawned processes")
    got, _ = split_run()
    print()
    print("[3/3] gradient comparison")
    ok = compare(ref, got)
    print()
    print("=" * 66)
    if ok:
        print("  PASS — every parameter gradient is bit-identical.")
        print("  Splitting a model across processes preserves autograd exactly.")
        print("  D1 (PyTorch) and D6 (pipeline topology) stand.")
    else:
        print("  FAIL — gradients diverge across the boundary.")
        print("  Investigate before building anything on top of this.")
    print("=" * 66)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
