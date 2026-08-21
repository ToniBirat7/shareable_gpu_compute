#!/usr/bin/env python3
"""Spike 4: hybrid topology — G data-parallel groups x P pipeline stages.

This is D6's topology, end to end, and the only spike where the answer is not
"bit-exact".

    group 0:  stage 0 (layers 0-1) --activation--> stage 1 (layers 2-3)
    group 1:  stage 0 (layers 0-1) --activation--> stage 1 (layers 2-3)
                       |                                  |
                       +---- DiLoCo outer sync every H ----+

Within a group, pipeline parallelism: activations forward, gradients back.
Spike 2/2b already proved that is exact, so it is machinery here, not the
question.

Across groups, DiLoCo: each group trains on its OWN data shard with a local
AdamW inner optimizer for H steps, then the groups exchange a pseudo-gradient
(outer params minus local params), average it, and apply an outer Nesterov step.
That is ~H times less communication than syncing every step.

THE SUCCESS CRITERION IS DIFFERENT FROM EARLIER SPIKES.
DiLoCo is deliberately an approximation: groups diverge between syncs and are
pulled back together. Demanding bit-exactness would be demanding that the
algorithm not work. What we require is that the hybrid run CONVERGES, and lands
close to a single-process baseline that saw the same total data.

    python spike4_hybrid_topology.py [--groups 2] [--stages 2] [--steps 60] [--sync 10]
"""

from __future__ import annotations

import argparse
import io
import multiprocessing as mp
import socket
import statistics
import struct
import sys
import time

import torch
import torch.nn as nn

SEED = 1234
VOCAB, HIDDEN, HEADS, LAYERS = 256, 128, 4, 4
BATCH, SEQ = 4, 24
BASE_PORT = 47620


# ───────────────────────────── model ─────────────────────────────


class Block(nn.Module):
    def __init__(self, hidden: int, heads: int = HEADS):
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


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.blocks = nn.ModuleList([Block(HIDDEN) for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, VOCAB)

    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def batch_for(step: int, shard: int, nshards: int):
    """Disjoint data per group: true data parallelism, not the same batch twice.

    The target is a deterministic function of the input, so the task is
    genuinely learnable. Random targets would pin every run at chance level
    (ln(VOCAB)) and the test would measure nothing.
    """
    g = torch.Generator().manual_seed(10_000 + step * nshards + shard)
    ids = torch.randint(0, VOCAB, (BATCH, SEQ), generator=g)
    return ids, (ids + 1) % VOCAB


# ─────────────────────────── wire format ───────────────────────────


def dumps(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def send(sock, obj):
    p = dumps(obj)
    sock.sendall(struct.pack("!Q", len(p)) + p)


def recv(sock):
    (n,) = struct.unpack("!Q", _exact(sock, 8))
    return torch.load(io.BytesIO(_exact(sock, n)), weights_only=False)


def _exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        c = sock.recv(min(1 << 20, n - len(buf)))
        if not c:
            raise ConnectionError("peer closed")
        buf.extend(c)
    return bytes(buf)


# ───────────────────────── stage worker ─────────────────────────


def stage_worker(port: int, stage: int, nstages: int, ready):
    """One pipeline stage. Owns a contiguous slice of the model and a local
    AdamW. Knows nothing about groups or DiLoCo: those live in the coordinator."""
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    full = Net().float()

    per = LAYERS // nstages
    lo, hi = stage * per, (stage + 1) * per
    blocks = nn.ModuleList(list(full.blocks)[lo:hi])
    mods = {"blocks": blocks}
    if stage == 0:
        mods["embed"] = full.embed
    if stage == nstages - 1:
        mods["norm"], mods["head"] = full.norm, full.head

    params = [p for m in mods.values() for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-3)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    ready.set()
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    saved = {}
    while True:
        try:
            msg = recv(conn)
        except (ConnectionError, OSError):
            break
        op = msg["op"]

        if op == "fwd":
            x = msg["h"]
            if stage == 0:
                x = mods["embed"](msg["ids"])
            else:
                x = x.requires_grad_(True)
                saved["inp"] = x
            for b in blocks:
                x = b(x)
            if stage == nstages - 1:
                logits = mods["head"](mods["norm"](x))
                loss = nn.functional.cross_entropy(
                    logits.view(-1, VOCAB), msg["tgt"].view(-1))
                saved["loss"] = loss
                send(conn, {"loss": loss.item()})
            else:
                saved["out"] = x
                send(conn, {"h": x.detach()})

        elif op == "bwd":
            if stage == nstages - 1:
                saved["loss"].backward()
            else:
                saved["out"].backward(msg["grad"])
            gi = saved["inp"].grad if stage > 0 else None
            send(conn, {"grad": gi})

        elif op == "opt_step":
            opt.step()
            opt.zero_grad(set_to_none=True)
            send(conn, {"ok": True})

        elif op == "get_params":
            send(conn, {"p": {f"{k}.{n}": p.detach().clone()
                              for k, m in mods.items() for n, p in m.named_parameters()}})

        elif op == "set_params":
            with torch.no_grad():
                incoming = msg["p"]
                for k, m in mods.items():
                    for n, p in m.named_parameters():
                        p.copy_(incoming[f"{k}.{n}"])
            # DiLoCo replaces the weights, so the inner optimizer's moment
            # estimates now describe a trajectory that no longer exists.
            opt.state.clear()
            send(conn, {"ok": True})

        elif op == "shutdown":
            break

    conn.close()
    srv.close()


# ─────────────────────────── coordinator ───────────────────────────


class Group:
    """A pipeline of stages that collectively hold one model replica."""

    def __init__(self, gid: int, nstages: int, procs, socks):
        self.gid, self.nstages, self.procs, self.socks = gid, nstages, procs, socks

    def train_step(self, step: int, nshards: int) -> float:
        ids, tgt = batch_for(step, self.gid, nshards)
        # forward down the pipeline
        h = None
        for s in range(self.nstages):
            payload = {"op": "fwd", "h": h, "ids": ids, "tgt": tgt}
            send(self.socks[s], payload)
            r = recv(self.socks[s])
            if s == self.nstages - 1:
                loss = r["loss"]
            else:
                h = r["h"]
        # backward up the pipeline
        grad = None
        for s in reversed(range(self.nstages)):
            send(self.socks[s], {"op": "bwd", "grad": grad})
            grad = recv(self.socks[s])["grad"]
        for s in range(self.nstages):
            send(self.socks[s], {"op": "opt_step"})
            recv(self.socks[s])
        return loss

    def get_params(self) -> list[dict]:
        out = []
        for s in range(self.nstages):
            send(self.socks[s], {"op": "get_params"})
            out.append(recv(self.socks[s])["p"])
        return out

    def set_params(self, per_stage: list[dict]) -> None:
        for s in range(self.nstages):
            send(self.socks[s], {"op": "set_params", "p": per_stage[s]})
            recv(self.socks[s])

    def shutdown(self):
        for s in range(self.nstages):
            try:
                send(self.socks[s], {"op": "shutdown"})
            except OSError:
                pass
            self.socks[s].close()
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


def baseline(steps: int, nshards: int) -> list[float]:
    """Single process seeing every shard: the reference trajectory."""
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model = Net().float()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for step in range(steps):
        tot = 0.0
        opt.zero_grad(set_to_none=True)
        for shard in range(nshards):
            ids, tgt = batch_for(step, shard, nshards)
            loss = nn.functional.cross_entropy(
                model(ids).view(-1, VOCAB), tgt.view(-1)) / nshards
            loss.backward()
            tot += loss.item() * nshards
        opt.step()
        losses.append(tot / nshards)
    return losses


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--stages", type=int, default=2)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--sync", type=int, default=10, help="DiLoCo outer sync interval H")
    a = ap.parse_args()

    print("=" * 70)
    print("SPIKE 4 — hybrid topology: G groups x P stages, DiLoCo across groups")
    print("=" * 70)
    print(f"  torch {torch.__version__} | {a.groups} groups x {a.stages} stages "
          f"= {a.groups * a.stages} processes")
    print(f"  {LAYERS} layers, hidden {HIDDEN} | {a.steps} steps, outer sync every {a.sync}")
    print(f"  each group trains on its OWN data shard (true data parallelism)")
    print()

    print("[1/3] single-process baseline over the same total data")
    t0 = time.time()
    ref = baseline(a.steps, a.groups)
    print(f"  first loss {ref[0]:.4f} -> last {ref[-1]:.4f}   ({time.time()-t0:.1f}s)")
    print()

    print(f"[2/3] launching {a.groups * a.stages} stage processes")
    ctx = mp.get_context("spawn")
    groups, port = [], BASE_PORT
    for g in range(a.groups):
        procs, socks = [], []
        for s in range(a.stages):
            ready = ctx.Event()
            p = ctx.Process(target=stage_worker, args=(port, s, a.stages, ready))
            p.start()
            if not ready.wait(timeout=120):
                print(f"  stage g{g}s{s} failed to start")
                return 1
            sk = socket.create_connection(("127.0.0.1", port), timeout=30)
            sk.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            procs.append(p)
            socks.append(sk)
            port += 1
        groups.append(Group(g, a.stages, procs, socks))
        print(f"  group {g}: {a.stages} stages up")
    print()

    try:
        print(f"[3/3] training with DiLoCo outer sync every {a.sync} steps")
        # Outer parameters: the shared model DiLoCo pulls every group back toward.
        outer = groups[0].get_params()
        outer_momentum = [{k: torch.zeros_like(v) for k, v in st.items()} for st in outer]
        hybrid, syncs = [], 0
        t0 = time.time()

        for step in range(a.steps):
            step_losses = [g.train_step(step, a.groups) for g in groups]
            hybrid.append(statistics.mean(step_losses))

            if (step + 1) % a.sync == 0:
                # DiLoCo: pseudo-gradient = outer - local, averaged over groups,
                # applied by an outer Nesterov-momentum SGD step.
                locals_ = [g.get_params() for g in groups]
                new_outer = []
                for si in range(a.stages):
                    st = {}
                    for k in outer[si]:
                        pseudo = torch.zeros_like(outer[si][k])
                        for lp in locals_:
                            pseudo += outer[si][k] - lp[si][k]
                        pseudo /= len(locals_)
                        outer_momentum[si][k].mul_(0.9).add_(pseudo)
                        st[k] = outer[si][k] - (0.7 * outer_momentum[si][k] + 0.3 * pseudo)
                    new_outer.append(st)
                outer = new_outer
                for g in groups:
                    g.set_params(outer)
                syncs += 1
                print(f"  step {step+1:3d}: loss {hybrid[-1]:.4f}  [outer sync {syncs}]")
            elif (step + 1) % max(a.sync // 2, 1) == 0:
                print(f"  step {step+1:3d}: loss {hybrid[-1]:.4f}")

        wall = time.time() - t0
    finally:
        for g in groups:
            g.shutdown()

    print()
    print("=" * 70)
    print("RESULT")
    print("=" * 70)
    tail = max(a.steps // 10, 1)
    ref_end = statistics.mean(ref[-tail:])
    hyb_end = statistics.mean(hybrid[-tail:])
    print(f"  baseline : {ref[0]:.4f} -> {ref_end:.4f}   (mean of last {tail})")
    print(f"  hybrid   : {hybrid[0]:.4f} -> {hyb_end:.4f}   (mean of last {tail})")
    gap = abs(hyb_end - ref_end)
    start = ref[0]
    # Report the gap against the DISTANCE TRAVELLED, not against the final loss.
    # Once both runs are near zero, dividing by the final value produces
    # meaningless percentages.
    print(f"  gap      : {gap:.4f} absolute "
          f"({100*gap/max(start-min(ref_end,hyb_end),1e-9):.2f}% of the distance travelled)")
    print(f"  outer syncs: {syncs} in {a.steps} steps "
          f"({a.steps/max(syncs,1):.0f}x less coordination than per-step)")
    print(f"  wall time  : {wall:.1f}s")
    print()

    converged = hyb_end < hybrid[0] * 0.98
    close = abs(hyb_end - ref_end) < max(0.15 * ref_end, 0.05)
    if converged and close:
        print("  PASS — the hybrid topology converges and tracks the baseline.")
        print("  D6 (G groups x P stages with DiLoCo between them) is validated.")
        print()
        print("  Two caveats, stated so the result is not oversold:")
        print("  1. NOT bit-exact, and should not be. DiLoCo is an approximation")
        print("     that trades exactness for far less coordination traffic.")
        print("  2. The hybrid takes G optimizer steps per reported step (one per")
        print("     group) against the baseline's one, so a faster-looking curve")
        print("     is not evidence that DiLoCo beats single-process training.")
    else:
        print(f"  FAIL — converged={converged} close_to_baseline={close}")
    print("=" * 70)
    return 0 if (converged and close) else 1


if __name__ == "__main__":
    sys.exit(main())
