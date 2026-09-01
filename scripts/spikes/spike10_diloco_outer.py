"""Spike 10: where a second data-parallel group pays, and what the outer
optimiser should be (#31, D6).

    ./scripts/ops/test.sh --torch uv run python /app/scripts/spikes/spike10_diloco_outer.py

Reproduces the numbers in D6's "Built 2026-09-01" note and AUDIT 10h. The
conclusion that changed a shipped constant: DiLoCo's outer momentum of 0.9
measures worse here than plain averaging at every interval and run length
tried, so `diloco.OUTER_MOMENTUM` defaults to 0.

Deterministic - every seed is fixed - so a different answer means something
changed rather than that it was rerun.

The first attempt at the convergence test used an over-determined problem - 256
i.i.d. samples for a 16x16 linear map - where the second group's data taught
nothing, so no sync scheme could beat one group. This is the same question on a
problem that is actually data-limited: few noisy samples, so averaging more
gradients reduces variance and shows up on a clean held-out set.
"""
import sys
from array import array

sys.path.insert(0, "/app")

import torch  # noqa: E402

from daemon.models import diloco  # noqa: E402
from daemon.models.adapter import Tensor, read, write  # noqa: E402

DIM, RANK = 32, 4


def key(i, ab):
    return f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight"


class Group:
    def __init__(self, base, seed, lr):
        g = torch.Generator().manual_seed(seed)
        self.base = base
        self.a = (torch.randn(RANK, DIM, generator=g) * 0.02).requires_grad_(True)
        self.b = torch.zeros(DIM, RANK, requires_grad=True)
        self.opt = torch.optim.AdamW([self.a, self.b], lr=lr)

    def out(self, x):
        return x @ self.base.T + (x @ self.a.T) @ self.b.T

    def step(self, x, y):
        self.opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(self.out(x), y)
        loss.backward()
        self.opt.step()
        return float(loss.detach())

    def dump(self):
        return write([
            Tensor(name=key(0, n), dtype="F32", shape=tuple(t.shape),
                   data=diloco.from_floats(array("f", t.detach().flatten().tolist()), "F32"))
            for n, t in (("A", self.a), ("B", self.b))
        ])

    def load(self, blob):
        got = {t.name: t for t in read(blob)[0]}
        with torch.no_grad():
            for n, t in (("A", self.a), ("B", self.b)):
                v = list(diloco.to_floats(got[key(0, n)].data, got[key(0, n)].dtype))
                t.copy_(torch.tensor(v).reshape(t.shape))
        self.opt.state.clear()


def problem(n_train, noise, seed=7):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(DIM, DIM, generator=g) * 0.1
    # A rank-RANK target the adapter can represent exactly.
    ta = torch.randn(RANK, DIM, generator=g) * 0.3
    tb = torch.randn(DIM, RANK, generator=g) * 0.3
    def clean(x):
        return x @ base.T + (x @ ta.T) @ tb.T
    xs = torch.randn(n_train, DIM, generator=g)
    ys = clean(xs) + torch.randn(n_train, DIM, generator=g) * noise
    hx = torch.randn(1024, DIM, generator=g)
    return base, xs, ys, hx, clean(hx)


def held(gr, hx, hy):
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(gr.out(hx), hy))


def batches(n, steps, bs, seed):
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        yield torch.randint(0, n, (bs,), generator=g)


def run(steps, bs, lr, n_train, noise, *, groups=1, sync_every=0,
        mom=0.9, nest=0.7, grad=0.3):
    base, xs, ys, hx, hy = problem(n_train, noise)
    old = (diloco.OUTER_MOMENTUM, diloco.OUTER_NESTEROV, diloco.OUTER_GRADIENT)
    diloco.OUTER_MOMENTUM, diloco.OUTER_NESTEROV, diloco.OUTER_GRADIENT = mom, nest, grad
    try:
        gs = [Group(base, 1 + i, lr) for i in range(groups)]
        # Every group gets its own slice, as corpus.shard() gives it.
        idx = [torch.arange(i, n_train, groups) for i in range(groups)]
        streams = [batches(len(idx[i]), steps, bs, 100 + i) for i in range(groups)]
        blob, momentum = b"", b""
        for step in range(steps):
            for i, gr in enumerate(gs):
                pick = idx[i][next(streams[i])]
                gr.step(xs[pick], ys[pick])
            if not sync_every or (step + 1) % sync_every or step + 1 >= steps:
                continue
            contrib = {i: [gr.dump()] for i, gr in enumerate(gs)}
            if not blob:
                blob = diloco.seed(contrib)
            else:
                up, momentum = diloco.apply(blob, momentum, contrib)
                blob = up.blob
            for gr in gs:
                gr.load(blob)
        if sync_every and blob:
            gs[0].load(blob)
        return held(gs[0], hx, hy)
    finally:
        diloco.OUTER_MOMENTUM, diloco.OUTER_NESTEROV, diloco.OUTER_GRADIENT = old


STEPS, BS, LR, N, NOISE = 200, 4, 0.02, 64, 0.6

print(f"data-limited: {N} noisy samples, batch {BS}, {STEPS} steps, noise {NOISE}")
print(f"  one group             {run(STEPS, BS, LR, N, NOISE):.6f}")
print(f"  two, no sync          {run(STEPS, BS, LR, N, NOISE, groups=2):.6f}")
for h in (5, 10, 20, 40):
    d = run(STEPS, BS, LR, N, NOISE, groups=2, sync_every=h)
    p = run(STEPS, BS, LR, N, NOISE, groups=2, sync_every=h, mom=0, nest=0, grad=1)
    print(f"  two, H={h:<3} diloco {d:.6f}   plain-average {p:.6f}")

print("\nouter momentum sweep at H=10")
for mom in (0.0, 0.3, 0.6, 0.9):
    print(f"  momentum {mom:<4} {run(STEPS, BS, LR, N, NOISE, groups=2, sync_every=10, mom=mom):.6f}")

print("\nhow it scales with groups (H=10, DiLoCo constants)")
for g in (1, 2, 4):
    v = run(STEPS, BS, LR, N, NOISE, groups=g, sync_every=10 if g > 1 else 0)
    print(f"  G={g}  {v:.6f}")

print("\n=== with the outer momentum off, which the sweep above prefers ===")
for g in (1, 2, 4):
    v = run(STEPS, BS, LR, N, NOISE, groups=g,
            sync_every=10 if g > 1 else 0, mom=0, nest=0, grad=1)
    print(f"  G={g}  {v:.6f}")

print("\n=== why momentum hurts here: how many outer steps a run even takes ===")
for steps in (200, 1000, 4000):
    outer = steps // 10
    d = run(steps, BS, LR, N, NOISE, groups=2, sync_every=10)
    p = run(steps, BS, LR, N, NOISE, groups=2, sync_every=10, mom=0, nest=0, grad=1)
    print(f"  {steps:>5} steps = {outer:>3} outer   diloco-0.9 {d:.6f}   plain {p:.6f}"
          f"   {'plain wins' if p < d else 'momentum wins'}")
