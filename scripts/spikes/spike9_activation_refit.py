#!/usr/bin/env python3
"""Spike 9: re-fit the activation coefficients for all-linear LoRA.

`profiler.py`'s `ACT_HIDDEN_TERMS` and `ACT_INTERMEDIATE_TERMS` were fitted with
adapters on `q_proj` and `v_proj` alone. All-linear became the default on
2026-08-30 and adapts about seven projections per block instead of two, each
keeping its own input for the backward pass. Most of those inputs are tensors
the base modules already store - q, k and v share one, gate and up share another
- so the increase is far below 3.5x, but `down_proj`'s input is
`intermediate`-sized rather than `hidden`-sized and none of it is zero.

The direction matters: the planner **understates** a stage, and understating is
the direction that OOMs.

**How this fits, and why it assumes nothing.**

The obvious method - vary tokens, take the slope - gives
`L * act_per_token + logit_per_token`, which needs the logits term to be already
correct in order to recover the activation term. That is fitting one claim
against another.

So this sweeps **layers and tokens together** and takes the mixed difference:

    peak(L, T) = weights(L) + logits(T) + L * a * T + constant
    d/dL       = weight_per_layer + a * T           <- logits gone
    d/dL/dT    = a                                  <- weights gone

Nothing about weights, logits, the optimiser or fragmentation survives into `a`,
because none of them depends on both L and T. What is left is exactly the
quantity the coefficients claim to be.

Two models with different `intermediate/hidden` ratios then give two equations
in the two unknowns:

    a / compute_bytes = ACT_HIDDEN_TERMS * hidden + ACT_INTERMEDIATE_TERMS * inter

Run:
    DSCP_HOME=... python3 scripts/spikes/spike9_activation_refit.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("DSCP_HOME", "/run/media/tonibirat/TOSHIBA_EXT/dscp"))
PYTHON = HOME / "runtime" / "py312" / "bin" / "python3"
TRAINER = REPO / "worker" / "trainer.py"

# Two token counts and two layer counts is the smallest grid the mixed
# difference needs. Widely separated on both axes so the differences are far
# above the noise of allocator rounding.
LAYERS = (8, 16)
TOKENS = (128, 512)
STEPS = 4


@dataclass
class Point:
    model: str
    layers: int
    tokens: int
    peak_mb: float


def run(model: str, layers: int, batch: int, seq: int, *, mode: str,
        recompute: bool = False) -> float | None:
    """One single-stage run. Returns peak VRAM in MB, or None if it failed."""
    cmd = [
        str(PYTHON), str(TRAINER),
        "--job-id", f"cal-{model}-{layers}-{batch * seq}",
        "--stage-idx", "0", "--total-stages", "1",
        "--model-dir", str(HOME / "models" / model),
        "--layer-start", "0", "--layer-end", str(layers),
        "--steps", str(STEPS), "--batch", str(batch), "--seq", str(seq),
        "--dtype", "nf4", "--device", "cuda",
        "--lora-mode", mode, "--lr", "1e-4",
    ]
    if recompute:
        cmd.append("--gradient-checkpointing")

    env = {
        **os.environ,
        "DSCP_HOME": str(HOME),
        "HF_HOME": str(HOME / "hf-cache"),
        # A progress bar per run is thousands of lines of carriage returns in
        # what is meant to be a table of numbers.
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TRANSFORMERS_VERBOSITY": "error",
    }
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    peak = None
    for line in proc.stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "done":
            peak = event.get("peak_vram_mb")
        if event.get("event") == "error":
            print(f"    error: {event.get('error', '')[:120]}")
    if peak is None:
        tail = proc.stderr.strip().splitlines()[-3:]
        print(f"    no result (exit {proc.returncode}): {' | '.join(tail)[:200]}")
    return peak


def sweep(model: str, mode: str, *, recompute: bool = False) -> list[Point]:
    out: list[Point] = []
    for layers in LAYERS:
        for tokens in TOKENS:
            batch, seq = 1, tokens
            peak = run(model, layers, batch, seq, mode=mode, recompute=recompute)
            if peak is None:
                continue
            out.append(Point(model, layers, tokens, peak))
            print(f"    {model:14s} L={layers:3d} T={tokens:4d}  peak {peak:9.1f} MB")
    return out


def per_token_per_layer(points: list[Point]) -> float | None:
    """The mixed difference, in bytes per token per layer."""
    grid = {(p.layers, p.tokens): p.peak_mb for p in points}
    (l0, l1), (t0, t1) = LAYERS, TOKENS
    try:
        mixed = (
            (grid[(l1, t1)] - grid[(l1, t0)]) - (grid[(l0, t1)] - grid[(l0, t0)])
        )
    except KeyError:
        return None
    return mixed * 1e6 / ((l1 - l0) * (t1 - t0))


def config(model: str) -> dict:
    return json.loads((HOME / "models" / model / "config.json").read_text())


def main() -> int:
    sys.path.insert(0, str(REPO))
    from daemon.models.profiler import (
        ACT_HIDDEN_TERMS,
        ACT_INTERMEDIATE_TERMS,
        COMPUTE_BYTES,
    )

    if not PYTHON.exists():
        print(f"no runtime at {PYTHON}")
        return 1

    cb = COMPUTE_BYTES["nf4"]
    models = sys.argv[1:] or ["SmolLM2-135M", "SmolLM2-1.7B"]
    rows = []
    for model in models:
        print(f"\n  sweeping {model} (all-linear, nf4)")
        a = per_token_per_layer(sweep(model, "all-linear"))
        if a is None:
            print(f"  {model}: incomplete grid, skipping")
            continue
        cfg = config(model)
        rows.append((model, cfg["hidden_size"], cfg["intermediate_size"], a))
        print(f"    -> {a:.1f} bytes per token per layer "
              f"({a / cb:.1f} elements)")

    print("\n  === fit ===")
    for model, hidden, inter, a in rows:
        predicted = (ACT_HIDDEN_TERMS * hidden + ACT_INTERMEDIATE_TERMS * inter) * cb
        print(f"  {model:14s} measured {a:9.1f}  current model {predicted:9.1f}  "
              f"ratio {a / predicted:.2f}")

    if len(rows) >= 2:
        (_, h0, i0, a0), (_, h1, i1, a1) = rows[0], rows[1]
        det = h0 * i1 - h1 * i0
        if abs(det) < 1e-9:
            print("  the two models have the same shape ratio; cannot separate the terms")
            return 0
        e0, e1 = a0 / cb, a1 / cb
        hidden_term = (e0 * i1 - e1 * i0) / det
        inter_term = (h0 * e1 - h1 * e0) / det
        print(f"\n  ACT_HIDDEN_TERMS       {ACT_HIDDEN_TERMS} -> {hidden_term:.2f}")
        print(f"  ACT_INTERMEDIATE_TERMS {ACT_INTERMEDIATE_TERMS} -> {inter_term:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
