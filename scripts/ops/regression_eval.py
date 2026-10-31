#!/usr/bin/env python3
"""Regression eval: deterministic fixed-seed micro-job (D14, D21).

Catches software releases, dependency upgrades, or refactorings that degrade
training convergence or cause numerical divergence. Measures the loss curve of
a fixed-seed 4-layer LLaMA model against a golden reference trajectory measured
from master.

    python3 scripts/ops/regression_eval.py               # run check
    python3 scripts/ops/regression_eval.py --calibrate   # print reference curve
    python3 scripts/ops/regression_eval.py --device cuda # run on GPU if free
"""

from __future__ import annotations

import argparse
import json
import sys

# Golden reference loss values measured on master (seed 1234, batch 2, seq 64).
# Measured with AdamW (lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01).
GOLDEN_LOSSES: dict[int, float] = {
    1: 5.54133,
    5: 4.16690,
    10: 2.85298,
    15: 1.47153,
}

# Calibrated tolerance based on D14 (accounting/tolerance.py)
DEFAULT_ATOL = 1e-4
DEFAULT_RTOL = 5e-3
MIN_LOSS_DROP_RATIO = 0.15


def run_micro_job(device: str, steps: int = 15) -> list[tuple[int, float]]:
    """Runs a fixed-seed 4-layer LLaMA training loop and returns (step, loss)."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(1234)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)

    cfg = LlamaConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=8,
        vocab_size=256,
    )
    model = LlamaForCausalLM(cfg).to(device)
    model.train()

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    # Deterministic synthetic token stream: fixed sequence to measure genuine convergence
    torch.manual_seed(4321)
    inputs = torch.randint(0, 256, (2, 64), dtype=torch.long, device=device)
    labels = inputs.clone()

    results: list[tuple[int, float]] = []
    for step in range(steps):
        opt.zero_grad()
        out = model(input_ids=inputs, labels=labels)
        loss = out.loss
        if torch.isnan(loss) or torch.isinf(loss):
            raise FloatingPointError(f"Step {step + 1}: loss produced NaN or Inf")
        loss.backward()
        opt.step()
        results.append((step + 1, round(float(loss.item()), 5)))

    return results


def check_trajectory(
    losses: list[tuple[int, float]],
    golden: dict[int, float],
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> tuple[bool, list[str]]:
    """Verifies that the actual loss trajectory matches golden reference."""
    loss_map = dict(losses)
    logs: list[str] = []
    passed = True

    # Check 1: Loss must decrease by at least MIN_LOSS_DROP_RATIO
    first_loss = loss_map.get(1)
    last_loss = losses[-1][1]
    if first_loss is not None and first_loss > 0:
        drop = (first_loss - last_loss) / first_loss
        if drop < MIN_LOSS_DROP_RATIO:
            passed = False
            logs.append(
                f"FAIL: loss dropped only {drop:.1%} from step 1 ({first_loss}) to step "
                f"{losses[-1][0]} ({last_loss}); minimum required is {MIN_LOSS_DROP_RATIO:.1%}"
            )
        else:
            logs.append(
                f"PASS: loss decreased by {drop:.1%} ({first_loss} -> {last_loss})"
            )

    # Check 2: Compare against golden checkpoints
    for step, ref_loss in sorted(golden.items()):
        act_loss = loss_map.get(step)
        if act_loss is None:
            continue
        diff = abs(act_loss - ref_loss)
        allowed = atol + rtol * ref_loss
        ok = diff <= allowed
        verdict = "PASS" if ok else "FAIL"
        if not ok:
            passed = False
        logs.append(
            f"{verdict}: step {step:2d} actual={act_loss:.5f} golden={ref_loss:.5f} "
            f"diff={diff:.5f} allowed={allowed:.5f}"
        )

    return passed, logs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="compute device (default: cpu)",
    )
    ap.add_argument("--steps", type=int, default=15, help="number of steps (default: 15)")
    ap.add_argument("--calibrate", action="store_true", help="output golden reference JSON")
    ap.add_argument("--atol", type=float, default=DEFAULT_ATOL, help="absolute tolerance")
    ap.add_argument("--rtol", type=float, default=DEFAULT_RTOL, help="relative tolerance")
    args = ap.parse_args()

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Running regression eval on {device} (torch {torch.__version__})...")
    losses = run_micro_job(device, steps=args.steps)

    if args.calibrate:
        checkpoints = {step: val for step, val in losses if step in (1, 5, 10, 15)}
        print("\nCalibrated golden loss checkpoints:")
        print(json.dumps(checkpoints, indent=2))
        return 0

    passed, logs = check_trajectory(
        losses,
        GOLDEN_LOSSES,
        atol=args.atol,
        rtol=args.rtol,
    )
    for line in logs:
        print(f"  {line}")

    if not passed:
        print("\nRegression eval FAILED: training trajectory diverged from reference.")
        return 1

    print("\nRegression eval PASSED: model converges cleanly within tolerance band.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
