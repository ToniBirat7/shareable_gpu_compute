#!/usr/bin/env python3
"""Measure how far apart two honest backends' gradients land (D14).

D14 verifies work within a tolerance rather than by hashing, because Spike 2b
measured two honest CPUs disagreeing by 1.49e-08 on the same computation. That
figure is one pairing of two consumer x86 chips at float32. It is the mildest
case anyone will meet, and using it as the production tolerance would be
calibrating a heterogeneous pool against its most homogeneous corner.

This runs the same microbatch through the same decoder stage on every backend
this machine has and reports the divergence between each pair.

**No single machine can answer this.** The question is about differences between
architectures, and a laptop has one GPU. So the output is JSON, and `--merge`
combines files from different machines into one table. Run it wherever you can,
keep the files, merge them.

    python3 scripts/ops/calibrate_tolerance.py                    # this machine
    python3 scripts/ops/calibrate_tolerance.py --out mine.json
    python3 scripts/ops/calibrate_tolerance.py --merge *.json     # everyone's

What is compared is the **gradient of the stage input**, because that is what
crosses the wire and what a verifier would recompute. Comparing the loss instead
would hide divergence inside the backward pass, which is where the reductions
that differ actually live.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from daemon.accounting.tolerance import (  # noqa: E402
    TOLERANCES,
    compare,
    required_rtol,
)

SEED = 1234


def backends() -> list[str]:
    """Every backend this machine can actually run, cheapest check first."""
    import torch

    found = ["cpu"]
    if torch.cuda.is_available():
        found.append("cuda")
    # D3 puts Apple Silicon in v2, but the calibration is exactly the thing that
    # should be taken before the port rather than after it.
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        found.append("mps")
    return found


def describe(device: str) -> str:
    import torch

    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        return f"{p.name} sm_{p.major}{p.minor}"
    if device == "mps":
        return f"Apple {platform.machine()}"
    return f"{platform.processor() or platform.machine()}"


def run_stage(device: str, dtype: str, layers: int, hidden: int, seq: int) -> list[float]:
    """One stage's forward and backward. Returns the input gradient, flattened.

    Deterministic by construction: the same seed builds the same weights and the
    same activation on every backend, so anything that differs afterwards is the
    hardware, which is the entire measurement.
    """
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    from daemon.models.boundary import boundary_kwargs, find_decoder_layers, run_layers

    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
                   "float16": torch.float16}[dtype]

    torch.manual_seed(SEED)
    cfg = LlamaConfig(
        hidden_size=hidden, intermediate_size=hidden * 2, num_hidden_layers=layers,
        num_attention_heads=8, num_key_value_heads=8, vocab_size=256,
    )
    model = LlamaForCausalLM(cfg).to(device=device, dtype=torch_dtype).eval()
    _, blocks = find_decoder_layers(model)

    torch.manual_seed(SEED)
    h = torch.randn(1, seq, hidden, dtype=torch_dtype).to(device).requires_grad_(True)
    kwargs, _ = boundary_kwargs(model, h)
    out = run_layers(blocks, h, kwargs, 0, layers)
    out.float().sum().backward()
    assert h.grad is not None
    return h.grad.detach().float().cpu().flatten().tolist()


def measure(dtypes: list[str], layers: int, hidden: int, seq: int) -> dict[str, Any]:
    import torch

    available = backends()
    print(f"backends: {', '.join(f'{b} ({describe(b)})' for b in available)}")

    results: dict[str, Any] = {
        "host": platform.node(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "backends": {b: describe(b) for b in available},
        "shape": {"layers": layers, "hidden": hidden, "seq": seq},
        "pairs": [],
    }

    for dtype in dtypes:
        grads: dict[str, list[float]] = {}
        for b in available:
            try:
                grads[b] = run_stage(b, dtype, layers, hidden, seq)
            except Exception as exc:  # noqa: BLE001 - a backend that cannot is data
                print(f"  {dtype:9} {b:5}: unavailable ({type(exc).__name__}: {exc})")
        names = sorted(grads)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                d = compare(grads[a], grads[b], dtype)
                atol, _ = TOLERANCES[dtype]
                need = required_rtol(grads[a], grads[b], atol)
                verdict = (
                    "within the calibrated tolerance" if d.agrees
                    else f"OUTSIDE it, {d.violations}/{d.count} elements; "
                         f"would need rtol >= {need:.2e} at atol {atol:.1e}"
                )
                print(
                    f"  {dtype:9} {a} vs {b}: max_abs {d.max_abs:.3e} "
                    f"max_rel {d.max_rel:.3e}  {verdict}"
                )
                results["pairs"].append({
                    "dtype": dtype, "a": a, "b": b,
                    "a_desc": describe(a), "b_desc": describe(b),
                    "required_rtol": need,
                    **d.as_json(),
                })
    return results


def merge(paths: list[str]) -> None:
    """One table from many machines, because no machine has the diversity."""
    rows: list[dict[str, Any]] = []
    for p in paths:
        data = json.loads(Path(p).read_text())
        for pair in data["pairs"]:
            rows.append({**pair, "host": data["host"]})
    if not rows:
        print("no measurements in those files")
        return

    print(f"{'dtype':10} {'a':22} {'b':22} {'max_abs':>11} {'max_rel':>11}  ok")
    for r in sorted(rows, key=lambda x: (x["dtype"], -x["max_abs"])):
        print(
            f"{r['dtype']:10} {r['a_desc'][:22]:22} {r['b_desc'][:22]:22} "
            f"{r['max_abs']:11.3e} {r['max_rel']:11.3e}  "
            f"{'yes' if r['agrees'] else 'NO'}"
        )

    print("\nWorst observed per precision, and what is currently calibrated:")
    for dtype in sorted({r["dtype"] for r in rows}):
        worst = max((r for r in rows if r["dtype"] == dtype), key=lambda r: r["max_abs"])
        atol, rtol = TOLERANCES.get(dtype, (float("nan"), float("nan")))
        # Marked on whether the pair actually passed, not on max_abs against
        # atol. The test is `|a-b| <= atol + rtol*|b|` and the relative term
        # carries most of it, so comparing against atol alone flags pairs that
        # are comfortably inside and invites someone to widen a tolerance that
        # did not need widening.
        head = "  " if worst["agrees"] else "! "
        print(
            f"{head}{dtype:10} worst max_abs {worst['max_abs']:.3e} "
            f"({worst['a_desc']} vs {worst['b_desc']}), atol {atol:.3e} rtol {rtol:.3e}"
        )
    if any(not r["agrees"] for r in rows):
        print(
            "\nAt least one honest pair fell outside the tolerance. That is the "
            "tolerance being wrong, not the peers: raise it in "
            "daemon/accounting/tolerance.py and say which pairing forced it."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merge", nargs="+", metavar="FILE",
                    help="combine measurements taken on different machines")
    ap.add_argument("--out", metavar="FILE", help="write this machine's measurements")
    ap.add_argument("--dtypes", nargs="+", default=["float32", "bfloat16"])
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seq", type=int, default=64)
    args = ap.parse_args()

    if args.merge:
        merge(args.merge)
        return 0

    results = measure(args.dtypes, args.layers, args.hidden, args.seq)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.out}")
        print("Take this on other hardware too and merge them; one machine has "
              "one GPU, and the question is about the differences between them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
