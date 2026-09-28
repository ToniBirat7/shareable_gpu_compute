#!/usr/bin/env python3
"""Does int8 at a pipeline boundary cost anything a run can see? (D32)

Two measurements, on one machine, because neither needs a second one:

**cost** - how long `daemon/net/codec.py` takes to encode and decode a real
boundary tensor on this GPU, against how long its bytes take on each link.

**quality** - the same pre-training run from scratch, twice or more, with the
model cut into stages inside one process. At every cut the activation is
encoded and decoded on the way forward and its gradient on the way back,
exactly what two stages over the wire would do, so the only difference between
the runs is the rounding. Same initial weights, same batches, same order.
A second plain run with a different data order gives the noise floor to read
the difference against (`--variants none none@1 int8`).

    $DSCP_PY scripts/ops/bench_boundary.py [--out f.json] cost
    $DSCP_PY scripts/ops/bench_boundary.py [--out f.json] quality --steps 600 --stages 3
    $DSCP_PY scripts/ops/bench_boundary.py quality --mode lora --model-dir .../SmolLM2-1.7B \
        --lr 2e-4 --stages 4                           # O14: LoRA on a frozen nf4 base

Needs torch and transformers (the runtime's python), the model's config in
`$DATA/dscp/models/<model>`, and a corpus `.bin` (`--corpus`). Only the
config is read: the model is built from random weights, as a pre-training job
would.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from daemon.data.store import Corpus  # noqa: E402
from daemon.net import codec  # noqa: E402

DATA = Path(os.environ.get("DSCP_DATA", "/run/media/tonibirat/New Volume"))
CORPUS = DATA / "dscp/datasets/corpora/08bfce3335cc8d4ae4d9cb784b8fe303.bin"

# The links in `research/WIRED_LINKS.md` §10, in MB/s.
LINKS = {"Wi-Fi 9.8": 9.8, "Wi-Fi 26.6": 26.6, "cable as measured": 58.0, "1 GbE": 117.0}


def roundtrip(t: torch.Tensor) -> torch.Tensor:
    enc = codec.encode({"h": t}, ("h",))
    return codec.decode(enc)["h"]


class Boundary(torch.autograd.Function):
    """Identity, except that both directions cross an int8 wire."""

    @staticmethod
    def forward(ctx, x):  # type: ignore[override]
        return roundtrip(x)

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        return roundtrip(g)


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ───────────────────────── cost ─────────────────────────


def cost(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for batch, seq, hidden in [(4, 512, 576), (8, 1024, 960), (8, 1024, 2048), (2, 256, 5120)]:
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.randn(batch, seq, hidden, device=device, dtype=dtype)
            for _ in range(3):
                roundtrip(x)
            sync()
            n = 20
            t0 = time.perf_counter()
            for _ in range(n):
                enc = codec.encode({"h": x}, ("h",))
            sync()
            t_enc = (time.perf_counter() - t0) / n
            t0 = time.perf_counter()
            for _ in range(n):
                codec.decode(enc)
            sync()
            t_dec = (time.perf_counter() - t0) / n
            plain = x.numel() * x.element_size()
            sent = enc["h"].numel() + enc["h~scale"].numel() * enc["h~scale"].element_size()
            err = (codec.decode(enc)["h"].float() - x.float()).norm() / x.float().norm()
            row = {
                "shape": [batch, seq, hidden], "dtype": str(dtype).split(".")[-1],
                "plain_mb": plain / 1e6, "int8_mb": sent / 1e6,
                "encode_ms": t_enc * 1e3, "decode_ms": t_dec * 1e3,
                "relative_error": float(err),
                "saved_ms": {k: (plain - sent) / (v * 1e6) * 1e3 for k, v in LINKS.items()},
            }
            rows.append(row)
            print(f"{str(row['shape']):>18} {row['dtype']:>8}: {row['plain_mb']:7.2f} -> "
                  f"{row['int8_mb']:6.2f} MB, encode {row['encode_ms']:.2f} ms, decode "
                  f"{row['decode_ms']:.2f} ms, error {row['relative_error']:.4f}; saves "
                  + ", ".join(f"{k} {v:.0f} ms" for k, v in row["saved_ms"].items()))
    return {"device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "rows": rows}


# ───────────────────────── quality ─────────────────────────


def build(model_dir: Path, seed: int, device: torch.device):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_dir)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    return model.to(device=device, dtype=torch.float32)


def build_lora(model_dir: Path, seed: int, rank: int, device: torch.device):
    """A pretrained base at nf4 with all-linear adapters, through the trainer's
    own loader and wrapper, so what is measured is what a LoRA job runs (D2)."""
    sys.path.insert(0, str(REPO / "worker"))
    import trainer  # needs torch and bitsandbytes, and only the lora mode does
    from transformers import AutoConfig

    n = AutoConfig.from_pretrained(model_dir).num_hidden_layers
    model = trainer.load_stage(model_dir, device, 0, n, "nf4")[0]
    torch.manual_seed(seed)
    _, layers = trainer.find_decoder_layers(model)
    trainable = trainer.apply_lora(layers, range(n), rank=rank, alpha=2 * rank,
                                   compute_dtype=torch.bfloat16)
    model.train()
    return model, trainable


def cut(model, stages: int, codec_name: str) -> list:
    """Put a boundary after the last layer of every stage but the last."""
    layers = model.model.layers
    n = len(layers)
    ends = [round(n * (s + 1) / stages) - 1 for s in range(stages - 1)]
    hooks = []
    if codec_name == "none":
        return hooks

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (Boundary.apply(output[0]), *output[1:])
        return Boundary.apply(output)

    for i in ends:
        hooks.append(layers[i].register_forward_hook(hook))
    return hooks


def batches(corpus: Corpus, seq: int, batch: int, start: int, count: int, order_seed: int):
    g = torch.Generator().manual_seed(order_seed)
    idx = (torch.randperm(count, generator=g) + start).tolist()
    for i in range(0, len(idx) - batch + 1, batch):
        rows = [corpus.window(j, seq + 1)[0] for j in idx[i:i + batch]]
        yield torch.tensor(rows, dtype=torch.long)


def evaluate(model, held: list[torch.Tensor], device: torch.device) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        for ids in held:
            total += float(_loss(model, ids.to(device)))
    model.train()
    return total / len(held)


def _loss(model, ids: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=ids[:, :-1]).logits
    return torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))


def run(args: argparse.Namespace, variant: str, corpus: Corpus, held: list) -> dict:
    codec_name, _, order = variant.partition("@")
    device = torch.device("cuda")
    if args.mode == "lora":
        model, params = build_lora(args.model_dir, args.seed, args.lora_rank, device)
    else:
        model = build(args.model_dir, args.seed, device)
        params = list(model.parameters())
    hooks = cut(model, args.stages, codec_name)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1 if args.mode == "pretrain" else 0.0)
    warm = max(1, args.steps // 20)

    def lr_at(step: int) -> float:
        if step < warm:
            return args.lr * (step + 1) / warm
        p = (step - warm) / max(1, args.steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    train_windows = args.train_windows
    stream = batches(corpus, args.seq, args.batch, 0, train_windows, int(order or 0) + 1)
    curve, evals = [], []
    t0 = time.perf_counter()
    for step in range(args.steps):
        ids = next(stream).to(device)
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = _loss(model, ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        curve.append(loss.item())
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            evals.append((step + 1, evaluate(model, held, device)))
            print(f"  {variant:>8} step {step + 1:5d}: train {sum(curve[-50:]) / len(curve[-50:]):.4f}"
                  f"  held-out {evals[-1][1]:.4f}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    for h in hooks:
        h.remove()
    del model, opt
    torch.cuda.empty_cache()
    return {"variant": variant, "curve": curve, "evals": evals,
            "final_held_out": evals[-1][1], "seconds": time.perf_counter() - t0}


def quality(args: argparse.Namespace) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = True
    corpus = Corpus(args.corpus)
    total = corpus.windows(args.seq + 1)
    args.train_windows = min(total - args.held_windows, args.steps * args.batch)
    held_start = total - args.held_windows
    held = list(batches(corpus, args.seq, args.batch, held_start, args.held_windows, 0))
    results = []
    for variant in args.variants:
        print(f"== {variant}", flush=True)
        results.append(run(args, variant, corpus, held))
    base = results[0]["final_held_out"]
    print("\nfinal held-out loss:")
    for r in results:
        print(f"  {r['variant']:>8}: {r['final_held_out']:.4f}  ({r['final_held_out'] - base:+.4f})")
    return {"model": args.model_dir.name, "mode": args.mode, "stages": args.stages,
            "steps": args.steps,
            "batch": args.batch, "seq": args.seq, "lr": args.lr, "seed": args.seed,
            "results": results}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("cost")
    q = sub.add_parser("quality")
    q.add_argument("--mode", choices=("pretrain", "lora"), default="pretrain",
                   help="pretrain: random weights, all trained. lora: the pretrained "
                        "base at nf4, frozen, all-linear adapters trained (O14)")
    q.add_argument("--lora-rank", type=int, default=16)
    q.add_argument("--model-dir", type=Path, default=DATA / "dscp/models/SmolLM2-135M")
    q.add_argument("--corpus", type=Path, default=CORPUS)
    q.add_argument("--variants", nargs="+", default=["none", "none@1", "int8"])
    q.add_argument("--stages", type=int, default=3)
    q.add_argument("--steps", type=int, default=600)
    q.add_argument("--batch", type=int, default=4)
    q.add_argument("--seq", type=int, default=512)
    q.add_argument("--lr", type=float, default=1e-3)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--eval-every", type=int, default=100)
    q.add_argument("--held-windows", type=int, default=256)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    result = cost(args) if args.what == "cost" else quality(args)
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))
        print(f"\n{args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
