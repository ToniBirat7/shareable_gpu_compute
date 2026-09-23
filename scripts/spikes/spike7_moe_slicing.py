#!/usr/bin/env python3
"""Spike 7: can a Mixture-of-Experts model be sliced the way a dense one is?

The received answer is no, or not cheaply. Expert parallelism splits a layer's
experts across machines, and every token then has to be routed to whichever
machine holds its top-k experts and routed back, which is an all-to-all exchange
per layer. On a campus Wi-Fi link measured at 9.8 MB/s in its slow direction
(Spike 1), that is not a thing anyone should build.

This spike asks whether we have that problem at all, and the answer turns on
what LoRA actually adapts. `LORA_TARGETS` is `q_proj` and `v_proj`: attention.
The experts are feed-forward, they are part of the frozen base, and D2 is
explicit that workers never update base weights. A frozen expert never leaves
the stage that holds it, so there is nothing to route.

What this checks, on a real MoE decoder built from config rather than
downloaded, because the question is about the architecture and not about any
particular checkpoint:

  1. the boundary contract holds: a stage rebuilds what a MoE block needs from
     the activation alone, and gradients flow back through it
  2. adapters land on attention and nowhere near an expert
  3. the experts and the router stay frozen through a backward pass
  4. the planner already sizes and places a real one

Run:
    HF_HOME=... python3 scripts/spikes/spike7_moe_slicing.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "worker"))


def check_architecture() -> bool:
    import torch
    from trainer import apply_lora
    from transformers import MixtralConfig, MixtralForCausalLM

    from daemon.models.boundary import (
        boundary_kwargs,
        find_decoder_layers,
        run_epilogue,
        run_layers,
    )

    cfg = MixtralConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
        num_local_experts=8, num_experts_per_tok=2,
    )
    model = MixtralForCausalLM(cfg).eval()
    # Exactly what load_stage does before adapters are applied.
    for p in model.parameters():
        p.requires_grad_(False)

    _, layers = find_decoder_layers(model)
    print(f"  decoder layers      : {len(layers)} x {type(layers[0]).__name__}")

    trainable = apply_lora(layers, range(1, 3), rank=4, alpha=8, compute_dtype=torch.float32)

    h = torch.randn(2, 8, cfg.hidden_size, requires_grad=True)
    kwargs, _ = boundary_kwargs(model, h)
    out = run_layers(layers, h, kwargs, 1, 3)
    run_epilogue(model, out).float().sum().backward()

    experts = [p for n, p in model.named_parameters() if "experts" in n]
    router = [p for n, p in model.named_parameters() if "block_sparse_moe.gate" in n]
    adapted = [n for n, m in model.named_modules() if type(m).__name__ == "LoRALinear"]

    ok = True
    checks = [
        ("stage forward returns an activation", tuple(out.shape) == (2, 8, cfg.hidden_size)),
        ("gradient reaches the stage input", bool(h.grad is not None and h.grad.abs().sum() > 0)),
        ("adapters receive gradients", all(p.grad is not None for p in trainable)),
        ("no adapter touches an expert", not any("experts" in n for n in adapted)),
        ("experts stay frozen", all(p.grad is None for p in experts)),
        ("router stays frozen", all(p.grad is None for p in router)),
    ]
    for label, passed in checks:
        print(f"  {'ok  ' if passed else 'FAIL'} {label}")
        ok = ok and passed

    trained = sum(p.numel() for p in trainable)
    total = sum(p.numel() for p in model.parameters())
    print(f"  trainable fraction  : {trained}/{total} = {100 * trained / total:.3f}%")
    return ok


def check_planning() -> bool:
    """The other half: does the solver already place a real MoE model?"""
    from daemon.models.profiler import profile_config
    from daemon.scheduler.topology import Peer, TopologyError, solve

    cfg = json.loads((REPO / "tests/fixtures/configs/mixtral-8x7b.json").read_text())
    profile = profile_config(cfg, name="Mixtral-8x7B", dtype="nf4", seq_len=2048)
    per_layer = profile.per_layer_bytes[0] / 1e9
    print(f"  Mixtral-8x7B at nf4 : {profile.num_layers} layers, "
          f"{profile.total_bytes() / 1e9:.1f} GB, {per_layer:.2f} GB per layer")
    print(f"  layers marked MoE   : {len(profile.moe_layer_indices)}")

    ok = False
    for n in (4, 6, 8):
        peers = [Peer(node_id=f"n{i}", tier=1, vram_free_gb=6.0, tflops=12.7) for i in range(n)]
        links = {(a.node_id, b.node_id): 25.0 for a in peers for b in peers if a is not b}
        try:
            plan = solve(peers, links, profile, seq_len=2048)
            need = [s.bytes_required / 1e9 for g in plan.groups for s in g.stages]
            print(f"  {n} x 6 GB laptops   : {plan.num_groups}G x {plan.stages_per_group}P, "
                  f"{min(need):.2f}-{max(need):.2f} GB each")
            ok = True
        except TopologyError as exc:
            print(f"  {n} x 6 GB laptops   : refused, {exc}")
    return ok


def main() -> int:
    print("=== Spike 7: MoE slicing ===")
    print("\narchitecture")
    a = check_architecture()
    print("\nplanning")
    b = check_planning()
    print("\nPASS" if a and b else "\nFAIL")
    return 0 if a and b else 1


if __name__ == "__main__":
    raise SystemExit(main())
