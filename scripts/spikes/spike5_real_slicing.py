#!/usr/bin/env python3
"""Spike 5: does the plan survive contact with real weights?

Everything built so far runs on `config.json` alone. The profiler reads a few
kilobytes of JSON, the solver turns that into stage boundaries, and neither has
ever been checked against a tensor. This closes that loop on SmolLM2-135M, a
real `LlamaForCausalLM` small enough to download in seconds:

    config.json -> profile_file -> solve -> slice real weights at exactly those
    boundaries -> assert the logits match the unsplit model

It validates `daemon/models/boundary.py` directly rather than a copy of it, so a
pass here is a statement about the shipped code.

The questions, ordered by how much a wrong answer costs:

  1  Is `model.model.layers` still the decoder ModuleList on transformers 5.x?
     `uv.lock` resolves 5.8.1 against a `>=4.40` constraint, so the path this
     project assumes has never run on the version it would ship.
  2  What actually has to cross a stage boundary? `daemon/execution/runner.py`
     calls `layers[i](hidden)[0]`, which cannot work on any recent version.
     This records the real contract by observing a normal forward.
  3  Can a stage-0 worker rebuild that prologue with only its own shard?
  4  Do the profiler's predicted bytes match the weights on disk?
  5  Does autograd cross a real boundary exactly? Spike 2 proved this on a
     synthetic stack; a real block adds residuals, norms and rotary embeddings.

Run:
    python scripts/spike5_real_slicing.py [--model DIR] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from daemon.models.boundary import (  # noqa: E402
    boundary_kwargs,
    build_prologue,
    find_decoder_layers,
    run_epilogue,
    run_layers,
)
from daemon.models.profiler import estimate_parameters, profile_file  # noqa: E402
from daemon.scheduler.topology import Peer, solve  # noqa: E402

SEQ = 128
BATCH = 2
SEED = 1234

results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return ok


def header(text: str) -> None:
    print(f"\n{text}\n{'-' * len(text)}")


def capture_layer_inputs(model, layers, input_ids):
    """Record exactly what each block receives during a normal forward.

    Observation beats reading the source: this is the contract a worker has to
    reproduce, for this version, on this architecture.
    """
    captured: dict[int, dict] = {}
    handles = []

    def hook(idx):
        def fn(_mod, args, kwargs):
            captured[idx] = {
                "positional": len(args),
                "kwargs": {k: v for k, v in kwargs.items() if v is not None},
                "hidden_in": args[0] if args else kwargs.get("hidden_states"),
            }
        return fn

    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_pre_hook(hook(i), with_kwargs=True))
    with torch.no_grad():
        # use_cache=False matters: a Cache is written into by the forward, and
        # replaying the captured kwargs against a populated one would attend
        # over a doubled sequence and quietly give different logits.
        out = model(input_ids=input_ids, use_cache=False)
    for h in handles:
        h.remove()
    return captured, out.logits


def forward_split(model, layers, hidden, kwargs, boundaries):
    """Drive the model one stage at a time, as separate workers would."""
    for start, end in boundaries:
        hidden = run_layers(layers, hidden, kwargs, start, end)
    return run_epilogue(model, hidden)


def _results_dir(repo: Path) -> Path:
    """Measurements land in results/, not scattered at the repo root.

    Gitignored: these are local measurements, not source. The one that matters
    is the reference curve a later run compares against.
    """
    d = repo / "results"
    d.mkdir(exist_ok=True)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/run/media/tonibirat/TOSHIBA_EXT/dscp/models/SmolLM2-135M")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model_dir = Path(args.model)
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"no config.json under {model_dir}")

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    device = torch.device(args.device)
    print(f"transformers {transformers.__version__} | torch {torch.__version__} | {device}")
    if device.type == "cuda":
        cap = ".".join(map(str, torch.cuda.get_device_capability(0)))
        free, total = torch.cuda.mem_get_info()
        print(f"gpu: {torch.cuda.get_device_name(0)} sm{cap} "
              f"{free / 1e9:.2f} GB free of {total / 1e9:.2f} GB")

    torch.manual_seed(SEED)

    # ── plan from config.json alone, as the orchestrator would ──
    header("Plan (config.json only, no weights read)")
    profile = profile_file(model_dir / "config.json", name="SmolLM2-135M", dtype="float32")
    peers = [Peer(f"lab{i}", 1, 6.0, 12.7) for i in range(4)]
    links = {(a.node_id, b.node_id): 25.0 for a in peers for b in peers if a is not b}
    plan = solve(peers, links, profile, seq_len=SEQ)
    stages = plan.groups[0].stages
    boundaries = [(s.layer_start, s.layer_end) for s in stages]
    print(f"  {profile.num_layers} layers, hidden {profile.hidden_size}, "
          f"tied={profile.tie_word_embeddings}")
    print(f"  {plan.stages_per_group} stages: " +
          ", ".join(f"{s.node_id}[{s.layer_start}:{s.layer_end}]" for s in stages))

    header("Loading real weights")
    cfg = AutoConfig.from_pretrained(model_dir)
    try:  # `torch_dtype` was renamed `dtype` in transformers 5.x
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, config=cfg)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float32, config=cfg
        )
    model = model.to(device).eval()
    print(f"  {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters loaded")

    # ── 1. module layout ──
    header(f"1. Module layout on transformers {transformers.__version__}")
    path, layers = find_decoder_layers(model)
    check("decoder blocks live at the assumed path", path == "model.layers",
          f"found {len(layers)} blocks at model.{path}")
    check("layer count matches config", len(layers) == profile.num_layers,
          f"{len(layers)} vs {profile.num_layers}")
    lo, hi = boundaries[0]
    sliced = layers[lo:hi]
    check("the ModuleList slices", isinstance(sliced, torch.nn.ModuleList),
          f"layers[{lo}:{hi}] -> {type(sliced).__name__} of {len(sliced)}")
    print(f"  block type: {type(layers[0]).__name__}")

    # ── 2. tied embeddings, on the actual tensors ──
    header("2. Tied embeddings")
    emb_w = model.model.embed_tokens.weight
    head_w = model.lm_head.weight
    shared = emb_w.data_ptr() == head_w.data_ptr()
    check("weights share storage exactly as the profiler predicted",
          shared == profile.tie_word_embeddings,
          f"data_ptr shared={shared}, profile said tie={profile.tie_word_embeddings}")

    # ── 3. profiler predictions vs the weights on disk ──
    header("3. Profiler predictions vs real parameter bytes")

    def nbytes(mod) -> int:
        seen, total = set(), 0
        for p in mod.parameters():
            if p.data_ptr() in seen:
                continue
            seen.add(p.data_ptr())
            total += p.numel() * 4  # profiled as float32
        return total

    real_layer = nbytes(layers[0])
    pred_layer = profile.per_layer_bytes[0]
    check("per-layer bytes within 2%", 0.98 < real_layer / pred_layer < 1.02,
          f"predicted {pred_layer / 1e6:.2f} MB, real {real_layer / 1e6:.2f} MB "
          f"({real_layer / pred_layer:.4f}x)")

    real_emb = emb_w.numel() * 4
    check("embedding bytes within 1%", 0.99 < real_emb / profile.embedding_bytes < 1.01,
          f"predicted {profile.embedding_bytes / 1e6:.2f} MB, real {real_emb / 1e6:.2f} MB")

    real_total = sum(p.numel() for p in model.parameters())
    est_total = estimate_parameters(profile, dtype="float32")
    check("whole-model parameter count within 3%", 0.97 < est_total / real_total < 1.03,
          f"estimated {est_total / 1e6:.1f}M, real {real_total / 1e6:.1f}M")

    # ── 4. the boundary contract, by observation ──
    header("4. What a decoder block actually receives")
    ids = torch.randint(0, cfg.vocab_size, (BATCH, SEQ), device=device)
    captured, ref_logits = capture_layer_inputs(model, layers, ids)
    first = captured[0]
    contract = sorted(first["kwargs"])
    print(f"  positional args: {first['positional']}")
    for k, v in sorted(first["kwargs"].items()):
        if torch.is_tensor(v):
            print(f"    {k:22s} tensor {tuple(v.shape)} {v.dtype}")
        elif isinstance(v, tuple) and v and torch.is_tensor(v[0]):
            print(f"    {k:22s} tuple of {len(v)} x {tuple(v[0].shape)} {v[0].dtype}")
        else:
            print(f"    {k:22s} {type(v).__name__}={v}")
    check("position_embeddings is required at the boundary",
          "position_embeddings" in first["kwargs"],
          "so runner.py calling layers[i](hidden) alone cannot work")
    check("every block takes the same auxiliary inputs",
          sorted(captured[len(layers) // 2]["kwargs"]) == contract,
          "one contract covers all stages")

    # ── 5a. slicing, replaying the observed prologue ──
    header("5a. Split forward using the captured prologue")
    with torch.no_grad():
        split_logits = forward_split(
            model, layers, captured[0]["hidden_in"], dict(captured[0]["kwargs"]), boundaries
        )
    d = (split_logits - ref_logits).abs().max().item()
    check("logits identical to the unsplit model", d == 0.0,
          f"max abs diff {d:.3e} over {ref_logits.numel()} logits")

    # ── 5b. slicing, with the prologue rebuilt from a stage-0 shard ──
    header("5b. Split forward with the prologue rebuilt by build_prologue()")
    with torch.no_grad():
        h0, kwargs, how = build_prologue(model, ids)
        split_b = forward_split(model, layers, h0, kwargs, boundaries)
    for k, v in how.items():
        print(f"  {k:8s} {v}")
    db = (split_b - ref_logits).abs().max().item()
    check("reconstructed prologue reproduces the model exactly", db == 0.0,
          f"max abs diff {db:.3e}")
    check("reconstructed hidden state matches the captured one",
          torch.equal(h0, captured[0]["hidden_in"]))

    # ── 5c. every stage rebuilding its own kwargs, as separate processes do ──
    header("5c. Each stage rebuilding the contract from the tensor it received")
    with torch.no_grad():
        h, kw, _ = build_prologue(model, ids)
        for n, (start, end) in enumerate(boundaries):
            if n > 0:
                # A peer sends an activation and nothing else. This is the
                # situation daemon/execution/runner.py is actually in.
                kw, _ = boundary_kwargs(model, h)
            h = run_layers(layers, h, kw, start, end)
        indep = run_epilogue(model, h)
    di = (indep - ref_logits).abs().max().item()
    check("a stage can rebuild the contract from the activation alone", di == 0.0,
          f"max abs diff {di:.3e}; nothing but the tensor crosses the wire")

    # ── 6. stage residency against the solver's own numbers ──
    header("6. Stage weight bytes vs the solver's prediction")
    for s in stages:
        real = sum(nbytes(layers[i]) for i in range(s.layer_start, s.layer_end))
        pred = sum(profile.per_layer_bytes[s.layer_start:s.layer_end])
        if s.holds_embedding or (s.holds_head and profile.tie_word_embeddings):
            real += real_emb
            pred += profile.embedding_bytes
        elif s.holds_head:
            real += head_w.numel() * 4
            pred += profile.lm_head_bytes
        check(f"stage {s.node_id}[{s.layer_start}:{s.layer_end}] weight bytes",
              0.98 < real / pred < 1.02,
              f"predicted {pred / 1e6:7.2f} MB, real {real / 1e6:7.2f} MB")

    # ── 7. autograd across a real boundary ──
    header("7. Gradients across a real stage boundary")
    for p in model.parameters():
        p.requires_grad_(False)
    target = layers[boundaries[1][0]].mlp.down_proj.weight  # first block of stage 1
    target.requires_grad_(True)

    def loss_of(logits):
        return logits.float().pow(2).mean()

    model.zero_grad(set_to_none=True)
    h, kw, _ = build_prologue(model, ids)
    loss_of(forward_split(model, layers, h, kw, [(0, len(layers))])).backward()
    ref_grad = target.grad.detach().clone()

    # The same computation with the boundary cut, as separate processes run it:
    # each stage detaches its input so no graph spans a boundary, and the
    # gradient is carried back across by hand exactly as the wire would.
    model.zero_grad(set_to_none=True)
    stage_in: list[torch.Tensor] = []
    stage_out: list[torch.Tensor] = []
    h, kw, _ = build_prologue(model, ids)
    for start, end in boundaries:
        h = h.detach().requires_grad_(True)
        stage_in.append(h)
        h = run_layers(layers, h, kw, start, end)
        stage_out.append(h)

    loss_of(run_epilogue(model, stage_out[-1])).backward()
    # stage_in[k+1] is stage_out[k] detached, so its gradient is precisely what
    # the stage upstream must receive.
    grad = stage_in[-1].grad
    for k in range(len(boundaries) - 2, -1, -1):
        stage_out[k].backward(grad)
        grad = stage_in[k].grad
    split_grad = target.grad.detach().clone()

    num = (ref_grad - split_grad).abs().max().item()
    denom = ref_grad.abs().max().item()
    check("gradient at a boundary-crossing parameter matches end to end",
          num <= 1e-6 * max(denom, 1e-12),
          f"max abs diff {num:.3e} against a max gradient of {denom:.3e}")

    # ── 8. a peer really does hold only its own stage ──
    # The whole topology solver rests on this: a machine assigned layers
    # [a, b) needs their bytes in VRAM and not the model's. Every check so far
    # had the entire model resident, so none of them tested it.
    if device.type == "cuda":
        header("8. Resident VRAM for one stage alone")
        model.zero_grad(set_to_none=True)
        model.to("cpu")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()

        s1 = stages[1]  # a middle stage: no embedding, no head
        shard = torch.nn.ModuleList(
            [layers[i] for i in range(s1.layer_start, s1.layer_end)]
        ).to(device)
        resident = torch.cuda.memory_allocated() - before
        predicted = sum(profile.per_layer_bytes[s1.layer_start:s1.layer_end])
        full = sum(profile.per_layer_bytes) + profile.embedding_bytes
        check(f"stage {s1.node_id} alone occupies its predicted VRAM",
              0.95 < resident / predicted < 1.10,
              f"predicted {predicted / 1e6:.1f} MB, resident {resident / 1e6:.1f} MB "
              f"({resident / full:.0%} of the whole model)")
        assert shard is not None  # keep the shard alive across the measurement

    # ── summary ──
    header("Summary")
    failed = [n for n, ok in results if not ok]
    for n, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"\n  {len(results) - len(failed)}/{len(results)} passed")
    if device.type == "cuda":
        print(f"  peak GPU memory: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")

    out_path = _results_dir(REPO) / f"spike5-result-{device.type}.json"
    out_path.write_text(json.dumps({
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "layer_path": f"model.{path}",
        "boundary_kwargs": contract,
        "boundaries": boundaries,
        "prologue": how,
        "passed": len(results) - len(failed),
        "total": len(results),
        "failed": failed,
    }, indent=2))
    print(f"  wrote {out_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
