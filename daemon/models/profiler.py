"""Build a `ModelProfile` from a HuggingFace `config.json`.

The topology solver needs per-layer costs, and `config.json` is a few kilobytes,
so a model can be planned without downloading any weights.

Only four properties actually affect where a model can be cut (D19). Everything
else in a config - attention variant, RoPE flavour, norm placement, activation -
is internal to a block and invisible to the splitter:

  1. tied embeddings      one tensor needed at both ends of the pipeline
  2. MoE layers           indivisible, and far heavier than a dense layer
  3. non-uniform layers   Gemma 3 interleaves local and global attention, so
                          per-layer KV footprints differ within one model
  4. non-block modules    the embedding table alone can be gigabytes

`profile_config` refuses anything it cannot account for rather than guessing.
A wrong profile produces a wrong split, which produces wrong gradients; a
refusal is merely inconvenient.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from daemon.scheduler.topology import ModelProfile

# Architectures whose blocks form a uniform ModuleList we can slice (D19 Tier A/B).
# Every entry here is exercised by `tests/unit/test_architectures.py`, which
# builds it tiny from config and requires the split path to reproduce the
# model's own forward. Before that harness existed, four of these had ever been
# run and the rest was an assertion - and two of them were silently wrong.
#
# **Adding one means adding it to the harness, not to this set.** An entry the
# harness does not cover is a claim nothing checks, which is what D19 exists to
# prevent.
#
# Removed 2026-08-30, with reasons:
#
# - `smollm` - dead. No model emits this `model_type`; transformers does not
#   recognise it, so the entry could never have matched anything.
# - `deepseek_v2`, `deepseek_v3` - **unverifiable, therefore not claimed.**
#   Multi-head Latent Attention is a different mechanism, not a variation on
#   this one: q and k are split into `qk_nope_head_dim` plus `qk_rope_head_dim`,
#   v has its own `v_head_dim`, and the KV path is compressed through
#   `kv_lora_rank`. The attention arithmetic below models none of that, so the
#   per-layer size it produces is wrong and the split that follows is wrong with
#   it. The harness cannot even build one at toy scale to measure how wrong.
#   Refusing an architecture we cannot size is exactly what D19 asks for; the
#   alternative is a plausible loss curve on a bad split.
SUPPORTED_MODEL_TYPES = frozenset(
    {
        "llama", "qwen2", "qwen3", "mistral", "gemma", "gemma2", "gemma3_text",
        "phi3", "starcoder2", "cohere", "olmo", "olmo2",
        "mixtral", "qwen2_moe", "qwen3_moe",
    }
)

# Architectures whose MLP is two matrices rather than the SwiGLU three. Charging
# a plain `c_fc -> c_proj` block as `gate, up, down` overstates the layer by half
# its MLP, which for starcoder2 measured as a 26% overcount of the whole layer -
# enough to refuse a card that could hold the stage.
#
# A table because there is no config field that says so: `hidden_act` does not
# imply it and neither does anything else. The table is the claim;
# `tests/unit/test_architectures.py` measuring predicted against a real module is
# what makes it a fact, and what catches the next architecture that needs adding.
NON_GATED_MLP = frozenset({"starcoder2"})

DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2, "int8": 1, "nf4": 0.5, "4bit": 0.5}

# Activations are held at the *compute* precision, which is not the storage
# precision: a quantised base still computes in bfloat16 (D2, and the trainer's
# `bnb_4bit_compute_dtype`). Sizing a QLoRA job's activations at half a byte
# would understate them fourfold.
COMPUTE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2, "int8": 2, "nf4": 2, "4bit": 2}

# What one token of one micro-batch costs a single decoder layer, in elements
# that autograd keeps for the backward pass. Fitted to measurement, not derived
# from counting tensors: Qwen3-4B at bfloat16 on an RTX 5070 peaked at 11509.3
# MB at 512 tokens per micro-batch and 9009.3 MB at 128, and the difference is
# linear in tokens to within half a percent. Attention scores do not appear,
# which is what a flash/SDPA kernel that never materialises them looks like.
#
# That is now enforced rather than assumed. `worker/trainer.py` pins
# `attn_implementation="sdpa"` on both load paths and refuses to run if the model
# reports anything else - eager attention materialises the `seq x seq` matrix,
# nothing below charges for it, and the extra memory is quadratic in sequence
# length. Before the pin, a transformers release changing its default was enough
# to invalidate every coefficient here, and the symptom would have been an OOM
# the planner did not predict.
#
# Measured on one architecture. A model whose block is shaped very differently
# will be mis-sized, and the honest failure is an OOM the planner did not
# predict, so this is a floor to improve on rather than a constant to trust.
# NOT re-fitted for all-linear LoRA, which became the trainer's default on
# 2026-08-30. The three measurements below were taken with adapters on q_proj and
# v_proj alone; all-linear adapts about seven projections per block instead of
# two, and each keeps its own input for the backward pass. Most of those inputs
# are tensors the base modules already store - q, k and v share one, gate and up
# share another - so the increase is far less than 3.5x, but it is not zero, and
# `down_proj`'s input is `intermediate`-sized rather than `hidden`-sized.
#
# Direction of the error is the part that matters: the planner now **understates**
# a stage, and understating is the direction that OOMs. Re-fit against a real
# all-linear run before trusting a plan that sits close to a card's limit.
ACT_HIDDEN_TERMS = 6
ACT_INTERMEDIATE_TERMS = 7

# What a recomputing stage still keeps, as a fraction of what it would have.
#
# In theory this is a block's input alone - `hidden * compute_bytes`, a 32x cut.
# Measured, it is 8.4x that. Qwen3-4B bf16 on an RTX 5070, 36 layers, 512 tokens
# per micro-batch: peak went 11509.3 MB to 9228 MB, a saving of 2281 MB against
# a stored activation term of 3075 MB. So a quarter of it survives, in the
# transient recompute of the block being backpropagated, in what the
# non-reentrant checkpoint saves anyway, and in fragmentation.
#
# The theoretical figure would have promised 2981 MB and delivered 2281, and a
# planner that optimistic is one that admits jobs which then OOM. One data
# point, on one architecture, in the conservative direction.
RECOMPUTE_KEPT = 0.26


class ProfileError(ValueError):
    """Raised when a config cannot be profiled. Never guess a profile."""


def _text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Multimodal configs (Gemma 3, Llava) nest the language model.

    Returning the wrapper would give a config with no `num_hidden_layers`,
    so this must happen before any field is read.
    """
    for key in ("text_config", "llm_config", "language_config"):
        if isinstance(cfg.get(key), dict):
            nested = dict(cfg[key])
            # Some fields live only on the wrapper. Inherit them rather than
            # losing them, but let the nested value win where both exist.
            for inherited in ("tie_word_embeddings", "torch_dtype"):
                if inherited not in nested and inherited in cfg:
                    nested[inherited] = cfg[inherited]
            return nested
    return cfg


def _require(cfg: dict[str, Any], key: str) -> int:
    v = cfg.get(key)
    if not isinstance(v, int):
        raise ProfileError(f"config is missing required integer field {key!r}")
    return v


def _head_dim(cfg: dict[str, Any], hidden: int, heads: int) -> int:
    """Gemma 3 sets head_dim explicitly and it is NOT hidden/heads.

    Gemma-3-4B has hidden 2560 with 8 heads but head_dim 256, so deriving it
    would understate attention parameters by 20%.
    """
    hd = cfg.get("head_dim")
    if isinstance(hd, int) and hd > 0:
        return hd
    if heads <= 0:
        raise ProfileError("num_attention_heads must be positive")
    return hidden // heads


def _moe_fields(cfg: dict[str, Any]) -> tuple[int, int, int]:
    """Return (num_experts, expert_intermediate, shared_intermediate).

    `(0, 0, 0)` for a dense model. The third field is what was missing: Qwen2-MoE
    and DeepSeek both put a **shared expert** beside the routed ones that every
    token goes through, and it is ordinary weights that have to fit on the card
    like any other. Charging only the routed experts undercounted a Qwen2-MoE
    layer by 29% against the real module.
    """
    for k in ("num_local_experts", "num_experts", "n_routed_experts"):
        n = cfg.get(k)
        if isinstance(n, int) and n > 1:
            inter = cfg.get("moe_intermediate_size") or cfg.get("intermediate_size")
            if not isinstance(inter, int):
                raise ProfileError(f"MoE config has {k}={n} but no usable intermediate size")
            shared = cfg.get("shared_expert_intermediate_size")
            if not isinstance(shared, int):
                # DeepSeek counts shared experts rather than sizing them.
                count = cfg.get("n_shared_experts")
                shared = inter * count if isinstance(count, int) and count > 0 else 0
            return n, inter, shared
    return 0, 0, 0


def _dense_layers(cfg: dict[str, Any], n_layers: int) -> frozenset[int]:
    """Indices of layers that are dense MLP even though the model is MoE.

    Three conventions, all of them real: DeepSeek makes the first
    `first_k_dense_replace` layers dense, Qwen2-MoE places an expert block only
    every `decoder_sparse_step` layers, and both allow an explicit
    `mlp_only_layers` list. Charging every layer as MoE overstates a model by
    the whole expert stack on each dense layer.
    """
    dense: set[int] = set()
    first_k = cfg.get("first_k_dense_replace")
    if isinstance(first_k, int) and first_k > 0:
        dense |= set(range(min(first_k, n_layers)))
    step = cfg.get("decoder_sparse_step")
    if isinstance(step, int) and step > 1:
        dense |= {i for i in range(n_layers) if (i + 1) % step != 0}
    listed = cfg.get("mlp_only_layers")
    if isinstance(listed, list):
        dense |= {i for i in listed if isinstance(i, int) and 0 <= i < n_layers}
    return frozenset(dense)


def _sliding_layers(cfg: dict[str, Any], n_layers: int) -> frozenset[int]:
    """Indices of layers using sliding-window rather than global attention.

    Gemma 3 interleaves 5 local layers per global layer via
    `sliding_window_pattern`. HF marks a layer sliding when
    `(idx + 1) % pattern != 0`, so every `pattern`-th layer is global.
    This does not change where we can cut, but it changes per-layer KV cost,
    which the memory-weighted assignment depends on.
    """
    window = cfg.get("sliding_window")
    if not isinstance(window, int) or window <= 0:
        return frozenset()
    pattern = cfg.get("sliding_window_pattern") or cfg.get("layer_types")
    if isinstance(pattern, int) and pattern > 1:
        return frozenset(i for i in range(n_layers) if (i + 1) % pattern != 0)
    if isinstance(pattern, list):
        return frozenset(
            i for i, t in enumerate(pattern) if isinstance(t, str) and "sliding" in t
        )
    # A window with no pattern means every layer slides (Mistral-style).
    return frozenset(range(n_layers))


def profile_config(
    cfg: dict[str, Any],
    *,
    name: str = "",
    dtype: str = "bfloat16",
    seq_len: int = 2048,
) -> ModelProfile:
    """Turn a parsed `config.json` into a `ModelProfile`.

    `dtype` is the *stored* weight precision: pass "nf4" or "4bit" for a
    quantised base, which is the D2 default.
    """
    cfg = _text_config(cfg)

    mtype = cfg.get("model_type", "")
    if not mtype:
        # `if mtype and ...` let a config with no model_type through the gate
        # entirely, which is the one input D19 is most emphatic about: "fail
        # loudly on anything unprofiled, reject at submission rather than
        # splitting on a guess". The dashboard's job form takes pasted JSON, so
        # this was reachable by an ordinary user and not only by an attacker.
        raise ProfileError(
            "config has no model_type, so there is nothing to check it against. "
            "Splitting on a guess risks a wrong split and therefore wrong "
            "gradients, which is worse than a refusal."
        )
    if mtype not in SUPPORTED_MODEL_TYPES:
        raise ProfileError(
            f"model_type {mtype!r} is not a known uniform-block architecture. "
            f"Profile it explicitly before splitting; guessing would risk a "
            f"wrong split and therefore wrong gradients."
        )

    if dtype not in DTYPE_BYTES:
        raise ProfileError(f"unknown dtype {dtype!r}; expected one of {sorted(DTYPE_BYTES)}")
    wb = DTYPE_BYTES[dtype]

    layers = _require(cfg, "num_hidden_layers")
    hidden = _require(cfg, "hidden_size")
    heads = _require(cfg, "num_attention_heads")
    vocab = _require(cfg, "vocab_size")
    kv_heads = cfg.get("num_key_value_heads")
    if not isinstance(kv_heads, int) or kv_heads <= 0:
        kv_heads = heads  # pre-GQA models
    inter = cfg.get("intermediate_size")
    if not isinstance(inter, int):
        raise ProfileError("config is missing intermediate_size")

    hd = _head_dim(cfg, hidden, heads)
    n_experts, expert_inter, shared_inter = _moe_fields(cfg)
    dense_layers = _dense_layers(cfg, layers)
    sliding = _sliding_layers(cfg, layers)
    window = cfg.get("sliding_window") if sliding else None

    # attention block: q, k, v, o. GQA shrinks k and v only.
    attn_params = hidden * (heads * hd) + 2 * hidden * (kv_heads * hd) + (heads * hd) * hidden
    # gate, up, down - or just up and down where the block is not gated.
    mlp_matrices = 2 if mtype in NON_GATED_MLP else 3
    dense_mlp = mlp_matrices * hidden * inter
    moe_mlp = (
        # routed experts, the router that picks between them, and the shared
        # expert every token passes through in addition.
        n_experts * mlp_matrices * hidden * expert_inter
        + hidden * n_experts
        + mlp_matrices * hidden * shared_inter
    ) if n_experts else 0
    norms = 2 * hidden

    per_layer_bytes: list[int] = []
    per_layer_kv_bytes: list[int] = []
    for i in range(layers):
        mlp = moe_mlp if (n_experts and i not in dense_layers) else dense_mlp
        per_layer_bytes.append(int((attn_params + mlp + norms) * wb))
        # KV cache is always held at runtime precision, never quantised to nf4.
        eff_seq = min(seq_len, window) if (i in sliding and isinstance(window, int)) else seq_len
        per_layer_kv_bytes.append(2 * eff_seq * kv_heads * hd * 2)

    # HF's PretrainedConfig defaults tie_word_embeddings to True, and several
    # architectures (Gemma 3 among them) omit the field entirely. Defaulting to
    # False here silently added a whole duplicate embedding table - 671M params
    # for Gemma-3-4B, a 15% overcount that would mis-size the tail stage.
    tied = bool(cfg.get("tie_word_embeddings", True))
    embedding_bytes = int(vocab * hidden * wb)
    lm_head_bytes = 0 if tied else int(vocab * hidden * wb)

    cb = COMPUTE_BYTES[dtype]
    act_per_token = int((ACT_HIDDEN_TERMS * hidden + ACT_INTERMEDIATE_TERMS * inter) * cb)
    # Logits are `tokens x vocab`, and cross-entropy holds a second copy while it
    # computes log-softmax. On Qwen3-4B that is 0.61 MB per token against 0.16
    # for a whole layer: the largest single tensor in the run, and the reason the
    # last stage is not interchangeable with the first.
    logit_per_token = int(vocab * cb * 2)
    recompute_per_token = int(act_per_token * RECOMPUTE_KEPT)

    return ModelProfile(
        name=name or cfg.get("_name_or_path", "") or mtype or "unknown",
        hidden_size=hidden,
        per_layer_bytes=tuple(per_layer_bytes),
        per_layer_kv_bytes=tuple(per_layer_kv_bytes),
        embedding_bytes=embedding_bytes,
        lm_head_bytes=lm_head_bytes,
        tie_word_embeddings=tied,
        moe_layer_indices=frozenset(
            i for i in range(layers) if i not in dense_layers
        ) if n_experts else frozenset(),
        activation_bytes_per_token=act_per_token,
        logit_bytes_per_token=logit_per_token,
        recompute_bytes_per_token=recompute_per_token,
    )


def profile_file(path: str | Path, **kw: Any) -> ModelProfile:
    p = Path(path)
    try:
        cfg = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ProfileError(f"could not read {p}: {exc}") from exc
    kw.setdefault("name", p.stem)
    return profile_config(cfg, **kw)


def estimate_parameters(profile: ModelProfile, dtype: str = "bfloat16") -> int:
    """Recover an approximate parameter count from a profile.

    Useful as a sanity check: a profile whose implied parameter count is far
    from the model's advertised size means a field was misread.
    """
    wb = DTYPE_BYTES[dtype]
    weight_bytes = sum(profile.per_layer_bytes) + profile.embedding_bytes + profile.lm_head_bytes
    return int(weight_bytes / wb)
