"""What has to cross a pipeline stage boundary, and how to drive one stage.

A decoder block is not a function of its hidden state alone. It also needs the
rotary embeddings, the position ids and the causal mask, and none of those are
recoverable from the activation tensor a peer sends over the wire. Any stage
past the first therefore has two choices: receive them, or rebuild them. This
module rebuilds them, because they are cheap to compute from `(batch, seq)` and
expensive to ship every microbatch.

`daemon/execution/runner.py` calls `layers[i](hidden)[0]`, which predates all of
this and cannot work on any recent transformers: `position_embeddings` is a
required argument. Spike 5 measures the real contract against real weights, so
what is written here is observed rather than assumed.

Torch and transformers are imported inside functions on purpose. The test image
does not install the `gpu` extra, so this module has to stay importable without
them.
"""

from __future__ import annotations

import inspect
from typing import Any

# transformers wires a decoder block up with more keyword arguments than any one
# version uses. We offer the full set and pass only what the installed version's
# signature accepts, which keeps one call site working across versions.
_BOUNDARY_KEYS = (
    "attention_mask",
    "position_ids",
    "position_embeddings",
    "cache_position",
    "past_key_value",
    "past_key_values",
    "use_cache",
)


def find_decoder_layers(model: Any) -> tuple[str, Any]:
    """Locate the decoder block list, without hard-coding `model.model.layers`.

    Returns `(dotted_path, module_list)`. The convention holds across the
    Llama-family architectures in D19, but a version bump that moved it would
    otherwise show up as a confusing failure much deeper in a run.
    """
    import torch

    candidates = [
        (path, mod)
        for path, mod in model.named_modules()
        if isinstance(mod, torch.nn.ModuleList) and len(mod) > 1
    ]
    if not candidates:
        raise ValueError(
            f"{type(model).__name__} has no ModuleList of decoder blocks; "
            f"it cannot be split at layer boundaries"
        )
    candidates.sort(key=lambda kv: len(kv[1]), reverse=True)
    return candidates[0]


def boundary_kwargs(
    model: Any, hidden: Any, *, attention_mask: Any = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Rebuild what the blocks need, from an activation tensor alone.

    This is the entry point for every stage past the first. A peer sends only a
    `(batch, seq, hidden)` tensor, but that is enough: positions are `arange(seq)`
    and the rotary module is part of the shard, so nothing has to be shipped
    alongside the activation.

    The exception is padding. With a ragged batch the causal mask also encodes
    which positions are real, and that cannot be recovered from the activation
    shape, so `attention_mask` has to cross the boundary. Callers that pad must
    pass it. We do not pad: samples are packed to a fixed length.

    Returns `(kwargs, how)`, where `how` records which mechanism produced each
    piece so a transformers change is visible rather than silent.
    """
    import torch

    inner = model.model
    seq = hidden.shape[1]
    how: dict[str, str] = {}

    cache_position = torch.arange(seq, device=hidden.device)
    position_ids = cache_position.unsqueeze(0)

    pos_emb = None
    if hasattr(inner, "rotary_emb"):
        pos_emb = inner.rotary_emb(hidden, position_ids)
        how["rotary"] = "model.rotary_emb(hidden, position_ids)"
    else:
        how["rotary"] = "absent (block computes its own)"

    mask, how["mask"] = _causal_mask(inner, hidden, cache_position, position_ids, attention_mask)

    kwargs: dict[str, Any] = {
        "attention_mask": mask,
        "position_ids": position_ids,
        "position_embeddings": pos_emb,
        "cache_position": cache_position,
        "past_key_value": None,
        "past_key_values": None,
        # Training never wants a KV cache, and a populated cache silently makes a
        # replayed forward attend over a doubled sequence.
        "use_cache": False,
    }
    return kwargs, how


def build_prologue(model: Any, input_ids: Any) -> tuple[Any, dict[str, Any], dict[str, str]]:
    """Embed the tokens, then build the same kwargs every other stage rebuilds.

    Only the stage holding layer 0 can run this, because only it owns the
    embedding table.
    """
    hidden = model.model.embed_tokens(input_ids)
    kwargs, how = boundary_kwargs(model, hidden)
    return hidden, kwargs, how


def _causal_mask(
    inner: Any, hidden: Any, cache_position: Any, position_ids: Any, attention_mask: Any = None
) -> tuple[Any, str]:
    """Build the causal mask however this transformers version wants it built.

    None is a valid answer: with no padding, SDPA and flash attention apply
    causality themselves.
    """
    try:
        from transformers.masking_utils import create_causal_mask
    except ImportError:
        pass
    else:
        available = {
            "config": inner.config,
            "input_embeds": hidden,
            "inputs_embeds": hidden,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "past_key_values": None,
            "position_ids": position_ids,
        }
        accepted = set(inspect.signature(create_causal_mask).parameters)
        try:
            return (
                create_causal_mask(**{k: v for k, v in available.items() if k in accepted}),
                "transformers.masking_utils.create_causal_mask",
            )
        except Exception as exc:
            return None, f"None (create_causal_mask raised {type(exc).__name__})"

    update = getattr(inner, "_update_causal_mask", None)
    if callable(update):
        try:
            return (
                update(attention_mask, hidden, cache_position, None, False),
                "model._update_causal_mask",
            )
        except Exception as exc:
            return None, f"None (_update_causal_mask raised {type(exc).__name__})"
    return None, "None (attention kernel applies causality)"


def call_layer(layer: Any, hidden: Any, kwargs: dict[str, Any]) -> Any:
    """Run one decoder block, passing only the arguments it accepts."""
    accepted = set(inspect.signature(layer.forward).parameters)
    passed = {k: v for k, v in kwargs.items() if k in _BOUNDARY_KEYS and k in accepted}
    out = layer(hidden, **passed)
    return out[0] if isinstance(out, tuple) else out


def run_layers(
    layers: Any,
    hidden: Any,
    kwargs: dict[str, Any],
    start: int,
    end: int,
    *,
    recompute: bool = False,
) -> Any:
    """Run the half-open layer range `[start, end)` this stage owns.

    With `recompute`, each block keeps only its input and runs forward a second
    time during backward. The stored activation per token per layer drops from
    the `6*hidden + 7*intermediate` elements the planner charges to `hidden`
    alone, which is a 32x cut on Qwen3-4B and the difference between a long
    sequence fitting a 6 GB card and not.

    It costs about 50% here rather than the 33% usually quoted. A frozen base
    means autograd computes grad-input and not grad-weight, so backward is
    roughly one forward rather than two; a step is ~2 forwards, and the extra
    one is half again rather than a third.

    `use_reentrant=False` is not a preference. Stage 0 builds its input from a
    frozen embedding, so `hidden.requires_grad` is False while the LoRA
    parameters inside the block do require grad, and the reentrant
    implementation silently returns outputs with `requires_grad=False` in
    exactly that case. Stages after the first call `requires_grad_(True)` on
    what they receive, so the reentrant version would break the first stage
    only, and produce an adapter of untouched zeros rather than an error.
    """
    if not recompute:
        for i in range(start, end):
            hidden = call_layer(layers[i], hidden, kwargs)
        return hidden

    from torch.utils.checkpoint import checkpoint

    for i in range(start, end):
        hidden = checkpoint(call_layer, layers[i], hidden, kwargs, use_reentrant=False)
    return hidden


def run_epilogue(model: Any, hidden: Any) -> Any:
    """Final norm and language-model head, owned by the last stage."""
    norm = getattr(model.model, "norm", None)
    if norm is not None:
        hidden = norm(hidden)
    return model.lm_head(hidden)
