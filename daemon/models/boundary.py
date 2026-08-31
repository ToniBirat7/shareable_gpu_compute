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

    inner = find_base_model(model)
    seq = hidden.shape[1]
    how: dict[str, str] = {}

    cache_position = torch.arange(seq, device=hidden.device)
    position_ids = cache_position.unsqueeze(0)

    pos_emb: Any = None
    if hasattr(inner, "rotary_emb"):
        pos_emb, how["rotary"] = _rotary(inner, hidden, position_ids)
    else:
        how["rotary"] = "absent (block computes its own)"

    mask, how["mask"] = _masks(inner, hidden, cache_position, position_ids, attention_mask)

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


def _rotary(inner: Any, hidden: Any, position_ids: Any) -> tuple[Any, str]:
    """Rotary embeddings, which are not always one tensor pair for the whole stack.

    Gemma 3 interleaves sliding-window and full-attention blocks and gives each
    kind its own rotary base, so its `rotary_emb.forward` takes a `layer_type`
    and its trunk builds a dict keyed by that. Calling it the ordinary way is a
    `TypeError`, which is at least loud - but the shape of the answer is what
    matters here: **position embeddings can be per layer**, and a stage that
    applies one block's to another's is computing different positions from the
    model it claims to be.

    So this returns either a tensor pair, or a **list indexed by absolute layer
    index** that `run_layers` unpacks per block. A list rather than a dict keyed
    by type, because the caller knows its layer index and should not have to
    know the architecture's naming for its own attention variants.
    """
    rotary = inner.rotary_emb
    takes_type = "layer_type" in inspect.signature(rotary.forward).parameters
    if not takes_type:
        return rotary(hidden, position_ids), "model.rotary_emb(hidden, position_ids)"

    types = list(getattr(inner.config, "layer_types", []) or [])
    if not types:
        raise ValueError(
            f"{type(inner).__name__}'s rotary embedding is per layer type, but its "
            f"config lists no `layer_types`, so there is no way to know which "
            f"block gets which. Splitting it would apply the wrong positions."
        )
    per_type = {t: rotary(hidden, position_ids, t) for t in dict.fromkeys(types)}
    return (
        [per_type[t] for t in types],
        f"model.rotary_emb(hidden, position_ids, layer_type) per layer, "
        f"{len(per_type)} distinct type(s)",
    )


def embed(model: Any, input_ids: Any) -> Any:
    """The input embedding, asked for rather than reached into.

    `model.model.embed_tokens` is the Llama-family spelling and not a rule -
    transformers records the real answer, so ask it. The same reasoning as
    `find_final_norm`, and the same failure avoided: an architecture that names
    or nests it differently should fail here, loudly, rather than deeper.
    """
    getter = getattr(model, "get_input_embeddings", None)
    table = getter() if callable(getter) else None
    if table is None:
        raise EpilogueError(
            f"{type(model).__name__} does not report an input embedding, so the "
            f"first stage has nothing to turn token ids into an activation with"
        )
    return table(input_ids)


def build_prologue(model: Any, input_ids: Any) -> tuple[Any, dict[str, Any], dict[str, str]]:
    """Embed the tokens, then build the same kwargs every other stage rebuilds.

    Only the stage holding layer 0 can run this, because only it owns the
    embedding table.
    """
    hidden = embed(model, input_ids)
    kwargs, how = boundary_kwargs(model, hidden)
    return hidden, kwargs, how


# Which transformers mask builder each attention variant wants. Gemma 3
# interleaves two of these and hands each block the matching mask, so a stage
# that builds one mask for the whole range attends over the wrong window in half
# its layers - a real numerical difference that no shape check would catch.
_MASK_BUILDERS = {
    "full_attention": "create_causal_mask",
    "sliding_attention": "create_sliding_window_causal_mask",
    "chunked_attention": "create_chunked_causal_mask",
}


def _masks(
    inner: Any, hidden: Any, cache_position: Any, position_ids: Any, attention_mask: Any = None
) -> tuple[Any, str]:
    """One mask, or one per layer when the architecture mixes attention types.

    Returns the same shape of answer as `_rotary`: a single mask, or a list
    indexed by absolute layer index that `run_layers` unpacks per block.
    """
    types = list(getattr(inner.config, "layer_types", []) or [])
    if len(set(types)) < 2:
        return _causal_mask(inner, hidden, cache_position, position_ids, attention_mask)

    unknown = sorted(set(types) - set(_MASK_BUILDERS))
    if unknown:
        raise ValueError(
            f"{type(inner).__name__} mixes attention types and {unknown} is not one "
            f"this code can build a mask for. Splitting it would attend over the "
            f"wrong window in those layers, which trains quietly wrong."
        )
    per_type = {
        t: _causal_mask(
            inner, hidden, cache_position, position_ids, attention_mask,
            builder=_MASK_BUILDERS[t],
        )[0]
        for t in dict.fromkeys(types)
    }
    return [per_type[t] for t in types], (
        f"per layer, {'/'.join(sorted(per_type))}"
    )


def _causal_mask(
    inner: Any, hidden: Any, cache_position: Any, position_ids: Any, attention_mask: Any = None,
    builder: str = "create_causal_mask",
) -> tuple[Any, str]:
    """Build the causal mask however this transformers version wants it built.

    None is a valid answer: with no padding, SDPA and flash attention apply
    causality themselves.
    """
    try:
        import transformers.masking_utils as masking

        create_causal_mask = getattr(masking, builder)
    except (ImportError, AttributeError):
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
                f"transformers.masking_utils.{builder}",
            )
        except Exception as exc:
            return None, f"None ({builder} raised {type(exc).__name__})"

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
    # Gemma 3 gives sliding-window and full-attention blocks different rotary
    # bases, so `boundary_kwargs` hands back a list indexed by absolute layer
    # index rather than one pair. Every other architecture in D19 gets the same
    # object for every block, and pays nothing for this branch.
    per_layer = {
        key: value for key, value in kwargs.items()
        if key in ("position_embeddings", "attention_mask") and isinstance(value, list)
    }

    def kw(i: int) -> dict[str, Any]:
        if not per_layer:
            return kwargs
        return {**kwargs, **{key: value[i] for key, value in per_layer.items()}}

    if not recompute:
        for i in range(start, end):
            hidden = call_layer(layers[i], hidden, kw(i))
        return hidden

    from torch.utils.checkpoint import checkpoint

    for i in range(start, end):
        hidden = checkpoint(call_layer, layers[i], hidden, kw(i), use_reentrant=False)
    return hidden


class EpilogueError(ValueError):
    """The tail of this architecture is not one we can reproduce."""


def find_base_model(model: Any) -> Any:
    """The decoder trunk under a `...ForCausalLM` wrapper.

    `model.model` is the Llama-family convention and not a rule. transformers
    records the real answer on the class as `base_model_prefix`, so ask.
    """
    prefix = getattr(model, "base_model_prefix", "model")
    base = getattr(model, prefix, None)
    if base is None:
        raise EpilogueError(
            f"{type(model).__name__} has no `{prefix}` attribute, so its decoder "
            f"trunk cannot be found"
        )
    return base


def find_final_norm(model: Any) -> Any:
    """The trunk's final normalisation, discovered rather than named.

    This used to be `getattr(model.model, "norm", None)`, and the `None` was the
    bug: an architecture that calls it something else, or nests it, took the
    "there is no final norm" branch and trained without one. That is the one
    place in this codebase where a wrong architecture did not fail loudly, which
    is what D19 forbids - and it is silent, because a model missing only its
    final norm still produces a plausible loss curve.

    Discovery, and then a refusal. A norm is a direct child of the trunk whose
    class name ends in `Norm`; the per-layer ones are inside the blocks, which
    are a `ModuleList` and do not match. Exactly one is expected; anything else
    is refused.

    Matched by class name rather than `isinstance`, so this module keeps the
    property its docstring claims: importable, and testable, on a machine with
    no torch. That is what the fast test image is.
    """
    base = find_base_model(model)
    found = [
        (name, child)
        for name, child in base.named_children()
        if type(child).__name__.endswith("Norm")
    ]
    if len(found) == 1:
        return found[0][1]
    raise EpilogueError(
        f"{type(model).__name__}: expected exactly one final norm on its trunk, "
        f"found {[n for n, _ in found]}. Splitting it would run the last stage "
        f"without the normalisation the model was trained with, which trains "
        f"quietly wrong rather than failing."
    )


def find_lm_head(model: Any) -> Any:
    head = getattr(model, "lm_head", None)
    if head is None:
        raise EpilogueError(
            f"{type(model).__name__} has no `lm_head`; its output projection is "
            f"somewhere this code does not know about"
        )
    return head


def scale_logits(model: Any, logits: Any) -> Any:
    """The config-driven transforms that live in `forward` after `lm_head`.

    Two architectures apply one and neither is visible from the module tree, so
    both were silently skipped:

    - **gemma2** caps logits with `tanh(x / c) * c` under `final_logit_softcapping`.
    - **cohere** multiplies by `logit_scale`, and Command-R's is 0.0625 - so
      omitting it ran the loss at 16x the intended temperature.

    Neither crashes. Both produce a plausible curve while training something
    other than the model that was asked for, which is why the harness in
    `tests/unit/test_architectures.py` compares against the model's own forward
    rather than against a list of transforms anybody remembered to write down.
    """
    cfg = getattr(model, "config", None)
    if cfg is None:
        return logits
    scale = getattr(cfg, "logit_scale", None)
    if scale is not None:
        logits = logits * scale
    cap = getattr(cfg, "final_logit_softcapping", None)
    if cap:
        # Imported here rather than at the top so this module keeps working on a
        # machine with no torch, which most of the suite runs on.
        import torch

        logits = torch.tanh(logits / cap) * cap
    return logits


MLP_NAMES = ("mlp", "feed_forward", "block_sparse_moe", "feedforward")

# Built once and cached. Defining it inside `recompute_mlp` made every call
# produce a *different* class, so the `isinstance` guard below never matched and
# a second call wrapped the wrapper - which a re-plan onto the same process does.
_RECOMPUTED: Any = None


def _recomputed_class() -> Any:
    """A module that runs its inner one without storing its internals."""
    global _RECOMPUTED
    if _RECOMPUTED is not None:
        return _RECOMPUTED

    import torch
    from torch.utils.checkpoint import checkpoint

    class Recomputed(torch.nn.Module):  # type: ignore[misc]  # torch is untyped here
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            # `use_reentrant=False` for the reason `run_layers` gives: the
            # reentrant implementation returns `requires_grad=False` when no
            # input requires grad, which for a frozen base plus adapters is
            # every MLP fed by a frozen attention block. It would produce an
            # adapter of untouched zeros rather than an error.
            return checkpoint(self.inner, *args, use_reentrant=False, **kwargs)

    _RECOMPUTED = Recomputed
    return Recomputed


def find_mlp(block: Any) -> tuple[str, Any] | None:
    """The block's feed-forward half, by the names transformers actually uses.

    Returns `(name, module)` or None. None rather than raising: a block with no
    separable MLP simply cannot use selective recomputation, and falling back to
    whole-block is a worse plan, not a broken one.
    """
    for name in MLP_NAMES:
        mod = getattr(block, name, None)
        if mod is not None:
            return name, mod
    return None


def recompute_mlp(layers: Any, start: int, end: int) -> int:
    """Recompute each block's MLP in backward, keeping attention as it is.

    Megatron's selective recomputation, and the split is worth deriving rather
    than borrowing. Of the `7*attn_width + 5*intermediate` elements the planner
    charges per token per layer, the MLP term is **63% on Qwen3-4B and 74% on
    SmolLM2-1.7B** - so recomputing it alone recovers most of the memory for the
    MLP's share of the compute, which is the cheaper half of a block.

    (The issue that asked for this said 82%, from the coefficients before Spike 9
    refitted them. The idea survives the correction; the number did not.)

    Wrapped once here rather than per forward call, so the cost is a module
    swap at setup instead of a branch on the hot path. Returns how many blocks
    were wrapped.
    """
    Recomputed = _recomputed_class()

    wrapped = 0
    for i in range(start, end):
        found = find_mlp(layers[i])
        if found is None:
            continue
        name, mod = found
        if isinstance(mod, Recomputed):
            continue
        setattr(layers[i], name, Recomputed(mod))
        wrapped += 1
    return wrapped


def run_epilogue(model: Any, hidden: Any) -> Any:
    """Final norm, language-model head, and whatever `forward` does after it.

    Owned by the last stage. Every piece is discovered or refused rather than
    defaulted, because the failure of a wrong tail is a plausible loss curve.
    """
    hidden = find_final_norm(model)(hidden)
    return scale_logits(model, find_lm_head(model)(hidden))
