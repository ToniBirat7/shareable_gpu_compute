"""Inference across stages: one stage's share of a forward pass, with a KV cache.

Training runs a whole sequence through every stage at once and keeps nothing
between steps. Generation is the opposite shape. The prompt goes through once
(the prefill), and then every new token is one position that has to attend
over everything before it, at every layer, on every stage. Recomputing the
prefix each time costs the square of the length; keeping each layer's keys and
values costs memory once. So each stage keeps a cache for **its own layers
only**, and what crosses the wire per token is one position's activation -
`hidden` values, a few kilobytes - rather than the sequence.

This is what makes a split model usable for inference at all over a network:
per token, a boundary carries `hidden_size x 2` bytes forward and one token id
back, which is latency-bound, not bandwidth-bound. A cable helps by cutting
the round trip, not by moving more bytes.

**Masks.** The prefill builds the causal mask exactly as training does, from an
empty cache. A single-token step needs no mask at all for full attention: the
one query may attend to every cached key. That is exact, and it avoids asking
transformers' mask builder for the cache length - which it reads from the
cache's first layer, and a stage that does not hold layer 0 has never filled
that layer, so it would build a mask for a sequence of length one.

That same reasoning is why architectures that mix in sliding-window layers are
refused here rather than approximated: past the window, a single-token step
*does* need a mask, and getting it wrong is not an error but a model that
attends to the wrong context and generates plausible text anyway.

Torch is imported inside functions, like `boundary.py`, so this module stays
importable where torch is not.
"""

from __future__ import annotations

from typing import Any

from daemon.models.boundary import (
    _causal_mask,
    _rotary,
    find_base_model,
    run_layers,
)


class GenerateError(ValueError):
    """This model cannot be split for generation without being wrong."""


def check_generatable(model: Any) -> None:
    """Refuse architectures whose single-token step would need a mask."""
    inner = find_base_model(model)
    cfg = inner.config
    types = set(getattr(cfg, "layer_types", None) or [])
    sliding = getattr(cfg, "sliding_window", None) if getattr(cfg, "use_sliding_window", True) else None
    if types - {"full_attention"} or (sliding and not types):
        raise GenerateError(
            f"{type(inner).__name__} uses sliding-window attention. Split generation "
            "here steps one token without a mask, which is exact only for full "
            "attention; past the window it would attend to context the model "
            "never sees. Run it on one machine instead."
        )


def new_cache(model: Any) -> Any:
    """An empty KV cache sized for the whole model, filled only for our layers.

    Built from the config so every layer index exists; the layers this stage
    does not hold stay empty and cost nothing.
    """
    from transformers import DynamicCache

    return DynamicCache(config=find_base_model(model).config)


def stage_forward(
    model: Any, layers: Any, start: int, end: int, hidden: Any, cache: Any, pos: int,
) -> Any:
    """Run `[start, end)` over `hidden`, whose first position is `pos`.

    `hidden` is `(batch, q, hidden_size)`: the whole prompt on the prefill
    (`pos == 0`), one token afterwards. The cache is updated in place.
    """
    import torch

    inner = find_base_model(model)
    q = hidden.shape[1]
    if q > 1 and pos != 0:
        raise GenerateError("a multi-token step must start at position 0 (the prefill)")
    cache_position = torch.arange(pos, pos + q, device=hidden.device)
    position_ids = cache_position.unsqueeze(0)
    pos_emb: Any = None
    if hasattr(inner, "rotary_emb"):
        pos_emb, _ = _rotary(inner, hidden, position_ids)
    mask: Any = None
    if q > 1:
        mask, _ = _causal_mask(inner, hidden, cache_position, position_ids)
    kwargs = {
        "attention_mask": mask,
        "position_ids": position_ids,
        "position_embeddings": pos_emb,
        "cache_position": cache_position,
        "past_key_value": cache,
        "past_key_values": cache,
        "use_cache": True,
    }
    return run_layers(layers, hidden, kwargs, start, end)


def sample(logits: Any, temperature: float, generator: Any = None) -> int:
    """The next token from the last position's logits. Greedy at temperature 0."""
    import torch

    # On the CPU, so a seeded CPU generator draws the same token whatever card
    # the head is on; the copy is one vocabulary row per token.
    last = logits[0, -1].float().cpu()
    if temperature <= 0:
        return int(torch.argmax(last))
    probs = torch.softmax(last / temperature, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))
