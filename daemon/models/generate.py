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


def sample(
    logits: Any, temperature: float, generator: Any = None, top_p: float = 1.0,
) -> int:
    """The next token from the last position's logits. Greedy at temperature 0."""
    import torch

    # On the CPU, so a seeded CPU generator draws the same token whatever card
    # the head is on; the copy is one vocabulary row per token.
    last = logits[0, -1].float().cpu()
    if temperature <= 0:
        return int(torch.argmax(last))
    probs = torch.softmax(last / temperature, dim=-1)
    if top_p < 1.0:
        # The nucleus: the smallest set of tokens whose mass reaches `top_p`.
        # The token that crosses the line is kept, so the set is never empty.
        ordered, order = torch.sort(probs, descending=True)
        keep = torch.cumsum(ordered, dim=-1) - ordered < top_p
        probs = torch.zeros_like(probs).scatter_(0, order[keep], ordered[keep])
    return int(torch.multinomial(probs, 1, generator=generator))


def chat_prompt(tok: Any, messages: list[dict[str, str]]) -> tuple[str, bool]:
    """A conversation as the text this model was trained to continue.

    Returns the text and whether it came from the tokenizer's own template. A
    templated prompt already carries its special tokens, so the caller must not
    add them again; a model with no template gets the plainest transcript there
    is, which a base model continues and a chat model was never going to need.
    """
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True), True
    lines = [f"{m['role']}: {m['content']}" for m in messages]
    return "\n".join([*lines, "assistant:"]), False


class TextStream:
    """Token ids in, the text a client may be shown out, piece by piece.

    Two things are held back. A token can end in the middle of a character, and
    decoding it alone gives the replacement character, so text is released only
    up to the last whole one. And an answer that might be starting a stop
    sequence is not shown until it is known not to be: a client must never see
    the stop string, or the first half of it.
    """

    def __init__(self, tok: Any, stop: list[str] | None = None) -> None:
        self.tok = tok
        self.stop = [s for s in (stop or []) if s]
        self.ids: list[int] = []
        self.sent = 0
        self.stopped = False

    def _visible(self, final: bool) -> str:
        text: str = self.tok.decode(self.ids, skip_special_tokens=True)
        cuts = [i for i in (text.find(s) for s in self.stop) if i >= 0]
        if cuts:
            self.stopped = True
            return text[:min(cuts)]
        if final:
            return text
        if text.endswith("\ufffd"):
            text = text.rstrip("\ufffd")
        hold = max(
            (n for s in self.stop for n in range(1, len(s)) if text.endswith(s[:n])),
            default=0,
        )
        return text[:len(text) - hold]

    def push(self, token: int) -> str:
        """Add a token; returns the new text that is safe to show, maybe none."""
        self.ids.append(token)
        return self._release(final=False)

    def finish(self) -> str:
        """Whatever was held back and can be shown now that nothing follows."""
        return self._release(final=True)

    def _release(self, final: bool) -> str:
        text = self._visible(final or self.stopped)
        piece = text[self.sent:]
        self.sent = max(self.sent, len(text))
        return piece
