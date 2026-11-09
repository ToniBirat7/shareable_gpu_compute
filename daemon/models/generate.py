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

from collections.abc import Mapping
from types import SimpleNamespace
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
    check_config(inner.config, type(inner).__name__)


def check_config(cfg: Any, name: str) -> None:
    """`check_generatable`, from the configuration alone (I18).

    The trainer runs it on `AutoConfig` before it loads a weight: run on the
    built model, a Gemma or a Mistral v0.1 loaded on every machine of its
    placement and then failed. The built config, not the file: transformers
    fills class defaults a `config.json` may leave out (Mistral's
    `sliding_window`, Qwen's `layer_types`).
    """
    types = set(getattr(cfg, "layer_types", None) or [])
    sliding = getattr(cfg, "sliding_window", None) if getattr(cfg, "use_sliding_window", True) else None
    if types - {"full_attention"} or (sliding and not types):
        raise GenerateError(
            f"{name} uses sliding-window attention. Split generation "
            "here steps one token without a mask, which is exact only for full "
            "attention; past the window it would attend to context the model "
            "never sees. Run it on one machine instead."
        )


def check_config_json(cfg: Mapping[str, Any], name: str) -> None:
    """`check_config` on a `config.json` as submitted, before any stage loads.

    The coordinator holds only the file, so this sees what the file says and
    nothing a class default fills in: a Mistral whose file names its
    `sliding_window` is refused here, at the submission (G6, 2026-11-07: two
    machines loaded a 7B, one stage failed, and the job was rejected for the
    wrong reason, "the pool offers only 11.65 GB across 1 peers"); one whose
    file leaves it out is still refused by the trainer, from the built config.
    A multimodal file (Gemma 3) keeps its text model's window one level down.
    """
    from daemon.models.profiler import _text_config

    check_config(SimpleNamespace(**_text_config(dict(cfg))), name)


# Tokens of a prompt sent down the pipe in one pass. A whole prompt in one frame
# capped the context at what a frame holds (16,384 tokens at hidden 8192), so a
# long one goes in chunks (I8b); 2,048 at hidden 8192 is a 32 MB frame. The
# planner charges a served stage for one chunk's activations, not the context's.
PREFILL_CHUNK = 2048

# Bytes one attention score costs when SDPA has no fused kernel and builds the
# whole matrix: 1288 MiB for 32 heads x 2048 x 2048 in bfloat16 on a GTX 1650
# Ti (sm75, torch 2.13, 2026-11-09). The same call with a fused kernel (any
# dtype on an RTX 3060, float16 on the 1650 Ti) held 16 MiB.
SCORE_BYTES = 10
ATTENTION_BUDGET = 256 * 2**20


def needs_bounded_attention(device: Any, dtype: Any) -> bool:
    """Whether this card builds every score of a bfloat16 attention call.

    PyTorch's fused SDPA kernels take bfloat16 only from Ampere (sm80) on, so
    a Turing or older card falls back to the math kernel, whose memory grows
    with queries x keys. A served prefill chunk is 2048 queries against every
    key before it: at 5,367 tokens a GTX 1650 Ti stage peaked at 5.1 GB on a
    4 GB card, and Windows paged it into system memory rather than failing.
    """
    import torch

    return bool(device.type == "cuda" and dtype == torch.bfloat16
                and torch.cuda.get_device_capability(device) < (8, 0))


def bound_attention(budget: int = ATTENTION_BUDGET) -> None:
    """Make transformers' `sdpa` attend in blocks of query rows within `budget`.

    Exact: each query row's softmax reads only its own scores, so a block of
    rows with its rows of the mask is the same arithmetic. A causal call with
    no mask gets the rows of the causal mask explicitly, aligned to the last
    key, which is where a prefill chunk's queries sit. Calls that fit run whole.
    The mapping is global to the process, so only a serving stage calls this.
    """
    import torch
    from transformers import AttentionInterface
    from transformers.integrations import sdpa_attention

    whole = sdpa_attention.sdpa_attention_forward

    def blocked(module: Any, query: Any, key: Any, value: Any, attention_mask: Any,
                *args: Any, is_causal: bool | None = None, **kwargs: Any) -> Any:
        heads, q, k = query.shape[1], query.shape[2], key.shape[2]
        rows = max(1, budget // (heads * k * SCORE_BYTES))
        if q <= rows:
            return whole(module, query, key, value, attention_mask, *args, is_causal=is_causal, **kwargs)
        causal = attention_mask is None and (
            is_causal if is_causal is not None else getattr(module, "is_causal", True))
        outs = []
        for lo in range(0, q, rows):
            hi = min(lo + rows, q)
            mask = attention_mask
            if mask is not None and mask.shape[2] != 1:
                mask = mask[:, :, lo:hi]
            elif causal:
                seen = torch.arange(k - q + lo, k - q + hi, device=query.device)
                mask = (torch.arange(k, device=query.device)[None, :] <= seen[:, None])[None, None]
            out, _ = whole(module, query[:, :, lo:hi], key, value, mask, *args, is_causal=False, **kwargs)
            outs.append(out)
        return torch.cat(outs, dim=1), None

    AttentionInterface.register("sdpa", blocked)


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


class SlotCache:
    """Keys and values for several conversations at once, at fixed addresses.

    One tensor per layer, `(slots, heads, context, dim)`, allocated when the
    layer first writes and never again. A conversation is a row; how much of
    the row is in use is **the caller's** to say, on every pass, as the position
    it is writing. That is what lets a length move back: nothing is erased, the
    next pass names an earlier position and what lay beyond it is masked, then
    overwritten.

    A `DynamicCache` grows by concatenating, which for one conversation is a
    copy per token per layer and for a batch is impossible: its rows share one
    length. Here a step for every conversation is one indexed write and a view.

    The rows a step computes are `[0, n)`, a prefix, so what attention reads is
    a slice and not a gather; a free row inside the prefix is computed and
    thrown away, which is the cheaper of the two.
    """

    def __init__(self, slots: int, context: int) -> None:
        self.slots = slots
        self.context = context
        self.keys: dict[int, Any] = {}
        self.values: dict[int, Any] = {}
        self._slot: int | None = None
        self._at: Any = None
        self._offset = 0

    def aim(
        self, slot: int | None = None, at: Any = None, width: int | None = None, offset: int = 0,
    ) -> None:
        """Where the next pass writes: a prompt, or a chunk of one from
        `offset`, into `slot`; or one position per row at `at`, reading back
        `width` positions."""
        self._slot, self._at, self._width, self._offset = slot, at, width, offset

    def update(
        self, key_states: Any, value_states: Any, layer_idx: int, cache_kwargs: Any = None,
    ) -> tuple[Any, Any]:
        """What a transformers attention layer calls with its new keys and values."""
        keys = self.keys.get(layer_idx)
        if keys is None:
            _, heads, _, dim = key_states.shape
            shape = (self.slots, heads, self.context, dim)
            keys = self.keys[layer_idx] = key_states.new_zeros(shape)
            self.values[layer_idx] = value_states.new_zeros(shape)
        values = self.values[layer_idx]
        if self._slot is not None:
            b, lo = self._slot, self._offset
            hi = lo + key_states.shape[2]
            keys[b, :, lo:hi] = key_states[0]
            values[b, :, lo:hi] = value_states[0]
            return keys[b:b + 1, :, :hi], values[b:b + 1, :, :hi]
        import torch

        n = key_states.shape[0]
        rows = torch.arange(n, device=key_states.device)
        keys[rows, :, self._at] = key_states[:, :, 0]
        values[rows, :, self._at] = value_states[:, :, 0]
        width = self._width if self._width is not None else int(self._at.max()) + 1
        return keys[:n, :, :width], values[:n, :, :width]


def slots_forward(
    model: Any, layers: Any, start: int, end: int, hidden: Any, cache: SlotCache,
    slot: int | None = None, at: Any = None, top: int | None = None, offset: int = 0,
) -> Any:
    """Run `[start, end)` for many conversations, each at its own length.

    Two shapes of pass. A prefill is one conversation's prompt, `(1, q,
    hidden)`, written into `slot` from position `offset`: 0 for a whole prompt,
    and where the last chunk ended for the next (I8b). A step is one token
    for each of the rows `[0, n)`, `(n, 1, hidden)`, where `at[i]` is the
    position row `i` is writing: it attends to its own `[0, at[i]]` and to
    nothing after, which is the mask a single conversation never needed and a
    batch of unequal lengths does.

    `top` is `at`'s highest position, from the host. Read from `at` on the card
    it is a sync, and it was read twice a pass and once in every attention
    layer, so the host could never queue kernels ahead (I13): read once when
    the caller does not say.
    """
    import torch

    inner = find_base_model(model)
    if (slot is None) == (at is None):
        raise GenerateError("a pass is either one slot's prefill or a step at given positions")
    mask: Any = None
    width: int | None = None
    if slot is not None:
        q = hidden.shape[1]
        if offset + q > cache.context:
            raise GenerateError(
                f"a prompt of {offset + q} tokens does not fit a context of {cache.context}")
        cache_position = torch.arange(offset, offset + q, device=hidden.device)
        position_ids = cache_position.unsqueeze(0)
        if offset:
            # A later chunk: each of its positions sees the row up to itself,
            # what the chunks before it wrote included. The builder transformers
            # has assumes nothing came before, so the mask is made here, as a
            # step's is.
            beyond = torch.arange(offset + q, device=hidden.device)[None, :] > cache_position[:, None]
            mask = torch.zeros((1, 1, q, offset + q), dtype=hidden.dtype, device=hidden.device)
            mask = mask.masked_fill(beyond[None, None], torch.finfo(hidden.dtype).min)
        elif q > 1:
            mask, _ = _causal_mask(inner, hidden, cache_position, position_ids)
    else:
        if hidden.shape[1] != 1:
            raise GenerateError("a step is one token for each conversation")
        top = int(at.max()) if top is None else top
        if top >= cache.context:
            raise GenerateError(f"a conversation ran past its context of {cache.context}")
        position_ids = at.unsqueeze(1)
        cache_position = at[:1]
        width = top + 1
        beyond = torch.arange(width, device=hidden.device)[None, :] > at[:, None]
        mask = torch.zeros((at.shape[0], 1, 1, width), dtype=hidden.dtype, device=hidden.device)
        mask = mask.masked_fill(beyond[:, None, None, :], torch.finfo(hidden.dtype).min)
    pos_emb: Any = None
    if hasattr(inner, "rotary_emb"):
        pos_emb, _ = _rotary(inner, hidden, position_ids)
    cache.aim(slot=slot, at=at, width=width, offset=offset)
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

    last = logits[0, -1].float()
    if temperature <= 0:
        # On the CPU, so a tie is broken the same way whatever card the head
        # is on; the copy is one vocabulary row.
        return int(torch.argmax(last.cpu()))
    probs = torch.softmax(last / temperature, dim=-1)
    if top_p >= 1.0:
        return int(torch.multinomial(probs.cpu(), 1, generator=generator))
    # The nucleus: the smallest set of tokens whose mass reaches `top_p`. The
    # token that crosses the line is kept, so the set is never empty.
    #
    # Sorted where the logits are, and only the nucleus brought to the CPU for
    # the draw, which is what a seeded CPU generator needs to give the same
    # token on any card. Sorting the whole vocabulary on the CPU was 4.6 ms a
    # row: with eight conversations sampling it tripled the last stage's pass
    # and took a batch from 30 tokens a second each to 14 (the time account
    # showed it as the first stage's wait, 15 ms against 52).
    ordered, order = torch.sort(probs, descending=True)
    keep = torch.cumsum(ordered, dim=-1) - ordered < top_p
    ordered, order = ordered[keep].cpu(), order[keep].cpu()
    return int(order[torch.multinomial(ordered, 1, generator=generator)])


def chat_prompt(
    tok: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
) -> tuple[str, bool]:
    """A conversation as the text this model was trained to continue.

    Returns the text and whether it came from the tokenizer's own template. A
    templated prompt already carries its special tokens, so the caller must not
    add them again; a model with no template gets the plainest transcript there
    is, which a base model continues and a chat model was never going to need.

    `tools` go where the model's template puts them. A template that never
    mentions them would drop them without a word, and the client would wait
    for a call the model was never told it could make: that is refused.
    """
    template = getattr(tok, "chat_template", None)
    if tools and "tools" not in str(template or ""):
        raise ValueError("this model's chat template takes no tools, so it cannot call one")
    if template:
        return tok.apply_chat_template(
            messages, tools=tools or None, tokenize=False, add_generation_prompt=True), True
    lines = [f"{m['role']}: {m['content']}" for m in messages]
    return "\n".join([*lines, "assistant:"]), False


class TextStream:
    """Token ids in, the text a client may be shown out, piece by piece.

    Two things are held back. A token can end in the middle of a character, and
    decoding it alone gives the replacement character, so text is released only
    up to the last whole one. And an answer that might be starting a stop
    sequence is not shown until it is known not to be: a client must never see
    the stop string, or the first half of it.

    **Incremental.** Each token decodes the few ids since the last whole
    character, beside the few before them for context (a tokenizer drops a
    word's leading space when it decodes the word alone), and stop strings are
    searched for only where a new one could have begun. Decoding the whole
    answer again for every token, and searching all of it, cost the square of
    its length on every row of the batch (I12).
    """

    def __init__(self, tok: Any, stop: list[str] | None = None) -> None:
        self.tok = tok
        self.stop = [s for s in (stop or []) if s]
        self.ids: list[int] = []
        # The ids decoded into `text`: `[prefix, read)` is the context for the next.
        self.prefix = 0
        self.read = 0
        self.text = ""
        # How far `text` has been searched for a stop string, and where one began.
        self.searched = 0
        self.cut: int | None = None
        self.sent = 0
        self.stopped = False

    def _decode(self, ids: list[int]) -> str:
        text: str = self.tok.decode(ids, skip_special_tokens=True)
        return text

    def _grow(self, final: bool) -> None:
        if self.read >= len(self.ids):
            return
        before = self._decode(self.ids[self.prefix:self.read])
        after = self._decode(self.ids[self.prefix:])
        if len(after) > len(before) and (final or not after.endswith("\ufffd")):
            self.text += after[len(before):]
            self.prefix, self.read = self.read, len(self.ids)

    def _visible(self, final: bool) -> str:
        if self.cut is not None:
            return self.text[:self.cut]
        self._grow(final)
        text = self.text
        longest = max((len(s) for s in self.stop), default=0)
        start = max(0, self.searched - longest + 1)
        self.searched = len(text)
        cuts = [i for i in (text.find(s, start) for s in self.stop) if i >= 0]
        if cuts:
            self.stopped = True
            self.cut = min(cuts)
            return text[:self.cut]
        if final:
            return text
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
