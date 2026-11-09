"""Split generation produces the tokens the whole model does.

Differential, like `test_architectures.py`: a tiny model built from config,
generated from once by transformers' own `generate` and once by two stages that
each hold half the layers and their own KV cache, handing one position across
per token exactly as two machines would. Greedy, so the answer is one sequence
and any difference - a mask built for the wrong length, a rotary position off by
one, a cache written by the wrong layer - is a different token.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="run with ./scripts/ops/test.sh --torch")
transformers = pytest.importorskip("transformers")

from daemon.models.boundary import embed, find_decoder_layers, run_epilogue  # noqa: E402
from daemon.models.generate import (  # noqa: E402
    GenerateError,
    SlotCache,
    check_generatable,
    new_cache,
    sample,
    slots_forward,
    stage_forward,
)

TINY = dict(
    hidden_size=64, intermediate_size=128, num_hidden_layers=6,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
    max_position_embeddings=256, tie_word_embeddings=False,
    pad_token_id=0, bos_token_id=1, eos_token_id=2,
)


def _model(model_type: str = "llama", **extra):
    torch.manual_seed(0)
    cfg = transformers.AutoConfig.for_model(model_type, **{**TINY, **extra})
    return transformers.AutoModelForCausalLM.from_config(cfg).eval()


def _split_generate(model, prompt, new_tokens, cut):
    _, layers = find_decoder_layers(model)
    n = len(layers)
    stages = [(0, cut, new_cache(model)), (cut, n, new_cache(model))]
    out = list(prompt)
    ids = torch.tensor([prompt])
    pos = 0
    with torch.no_grad():
        for _ in range(new_tokens):
            hidden = embed(model, ids)
            for start, end, cache in stages:
                hidden = stage_forward(model, layers, start, end, hidden, cache, pos)
            tok = sample(run_epilogue(model, hidden), temperature=0.0)
            pos += ids.shape[1]
            out.append(tok)
            ids = torch.tensor([[tok]])
    return out


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "mistral"])
@pytest.mark.parametrize("cut", [1, 3, 5])
def test_two_stages_generate_what_the_whole_model_does(model_type, cut):
    extra = {"sliding_window": None} if model_type == "mistral" else {}
    model = _model(model_type, **extra)
    prompt = [1, 17, 42, 99, 7, 123, 5]
    with torch.no_grad():
        want = model.generate(
            torch.tensor([prompt]), max_new_tokens=12, do_sample=False,
            pad_token_id=0, eos_token_id=None,
        )[0].tolist()
    assert _split_generate(model, prompt, 12, cut) == want


def test_a_sliding_window_model_is_refused_rather_than_approximated():
    model = _model("mistral", sliding_window=4)
    with pytest.raises(GenerateError, match="sliding-window"):
        check_generatable(model)


def test_a_sliding_window_model_is_refused_before_a_weight_is_loaded(tmp_path, monkeypatch):
    """It was refused only after every stage had loaded its weights (I18): a
    Gemma or a Mistral v0.1 took a placement's machines and their downloads
    for a refusal its config already said. From the built config, so a class
    default the file leaves out (Mistral's 4096 window) counts too."""
    from types import SimpleNamespace

    from transformers import LlamaConfig, MistralConfig

    from worker import trainer

    MistralConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, vocab_size=64).save_pretrained(tmp_path)
    raw = (tmp_path / "config.json").read_text()
    loaded = []
    monkeypatch.setattr(trainer, "load_stage", lambda *a, **k: loaded.append(1) or (None, None, 0))
    args = SimpleNamespace(generate='{"prompts": ["x"]}', groups=1, group_id=0, model_dir=str(tmp_path),
                           layer_start=0, layer_end=2, dtype="float32", stage_idx=0)
    with pytest.raises(GenerateError, match="sliding-window"):
        trainer.generate(args, torch.device("cpu"))
    assert not loaded, "the weights were loaded for a model refused by its config"
    assert "sliding_window" in raw

    from daemon.models.generate import check_config

    check_config(LlamaConfig(), "llama")


def test_sampling_at_temperature_zero_is_the_argmax():
    logits = torch.tensor([[[0.1, 3.0, 0.2]]])
    assert sample(logits, 0.0) == 1
    g = torch.Generator().manual_seed(0)
    assert sample(logits, 0.7, g) in (0, 1, 2)


def test_the_nucleus_keeps_the_token_that_crosses_the_line_and_nothing_after():
    # Probabilities 0.5, 0.3, 0.15, 0.05. At top_p 0.6 the first two are the
    # nucleus (0.5 alone is short of it); the other two are never drawn.
    logits = torch.log(torch.tensor([[[0.5, 0.3, 0.15, 0.05]]]))
    g = torch.Generator().manual_seed(0)
    drawn = {sample(logits, 1.0, g, top_p=0.6) for _ in range(200)}
    assert drawn == {0, 1}
    # A nucleus smaller than the likeliest token is still that token.
    assert {sample(logits, 1.0, g, top_p=0.01) for _ in range(20)} == {0}


# ── Many conversations in one pass (Q3) ──

PROMPTS = [[1, 17, 33, 9], [1, 5], [1, 200, 3, 77, 41, 8, 90], [1, 60, 61]]


def _whole_greedy(model, prompt, new_tokens):
    with torch.no_grad():
        out = model.generate(torch.tensor([prompt]), max_new_tokens=new_tokens, do_sample=False,
                             eos_token_id=None, pad_token_id=0)
    return out[0].tolist()


def _batched(model, prompts, new_tokens, cut, slots=None, context=64, join_at=None):
    """Greedy decoding of `prompts` through two stages sharing one batch of slots.

    `join_at[i]` is the tick conversation `i` is admitted on, so lengths differ
    and a row is free, inside the prefix, while others are decoding.
    """
    _, layers = find_decoder_layers(model)
    n = len(layers)
    slots = slots or len(prompts)
    stages = [(0, cut, SlotCache(slots, context)), (cut, n, SlotCache(slots, context))]
    join_at = join_at or [0] * len(prompts)
    out = [list(p) for p in prompts]
    at = [-1] * slots                  # the position each row writes next; -1 is free
    feed = [0] * slots
    left = [new_tokens] * len(prompts)

    def run(hidden, **where):
        for start, end, cache in stages:
            hidden = slots_forward(model, layers, start, end, hidden, cache, **where)
        return run_epilogue(model, hidden[:, -1:])

    with torch.no_grad():
        tick = 0
        while any(left):
            for i, p in enumerate(prompts):
                if join_at[i] == tick:
                    logits = run(embed(model, torch.tensor([p])), slot=i)
                    feed[i], at[i] = sample(logits, 0.0), len(p)
                    out[i].append(feed[i])
                    left[i] -= 1
            live = [i for i in range(len(prompts)) if at[i] >= 0 and left[i]]
            if live:
                hi = max(live) + 1
                where = torch.tensor([max(a, 0) for a in at[:hi]])
                logits = run(embed(model, torch.tensor([[t] for t in feed[:hi]])), at=where)
                for i in live:
                    feed[i] = sample(logits[i:i + 1], 0.0)
                    at[i] += 1
                    out[i].append(feed[i])
                    left[i] -= 1
            tick += 1
    return out


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "mistral"])
def test_a_batch_of_unequal_conversations_decodes_what_each_would_alone(model_type):
    model = _model(model_type)
    got = _batched(model, PROMPTS, 12, cut=3)
    assert got == [_whole_greedy(model, p, 12) for p in PROMPTS]


def test_a_conversation_that_joins_late_changes_nobody_elses_answer():
    model = _model()
    # Row 1 is free for three ticks while rows 0 and 2 decode around it, and
    # row 3 arrives last: a free row inside the prefix is computed and ignored.
    got = _batched(model, PROMPTS, 10, cut=2, join_at=[0, 3, 0, 5])
    assert got == [_whole_greedy(model, p, 10) for p in PROMPTS]


def test_a_slot_is_reused_without_what_the_last_conversation_left_in_it():
    model = _model()
    _, layers = find_decoder_layers(model)
    cache = SlotCache(2, 64)
    long, short = PROMPTS[2], PROMPTS[1]

    def first_token(prompt):
        with torch.no_grad():
            h = slots_forward(model, layers, 0, len(layers), embed(model, torch.tensor([prompt])),
                              cache, slot=0)
            return sample(run_epilogue(model, h[:, -1:]), 0.0)

    first_token(long)
    assert first_token(short) == _whole_greedy(model, short, 1)[-1]


def test_a_length_can_move_back():
    """Decode three tokens, go back two, decode again: the same three tokens.

    This is what a draft model's rejected guesses need (Q6): nothing is erased,
    the next pass names an earlier position.
    """
    model = _model()
    _, layers = find_decoder_layers(model)
    cache = SlotCache(1, 64)
    prompt = PROMPTS[0]

    def run(hidden, **where):
        with torch.no_grad():
            h = slots_forward(model, layers, 0, len(layers), hidden, cache, **where)
            return sample(run_epilogue(model, h[:, -1:]), 0.0)

    t = run(embed(model, torch.tensor([prompt])), slot=0)
    first = [t]
    for k in range(2):
        t = run(embed(model, torch.tensor([[t]])), at=torch.tensor([len(prompt) + k]))
        first.append(t)
    # Back to just after the first token, as if the two after it were rejected.
    t, again = first[0], [first[0]]
    for k in range(2):
        t = run(embed(model, torch.tensor([[t]])), at=torch.tensor([len(prompt) + k]))
        again.append(t)
    assert again == first == _whole_greedy(model, prompt, 3)[len(prompt):]


def test_a_conversation_past_its_context_is_refused_not_wrapped():
    model = _model()
    _, layers = find_decoder_layers(model)
    cache = SlotCache(1, 4)
    with pytest.raises(GenerateError):
        slots_forward(model, layers, 0, 1, embed(model, torch.tensor([PROMPTS[2]])), cache, slot=0)
    with pytest.raises(GenerateError):
        slots_forward(model, layers, 0, 1, embed(model, torch.tensor([[5]])), cache,
                      at=torch.tensor([4]))


def test_a_step_reads_its_positions_back_from_the_card_once_at_most(monkeypatch):
    """`int(at.max())` ran twice a pass and once in every attention layer, and
    with `at` on the card each is a sync that stops the host queuing kernels
    ahead, on a step bound by kernel launches already (I13). Given the highest
    position from the host, a step reads none back."""
    model = _model()
    _, layers = find_decoder_layers(model)
    cache = SlotCache(2, 64)
    with torch.no_grad():
        for slot, prompt in enumerate(PROMPTS[:2]):
            slots_forward(model, layers, 0, len(layers), embed(model, torch.tensor([prompt])),
                          cache, slot=slot)
        at = torch.tensor([len(PROMPTS[0]), len(PROMPTS[1])])
        step = embed(model, torch.tensor([[5], [6]]))
        reads = []
        real = torch.Tensor.max
        monkeypatch.setattr(torch.Tensor, "max", lambda t, *a, **k: (reads.append(1), real(t, *a, **k))[1])
        told = slots_forward(model, layers, 0, len(layers), step, cache, at=at, top=int(real(at)))
        assert reads == [], f"{len(reads)} reads of the positions"
        found = slots_forward(model, layers, 0, len(layers), step, cache, at=at)
        assert len(reads) == 1
        assert torch.equal(told, found)


@pytest.mark.parametrize("chunks", [[3, 3, 1], [1, 1, 1, 1, 1, 1, 1], [5, 2]])
def test_a_prompt_prefilled_in_chunks_decodes_what_the_whole_model_does(chunks):
    """I8b. A prefill was one frame, so a served prompt was capped by what one
    frame can carry (16,384 tokens at hidden 8192). In chunks, each continuing
    its row where the last left off, the answer is the same."""
    model = _model()
    assert _chunked_greedy(model, PROMPTS[2], chunks) == _whole_greedy(model, PROMPTS[2], 8)


def _chunked_greedy(model, prompt, chunks):
    _, layers = find_decoder_layers(model)
    assert sum(chunks) == len(prompt)
    stages = [(0, 2, SlotCache(2, 64)), (2, len(layers), SlotCache(2, 64))]
    out = list(prompt)
    with torch.no_grad():
        done = 0
        for size in chunks:
            hidden = embed(model, torch.tensor([prompt[done:done + size]]))
            for start, end, cache in stages:
                hidden = slots_forward(model, layers, start, end, hidden, cache, slot=1, offset=done)
            done += size
        feed = sample(run_epilogue(model, hidden[:, -1:]), 0.0)
        out.append(feed)
        for at in range(len(prompt), len(prompt) + 7):
            hidden = embed(model, torch.tensor([[0], [feed]]))
            where = torch.tensor([0, at])
            for start, end, cache in stages:
                hidden = slots_forward(model, layers, start, end, hidden, cache, at=where)
            feed = sample(run_epilogue(model, hidden[1:2, -1:]), 0.0)
            out.append(feed)
    return out


def test_a_config_file_is_checked_as_the_built_config_would_be():
    from daemon.models.generate import check_config_json

    # Mistral's file names its window and leaves `use_sliding_window` out.
    with pytest.raises(GenerateError, match="sliding-window"):
        check_config_json({"model_type": "mistral", "sliding_window": 4096}, "mistral")
    # Qwen2.5 names a window it does not use; Qwen3 names none.
    check_config_json(
        {"model_type": "qwen2", "sliding_window": 131072, "use_sliding_window": False}, "qwen2"
    )
    check_config_json({"model_type": "qwen3", "sliding_window": None}, "qwen3")


def test_attention_in_query_blocks_decodes_what_the_whole_model_does(monkeypatch):
    """A card with no fused bfloat16 attention (Turing) holds every score of a
    prefill chunk at once: 3.7 GB for one layer of a 2048-token chunk against
    6144 keys on a GTX 1650 Ti, which Windows spilled into system memory. In
    blocks of rows the answer is the same and no call sees more than a block."""
    from transformers import AttentionInterface
    from transformers.integrations import sdpa_attention

    from daemon.models.generate import bound_attention

    assert _model().config._attn_implementation == "sdpa"
    monkeypatch.setitem(AttentionInterface._global_mapping, "sdpa", sdpa_attention.sdpa_attention_forward)
    rows: list[int] = []
    real = sdpa_attention.sdpa_attention_forward
    monkeypatch.setattr(sdpa_attention, "sdpa_attention_forward",
                        lambda m, q, *a, **k: (rows.append(q.shape[2]), real(m, q, *a, **k))[1])
    model = _model()
    want = _whole_greedy(model, PROMPTS[2], 8)
    bound_attention(budget=1)
    for chunks in ([3, 3, 1], [7]):
        assert _chunked_greedy(model, PROMPTS[2], chunks) == want
    assert _whole_greedy(model, PROMPTS[2], 8) == want
    assert rows and max(rows) == 1
