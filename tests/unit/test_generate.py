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
    check_generatable,
    new_cache,
    sample,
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
