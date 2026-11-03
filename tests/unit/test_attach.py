"""Adapters attached per conversation to a served model (Q5).

The claim is exactness: a row answered through an attached adapter computes
what the model with that adapter merged into its weights computes, whatever
the rows beside it are using.
"""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from safetensors.torch import save_file  # noqa: E402

from daemon.models.attach import Attached, AttachError  # noqa: E402
from daemon.models.boundary import embed, find_decoder_layers, run_epilogue  # noqa: E402
from daemon.models.generate import SlotCache, slots_forward  # noqa: E402

TINY = dict(
    hidden_size=64, intermediate_size=128, num_hidden_layers=6,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
    max_position_embeddings=256, tie_word_embeddings=False,
    pad_token_id=0, bos_token_id=1, eos_token_id=2,
)
RANK, ALPHA = 4, 8
PROMPTS = [[1, 17, 33, 9], [1, 5, 44], [1, 200, 3, 77, 41]]


def _model():
    torch.manual_seed(0)
    cfg = transformers.AutoConfig.for_model("llama", **TINY)
    return transformers.AutoModelForCausalLM.from_config(cfg).eval()


def _adapter(model, seed: int, path, targets=("q_proj", "v_proj")):
    """A random adapter in PEFT's naming, and the model with it merged in."""
    g = torch.Generator().manual_seed(seed)
    merged = copy.deepcopy(model)
    tensors = {}
    for name, mod in merged.named_modules():
        if name.rsplit(".", 1)[-1] not in targets or not isinstance(mod, torch.nn.Linear):
            continue
        a = torch.randn(RANK, mod.in_features, generator=g) * 0.2
        b = torch.randn(mod.out_features, RANK, generator=g) * 0.2
        tensors[f"base_model.model.{name}.lora_A.weight"] = a
        tensors[f"base_model.model.{name}.lora_B.weight"] = b
        with torch.no_grad():
            mod.weight += (b @ a) * (ALPHA / RANK)
    save_file(tensors, str(path))
    return merged


def _logits_alone(model, prompt):
    with torch.no_grad():
        return model(torch.tensor([prompt])).logits[0, -1]


def _prefill(model, stages, prompt, slot, name):
    _, layers = find_decoder_layers(model)
    hidden = embed(model, torch.tensor([prompt]))
    with torch.no_grad():
        for start, end, cache, attached in stages:
            attached.routing.rows = [name]
            hidden = slots_forward(model, layers, start, end, hidden, cache, slot=slot)
        return run_epilogue(model, hidden[:, -1:])[0, -1]


def _stages(model, cuts, tmp_path, adapters):
    n = len(find_decoder_layers(model)[1])
    edges = [0, *cuts, n]
    stages = []
    for start, end in zip(edges, edges[1:], strict=False):
        attached = Attached(model, start, end, torch.device("cpu"), torch.float32)
        for name in adapters:
            attached.load(name, tmp_path / f"{name}.safetensors", ALPHA)
        stages.append((start, end, SlotCache(4, 64), attached))
    return stages


@pytest.mark.parametrize("cuts", [(), (3,), (2, 4)])
def test_each_row_is_answered_by_its_own_adapter(tmp_path, cuts):
    model = _model()
    merged = {name: _adapter(model, seed, tmp_path / f"{name}.safetensors")
              for seed, name in enumerate(("one", "two"))}
    served = copy.deepcopy(model)
    stages = _stages(served, cuts, tmp_path, merged)
    _, layers = find_decoder_layers(served)
    who = ["one", None, "two"]

    # Prefill each row with its adapter, then one step for all three at once.
    feed, at = [], []
    for slot, (prompt, name) in enumerate(zip(PROMPTS, who, strict=True)):
        want = _logits_alone(merged[name] if name else model, prompt)
        got = _prefill(served, stages, prompt, slot, name)
        assert torch.allclose(got, want, atol=1e-4), name
        feed.append(int(got.argmax()))
        at.append(len(prompt))
    hidden = embed(served, torch.tensor([[t] for t in feed]))
    with torch.no_grad():
        for start, end, cache, attached in stages:
            attached.routing.rows = who
            hidden = slots_forward(served, layers, start, end, hidden, cache,
                                   at=torch.tensor(at))
        logits = run_epilogue(served, hidden)
    for row, (prompt, name) in enumerate(zip(PROMPTS, who, strict=True)):
        want = _logits_alone(merged[name] if name else model, [*prompt, feed[row]])
        assert torch.allclose(logits[row, -1], want, atol=1e-4), name


def test_with_nothing_routed_the_model_is_the_base(tmp_path):
    model = _model()
    _adapter(model, 0, tmp_path / "one.safetensors")
    served = copy.deepcopy(model)
    stages = _stages(served, (), tmp_path, ["one"])
    got = _prefill(served, stages, PROMPTS[0], 0, None)
    assert torch.allclose(got, _logits_alone(model, PROMPTS[0]), atol=1e-5)


def test_a_stage_takes_only_the_layers_it_holds(tmp_path):
    model = _model()
    _adapter(model, 0, tmp_path / "one.safetensors")
    early = Attached(model, 0, 2, torch.device("cpu"), torch.float32)
    late = Attached(model, 2, 6, torch.device("cpu"), torch.float32)
    # Two targets a layer.
    assert early.load("one", tmp_path / "one.safetensors", ALPHA) == 4
    assert late.load("one", tmp_path / "one.safetensors", ALPHA) == 8
    assert early.has("one") and not early.has("two")


def test_an_adapter_trained_on_another_model_is_refused(tmp_path):
    model = _model()
    other = transformers.AutoModelForCausalLM.from_config(
        transformers.AutoConfig.for_model("llama", **{**TINY, "hidden_size": 32,
                                                      "intermediate_size": 64}))
    _adapter(other, 0, tmp_path / "wrong.safetensors")
    attached = Attached(model, 0, 6, torch.device("cpu"), torch.float32)
    with pytest.raises(AttachError, match="another model"):
        attached.load("wrong", tmp_path / "wrong.safetensors", ALPHA)


class _Packed(torch.nn.Module):
    """A projection as bitsandbytes' `Linear4bit` holds it: the weight packed
    two values a byte into one column, the shape it was built with kept as
    `in_features` and `out_features`, and the arithmetic of the original."""

    def __init__(self, linear):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = torch.nn.Parameter(torch.zeros(
            linear.in_features * linear.out_features // 2, 1, dtype=torch.uint8),
            requires_grad=False)
        self.register_buffer("_dense", linear.weight.detach().clone())

    def forward(self, x):
        return torch.nn.functional.linear(x, self._dense)


def test_an_adapter_attaches_over_a_quantised_base(tmp_path):
    """nf4 is the default for a served model, and its packed weight is never the
    projection's shape: the shape check refused every adapter over it as
    "trained on another model" (I6)."""
    model = _model()
    merged = _adapter(model, 0, tmp_path / "one.safetensors")
    served = copy.deepcopy(model)
    for name, mod in list(served.named_modules()):
        for leaf in ("q_proj", "v_proj"):
            if isinstance(getattr(mod, leaf, None), torch.nn.Linear):
                setattr(mod, leaf, _Packed(getattr(mod, leaf)))
    stages = _stages(served, (3,), tmp_path, ["one"])
    got = _prefill(served, stages, PROMPTS[0], 0, "one")
    assert torch.allclose(got, _logits_alone(merged, PROMPTS[0]), atol=1e-4)


def test_the_oldest_unused_adapter_makes_room(tmp_path, monkeypatch):
    import daemon.models.attach as attach

    monkeypatch.setattr(attach, "KEPT", 2)
    model = _model()
    for seed, name in enumerate(("a", "b", "c")):
        _adapter(model, seed, tmp_path / f"{name}.safetensors")
    attached = Attached(model, 0, 6, torch.device("cpu"), torch.float32)
    attached.load("a", tmp_path / "a.safetensors", ALPHA)
    attached.load("b", tmp_path / "b.safetensors", ALPHA)
    # `a` is the oldest, but a conversation is using it: `b` goes instead.
    attached.load("c", tmp_path / "c.safetensors", ALPHA, in_use={"a"})
    assert attached.has("a") and attached.has("c") and not attached.has("b")
