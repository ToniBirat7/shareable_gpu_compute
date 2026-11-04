"""One test per entry in `SUPPORTED_MODEL_TYPES`, so the list stops being a claim.

Of the 15 real entries, four had ever been run. The rest was an assertion, and
two of them were **silently wrong** rather than crashing - gemma2's
`final_logit_softcapping` and cohere's `logit_scale`, which on Command-R is
0.0625, so the loss ran at 16x the intended temperature. Both produce a
plausible loss curve while training something other than the model that was
asked for, which is the worst failure this project can have.

The check that finds them is **differential**, not a checklist: build the model
tiny from config, run its own `forward`, then run the same input through the
split path this project uses, and require the logits to match. That catches any
tail transform, including ones nobody thought to write down, and it will catch
the next one a transformers release adds.

Tiny from `AutoConfig.for_model`, never downloaded. The question is about the
architecture, not about any particular checkpoint, and a test that needs 8 GB of
weights is a test nobody runs.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="run with ./scripts/ops/test.sh --torch")
transformers = pytest.importorskip("transformers")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "worker"))

from trainer import apply_lora, find_lora_targets  # noqa: E402

from daemon.models.boundary import (  # noqa: E402
    boundary_kwargs,
    find_decoder_layers,
    find_final_norm,
    run_epilogue,
    run_layers,
)
from daemon.models.profiler import SUPPORTED_MODEL_TYPES  # noqa: E402

# Small enough to build in well under a second, large enough to be a real block:
# several heads, grouped-query attention, a gated MLP with a distinct
# intermediate size, and more than one layer so a split has somewhere to land.
TINY = dict(
    hidden_size=64, intermediate_size=128, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
    max_position_embeddings=128, tie_word_embeddings=False,
    # Several architectures default `pad_token_id` to a real checkpoint's, which
    # is far above a 256-token toy vocabulary, and `nn.Embedding` asserts on it.
    pad_token_id=0, bos_token_id=1, eos_token_id=2,
)
# Per-architecture extras, only where a default would build something degenerate.
EXTRA: dict[str, dict[str, object]] = {
    # Alternating attention types on purpose. Gemma 3 gives sliding-window and
    # full-attention blocks different rotary bases, and a config that happens to
    # be all-sliding exercises the per-layer path without ever proving it picks
    # the right entry.
    "gemma3_text": {
        "layer_types": ["sliding_attention", "full_attention",
                        "sliding_attention", "full_attention"],
        "sliding_window": 4,
    },
    # A cap small enough to bite. Gemma 2 defaults to 30.0, and a randomly
    # initialised toy model's logits are far inside that, so `tanh(x/c)*c` is
    # indistinguishable from `x` and the test would pass with the transform
    # missing - which is the exact bug it exists to catch.
    "gemma2": {"final_logit_softcapping": 0.5, "attn_logit_softcapping": 50.0},
    "mixtral": {"num_local_experts": 4, "num_experts_per_tok": 2},
    "qwen2_moe": {"num_experts": 4, "num_experts_per_tok": 2, "shared_expert_intermediate_size": 128,
                  "moe_intermediate_size": 64, "decoder_sparse_step": 1},
    "qwen3_moe": {"num_experts": 4, "num_experts_per_tok": 2,
                  "moe_intermediate_size": 64, "decoder_sparse_step": 1},
}

TYPES = sorted(SUPPORTED_MODEL_TYPES)


def build(model_type: str):
    """A tiny model of this architecture, or a skip if transformers cannot make one."""
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        cfg = AutoConfig.for_model(model_type, **{**TINY, **EXTRA.get(model_type, {})})
    except (KeyError, ValueError) as exc:
        pytest.skip(f"transformers {transformers.__version__} cannot configure {model_type}: {exc}")
    try:
        model = AutoModelForCausalLM.from_config(cfg)
    except (KeyError, ValueError, NotImplementedError, ImportError) as exc:
        pytest.skip(f"transformers {transformers.__version__} cannot build {model_type}: {exc}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@pytest.fixture(params=TYPES, ids=TYPES)
def arch(request):
    return request.param, build(request.param)


# ───────────────────── the split must equal the model ─────────────────────


def test_the_split_path_reproduces_the_models_own_forward(arch):
    """The check that catches a wrong tail without knowing what tails exist.

    gemma2 and cohere both failed here: the epilogue ran `lm_head` and stopped,
    while their `forward` goes on to soft-cap or rescale the logits. Neither
    crashed. Both trained a different model from the one requested.
    """
    name, model = arch
    ids = torch.randint(0, model.config.vocab_size, (2, 8))

    with torch.no_grad():
        reference = model(input_ids=ids).logits

        _, layers = find_decoder_layers(model)
        hidden = model.get_input_embeddings()(ids)
        kwargs, _ = boundary_kwargs(model, hidden)
        hidden = run_layers(layers, hidden, kwargs, 0, len(layers))
        split = run_epilogue(model, hidden)

    assert split.shape == reference.shape
    torch.testing.assert_close(split, reference, rtol=2e-4, atol=2e-4, msg=lambda m: (
        f"{name}: the split path does not compute what the model computes.\n{m}\n"
        "Something in this architecture's forward after the decoder blocks is not "
        "reproduced by run_epilogue, and a job on it would train quietly wrong."
    ))


def test_the_final_norm_is_found_rather_than_defaulted(arch):
    """`getattr(model.model, "norm", None)` used to turn "nests its norm
    elsewhere" into "train without one", which D19 forbids."""
    name, model = arch
    norm = find_final_norm(model)
    assert norm is not None, name
    # Not "has parameters": olmo's final LayerNorm is deliberately
    # non-parametric (`elementwise_affine=False`), and it is still a norm the
    # last stage has to run.
    assert callable(norm), name


# ───────────────────── the pieces a stage needs ─────────────────────


def test_the_decoder_blocks_are_discoverable(arch):
    name, model = arch
    path, layers = find_decoder_layers(model)
    assert len(layers) == model.config.num_hidden_layers, f"{name}: found {path}"


def test_a_middle_stage_runs_from_an_activation_alone(arch):
    """The boundary contract: a stage rebuilds positions, rotary and mask from a
    `(batch, seq, hidden)` tensor, because nothing else crosses the wire."""
    name, model = arch
    _, layers = find_decoder_layers(model)
    hidden = torch.randn(2, 8, model.config.hidden_size, requires_grad=True)

    kwargs, _ = boundary_kwargs(model, hidden)
    out = run_layers(layers, hidden, kwargs, 1, 3)
    out.float().sum().backward()

    assert out.shape == hidden.shape, name
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0, (
        f"{name}: no gradient reached the stage input, so the stage before it "
        f"would receive nothing"
    )


def test_lora_targets_are_discovered_and_trainable(arch):
    """Reaching targets by literal name is what broke phi3 (fused `qkv_proj`)
    and deepseek (MLA has no `v_proj`). Discovery by module type finds them."""
    name, model = arch
    _, layers = find_decoder_layers(model)

    targets = find_lora_targets(layers[0])
    assert targets, f"{name}: no linear projection found to adapt"

    trainable = apply_lora(layers, range(1, 3), rank=4, alpha=8)
    assert len(trainable) == 2 * 2 * len(targets), name

    hidden = torch.randn(2, 8, model.config.hidden_size)
    kwargs, _ = boundary_kwargs(model, hidden)
    run_layers(layers, hidden, kwargs, 1, 3).float().sum().backward()

    ungrad = [i for i, p in enumerate(trainable) if p.grad is None]
    assert not ungrad, f"{name}: {len(ungrad)} adapter tensors got no gradient"


def test_the_base_stays_frozen_under_all_linear(arch):
    """D2's split: a worker holds frozen base layers and never updates them.
    All-linear adapts more modules, so it is more places to get this wrong."""
    name, model = arch
    _, layers = find_decoder_layers(model)
    apply_lora(layers, range(1, 3), rank=4, alpha=8)

    hidden = torch.randn(2, 8, model.config.hidden_size)
    kwargs, _ = boundary_kwargs(model, hidden)
    run_layers(layers, hidden, kwargs, 1, 3).float().sum().backward()

    from trainer import LoRALinear

    leaked = [
        n for n, p in model.named_parameters()
        if p.grad is not None and ".lora_" not in n
    ]
    assert not leaked, f"{name}: gradient reached frozen base weights: {leaked[:5]}"
    assert any(isinstance(m, LoRALinear) for m in model.modules()), name


def test_an_moe_router_is_never_adapted(arch):
    """Adapting a router changes which experts run rather than what they
    compute, and D2 freezes the experts it would be routing to."""
    name, model = arch
    _, layers = find_decoder_layers(model)
    targets = find_lora_targets(layers[-1])
    routers = [t for t in targets if t.rsplit(".", 1)[-1] in ("gate", "router")]
    assert not routers, f"{name}: would adapt {routers}"


# ───────────────────── the planner agrees with the model ─────────────────────


def test_the_profiler_accepts_every_supported_type(arch):
    """`SUPPORTED_MODEL_TYPES` is what `profile_config` gates on, so an entry it
    then refuses is a list disagreeing with itself."""
    from daemon.models.profiler import profile_config

    name, model = arch
    profile = profile_config(model.config.to_dict(), name=name, dtype="bfloat16", seq_len=64)
    assert profile.num_layers == model.config.num_hidden_layers, name
    assert profile.total_bytes() > 0, name


def test_the_profiler_sizes_a_layer_within_reach_of_the_real_one(arch):
    """A split rests on per-layer bytes. A 50% error - which is what charging a
    non-gated MLP as gated does - puts a stage on a card that cannot hold it."""
    from daemon.models.profiler import profile_config

    name, model = arch
    profile = profile_config(model.config.to_dict(), name=name, dtype="float32", seq_len=64)
    _, layers = find_decoder_layers(model)

    real = sum(p.numel() for p in layers[-1].parameters()) * 4
    predicted = profile.per_layer_bytes[-1]
    ratio = predicted / real
    # Tight on purpose. Every architecture here lands within 2% once shared
    # experts, dense layers in an MoE stack and non-gated MLPs are counted, so a
    # loose bound would only hide the next one that is not. The residual is
    # biases, which this deliberately does not model.
    assert 0.95 <= ratio <= 1.05, (
        f"{name}: planner says {predicted / 1e6:.3f} MB per layer, the layer is "
        f"{real / 1e6:.3f} MB - {ratio:.2f}x. A stage would be placed on a card "
        f"that cannot hold it, or a card that could would be refused."
    )


# ───────────────── the kernel the memory model was fitted to ─────────────────


def test_every_supported_type_builds_with_the_pinned_attention_kernel(arch):
    """The planner's coefficients have no attention-score term, which is only
    true of a kernel that never materialises one. An architecture that cannot
    run SDPA cannot be sized by this planner, whatever else it can do."""
    from trainer import ATTENTION_IMPL, pin_attention
    from transformers import AutoModelForCausalLM

    name, model = arch
    built = AutoModelForCausalLM.from_config(
        model.config, attn_implementation=ATTENTION_IMPL
    )
    assert pin_attention(built) in (ATTENTION_IMPL, "unknown (transformers does not "
                                    "report _attn_implementation)"), name


def test_an_eager_fallback_is_refused_rather_than_trained_on(arch):
    """The failure this pin exists for. Eager attention materialises the
    `seq x seq` score matrix, the planner charges nothing for it, and the result
    is an OOM at a size the plan called safe - so it has to be an error and not
    a slower run."""
    from trainer import pin_attention

    name, model = arch
    model.config._attn_implementation = "eager"
    with pytest.raises(SystemExit, match="quadratic in sequence length"):
        pin_attention(model)


def test_a_transformers_that_reports_nothing_says_so_rather_than_claiming_a_check():
    """Saying "unknown" beats claiming a check that did not happen."""
    from trainer import pin_attention

    class NoReport:
        config = type("Cfg", (), {})()

    assert "unknown" in pin_attention(NoReport())


def test_the_harness_runs_the_transformers_the_worker_installs() -> None:
    # Every case above is only true for the release a worker actually runs: an
    # unpinned image once failed gemma2 on a release no worker had.
    pinned = re.search(
        r'const TRANSFORMERS_VERSION: &str = "([^"]+)"',
        (REPO / "worker" / "src" / "main.rs").read_text(),
    )
    assert pinned, "TRANSFORMERS_VERSION not found in worker/src/main.rs"
    assert transformers.__version__ == pinned.group(1)


def test_the_image_installs_the_accelerate_the_worker_installs() -> None:
    """Without accelerate the streaming loader falls back to `from_pretrained`,
    and every test of it compares `from_pretrained` with itself (T8)."""
    pinned = re.search(
        r'const ACCELERATE_VERSION: &str = "([^"]+)"',
        (REPO / "worker" / "src" / "main.rs").read_text(),
    )
    assert pinned, "ACCELERATE_VERSION not found in worker/src/main.rs"
    assert f"accelerate=={pinned.group(1)}" in (REPO / "Dockerfile").read_text()
