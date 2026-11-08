"""Tests for the config profiler, against real HuggingFace configs.

Fixtures in `tests/fixtures/configs/` are verbatim `config.json` files, so these
tests fail if a real architecture changes shape rather than only if our own
assumptions drift.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from daemon.models.profiler import (
    ACT_ATTENTION_TERMS,
    ProfileError,
    estimate_parameters,
    profile_config,
    profile_file,
)
from daemon.scheduler.topology import Peer, solve

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"


def load(slug: str, **kw):
    return profile_file(CONFIGS / f"{slug}.json", **kw)


# ─────────────────── parameter counts vs advertised sizes ───────────────────


@pytest.mark.parametrize(
    "slug,advertised_b",
    [
        ("smollm2-135m", 0.135),
        ("qwen2.5-7b", 7.6),
        ("qwen3-8b", 8.2),
        ("mixtral-8x7b", 46.7),
        ("llama-3.2-3b", 3.2),
    ],
)
def test_estimated_parameters_match_advertised(slug: str, advertised_b: float):
    """A profile whose implied size is far off means a field was misread."""
    est = estimate_parameters(load(slug)) / 1e9
    assert 0.95 * advertised_b < est < 1.05 * advertised_b, (
        f"{slug}: estimated {est:.2f}B against an advertised {advertised_b}B"
    )


def test_gemma3_profiles_the_text_model_only():
    """Gemma-3-4B is multimodal. 4.3B includes a 27-layer vision tower.

    We split the language model, which is ~3.9B. Profiling the wrapper would
    also be wrong in the other direction: it has no `num_hidden_layers` at all.
    """
    est = estimate_parameters(load("gemma-3-4b")) / 1e9
    assert 3.7 < est < 4.1, f"expected the ~3.9B text model, got {est:.2f}B"


# ─────────────────── the four properties that matter (D19) ───────────────────


@pytest.mark.parametrize(
    "slug,tied",
    [
        ("smollm2-135m", True),
        ("llama-3.2-3b", True),
        ("gemma-3-4b", True),   # absent from the config; HF's default is True
        ("qwen2.5-7b", False),
        ("mixtral-8x7b", False),
    ],
)
def test_tied_embedding_detection(slug: str, tied: bool):
    p = load(slug)
    assert p.tie_word_embeddings is tied
    # A tied model has no separate lm_head to account for.
    assert (p.lm_head_bytes == 0) is tied


def test_absent_tie_flag_defaults_to_true_like_huggingface():
    """Regression: defaulting to False added a duplicate embedding table.

    For Gemma-3-4B that is 262208 x 2560 = 671M parameters, a 15% overcount
    that would have mis-sized the tail stage.
    """
    cfg = {
        "model_type": "llama", "num_hidden_layers": 4, "hidden_size": 128,
        "num_attention_heads": 4, "vocab_size": 1000, "intermediate_size": 256,
    }
    assert profile_config(cfg).tie_word_embeddings is True


def test_mixtral_is_detected_as_moe_and_layers_are_heavy():
    dense = load("qwen2.5-7b")
    moe = load("mixtral-8x7b")
    assert moe.moe_layer_indices, "Mixtral must be flagged MoE"
    assert not dense.moe_layer_indices
    # 8 experts make a layer far heavier than a comparable dense one. D19 relies
    # on this so memory-weighted assignment does not overfill a stage.
    assert moe.per_layer_bytes[0] > 4 * dense.per_layer_bytes[0]


def test_a_moe_layer_stores_activations_for_every_expert_a_token_visits():
    """Review, 2026-11-08: the activation charge read `intermediate_size` once,
    as if each token went through one MLP. Mixtral sends every token through
    two experts of that width, and Qwen2-MoE through four small ones plus a
    shared expert as wide as a dense MLP: half the stored MLP activations went
    uncharged, on the very models whose stages are tightest."""
    import json

    dense = json.loads((CONFIGS / "mixtral-8x7b.json").read_text())
    for k in ("num_local_experts", "num_experts_per_tok"):
        dense.pop(k)
    mixtral, one_mlp = profile_config(json.loads((CONFIGS / "mixtral-8x7b.json").read_text())), profile_config(dense)
    attn = one_mlp.activation_bytes_per_token - 5 * 14336 * 2
    assert mixtral.activation_bytes_per_token == attn + 5 * 2 * 14336 * 2

    qwen = {
        "model_type": "qwen2_moe", "num_hidden_layers": 4, "hidden_size": 2048,
        "num_attention_heads": 16, "num_key_value_heads": 16, "vocab_size": 1000,
        "intermediate_size": 5632, "moe_intermediate_size": 1408, "num_experts": 60,
        "num_experts_per_tok": 4, "shared_expert_intermediate_size": 5632,
        "decoder_sparse_step": 1,
    }
    p = profile_config(qwen)
    assert p.activation_bytes_per_token == int((ACT_ATTENTION_TERMS * 2048 + 5 * (4 * 1408 + 5632)) * 2)

    # A dense layer wider than the routed path (`mlp_only_layers`, DeepSeek's
    # `first_k_dense_replace`): the per-token charge is the larger of the two.
    p = profile_config(dict(qwen, intermediate_size=20000, mlp_only_layers=[0]))
    assert p.activation_bytes_per_token == int((ACT_ATTENTION_TERMS * 2048 + 5 * 20000) * 2)


def test_gemma3_interleaves_local_and_global_attention():
    """5 sliding-window layers per global layer, so KV cost is non-uniform."""
    p = load("gemma-3-4b", seq_len=4096)
    kv = set(p.per_layer_kv_bytes)
    assert len(kv) == 2, f"expected two distinct KV footprints, got {sorted(kv)}"
    big, small = max(kv), min(kv)
    n_global = sum(1 for v in p.per_layer_kv_bytes if v == big)
    assert n_global == len(p.per_layer_bytes) // 6, "one global layer in six"
    assert small < big, "sliding-window layers cache less"


def test_uniform_architectures_have_uniform_kv():
    p = load("qwen3-8b", seq_len=4096)
    assert len(set(p.per_layer_kv_bytes)) == 1


def test_explicit_head_dim_is_respected():
    """Gemma-3-4B has hidden 2560 with 8 heads but head_dim 256.

    Deriving head_dim as hidden/heads would give 320 and understate attention.
    """
    derived = profile_config(
        {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 2560,
         "num_attention_heads": 8, "vocab_size": 100, "intermediate_size": 1000}
    )
    explicit = profile_config(
        {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 2560,
         "num_attention_heads": 8, "vocab_size": 100, "intermediate_size": 1000,
         "head_dim": 256}
    )
    assert explicit.per_layer_bytes[0] != derived.per_layer_bytes[0]


# ─────────────────────────── quantisation ───────────────────────────


def test_four_bit_is_a_quarter_of_bfloat16_decoder_weights():
    bf16 = load("qwen3-8b", dtype="bfloat16")
    nf4 = load("qwen3-8b", dtype="nf4")
    assert nf4.per_layer_bytes[0] == bf16.per_layer_bytes[0] // 4


def test_the_embedding_is_not_quantised_with_the_decoder():
    """bitsandbytes replaces `nn.Linear` and nothing else.

    This test used to assert the opposite, and the assertion was the bug: the
    table is the largest single tensor in most models, so charging Qwen3-4B's
    151936 x 2560 at nf4 said 194 MB for something that occupies 778 MB.
    Measured on an RTX 3060 in Spike 9, that alone made the planner 583 MB
    optimistic about the stage holding layer 0.
    """
    bf16 = load("qwen3-8b", dtype="bfloat16")
    nf4 = load("qwen3-8b", dtype="nf4")
    assert nf4.embedding_bytes == bf16.embedding_bytes
    # And the head follows it, for a different reason: it is an `nn.Linear`, but
    # bitsandbytes skips the output projection by default.
    assert nf4.lm_head_bytes == bf16.lm_head_bytes


def test_kv_cache_is_not_quantised_with_the_weights():
    """KV lives at runtime precision even when the base is 4-bit."""
    bf16 = load("qwen3-8b", dtype="bfloat16")
    nf4 = load("qwen3-8b", dtype="nf4")
    assert nf4.per_layer_kv_bytes == bf16.per_layer_kv_bytes


# ─────────────────────── refuse rather than guess ───────────────────────


def test_unknown_architecture_is_refused():
    with pytest.raises(ProfileError, match="not a known uniform-block"):
        profile_config({"model_type": "some_unet_thing", "num_hidden_layers": 4,
                        "hidden_size": 64, "num_attention_heads": 4,
                        "vocab_size": 10, "intermediate_size": 64})


def test_missing_required_field_is_refused():
    with pytest.raises(ProfileError, match="num_hidden_layers"):
        profile_config({"model_type": "llama", "hidden_size": 64})


def test_unknown_dtype_is_refused():
    with pytest.raises(ProfileError, match="unknown dtype"):
        load("smollm2-135m", dtype="float8_maybe")


def test_unreadable_file_is_refused():
    with pytest.raises(ProfileError, match="could not read"):
        profile_file(CONFIGS / "does-not-exist.json")


# ─────────────────────── end to end into the solver ───────────────────────


def test_profile_feeds_the_topology_solver():
    """The whole point: config.json in, group assignment out, no weights."""
    profile = load("qwen3-8b", dtype="nf4")
    peers = [Peer(f"lab{i}", 1, 6.0, 12.7) for i in range(4)]
    links = {(a.node_id, b.node_id): 25.0 for a in peers for b in peers if a is not b}

    plan = solve(peers, links, profile, seq_len=2048)

    assert plan.num_groups >= 1
    covered: list[int] = []
    for s in plan.groups[0].stages:
        covered.extend(range(s.layer_start, s.layer_end))
    assert covered == list(range(len(profile.per_layer_bytes)))
    assert plan.activation_bytes == 2048 * profile.hidden_size * 2


def test_a_model_too_large_for_the_pool_is_refused_not_guessed():
    from daemon.scheduler.topology import TopologyError

    profile = load("mixtral-8x7b", dtype="nf4")  # ~23 GB at 4-bit
    peers = [Peer(f"n{i}", 1, 6.0, 12.7) for i in range(2)]  # ~11 GB usable
    links = {(a.node_id, b.node_id): 25.0 for a in peers for b in peers if a is not b}
    with pytest.raises(TopologyError):
        solve(peers, links, profile)


QWEN3_4B = {
    "model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "intermediate_size": 9728, "vocab_size": 151936, "tie_word_embeddings": True,
}

# Spike 9, 2026-08-31, RTX 3060 sm_86, nf4, all-linear LoRA. Bytes of activation
# per token per layer, measured by the mixed difference over layers and tokens -
# which is what makes them assumption-free: weights, logits, the optimiser and
# fragmentation all depend on one of the two axes and cancel.
#
# `(attention width, intermediate, measured bytes)`. Attention width rather than
# hidden size is the whole finding: Qwen3-4B's 32 heads of 128 are 4096 wide
# against a hidden size of 2560, and a model keyed on `hidden` underpredicted it
# by 14.3%.
MEASURED_PER_TOKEN_PER_LAYER = (
    ("SmolLM2-135M", 576, 1536, 22428.4),
    ("SmolLM2-1.7B", 2048, 8192, 106770.8),
    ("Qwen3-4B", 4096, 9728, 149902.3),
)


@pytest.mark.parametrize("name,attn_width,inter,measured", MEASURED_PER_TOKEN_PER_LAYER)
def test_the_activation_term_matches_what_the_gpu_did(name, attn_width, inter, measured):
    """Spike 9's measurements, which are what these coefficients are.

    Over rather than under on every one, deliberately: the unconstrained fit is
    6.94 and 4.78 and the constants are rounded up, because underpredicting a
    stage is how a planner admits a job that then OOMs.
    """
    from daemon.models.profiler import profile_config

    cfg = {**QWEN3_4B, "intermediate_size": inter,
           "num_attention_heads": 32, "head_dim": attn_width // 32,
           "hidden_size": attn_width}
    p = profile_config(cfg, name=name, dtype="nf4", seq_len=256)

    error = (p.activation_bytes_per_token - measured) / measured
    assert 0.0 <= error <= 0.06, (
        f"{name}: sized at {p.activation_bytes_per_token:.0f} bytes per token per "
        f"layer against {measured} measured ({error:+.1%}). Under is the direction "
        f"that OOMs; far over is a stage-sized amount of a card handed back."
    )


def test_attention_width_is_what_is_charged_for_not_hidden_size():
    """The finding that changed the shape of the model.

    Two of the three fitting models have `heads * head_dim == hidden`, so a form
    keyed on `hidden` fits them and cannot see the difference. Qwen3-4B's
    attention is 1.6x wider than its hidden size, and the old form underpredicted
    it by 14.3% - which is the direction that OOMs.
    """
    from daemon.models.profiler import profile_config

    narrow = profile_config(
        {**QWEN3_4B, "hidden_size": 4096, "num_attention_heads": 32, "head_dim": 64},
        name="narrow-attention", dtype="nf4", seq_len=256,
    )
    wide = profile_config(
        {**QWEN3_4B, "hidden_size": 4096, "num_attention_heads": 32, "head_dim": 128},
        name="wide-attention", dtype="nf4", seq_len=256,
    )
    assert wide.activation_bytes_per_token > narrow.activation_bytes_per_token, (
        "two models identical but for head_dim were charged the same, so the "
        "term is still keyed on hidden size"
    )


def test_the_older_measurements_are_still_reproduced():
    """Three peaks on an RTX 5070, Qwen3-4B at bfloat16, q/v-only LoRA.

    A superseded configuration - different GPU, dtype and LoRA mode - kept
    because coefficients fitted on none of those should still land near it, and
    they do: within 2%. That is cross-validation rather than calibration, which
    is why the tolerance is looser and why the coefficients were **not** tuned
    to close the last few percent - chasing a superseded configuration would
    mean inflating three clean measurements to move a confounded one.

    Over rather than under, which is the direction that matters: q/v-only stores
    less than all-linear, so coefficients fitted on all-linear should sit above
    a q/v run, and they do.
    """
    from daemon.models.profiler import profile_config

    for batch, seq, measured_mb in ((2, 256, 11509.3), (2, 256, 11503.4), (1, 128, 9009.3)):
        p = profile_config(QWEN3_4B, name="Qwen3-4B", dtype="bfloat16", seq_len=seq)
        tokens = batch * seq
        weights = sum(p.per_layer_bytes) + p.embedding_bytes + p.lm_head_bytes
        # One stage is both first and last, so exactly one micro-batch is ever
        # alive: 1F1B on a single stage is F, B, F, B.
        activations = p.num_layers * p.activation_bytes_per_token * tokens
        logits = p.logit_bytes_per_token * tokens
        # No context constant. The old test added 80 MB, which was fitted to the
        # old coefficients and is meaningless against these - and
        # `max_memory_allocated` does not include the CUDA context anyway, so it
        # was never measuring what it was named for.
        predicted_mb = (weights + activations + logits) / 1e6

        # A band rather than a floor at zero. This is cross-validation against a
        # different GPU, dtype and LoRA mode, so landing within a percent either
        # way is the result; the calibration tests above are the ones that must
        # never sit under.
        assert -0.01 < (predicted_mb - measured_mb) / measured_mb < 0.05, (
            f"batch={batch} seq={seq}: predicted {predicted_mb:.0f} MB "
            f"against {measured_mb} measured"
        )


def test_recomputation_keeps_what_theory_says_it_keeps():
    """It used to be sized at 0.26, and that was a measurement error.

    The old figure divided a *total peak* saving by a *claimed activation term* -
    two different quantities, and the total peak carries weights, the optimiser,
    logits and fragmentation, none of which recompute touches. It concluded that
    theory was wrong by 8.4x. Theory was right.

    Measured by the mixed difference, which isolates exactly the quantity this
    multiplies: SmolLM2-1.7B 106771 -> 4102 bytes per token per layer (0.038,
    theory 0.037), Qwen3-4B 149902 -> 5111 (0.034, theory 0.033).
    """
    from daemon.models.profiler import profile_config

    p = profile_config(QWEN3_4B, name="Qwen3-4B", dtype="nf4", seq_len=256)
    kept = p.recompute_bytes_per_token / p.activation_bytes_per_token

    # A block keeps its input alone, which is `hidden` of the `7*attn + 5*inter`
    # it would otherwise store.
    theory = 2560 / (7 * 4096 + 5 * 9728)
    # Above theory, because the transient of the one block being recomputed does
    # not scale with layer count and so cannot live in a per-layer term: a whole
    # stage measured 0.074 where the per-token-per-layer scaling is 0.034. Well
    # under the 0.26 the old measurement error produced.
    assert theory < kept < 0.15, (
        f"recompute keeps {kept:.3f} against a theoretical {theory:.3f}. Under "
        f"is a planner that admits jobs which OOM; far over is the old "
        f"measurement error, which divided a total-peak saving by an activation "
        f"term and called theory wrong by 8.4x."
    )


def test_recomputing_the_mlp_alone_sits_between_none_and_the_whole_block():
    """Measured, not assumed: mlp -31.2% memory for +25.9% time, block -48.7%
    for +40.1%, both at 0.088 ms per MB saved. A middle option, not a cheaper
    one - Megatron's 70%-for-2.7% does not reproduce here because its selective
    recomputation targets attention tensors SDPA never materialises."""
    from daemon.models.profiler import profile_config

    p = profile_config(QWEN3_4B, name="Qwen3-4B", dtype="nf4", seq_len=256)
    assert (
        p.recompute_bytes_per_token
        < p.recompute_mlp_bytes_per_token
        < p.activation_bytes_per_token
    )
    # The solver must reach all three through one accessor, or a mode added
    # later gets modelled in one place and forgotten in the other.
    from daemon.scheduler.topology import ModelProfile

    assert isinstance(p, ModelProfile)
    assert p.per_token("none") == p.activation_bytes_per_token
    assert p.per_token("mlp") == p.recompute_mlp_bytes_per_token
    assert p.per_token("block") == p.recompute_bytes_per_token
    # The boolean predates the modes and still means the whole block.
    assert p.per_token(True) == p.recompute_bytes_per_token
    assert p.per_token(False) == p.activation_bytes_per_token


def test_a_layer_count_no_model_has_is_refused_before_it_is_counted():
    """`profile_config` walked `range(num_hidden_layers)` with no bound, so a
    pasted `1e9` on the job form ran the coordinator out of memory (D21)."""
    import time

    from daemon.models.profiler import MAX_LAYERS, ProfileError, profile_config

    cfg = {"model_type": "llama", "num_hidden_layers": 10**9, "hidden_size": 64,
           "num_attention_heads": 4, "vocab_size": 256, "intermediate_size": 128}
    began = time.monotonic()
    with pytest.raises(ProfileError, match="num_hidden_layers"):
        profile_config(cfg)
    assert time.monotonic() - began < 1.0
    for bad in (0, -3, True):
        with pytest.raises(ProfileError):
            profile_config({**cfg, "num_hidden_layers": bad})
    assert len(profile_config({**cfg, "num_hidden_layers": MAX_LAYERS}).per_layer_bytes) == MAX_LAYERS

