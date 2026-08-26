"""Tests for the config profiler, against real HuggingFace configs.

Fixtures in `tests/fixtures/configs/` are verbatim `config.json` files, so these
tests fail if a real architecture changes shape rather than only if our own
assumptions drift.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from daemon.models.profiler import (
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


def test_four_bit_is_a_quarter_of_bfloat16_weights():
    bf16 = load("qwen3-8b", dtype="bfloat16")
    nf4 = load("qwen3-8b", dtype="nf4")
    assert nf4.per_layer_bytes[0] == bf16.per_layer_bytes[0] // 4
    assert nf4.embedding_bytes == bf16.embedding_bytes // 4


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


def test_the_sizing_model_reproduces_what_the_gpu_actually_did():
    """Three measured peaks on an RTX 5070, Qwen3-4B at bfloat16, one stage.

    The planner used to count weights and a KV-cache proxy and nothing else, and
    came out 42% under: 8.08 GB predicted against 11.51 GB measured. These are
    the numbers that calibrated the fix, so a change to the coefficients that
    breaks them is a regression, not a refinement.
    """
    from daemon.models.profiler import profile_config

    cfg = {
        "model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 9728, "vocab_size": 151936, "tie_word_embeddings": True,
    }
    context_gb = 0.08          # the residual, and it is the same in all three

    for batch, seq, measured_mb in ((2, 256, 11509.3), (2, 256, 11503.4), (1, 128, 9009.3)):
        p = profile_config(cfg, name="Qwen3-4B", dtype="bfloat16", seq_len=seq)
        tokens = batch * seq
        weights = sum(p.per_layer_bytes) + p.embedding_bytes + p.lm_head_bytes
        # One stage is both first and last, so exactly one micro-batch is ever
        # alive: 1F1B on a single stage is F, B, F, B.
        activations = p.num_layers * p.activation_bytes_per_token * tokens
        logits = p.logit_bytes_per_token * tokens
        predicted_mb = (weights + activations + logits) / 1e6 + context_gb * 1000

        assert abs(predicted_mb - measured_mb) / measured_mb < 0.01, (
            f"batch={batch} seq={seq}: predicted {predicted_mb:.0f} MB "
            f"against {measured_mb} measured"
        )


def test_a_quantised_base_still_computes_in_bfloat16():
    """Activations are held at the compute precision, not the storage precision.

    Sizing a QLoRA job's activations at nf4's half byte would understate them
    fourfold, on the part of the job that quantisation does not shrink at all.
    """
    from daemon.models.profiler import profile_config

    cfg = {
        "model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 4,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 9728, "vocab_size": 151936,
    }
    nf4 = profile_config(cfg, name="m", dtype="nf4", seq_len=256)
    bf16 = profile_config(cfg, name="m", dtype="bfloat16", seq_len=256)

    assert nf4.per_layer_bytes[0] < bf16.per_layer_bytes[0]          # weights shrink
    assert nf4.activation_bytes_per_token == bf16.activation_bytes_per_token
    assert nf4.logit_bytes_per_token == bf16.logit_bytes_per_token


def test_a_config_with_no_model_type_is_refused_rather_than_guessed():
    """`if mtype and ...` waved these straight through the gate.

    D19 is most emphatic about exactly this input: fail loudly on anything
    unprofiled, reject at submission rather than splitting on a guess, because a
    silent mis-split produces wrong gradients and that is worse than a refusal.
    The dashboard's job form takes pasted JSON, so it was reachable by an
    ordinary user.
    """
    from daemon.models.profiler import ProfileError, profile_config

    cfg = {
        "hidden_size": 2048, "num_hidden_layers": 4, "num_attention_heads": 16,
        "num_key_value_heads": 4, "intermediate_size": 8192, "vocab_size": 32000,
    }

    with pytest.raises(ProfileError, match="no model_type"):
        profile_config(cfg, name="mystery", dtype="bfloat16", seq_len=256)


def test_recomputation_is_sized_from_what_the_gpu_did_not_from_theory():
    """Theory says a recomputing block keeps its input alone, a 32x cut.

    The GPU says otherwise. Qwen3-4B bf16 on an RTX 5070, 36 layers, 512 tokens
    per micro-batch: peak went 11509.3 MB to 9228 MB. That is 2281 MB saved
    against a stored activation term of 3075 MB, so about a quarter survives.
    Theory would have promised 2981 MB, and a planner that optimistic admits
    jobs that then OOM.
    """
    from daemon.models.profiler import profile_config

    cfg = {
        "model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 9728, "vocab_size": 151936, "tie_word_embeddings": True,
    }
    p = profile_config(cfg, name="Qwen3-4B", dtype="bfloat16", seq_len=256)
    tokens = 2 * 256

    weights = sum(p.per_layer_bytes) + p.embedding_bytes + p.lm_head_bytes
    activations = p.num_layers * p.recompute_bytes_per_token * tokens
    logits = p.logit_bytes_per_token * tokens
    predicted_mb = (weights + activations + logits) / 1e6 + 80      # 80 MB CUDA context

    assert abs(predicted_mb - 9228) / 9228 < 0.01, f"{predicted_mb:.0f} MB against 9228 measured"
    # And it must be a real saving, not a rounding of the full term.
    assert p.recompute_bytes_per_token < p.activation_bytes_per_token / 3
