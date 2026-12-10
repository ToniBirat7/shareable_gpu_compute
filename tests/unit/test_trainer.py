"""Tests for `worker/trainer.py` - the one file in the project that computes gradients.

981 test functions and this had none, because `worker/` was neither copied into
the test image nor mounted by `test.sh`, so a test could not have run if one
existed. Both are fixed; run them with `./scripts/ops/test.sh --torch`.

What is covered here is the composition rather than the pieces. The five daemon
modules the trainer builds on are tested already; what was not tested is the
adapter key convention that decides whether the artefact loads anywhere else,
the seeding that decides whether a distributed run matches a single-process one,
and the argument handling that decides whether the process starts at all.

`load_stage` and `fixed_batches` are not here: they need transformers and a real
checkpoint, which is an integration concern and a several-gigabyte image.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="run with ./scripts/ops/test.sh --torch")
nn = pytest.importorskip("torch.nn")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "worker"))

import trainer  # noqa: E402

# ───────────────────────── fakes, shaped like a decoder ─────────────────────


class Attn(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)


class Mlp(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, dim, bias=False)
        self.down_proj = nn.Linear(dim, dim, bias=False)


class Block(nn.Module):
    """Attention plus a gated MLP, so all-linear has somewhere to land that
    attention-only does not."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.self_attn = Attn(dim)
        self.mlp = Mlp(dim)


class Trunk(nn.Module):
    """The decoder trunk `find_base_model` and `find_final_norm` look for.

    Holds the *same* ModuleList object the model registers, so `named_modules`
    still reports blocks as `layers.N...` - the adapter key assertions below are
    about DSCP's convention, not about mirroring transformers' nesting.
    """

    def __init__(self, layers: nn.ModuleList, embed: nn.Embedding, dim: int):
        super().__init__()
        self.layers = layers
        self.embed_tokens = embed
        self.norm = nn.LayerNorm(dim)


class Tiny(nn.Module):
    """Enough of a causal LM's shape for the adapter paths to be exercised."""

    base_model_prefix = "model"

    def __init__(self, layers: int = 4, dim: int = 8, vocab: int = 16):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        # Registered before `model`, so `named_modules` names these first.
        self.layers = nn.ModuleList(Block(dim) for _ in range(layers))
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.model = Trunk(self.layers, self.embed_tokens, dim)
        self.config = type("Cfg", (), {"vocab_size": vocab, "hidden_size": dim})()

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


@pytest.fixture
def model():
    return Tiny()


# ───────────────────────── LoRA ─────────────────────────


LINEARS_PER_BLOCK = 6        # q, k, v, gate, up, down
ATTENTION_PER_BLOCK = 2      # q, v


def test_the_adapted_model_starts_identical_to_the_base(model):
    """B is initialised to zero, so step 0 of a fine-tune is the base model."""
    x = torch.randn(2, 8)
    base = model.layers[0].self_attn.q_proj
    before = base(x).clone()

    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    after = model.layers[0].self_attn.q_proj(x)

    assert torch.equal(before, after)


def test_the_seed_comes_from_the_layer_index_not_the_stream(model):
    """The property that lets a stage holding layers 20-30 build exactly the
    adapters it would have built inside a single process. A global RNG stream
    cannot: its state depends on how many layers came before, which a stage
    holding the tail never saw."""
    # Discovered before anything is wrapped: `LoRALinear` holds the original as
    # `.base`, so asking an adapted block would return `...q_proj.base`.
    targets = trainer.find_lora_targets(Tiny().layers[0])

    whole = Tiny()
    trainer.apply_lora(whole.layers, range(0, 4), rank=4, alpha=8)

    tail = Tiny()
    trainer.apply_lora(tail.layers, range(2, 4), rank=4, alpha=8)

    for idx in (2, 3):
        for path in targets:
            a = whole.layers[idx].get_submodule(path).lora_a
            b = tail.layers[idx].get_submodule(path).lora_a
            assert torch.equal(a, b), f"layer {idx} {path} differs between stages"


def test_the_two_targets_of_one_layer_are_seeded_differently(model):
    """`slot` distinguishes them. Without it q_proj and v_proj would be the same
    matrix, and the adapter would have half the rank it claims."""
    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    attn = model.layers[0].self_attn
    assert not torch.equal(attn.q_proj.lora_a, attn.v_proj.lora_a)


def test_all_linear_adapts_the_mlp_as_well_as_attention(model):
    """QLoRA's conclusion, and the default since 2026-08-30: adapter count
    matters more than rank, and matching full finetuning needs all of them."""
    trainer.apply_lora(model.layers, range(0, 4), rank=4, alpha=8)
    block = model.layers[0]
    for mod in (block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj,
                block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj):
        assert isinstance(mod, trainer.LoRALinear)


def test_attention_mode_still_adapts_q_and_v_only(model):
    """The cheap option, kept as a mode: a job that only has memory for
    attention should be able to say so."""
    trainer.apply_lora(model.layers, range(0, 4), rank=4, alpha=8, mode="attention")
    block = model.layers[0]
    assert isinstance(block.self_attn.q_proj, trainer.LoRALinear)
    assert isinstance(block.self_attn.v_proj, trainer.LoRALinear)
    assert isinstance(block.self_attn.k_proj, nn.Linear)
    assert isinstance(block.mlp.gate_proj, nn.Linear)


def test_targets_are_discovered_by_type_not_by_name(model):
    """Reaching them by literal attribute name is what broke Phi-3 (fused
    `qkv_proj`) and DeepSeek (MLA has no `v_proj`)."""
    found = trainer.find_lora_targets(model.layers[0])
    assert found == sorted([
        "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj",
        "self_attn.k_proj", "self_attn.q_proj", "self_attn.v_proj",
    ])
    assert trainer.find_lora_targets(model.layers[0], mode="attention") == [
        "self_attn.q_proj", "self_attn.v_proj"
    ]


def test_only_the_stages_own_layers_are_wrapped(model):
    trainer.apply_lora(model.layers, range(1, 3), rank=4, alpha=8)
    wrapped = [
        i for i, b in enumerate(model.layers)
        if isinstance(b.self_attn.q_proj, trainer.LoRALinear)
    ]
    assert wrapped == [1, 2]


def test_the_base_is_frozen_and_the_adapter_is_not(model):
    trainable = trainer.apply_lora(model.layers, range(0, 2), rank=4, alpha=8)
    # Two layers x six projections x (A, B). This is what goes to the optimiser
    # and what D14 counts as this stage's trainable parameters.
    assert len(trainable) == 2 * LINEARS_PER_BLOCK * 2
    assert all(p.requires_grad for p in trainable)
    for block in model.layers[:2]:
        assert not block.self_attn.q_proj.base.weight.requires_grad


def test_a_trained_adapter_actually_changes_the_output(model):
    """D2: the frozen base plus a trainable update. If the update never reached
    the forward pass every one of these tests would still pass."""
    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    x = torch.randn(2, 8)
    q = model.layers[0].self_attn.q_proj
    before = q(x).clone()

    with torch.no_grad():
        q.lora_b += 0.5                                 # out of its zero
    after = q(x)

    assert not torch.equal(before, after)


def test_the_update_is_scaled_by_alpha_over_rank(model):
    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    assert model.layers[0].self_attn.q_proj.scale == pytest.approx(2.0)


def test_a_gradient_reaches_the_adapter_and_not_the_base(model):
    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    block = model.layers[0]
    x = torch.randn(2, 8)
    wrapped = [m for m in block.modules() if isinstance(m, trainer.LoRALinear)]
    assert len(wrapped) == LINEARS_PER_BLOCK
    sum(m(x).sum() for m in wrapped).backward()

    for mod in wrapped:
        assert mod.lora_a.grad is not None and mod.lora_b.grad is not None
        # D2's split: a worker holds frozen base layers and never updates them.
        assert mod.base.weight.grad is None


# ───────────────────────── the artefact ─────────────────────────


def test_saved_keys_follow_pefts_convention(model, tmp_path):
    """The whole reason for the naming. An adapter only this project can load is
    not something a student can take anywhere, which is the point of handing it
    back at all."""
    trainer.apply_lora(model.layers, range(0, 2), rank=4, alpha=8)
    out = tmp_path / "adapter.safetensors"
    count, size = trainer.save_adapter(model, out, "some/base-model")

    from safetensors.torch import load_file

    assert count == 2 * LINEARS_PER_BLOCK * 2 and size > 0
    keys = sorted(load_file(str(out)))
    assert all(k.startswith("base_model.model.layers.") for k in keys)
    assert all(k.endswith((".lora_A.weight", ".lora_B.weight")) for k in keys)
    # The MLP is in there now, which attention-only naming would never produce.
    assert "base_model.model.layers.0.mlp.down_proj.lora_A.weight" in keys
    assert "base_model.model.layers.1.self_attn.q_proj.lora_B.weight" in keys


def test_the_daemons_own_parser_reads_what_the_trainer_writes(model, tmp_path):
    """The two halves of the artefact, checked against each other rather than
    against a copy of the same convention written twice."""
    from daemon.models.adapter import peft_config, read

    trainer.apply_lora(model.layers, range(1, 3), rank=4, alpha=8)
    out = tmp_path / "adapter.safetensors"
    trainer.save_adapter(model, out, "some/base-model")

    tensors, metadata = read(out.read_bytes())
    # `Tensor.layer` is the daemon's own regex over PEFT's key convention. If
    # the trainer named anything differently this returns None and the merge
    # that assembles the finished adapter silently drops the shard.
    assert {t.layer for t in tensors} == {1, 2}
    assert metadata["base_model"] == "some/base-model"

    cfg = peft_config(
        "some/base-model", rank=4, alpha=8, targets=trainer.ATTENTION_TARGETS
    )
    assert cfg["r"] == 4 and cfg["target_modules"] == ["q_proj", "v_proj"]


def test_only_this_stages_layers_are_written(model, tmp_path):
    """The orchestrator assembles the shards and refuses a set with a hole in
    it, so a stage writing somebody else's layers is a collision, not a bonus."""
    trainer.apply_lora(model.layers, range(2, 4), rank=4, alpha=8)
    out = tmp_path / "adapter.safetensors"
    trainer.save_adapter(model, out, "base")

    from daemon.models.adapter import read

    assert {t.layer for t in read(out.read_bytes())[0]} == {2, 3}


def test_a_checkpoint_round_trips_through_save_and_load(model, tmp_path):
    trainer.apply_lora(model.layers, range(0, 2), rank=4, alpha=8)
    with torch.no_grad():
        model.layers[0].self_attn.q_proj.lora_b += 0.25
    out = tmp_path / "adapter.safetensors"
    trainer.save_adapter(model, out, "base")

    fresh = Tiny()
    trainer.apply_lora(fresh.layers, range(0, 2), rank=4, alpha=8)
    loaded = trainer.load_adapter(fresh, out)

    assert loaded == 2 * LINEARS_PER_BLOCK * 2
    assert torch.equal(
        fresh.layers[0].self_attn.q_proj.lora_b,
        model.layers[0].self_attn.q_proj.lora_b,
    )


def test_a_stage_resumes_from_the_whole_models_checkpoint(model, tmp_path):
    """The file is the whole model's adapter, because that is what the
    orchestrator can hand back. A stage takes its own keys and ignores the rest,
    which is what lets a replacement machine resume layers it never trained."""
    trainer.apply_lora(model.layers, range(0, 4), rank=4, alpha=8)
    with torch.no_grad():
        model.layers[3].self_attn.v_proj.lora_b += 0.5
    whole = tmp_path / "adapter.safetensors"
    trainer.save_adapter(model, whole, "base")

    replacement = Tiny()
    trainer.apply_lora(replacement.layers, range(2, 4), rank=4, alpha=8)
    loaded = trainer.load_adapter(replacement, whole)

    # Two tensors per adapted projection, for its two layers - not all four.
    assert loaded == 2 * LINEARS_PER_BLOCK * 2
    assert torch.equal(
        replacement.layers[3].self_attn.v_proj.lora_b,
        model.layers[3].self_attn.v_proj.lora_b,
    )


def test_a_layer_absent_from_the_checkpoint_starts_fresh_rather_than_failing(tmp_path):
    """A stage may legitimately hold layers that were never adapted."""
    partial = Tiny()
    trainer.apply_lora(partial.layers, range(0, 1), rank=4, alpha=8)
    out = tmp_path / "adapter.safetensors"
    trainer.save_adapter(partial, out, "base")

    wider = Tiny()
    trainer.apply_lora(wider.layers, range(0, 3), rank=4, alpha=8)
    # Layer 0's projections, and no error for the two layers it holds that the
    # checkpoint has never heard of.
    assert trainer.load_adapter(wider, out) == LINEARS_PER_BLOCK * 2


# ───────────────── what a middle stage does not have to carry ─────────────────


def test_a_middle_stage_drops_the_vocabulary_it_never_touches(model):
    """It embeds nothing and decodes nothing. The planner already charges those
    bytes to the end stages; the loader used to keep them everywhere, which on
    Qwen3-4B at float32 is 1.56 GB per stage of budget nobody accounted for."""
    drop = trainer._unused_embedding_keys(model, need_embed=False, need_head=False)
    assert "embed_tokens.weight" in drop
    assert "lm_head.weight" in drop
    assert not any(k.startswith("layers.") for k in drop)


def test_the_first_stage_keeps_its_embedding_and_the_last_its_head(model):
    assert "embed_tokens.weight" not in trainer._unused_embedding_keys(
        model, need_embed=True, need_head=False
    )
    assert "lm_head.weight" not in trainer._unused_embedding_keys(
        model, need_embed=False, need_head=True
    )
    assert trainer._unused_embedding_keys(model, need_embed=True, need_head=True) == set()


def test_a_streamed_tensor_replaces_the_meta_placeholder(model):
    value = torch.ones(16, 8)
    trainer._set_tensor(model, "embed_tokens.weight", value)
    assert torch.equal(model.embed_tokens.weight, value)
    # Loaded weights are frozen: D2's split says a worker never updates the base.
    assert not model.embed_tokens.weight.requires_grad


# ───────────────────────── starting up ─────────────────────────


def parse(*extra: str):
    argv = [
        "trainer.py", "--stage-idx", "0", "--total-stages", "2",
        "--model-dir", "/tmp/model", "--layer-start", "0", "--layer-end", "4",
        *extra,
    ]
    return argv


def test_a_link_is_either_answered_or_dialled_not_both(monkeypatch):
    """Conflating the two is how a stage ends up waiting for a peer that is
    waiting for it."""
    monkeypatch.setattr(sys, "argv", parse(
        "--upstream-listen", "47600", "--upstream-dial", "10.0.0.1:47600"
    ))
    with pytest.raises(SystemExit, match="either answered or dialled"):
        trainer.main()

    monkeypatch.setattr(sys, "argv", parse(
        "--downstream-listen", "47600", "--downstream-dial", "10.0.0.1:47600"
    ))
    with pytest.raises(SystemExit, match="either answered or dialled"):
        trainer.main()


def test_a_missing_gpu_refuses_rather_than_crawling_on_the_cpu(monkeypatch):
    """bfloat16 on a CPU is about 67 s a step against 1 s, so the job does not
    fail, it crawls, and the orchestrator kills it on the stall clock with a
    reason about machines that stopped reporting. That happened, once a card
    needed a reset: nvidia-smi showed it fine and is_available() was False."""
    monkeypatch.setattr(sys, "argv", parse())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    with pytest.raises(SystemExit) as exc:
        trainer.main()
    assert "no usable CUDA device" in str(exc.value)
    assert "GPU requires reset" in str(exc.value)      # where to look next
    assert "--device cpu" in str(exc.value)            # and how to override


def test_a_missing_gpu_tells_the_supervisor_as_an_error(monkeypatch, capsys):
    """The pilot, 2026-11-05: node-c's card needed a reset, and the refusal
    above left before `main`'s handler, so no `error` event reached the
    coordinator. It handed the same assignment out 95 times in ten minutes and
    then failed the week's job on its start clock. Said as an error, the stage
    is known broken within seconds and the job re-planned around it."""
    monkeypatch.setattr(sys, "argv", parse())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    with pytest.raises(SystemExit):
        trainer.main()
    events = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    errors = [e for e in events if e.get("event") == "error"]
    assert len(errors) == 1, events
    assert errors[0]["error"].startswith("no usable CUDA device")
    assert errors[0]["fault"] == "machine", "the machine's fault, not the job's"


def test_being_asked_to_stop_unwinds_instead_of_ending_where_it_stands(monkeypatch):
    """Python's default disposition for SIGTERM gives no unwinding and no chance
    for torch to tear down the CUDA context, and a context left that way can
    leave the card needing a reset - the one failure here that needs root."""
    import signal

    installed: dict[int, object] = {}
    monkeypatch.setattr(signal, "signal", lambda sig, fn: installed.setdefault(sig, fn))
    monkeypatch.setattr(sys, "argv", parse("--device", "cpu"))
    monkeypatch.setattr(trainer, "train", lambda *a, **k: 0)

    assert trainer.main() == 0
    handler = installed[signal.SIGTERM]
    with pytest.raises(SystemExit, match="stopped by signal 15"):
        handler(signal.SIGTERM, None)


def test_a_failure_is_emitted_as_data_before_it_is_raised(monkeypatch, capsys):
    """The supervisor parses stdout; a traceback on stderr tells it nothing.
    This is the event `Dispatcher._tend_running` recovers a job from."""
    monkeypatch.setattr(sys, "argv", parse("--device", "cpu", "--job-id", "J"))

    def boom(*_a, **_k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(trainer, "train", boom)
    with pytest.raises(RuntimeError):
        trainer.main()

    import json

    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    assert events[-1]["event"] == "error"
    assert events[-1]["job_id"] == "J"
    assert "CUDA out of memory" in events[-1]["error"]


def test_a_cancel_is_not_reported_as_an_error(monkeypatch, capsys):
    """`SystemExit` and not `Exception`, so being asked to stop is not a fault."""
    monkeypatch.setattr(sys, "argv", parse("--device", "cpu"))

    def stopped(*_a, **_k):
        raise SystemExit("stopped by signal 15")

    monkeypatch.setattr(trainer, "train", stopped)
    with pytest.raises(SystemExit):
        trainer.main()
    assert "error" not in capsys.readouterr().out


def test_the_defaults_match_what_the_orchestrator_assigns(monkeypatch):
    """Two stages that disagree about `microbatches` deadlock waiting for sends
    the other will never make, so the default is not a free choice."""
    seen: dict[str, object] = {}
    monkeypatch.setattr(sys, "argv", parse("--device", "cpu"))
    monkeypatch.setattr(trainer, "train", lambda args, _dev: seen.update(vars(args)) or 0)

    assert trainer.main() == 0
    assert seen["microbatches"] == 1
    assert seen["batch"] == 2
    assert seen["steps"] == 24
    assert seen["lora_rank"] == 8 and seen["lora_alpha"] == 16
    assert seen["gradient_checkpointing"] is False
    assert seen["start_step"] == 0 and seen["checkpoint_every"] == 0


# ───────────────────────── the loss ─────────────────────────


def test_loss_is_computed_in_float32_whatever_the_logits_are():
    """bfloat16 cross-entropy loses enough precision to make two runs
    incomparable, and comparing runs is what the loss curve is for."""
    logits = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    labels = torch.randint(0, 16, (2, 4))
    loss = trainer.loss_fn(logits, labels)
    assert loss.dtype is torch.float32
    assert loss.item() > 0


# ───────────────────────── the schedule ─────────────────────────


def test_warmup_rises_then_cosine_decays_to_the_floor():
    """There was no schedule at all: `AdamW(trainable, lr=args.lr)` and nothing
    else. Against three hardcoded sentences that is invisible; at lr=1e-3 on
    real data it is not."""
    at = trainer.lr_schedule(peak=1e-3, steps=100, warmup=10, min_ratio=0.1)

    assert at(0) == pytest.approx(1e-4)          # a first step at exactly 0 does nothing
    assert at(9) == pytest.approx(1e-3)          # warmup ends at the peak
    assert at(10) == pytest.approx(1e-3)
    assert at(55) < at(10)                       # decaying
    assert at(99) == pytest.approx(1e-4, rel=1e-2)
    rising = [at(i) for i in range(10)]
    assert rising == sorted(rising)
    falling = [at(i) for i in range(10, 100)]
    assert falling == sorted(falling, reverse=True)


def test_no_warmup_starts_at_the_peak():
    at = trainer.lr_schedule(peak=1e-3, steps=100, warmup=0, min_ratio=0.1)
    assert at(0) == pytest.approx(1e-3)


def test_a_warmup_longer_than_the_run_does_not_divide_by_zero():
    at = trainer.lr_schedule(peak=1e-3, steps=4, warmup=99, min_ratio=0.1)
    assert all(0 < at(i) <= 1e-3 for i in range(4))


def test_the_schedule_is_a_function_of_the_absolute_step():
    """A resumed run starts at --start-step on a fresh optimiser. A stateful
    scheduler would have to be wound forward by hand, and forgetting to is a
    silent wrong learning rate rather than an error."""
    at = trainer.lr_schedule(peak=1e-3, steps=100, warmup=10, min_ratio=0.1)
    assert at(60) == at(60)                      # no hidden state to advance
    assert at(60) != at(20)


def test_cosine_is_discontinuous_at_a_resume_and_wsd_is_not():
    """Why the default schedule changed, in one comparison.

    `steps` is what *one launch* was told to run; the step handed to the
    schedule is absolute. A 200-step job resumed at step 99 therefore asks
    cosine for `progress = 99/200` on its first step back - a learning rate two
    thirds of the way down a curve it has not travelled - and reaches the floor
    at step 200 with a third of the run still to go.

    WSD has no horizon to disagree about.
    """
    fresh = trainer.lr_schedule(peak=1e-3, steps=200, warmup=0, min_ratio=0.1)
    assert fresh(0) == pytest.approx(1e-3)
    # The same job, resumed at 99. The trainer is told `--steps 200` again.
    resumed = trainer.lr_schedule(peak=1e-3, steps=200, warmup=0, min_ratio=0.1)
    assert resumed(99) < 0.6e-3                  # mid-curve, on its first step back
    assert resumed(200) == pytest.approx(1e-4)   # the floor, with 99 steps to go
    assert resumed(299) == pytest.approx(1e-4)   # and flat there for all of them

    wsd = trainer.lr_schedule(
        peak=1e-3, steps=200, warmup=0, min_ratio=0.1, kind="wsd"
    )
    assert wsd(0) == wsd(99) == wsd(200) == wsd(299) == pytest.approx(1e-3)


def test_wsd_warms_up_then_holds_the_peak_for_as_long_as_the_run_lasts():
    at = trainer.lr_schedule(
        peak=1e-3, steps=100, warmup=10, min_ratio=0.1, kind="wsd"
    )
    assert at(0) == pytest.approx(1e-4)
    assert at(9) == pytest.approx(1e-3)          # warmup still ends at the peak
    rising = [at(i) for i in range(10)]
    assert rising == sorted(rising)
    # Every step of the stable phase is the same, which is what makes every
    # checkpoint in it a usable place to start from.
    assert all(at(i) == pytest.approx(1e-3) for i in range(10, 500))


def test_wsd_decays_only_over_the_window_somebody_named():
    at = trainer.lr_schedule(
        peak=1e-3, steps=100, warmup=10, min_ratio=0.1, kind="wsd", decay_steps=20
    )
    assert at(79) == pytest.approx(1e-3)         # stable right up to the window
    assert at(80) == pytest.approx(1e-3)         # the window opens at the peak
    assert at(90) == pytest.approx(5.5e-4)       # linear, halfway down
    assert at(100) == pytest.approx(1e-4)        # the floor, at the named end
    falling = [at(i) for i in range(80, 101)]
    assert falling == sorted(falling, reverse=True)


def test_a_decay_window_longer_than_the_run_still_starts_at_the_peak():
    """`--decay-steps 500` on a 100-step run is somebody's mistake, not a
    division by zero and not a run that trains at the floor throughout."""
    at = trainer.lr_schedule(
        peak=1e-3, steps=100, warmup=10, min_ratio=0.1, kind="wsd", decay_steps=500
    )
    assert at(10) == pytest.approx(1e-3)
    assert at(100) == pytest.approx(1e-4)
    assert all(1e-4 <= at(i) <= 1e-3 for i in range(101))


def test_dropout_applies_to_the_update_and_never_to_the_frozen_base(model):
    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8, dropout=0.5)
    q = model.layers[0].self_attn.q_proj
    assert isinstance(q.dropout, nn.Dropout)

    # B is still zero, so the outputs match whatever dropout does; what must
    # hold is that the base path is untouched by it.
    x = torch.randn(8, 8)
    q.train()
    torch.manual_seed(0)
    assert torch.equal(q(x), q.base(x))


# ───────────────────── the corpus reaching the model ─────────────────────


class FakeTokenizer:
    """Character codes as token ids. Deterministic, and no download."""

    eos_token_id = 255

    def __call__(self, text: str, add_special_tokens: bool = True):
        return type("Out", (), {"input_ids": [ord(c) % 200 for c in text]})()


def test_a_batch_is_ids_and_labels_shifted_by_one(model):
    """The shift that makes this causal. Off by one here is a model trained to
    predict the token it was just given, and the loss curve looks fine."""
    from daemon.data.corpus import Window

    windows = [Window(ids=(1, 2, 3, 4), labels=(1, 2, 3, 4))]
    ids, labels = trainer._to_tensors(windows)

    assert ids.tolist() == [[1, 2, 3]]
    assert labels.tolist() == [[2, 3, 4]]
    assert ids.dtype is torch.long and labels.dtype is torch.long


def test_masked_positions_survive_into_the_label_tensor():
    """`IGNORE_INDEX` is what `cross_entropy` skips. A label tensor built with
    the wrong sentinel trains on the prompt and nothing anywhere fails."""
    from daemon.data.corpus import IGNORE_INDEX, Window

    w = Window(ids=(10, 11, 12, 13), labels=(IGNORE_INDEX, IGNORE_INDEX, 12, 13))
    _, labels = trainer._to_tensors([w])
    assert labels.tolist() == [[IGNORE_INDEX, 12, 13]]

    logits = torch.randn(1, 3, 32)
    loss = trainer.loss_fn(logits, labels)
    assert torch.isfinite(loss), "ignored positions produced a non-finite loss"


def test_a_fully_masked_batch_is_not_silently_a_zero_loss():
    """Every position ignored means nothing to learn from, and torch answers
    that with NaN rather than 0. Worth knowing it is loud."""
    from daemon.data.corpus import IGNORE_INDEX

    labels = torch.full((1, 3), IGNORE_INDEX, dtype=torch.long)
    loss = trainer.loss_fn(torch.randn(1, 3, 32), labels)
    assert torch.isnan(loss)


def test_the_corpus_reaches_batches_of_the_planned_shape(tmp_path, monkeypatch):
    """End to end over the pure path: a JSONL file becomes tensors of the shape
    the planner sized the job against."""
    import json as _json

    corpus = tmp_path / "c.jsonl"
    corpus.write_text(
        "\n".join(_json.dumps({"text": "a sentence about GPUs " * 20}) for _ in range(40)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )
    args = type("Args", (), {
        "dataset": _json.dumps({"source": "file:c.jsonl", "holdout": 0.2}),
        "dataset_dir": str(tmp_path), "group_id": 0, "groups": 1,
        "job_id": "J", "stage_idx": 0,
        "start_step": 0, "microbatches": 1,
    })()

    packed, held = trainer.training_batches(args, tmp_path, count=4, batch=2, seq=16)

    assert len(packed) == 4 and all(len(b) == 2 for b in packed)
    ids, labels = trainer._to_tensors(packed[0])
    assert ids.shape == (2, 16) and labels.shape == (2, 16)
    assert held, "nothing was held out at holdout=0.2"


def test_each_group_gets_a_different_shard(tmp_path, monkeypatch):
    """Nothing all-reduces yet, so two groups on the same windows is waste."""
    import json as _json

    corpus = tmp_path / "c.jsonl"
    corpus.write_text(
        "\n".join(_json.dumps({"text": f"document number {i} " * 30}) for i in range(60)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )

    def batches_for(group_id: int):
        args = type("Args", (), {
            "dataset": _json.dumps({"source": "file:c.jsonl", "holdout": 0.0}),
            "dataset_dir": str(tmp_path), "group_id": group_id, "groups": 2,
            "job_id": "J", "stage_idx": 0,
            "start_step": 0, "microbatches": 1,
        })()
        packed, _ = trainer.training_batches(args, tmp_path, count=3, batch=2, seq=16)
        return {w.ids for b in packed for w in b}

    assert not (batches_for(0) & batches_for(1)), "both groups trained the same windows"


def _corpus_args(tmp_path, **kw):
    import json as _json

    base = {
        "dataset": _json.dumps({"source": "file:c.jsonl", "holdout": 0.0}),
        "dataset_dir": str(tmp_path), "group_id": 0, "groups": 1,
        "job_id": "J", "stage_idx": 0, "start_step": 0, "microbatches": 1,
    }
    base.update(kw)
    return type("Args", (), base)()


def _stream(tmp_path, monkeypatch, *, count, batch=2, docs=80):
    import json as _json

    (tmp_path / "c.jsonl").write_text(
        "\n".join(_json.dumps({"text": f"doc {i} " * 40}) for i in range(docs)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )
    packed, _ = trainer.training_batches(
        _corpus_args(tmp_path), tmp_path, count=count, batch=batch, seq=16
    )
    return packed


def test_a_run_builds_no_batches_before_its_first_step(tmp_path, monkeypatch):
    """The whole point. `need = args.steps * args.microbatches` used to be
    materialised before step 0: at 1000 steps, 4 micro-batches and `batch` 3
    that is 98 MB of int64 built before the first forward pass, growing linearly
    with run length, so the longest runs paid the most for the thing they needed
    least.

    The memory is the smaller half. It also fixed this stage's span at process
    start, so giving a group different windows meant restarting its trainer -
    and an outer-sync boundary, where D17 admits a new group, is the one moment
    a trainer must not restart.
    """
    packed = _stream(tmp_path, monkeypatch, count=100_000)

    assert len(packed) == 100_000, "the plan is still the plan"
    assert packed._produced == 0, "a batch was built before anything asked for one"

    packed[0]
    assert packed._produced == 1, "asking for one batch built more than one"


def test_the_stream_reads_forward_and_says_so_rather_than_rebuilding(
    tmp_path, monkeypatch
):
    """Which windows a batch holds depends on how many held-out ones were
    skipped before it, so answering for an arbitrary index means scanning from
    the start. Rebuilding quietly would hand back a *different* batch under the
    same index, which is the failure worth refusing."""
    packed = _stream(tmp_path, monkeypatch, count=64)

    for i in range(40):
        packed[i]
    # A short tail stays readable, because reading a batch and then looking at
    # it again is the natural thing to write.
    assert packed[39] is not None

    with pytest.raises(SystemExit, match="no longer held"):
        packed[0]


def test_reading_past_the_plan_ends_a_loop_rather_than_running_forever(
    tmp_path, monkeypatch
):
    """`IndexError` and not `SystemExit`, because Python's sequence protocol is
    what ends a `for` over this object. Without it, anything that iterates a
    stream which wraps its span forever iterates forever - which hung the test
    suite for twelve minutes."""
    packed = _stream(tmp_path, monkeypatch, count=3)

    assert len([b for b in packed]) == 3
    with pytest.raises(IndexError):
        packed[3]


def test_the_stream_refuses_to_be_sliced(tmp_path, monkeypatch):
    """A slice of a stream built one batch at a time is a whole-run allocation
    wearing a small syntax."""
    packed = _stream(tmp_path, monkeypatch, count=8)

    with pytest.raises(TypeError, match="cannot be sliced"):
        packed[0:4]


def test_a_resumed_stage_does_not_retrain_what_it_already_saw(tmp_path, monkeypatch):
    """The whole point of baking the offset into the batches. A stage recovered
    at step 4 must continue the stream, not restart it."""
    import json as _json

    (tmp_path / "c.jsonl").write_text(
        "\n".join(_json.dumps({"text": f"doc {i} " * 40}) for i in range(80)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )
    whole, _ = trainer.training_batches(
        _corpus_args(tmp_path), tmp_path, count=8, batch=2, seq=16
    )
    resumed, _ = trainer.training_batches(
        _corpus_args(tmp_path, start_step=4, microbatches=1),
        tmp_path, count=4, batch=2, seq=16,
    )
    # Resuming at step 4 with 1 microbatch of 2 skips 8 windows = 4 batches.
    # Read in order: the stream builds one batch at a time and cannot be sliced,
    # which is what lets a span be replaced at a boundary without a restart.
    assert [[w.ids for w in resumed[i]] for i in range(4)] == [
        [w.ids for w in whole[i]] for i in range(4, 8)
    ]


def test_the_same_span_replays_to_the_same_windows(tmp_path, monkeypatch):
    """Replayability is the precondition for a loss-spike rollback: what a stage
    trained has to be recomputable after the stage is gone."""
    import json as _json

    (tmp_path / "c.jsonl").write_text(
        "\n".join(_json.dumps({"text": f"doc {i} " * 40}) for i in range(60)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )
    once, _ = trainer.training_batches(
        _corpus_args(tmp_path), tmp_path, count=5, batch=2, seq=16
    )
    twice, _ = trainer.training_batches(
        _corpus_args(tmp_path), tmp_path, count=5, batch=2, seq=16
    )
    assert [[w.ids for w in b] for b in once] == [[w.ids for w in b] for b in twice]


def test_every_group_evaluates_on_the_same_held_out_windows(tmp_path, monkeypatch):
    """Two groups reporting eval loss over different data are reporting two
    different numbers, and the comparison between them means nothing."""
    import json as _json

    (tmp_path / "c.jsonl").write_text(
        "\n".join(_json.dumps({"text": f"doc {i} " * 40}) for i in range(80)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )
    spec = _json.dumps({"source": "file:c.jsonl", "holdout": 0.2})
    a = trainer.training_batches(
        _corpus_args(tmp_path, dataset=spec, group_id=0, groups=3),
        tmp_path, count=2, batch=2, seq=16)[1]
    b = trainer.training_batches(
        _corpus_args(tmp_path, dataset=spec, group_id=2, groups=3),
        tmp_path, count=2, batch=2, seq=16)[1]
    assert a and [w.ids for w in a] == [w.ids for w in b]


def test_no_group_trains_on_a_held_out_window(tmp_path, monkeypatch):
    """A held-out set that leaks into training measures memorisation.

    The corpus is deliberately non-repeating. With `"doc 3 " * 40` two *different*
    windows have identical ids, so a content comparison cannot tell them apart and
    the test fails against correct code - which is the mirror of why the holdout
    is keyed on the window id and not on its contents.
    """
    import json as _json

    words = (f"w{i}" for i in range(1_000_000))
    (tmp_path / "c.jsonl").write_text(
        "\n".join(
            _json.dumps({"text": " ".join(next(words) for _ in range(60))})
            for _ in range(80)
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )
    spec = _json.dumps({"source": "file:c.jsonl", "holdout": 0.25})
    packed, held = trainer.training_batches(
        _corpus_args(tmp_path, dataset=spec), tmp_path, count=10, batch=2, seq=16)
    trained = [w.ids for b in packed for w in b]
    assert trained and held
    assert len(set(trained)) == len(trained), "fixture is not distinct enough"
    assert not (set(trained) & {w.ids for w in held})


# ───────────────── evaluation, and agreeing on when ─────────────────


def evargs(**kw):
    base = {"eval_every": 5, "eval_batches": 4, "steps": 20, "loss_chunk": 0,
            "boundary_codec": "none"}
    base.update(kw)
    return type("Args", (), base)()


def test_every_stage_decides_to_evaluate_from_the_same_arguments():
    """There is no message here. A stage that evaluated on different steps from
    its peers would leave them blocked on a frame nobody sends."""
    args = evargs()
    due = [s for s in range(20) if trainer._eval_due(args, s)]
    assert due == [4, 9, 14, 19]


def test_the_last_step_always_evaluates():
    """A run that never reports a held-out number produced an adapter nobody can
    judge."""
    assert trainer._eval_due(evargs(eval_every=7, steps=10), 9) is True


def test_evaluation_is_off_when_it_is_not_asked_for():
    assert not any(trainer._eval_due(evargs(eval_every=0), s) for s in range(20))
    assert not any(trainer._eval_due(evargs(eval_batches=0), s) for s in range(20))


def test_an_upload_is_labelled_by_the_jobs_outer_step_not_the_loops():
    """A resumed stage's loop starts at 0, and its first upload is not outer
    step 0: it was, and the orchestrator discarded it as already closed."""
    fresh = SimpleNamespace(start_step=0, sync_every=20)
    assert [trainer._outer_label(fresh, s) for s in (19, 39)] == [0, 1]
    resumed = SimpleNamespace(start_step=40, sync_every=20)
    assert trainer._outer_label(resumed, 19) == 2
    # Mid-interval, from a stage's own checkpoint: still the step it is in.
    assert trainer._outer_label(SimpleNamespace(start_step=39, sync_every=20), 19) == 2


def test_a_sync_falls_on_the_jobs_boundaries_whatever_step_a_group_resumed_at():
    """The pilot rehearsal: woken from hibernation at step 99 of a sync every 10,
    the group synced ten steps later as outer step 10 while 9 was open, and the
    job failed. The first sync after a resume at 99 is at 99 itself, labelled 9."""
    def a(start):
        return SimpleNamespace(start_step=start, sync_every=10, steps=100000)
    woke = a(99)
    first = next(s for s in range(30) if trainer._sync_due(woke, s))
    assert (first, trainer._outer_label(woke, first)) == (0, 9)
    # On a boundary, as an admitted group resumes, nothing changes.
    admitted = a(40)
    assert [s for s in range(30) if trainer._sync_due(admitted, s)] == [9, 19, 29]
    assert [trainer._outer_label(admitted, s) for s in (9, 19)] == [4, 5]
    # And each sync is the step its label says: every absolute step `x` with
    # `x + 1` a multiple of ten, in both.
    for args in (woke, admitted, a(0), a(7)):
        for s in range(40):
            if trainer._sync_due(args, s):
                assert (args.start_step + s + 1) % 10 == 0
                assert trainer._outer_label(args, s) == (args.start_step + s) // 10


def test_the_schedule_uses_the_relative_step_not_the_absolute_one():
    """A replacement machine starts its loop at 0 whatever --start-step says, so
    a stage keying off the absolute step would disagree with its peers."""
    args = evargs(eval_every=5, steps=20)
    # `_eval_due` is given the loop index, and there is no `start_step` in sight.
    assert trainer._eval_due(args, 4) is True
    assert "start_step" not in trainer._eval_due.__code__.co_names


def test_evaluation_runs_without_gradients_and_restores_training_mode(model):
    """Dropout during evaluation makes the number noisy in a way that has
    nothing to do with the model."""
    from daemon.data.corpus import Window

    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8, dropout=0.5)
    model.train()

    seen = {}

    def fake_run_layers(layers, hidden, kwargs, start, end, **kw):
        seen["training"] = model.training
        seen["grad"] = torch.is_grad_enabled()
        return hidden

    monkey = pytest.MonkeyPatch()
    monkey.setattr(trainer, "run_layers", fake_run_layers)
    monkey.setattr(trainer, "run_epilogue", lambda m, h: torch.randn(h.shape[0], h.shape[1], 16))
    monkey.setattr(trainer, "boundary_kwargs", lambda m, h: ({}, {}))
    try:
        windows = [Window(ids=tuple(range(9)), labels=tuple(range(9)))] * 4
        args = evargs(batch=2, layer_start=0, layer_end=1)
        loss = trainer.evaluate(
            args, model, model.layers, torch.device("cpu"), (None, None), windows,
            first=True, last=True,
        )
    finally:
        monkey.undo()

    assert loss is not None and loss > 0
    assert seen["training"] is False, "dropout was live during evaluation"
    assert seen["grad"] is False, "evaluation built a graph it will never use"
    assert model.training is True, "training mode was not restored"


def test_evaluation_leaves_the_adapters_dropout_as_it_found_it(model):
    """`load_stage` leaves the model in eval, and the adapters added after it
    are in train. Restoring by the model's flag turned their dropout off for the
    rest of the run at the first evaluation (review, 2026-11-08)."""
    from daemon.data.corpus import Window

    model.eval()
    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8, dropout=0.5)
    drops = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    assert drops and all(d.training for d in drops)

    monkey = pytest.MonkeyPatch()
    monkey.setattr(trainer, "run_layers", lambda layers, hidden, kwargs, start, end, **kw: hidden)
    monkey.setattr(trainer, "run_epilogue", lambda m, h: torch.randn(h.shape[0], h.shape[1], 16))
    monkey.setattr(trainer, "boundary_kwargs", lambda m, h: ({}, {}))
    try:
        windows = [Window(ids=tuple(range(9)), labels=tuple(range(9)))] * 4
        trainer.evaluate(evargs(batch=2, layer_start=0, layer_end=1), model, model.layers,
                         torch.device("cpu"), (None, None), windows, first=True, last=True)
    finally:
        monkey.undo()
    assert all(d.training for d in drops), "the adapters' dropout was left off"
    assert model.training is False


def test_only_the_last_stage_reports_a_number(model):
    """It is the only one that sees logits."""
    from daemon.data.corpus import Window

    monkey = pytest.MonkeyPatch()
    monkey.setattr(trainer, "run_layers", lambda *a, **k: a[1])
    monkey.setattr(trainer, "boundary_kwargs", lambda m, h: ({}, {}))

    class Sink:
        def __init__(self):
            self.sent = 0

        def send_tensors(self, tensors):
            self.sent += 1

    down = Sink()
    try:
        windows = [Window(ids=tuple(range(9)), labels=tuple(range(9)))] * 4
        args = evargs(batch=2, layer_start=0, layer_end=1)
        loss = trainer.evaluate(
            args, model, model.layers, torch.device("cpu"), (None, down), windows,
            first=True, last=False,
        )
    finally:
        monkey.undo()

    assert loss is None
    assert down.sent == args.eval_batches, "a middle stage sent the wrong count"


def test_an_int8_stage_sends_its_activation_encoded_and_its_labels_as_they_are(model):
    """D32. The sender is the only side with a setting, so what it puts in the
    frame is the whole contract: int8 values, a scale per token, exact labels."""
    from daemon.data.corpus import Window
    from daemon.net import codec

    monkey = pytest.MonkeyPatch()
    monkey.setattr(trainer, "run_layers", lambda *a, **k: a[1])
    monkey.setattr(trainer, "boundary_kwargs", lambda m, h: ({}, {}))
    frames = []

    class Sink:
        def send_tensors(self, tensors):
            frames.append(tensors)

    try:
        windows = [Window(ids=tuple(range(9)), labels=tuple(range(9)))] * 4
        args = evargs(batch=2, layer_start=0, layer_end=1, eval_batches=1,
                      boundary_codec="int8")
        trainer.evaluate(args, model, model.layers, torch.device("cpu"), (None, Sink()),
                         windows, first=True, last=False)
    finally:
        monkey.undo()

    [frame] = frames
    assert frame["h"].dtype == torch.int8 and "h" + codec.SCALE in frame
    assert frame["labels"].dtype == torch.long
    assert codec.decode(frame)["h"].dtype == frame["h" + codec.SCALE].dtype


def test_a_short_held_out_set_is_cycled_rather_than_shortening_the_pass(model):
    """Truncating would leave the next stage blocked on a frame nobody sends."""
    from daemon.data.corpus import Window

    monkey = pytest.MonkeyPatch()
    monkey.setattr(trainer, "run_layers", lambda *a, **k: a[1])
    monkey.setattr(trainer, "boundary_kwargs", lambda m, h: ({}, {}))

    class Sink:
        def __init__(self):
            self.sent = 0

        def send_tensors(self, tensors):
            self.sent += 1

    down = Sink()
    try:
        one = [Window(ids=tuple(range(9)), labels=tuple(range(9)))]
        args = evargs(batch=2, layer_start=0, layer_end=1, eval_batches=6)
        trainer.evaluate(
            args, model, model.layers, torch.device("cpu"), (None, down), one,
            first=True, last=False,
        )
    finally:
        monkey.undo()

    assert down.sent == 6, "one held-out window shortened the pass"


# ───────────────── resuming with the moments intact (#23) ─────────────────


def test_adam_moments_round_trip_through_a_checkpoint(model, tmp_path):
    """Every recovery restarted Adam at zero, which measured as loss 1.941
    against 1.899 three steps after a resume. Over a real run that is a spike at
    every restart, and recovery is meant to be routine."""
    trainable = trainer.apply_lora(model.layers, range(0, 2), rank=4, alpha=8)
    opt = torch.optim.AdamW(trainable, lr=1e-3)

    # Two real steps, so the moments are not zero and the step counts are not 1.
    for _ in range(2):
        opt.zero_grad()
        x = torch.randn(2, 8)
        sum(m(x).sum() for m in model.modules() if isinstance(m, trainer.LoRALinear)).backward()
        opt.step()

    out = tmp_path / "adapter.optim.safetensors"
    count, size = trainer.save_optimizer(model, opt, out)
    # Two moments and a step count for each parameter. The step is counted
    # because it is state: Adam's bias correction depends on it, and restoring
    # the moments without it corrects by the wrong amount.
    assert count == 3 * len(trainable), "not every piece of state was saved"
    assert size > 0

    fresh = Tiny()
    fresh_trainable = trainer.apply_lora(fresh.layers, range(0, 2), rank=4, alpha=8)
    fresh_opt = torch.optim.AdamW(fresh_trainable, lr=1e-3)
    loaded = trainer.load_optimizer(fresh, fresh_opt, out)

    assert loaded == len(trainable)
    q = fresh.layers[0].self_attn.q_proj
    original = model.layers[0].self_attn.q_proj
    assert torch.equal(
        fresh_opt.state[q.lora_a]["exp_avg"], opt.state[original.lora_a]["exp_avg"]
    )
    # Adam's bias correction depends on the step count. Restoring the moments
    # without it corrects by the wrong amount and undoes most of the point.
    assert float(fresh_opt.state[q.lora_a]["step"]) == 2.0


def test_moments_are_keyed_by_path_so_a_replacement_machine_can_read_them(
    model, tmp_path
):
    """After a re-plan the machine holding layer 2 is a different one, and an
    index into *this* run's parameter list means nothing to it."""
    trainable = trainer.apply_lora(model.layers, range(0, 4), rank=4, alpha=8)
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    opt.zero_grad()
    x = torch.randn(2, 8)
    sum(m(x).sum() for m in model.modules() if isinstance(m, trainer.LoRALinear)).backward()
    opt.step()
    out = tmp_path / "a.optim.safetensors"
    trainer.save_optimizer(model, opt, out)

    # A stage that now holds only layers 2-3, as a recovery would give it.
    replacement = Tiny()
    tail = trainer.apply_lora(replacement.layers, range(2, 4), rank=4, alpha=8)
    tail_opt = torch.optim.AdamW(tail, lr=1e-3)

    assert trainer.load_optimizer(replacement, tail_opt, out) == len(tail)
    assert torch.equal(
        tail_opt.state[replacement.layers[3].self_attn.v_proj.lora_a]["exp_avg"],
        opt.state[model.layers[3].self_attn.v_proj.lora_a]["exp_avg"],
    )


def test_a_layer_the_checkpoint_never_trained_starts_at_zero_rather_than_failing(
    model, tmp_path
):
    """A replacement may hold layers nothing has trained yet."""
    trainable = trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    opt.zero_grad()
    x = torch.randn(2, 8)
    model.layers[0].self_attn.q_proj(x).sum().backward()
    opt.step()
    out = tmp_path / "a.optim.safetensors"
    trainer.save_optimizer(model, opt, out)

    wider = Tiny()
    wide_params = trainer.apply_lora(wider.layers, range(0, 3), rank=4, alpha=8)
    wide_opt = torch.optim.AdamW(wide_params, lr=1e-3)
    loaded = trainer.load_optimizer(wider, wide_opt, out)

    assert 0 < loaded < len(wide_params)      # only what the file had, and no error


def test_a_pre_training_stage_saves_its_optimiser_state(tmp_path):
    """The defect, reproduced.

    `save_optimizer` walked `named_modules()` and skipped anything that was not
    a `LoRALinear`. A pre-training stage has none - `unfreeze_stage` unfreezes
    raw block, embedding and head parameters - so it matched nothing, wrote
    nothing, and reported `optimizer_tensors=0` with no error. That is D21's
    first workload and it is what ran on this pool: the 1000-step run recorded
    as a successful recovery from a hardware death resumed with a fresh
    optimiser, and nothing said so.
    """
    model = Tiny()
    trainable = trainer.unfreeze_stage(model, model.layers, 0, 2)
    assert trainable, "the fixture must actually unfreeze something"
    assert not any(isinstance(m, trainer.LoRALinear) for m in model.modules())

    opt = torch.optim.AdamW(trainable, lr=1e-3)
    opt.zero_grad()
    x = torch.randn(2, 8)
    # Through the leaves, because `Block` has no forward of its own: what
    # matters here is that the raw weights get gradients, not how.
    sum(
        layer.self_attn.q_proj(x).sum() + layer.mlp.down_proj(x).sum()
        for layer in model.layers[0:2]
    ).backward()
    opt.step()

    out = tmp_path / "w.optim.safetensors"
    count, size = trainer.save_optimizer(model, opt, out)
    assert count > 0, "a pre-training stage wrote no optimiser state at all"
    assert size > 0

    fresh = Tiny()
    fresh_trainable = trainer.unfreeze_stage(fresh, fresh.layers, 0, 2)
    fresh_opt = torch.optim.AdamW(fresh_trainable, lr=1e-3)
    # Only the parameters that took a gradient have state. The rest were
    # unfrozen and unused by this one backward pass, and starting those at zero
    # is correct rather than missing.
    stepped = [param for param in trainable if param in opt.state]
    assert 0 < len(stepped) < len(trainable)
    assert trainer.load_optimizer(fresh, fresh_opt, out) == len(stepped)

    name = next(
        n for n, p in model.named_parameters() if p.requires_grad and p in opt.state
    )
    mine = dict(model.named_parameters())[name]
    theirs = dict(fresh.named_parameters())[name]
    assert torch.equal(
        fresh_opt.state[theirs]["exp_avg"], opt.state[mine]["exp_avg"]
    )
    assert float(fresh_opt.state[theirs]["step"]) == 1.0


def test_state_this_saver_has_never_heard_of_is_carried_anyway(tmp_path):
    """bitsandbytes keeps quantised `state1`/`state2` with a per-block `absmax`
    and a `qmap` codebook, and the previous version looked for exactly `exp_avg`
    and `exp_avg_sq`. So `--optimizer adamw8bit` - D21's default for anything
    large, and refused rather than downgraded - wrote nothing, in either mode.

    bitsandbytes is not installed here, so the shape of its state is what is
    exercised rather than the library: unfamiliar names, an unfamiliar dtype,
    and a scalar beside them.
    """
    model = Tiny()
    trainable = trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    opt.zero_grad()
    model.layers[0].self_attn.q_proj(torch.randn(2, 8)).sum().backward()
    opt.step()
    # Replace the state with something that looks like an 8-bit optimiser's.
    for param in trainable:
        opt.state[param] = {
            "state1": torch.randint(0, 255, (4, 8), dtype=torch.uint8),
            "absmax1": torch.rand(2),
            "qmap1": torch.rand(256),
            "step": 7,
        }

    out = tmp_path / "q.optim.safetensors"
    assert trainer.save_optimizer(model, opt, out)[0] > 0

    fresh = Tiny()
    fresh_trainable = trainer.apply_lora(fresh.layers, range(0, 1), rank=4, alpha=8)
    fresh_opt = torch.optim.AdamW(fresh_trainable, lr=1e-3)
    trainer.load_optimizer(fresh, fresh_opt, out)

    got = fresh_opt.state[fresh_trainable[0]]
    assert got["state1"].dtype == torch.uint8, (
        "a quantised buffer was widened, which requantises on load and drifts"
    )
    assert torch.equal(got["state1"], opt.state[trainable[0]]["state1"])
    assert got["step"] == 7 and not isinstance(got["step"], torch.Tensor)
    # An int, not a float. bitsandbytes' kernel declares `int step` and refuses
    # a float outright, on the first optimiser step after a resume. torch's
    # AdamW accepts either, which is why a live run found this and no test did.
    assert isinstance(got["step"], int), "the step count came back as a float"


def test_state_is_read_from_the_optimiser_and_not_from_its_state_dict(tmp_path):
    """The bitsandbytes shape, which cost a live run its optimiser twice.

    Measured on node-a with bitsandbytes 0.50.1: `opt.state[p]` holds `state1`
    and `state2` as uint8 tensors with their codebooks and block maxima, while
    `state_dict()["state"][i]` holds only `{"step": ...,
    "__bnb_optimizer_quant_state__": {...}}` - every buffer packed into one
    opaque dict. A saver reading the state dict captured the step and nothing
    else, wrote 17 KB for a 135M stage, and reported success.

    The first attempt at this test mutated `opt.state` on a real `AdamW`, whose
    `state_dict()` is built from `opt.state`, so the two agreed and it passed
    while the real thing failed. This one makes them disagree on purpose.
    """
    model = Tiny()
    trainable = trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)

    class Hidden:
        """Shaped like bitsandbytes: the buffers are not in the state dict."""

        def __init__(self, params):
            self.param_groups = [{"params": list(params)}]
            self.state = {
                p: {
                    "step": 5,
                    "state1": torch.randint(0, 255, p.shape, dtype=torch.uint8),
                    "qmap1": torch.rand(256),
                }
                for p in params
            }

        def state_dict(self):
            return {"state": {
                i: {"step": 5, "__bnb_optimizer_quant_state__": {}}
                for i, _ in enumerate(self.param_groups[0]["params"])
            }}

    opt = Hidden(trainable)
    out = tmp_path / "b.optim.safetensors"
    count, size = trainer.save_optimizer(model, opt, out)
    assert count > 2 * len(trainable), "only the step was captured, as before"

    fresh = Tiny()
    fresh_trainable = trainer.apply_lora(fresh.layers, range(0, 1), rank=4, alpha=8)
    fresh_opt = Hidden(fresh_trainable)
    for entry in fresh_opt.state.values():
        entry.clear()
    trainer.load_optimizer(fresh, fresh_opt, out)
    got = fresh_opt.state[fresh_trainable[0]]
    assert got["state1"].dtype == torch.uint8
    assert torch.equal(got["state1"], opt.state[trainable[0]]["state1"])


def test_a_step_count_with_no_moments_is_not_a_resume(tmp_path):
    """What the bitsandbytes defect actually looked like on disk: 272
    parameters, 272 scalars, zero tensors, and a success."""
    model = Tiny()
    trainable = trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)

    class StepOnly:
        def __init__(self, params):
            self.param_groups = [{"params": list(params)}]
            self.state = {p: {"step": 9} for p in params}

        def state_dict(self):
            return {"state": {}}

    with pytest.raises(trainer.OptimizerStateError, match="scalar"):
        trainer.save_optimizer(
            model, StepOnly(trainable), tmp_path / "s.optim.safetensors"
        )


def test_state_that_cannot_be_written_is_an_error_rather_than_a_silent_zero(tmp_path):
    """The shape of the defect this replaces. Writing nothing and returning a
    number nobody reads is how a run loses its optimiser without a line in a
    log."""
    model = Tiny()
    trainable = trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    opt.zero_grad()
    model.layers[0].self_attn.q_proj(torch.randn(2, 8)).sum().backward()
    opt.step()
    for param in trainable:
        opt.state[param] = {"something": object()}

    with pytest.raises(trainer.OptimizerStateError, match="none of it could be written"):
        trainer.save_optimizer(model, opt, tmp_path / "x.optim.safetensors")


def test_an_optimiser_that_has_never_stepped_writes_nothing():
    """Not an error: there is simply no state yet, and a file of nothing would
    make a resume think it had moments."""
    model = Tiny()
    trainable = trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "a.optim.safetensors"
        assert trainer.save_optimizer(model, opt, out) == (0, 0)
        assert not out.exists()


def test_the_optimiser_file_sits_beside_the_adapter_and_is_never_it():
    """The adapter is the artefact and its keys are what make it loadable by
    anyone else. Optimiser tensors in it would be carried into a download."""
    args = type("Args", (), {"adapter_out": "/tmp/j-stage0.safetensors"})()
    got = trainer._optimizer_path(args)
    assert got.name == "j-stage0.optim.safetensors"
    assert got.parent == Path("/tmp")


def test_a_file_appears_whole_or_not_at_all(tmp_path):
    """The supervisor sends these from disk, so the name must never point at a
    file that is still being written, and a failed write must leave the last
    good one where it was."""
    out = tmp_path / "j-stage0.safetensors"
    out.write_bytes(b"last good")

    with trainer.whole(out) as tmp:
        tmp.write_bytes(b"new")
        assert out.read_bytes() == b"last good"
    assert out.read_bytes() == b"new"

    with pytest.raises(RuntimeError), trainer.whole(out) as tmp:
        tmp.write_bytes(b"half")
        raise RuntimeError("disk full")
    assert out.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["j-stage0.safetensors"]


def test_what_a_killed_trainer_left_is_swept_and_nothing_else(tmp_path):
    """The directory is shared between jobs and stages, so a sweep that matched
    loosely would delete a file another trainer is writing right now."""
    out = tmp_path / "j-stage1.safetensors"
    mine = ["j-stage1.safetensors.tmp.7", "j-stage1.optim.safetensors.tmp.7",
            "j-stage1.rng.json.tmp.7", "j-stage1.sync-3.safetensors.tmp.7"]
    kept = ["j-stage1.safetensors", "j-stage10.safetensors.tmp.9",
            "k-stage1.safetensors.tmp.9"]
    for name in mine + kept:
        (tmp_path / name).write_bytes(b"x")

    assert trainer.sweep_unfinished(out) == len(mine)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(kept)


def test_a_resumed_run_continues_the_corpus_where_it_stopped(tmp_path, monkeypatch):
    """The loop indexes by its own step, which is 0 on a replacement machine
    however far the job had got, so the position has to be baked into the
    batches. Without this a job recovered at step 400 retrains the first 400
    steps' data - not a resume, an epoch the run did not ask for."""
    import json as _json

    (tmp_path / "c.jsonl").write_text(
        "\n".join(_json.dumps({"text": f"document {i} " * 40}) for i in range(80)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )

    def run(start_step: int, count: int):
        args = type("Args", (), {
            "dataset": _json.dumps({"source": "file:c.jsonl", "holdout": 0.0}),
            "dataset_dir": str(tmp_path), "group_id": 0, "groups": 1,
            "job_id": "J", "stage_idx": 0,
            "start_step": start_step, "microbatches": 1,
        })()
        packed, _ = trainer.training_batches(args, tmp_path, count=count, batch=2, seq=16)
        return [w.ids for b in packed for w in b]

    # What an uninterrupted six-step run would have seen.
    whole = run(0, 6)
    # And what a run resumed at step 3 sees: the second half, not the first again.
    resumed = run(3, 3)

    assert resumed != whole[:6], "the resumed run replayed the corpus from zero"
    assert resumed == whole[6:], "the resumed run did not continue where it stopped"


# ───────────────── selective recompute and chunked loss (#25) ─────────────────


def test_the_chunked_loss_equals_the_whole_one(model):
    """The claim that matters: cheaper memory, identical arithmetic.

    A mean over chunks weighted by how many positions each actually scored,
    which is not the same as a mean of means when the last chunk is short or a
    chunk is entirely masked.
    """
    from daemon.data.corpus import IGNORE_INDEX

    torch.manual_seed(0)
    hidden = torch.randn(2, 30, 8, requires_grad=True)
    labels = torch.randint(0, 16, (2, 30))
    labels[0, :7] = IGNORE_INDEX            # a masked prompt, unevenly placed

    whole = trainer.chunked_loss(model, hidden, labels, 0)
    for chunk in (7, 8, 16, 64):
        got = trainer.chunked_loss(model, hidden, labels, chunk)
        torch.testing.assert_close(
            got, whole, rtol=1e-5, atol=1e-6,
            msg=lambda m, c=chunk: f"chunk={c} disagrees with the unchunked loss.\n{m}",
        )


def test_the_chunked_loss_produces_the_same_gradients(model):
    """A loss that matches and gradients that do not is worse than neither."""
    labels = torch.randint(0, 16, (2, 24))

    grads = []
    for chunk in (0, 8):
        torch.manual_seed(1)
        hidden = torch.randn(2, 24, 8, requires_grad=True)
        trainer.chunked_loss(model, hidden, labels, chunk).backward()
        grads.append(hidden.grad.clone())
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-6)


def test_the_last_stage_of_a_split_tied_model_trains_a_head_of_its_own(tmp_path):
    """A tied head is listed once, under the embedding's name, so the stage that
    holds the head but not the embedding trained nothing at that end (T3)."""
    from safetensors.torch import save_file
    from transformers import LlamaConfig, LlamaForCausalLM

    m = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=True))
    assert "lm_head.weight" not in dict(m.named_parameters())
    before = m.get_input_embeddings().weight.detach().clone()

    assert trainer.untie_head(m)
    params = dict(m.named_parameters())
    assert torch.equal(params["lm_head.weight"], before)      # starts where it was
    assert params["model.embed_tokens.weight"].numel() == 0   # let go of on this stage
    assert m.config.tie_word_embeddings is False
    assert not trainer.untie_head(m)

    saved = tmp_path / "resume.safetensors"
    save_file({"model.embed_tokens.weight": torch.zeros(64, 16),
               "lm_head.weight": torch.full((64, 16), 3.0)}, str(saved))
    assert trainer.load_weights(m, saved) >= 1
    assert bool((m.lm_head.weight == 3.0).all())


def _tied_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    return LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=True))


def test_a_new_last_stage_takes_its_head_from_a_tied_checkpoint(tmp_path):
    """One stage to two: the one stage's shard names only the embedding, and
    the new last stage kept its own initial head while the rest resumed
    (review, 2026-11-08)."""
    from safetensors.torch import save_file

    m = _tied_llama()
    assert trainer.untie_head(m)
    saved = tmp_path / "resume.safetensors"
    save_file({"model.embed_tokens.weight": torch.full((64, 16), 3.0)}, str(saved))
    trainer.load_weights(m, saved)
    assert bool((m.lm_head.weight == 3.0).all())


def test_one_stage_resuming_a_split_run_keeps_the_head_it_trained(tmp_path):
    """Two stages to one: tied, the stage named only the embedding, and the
    head the last stage trained was replaced by stage 0's embedding (review,
    2026-11-08)."""
    from safetensors.torch import save_file

    m = _tied_llama()
    saved = tmp_path / "resume.safetensors"
    save_file({"model.embed_tokens.weight": torch.full((64, 16), 1.0),
               "lm_head.weight": torch.full((64, 16), 2.0)}, str(saved))
    assert trainer.trained_apart(m, saved)
    assert trainer.untie_head(m, keep_input=True)
    trainer.load_weights(m, saved)
    assert bool((m.lm_head.weight == 2.0).all())
    assert bool((m.get_input_embeddings().weight == 1.0).all())
    params = dict(m.named_parameters())
    assert "lm_head.weight" in params and params["model.embed_tokens.weight"].numel() == 64 * 16


def test_a_tied_checkpoint_does_not_untie_a_tied_stage(tmp_path):
    from safetensors.torch import save_file

    m = _tied_llama()
    w = torch.full((64, 16), 1.0)
    saved = tmp_path / "resume.safetensors"
    save_file({"model.embed_tokens.weight": w}, str(saved))
    assert not trainer.trained_apart(m, saved)
    save_file({"model.embed_tokens.weight": w, "lm_head.weight": w.clone()}, str(saved))
    assert not trainer.trained_apart(m, saved)


def test_every_stage_refuses_a_non_finite_update():
    """Only the last stage used to skip a step with a NaN loss; the stages
    before it received the NaN gradient and applied it (T1)."""
    assert trainer.update_is_finite(0.7, 2.3)
    assert trainer.update_is_finite(0.7, None)           # not the last stage
    assert not trainer.update_is_finite(math.nan, None)  # an earlier stage, NaN arrived
    assert not trainer.update_is_finite(math.inf, None)
    assert not trainer.update_is_finite(0.7, math.nan)   # the last stage's own loss


def test_a_fully_masked_batch_is_nan_either_way(model):
    """The unchunked path returns NaN for nothing-to-learn-from, and summing to
    zero and dividing would make the chunked path silently report 0.0."""
    from daemon.data.corpus import IGNORE_INDEX

    hidden = torch.randn(1, 12, 8)
    labels = torch.full((1, 12), IGNORE_INDEX)

    assert torch.isnan(trainer.chunked_loss(model, hidden, labels, 0))
    assert torch.isnan(trainer.chunked_loss(model, hidden, labels, 4))


def test_recomputing_the_mlp_leaves_attention_alone(model):
    """Selective recomputation: the feed-forward half only."""
    from daemon.models.boundary import RECOMPUTED, recompute_mlp

    wrapped = recompute_mlp(model.layers, 0, 4)
    assert wrapped == 4
    for block in model.layers:
        assert getattr(block.mlp, RECOMPUTED, False)
        assert not getattr(block.self_attn, RECOMPUTED, False), "attention was recomputed too"


def test_wrapping_twice_does_not_nest(model):
    """A re-plan onto the same process would otherwise recompute a recompute."""
    from daemon.models.boundary import recompute_mlp

    recompute_mlp(model.layers, 0, 4)
    assert recompute_mlp(model.layers, 0, 4) == 0
    assert type(model.layers[0].mlp).__name__ == "Mlp"


def test_a_block_with_no_separable_mlp_is_skipped_not_refused(model):
    """Falling back to whole-block is a worse plan, not a broken one."""
    from daemon.models.boundary import find_mlp, recompute_mlp

    del model.layers[0].mlp
    assert find_mlp(model.layers[0]) is None
    assert recompute_mlp(model.layers, 0, 4) == 3


def test_the_recomputed_mlp_still_produces_gradients(model):
    """`use_reentrant=False`, for the reason `run_layers` gives: the reentrant
    checkpoint returns requires_grad=False when no input requires grad, which is
    every MLP fed by a frozen attention block."""
    from daemon.models.boundary import recompute_mlp

    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    recompute_mlp(model.layers, 0, 1)

    x = torch.randn(2, 8)
    out = model.layers[0].mlp.down_proj(model.layers[0].mlp.up_proj(x))
    out.sum().backward()
    assert model.layers[0].mlp.up_proj.lora_a.grad is not None


def test_recomputing_the_mlp_keeps_every_name_a_model_without_it_has(model):
    """A wrapper put `.inner.` in every MLP name: the adapter, the pre-train
    artefact and the verifier's copy named the MLPs by a path no model without
    recomputation has, so half an adapter was dropped where it was loaded and
    serving refused it (review, 2026-11-08)."""
    from daemon.models.boundary import recompute_mlp

    before = [n for n, _ in model.named_parameters()]
    recompute_mlp(model.layers, 0, 4)
    assert [n for n, _ in model.named_parameters()] == before


def test_a_recomputed_forward_gives_the_same_output_and_gradients():
    """Checkpointed in place: the same numbers forward and back."""
    from daemon.models.boundary import recompute_mlp

    class Gated(nn.Module):
        def __init__(self):
            super().__init__()
            self.up_proj = nn.Linear(8, 8, bias=False)
            self.down_proj = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.down_proj(torch.relu(self.up_proj(x)))

    torch.manual_seed(0)
    plain = nn.ModuleList([nn.Module()])
    plain[0].mlp = Gated()
    again = nn.ModuleList([nn.Module()])
    again[0].mlp = Gated()
    again[0].mlp.load_state_dict(plain[0].mlp.state_dict())
    assert recompute_mlp(again, 0, 1) == 1
    x = torch.randn(3, 8, requires_grad=True)
    a, b = plain[0].mlp(x), again[0].mlp(x)
    assert torch.equal(a, b)
    a.sum().backward()
    ga = plain[0].mlp.up_proj.weight.grad.clone()
    b.sum().backward()
    assert torch.allclose(again[0].mlp.up_proj.weight.grad, ga)


# ─────────────── commitments: two implementations of one thing ───────────────


class _CommitArgs:
    """The handful of fields `commit_activation` reads."""

    def __init__(self, every=1, k=32, job_id="j1", start=0, end=4):
        self.commit_every = every
        self.commit_k = k
        self.job_id = job_id
        self.layer_start = start
        self.layer_end = end


def test_the_torch_commitment_matches_the_pure_python_one():
    """The risk the torch path buys, tested rather than assumed (#33).

    `daemon/accounting/commit.py` is pure Python so the orchestrator - which has
    no tensor library - can verify with it. The trainer cannot use it: a
    pure-Python top-k over the ~650k elements of a real activation, once per
    micro-batch per step, would cost more than the step it summarises. So there
    are two implementations of one selection, and they have to agree or a
    verifier rejects honest work.
    """
    from daemon.accounting.commit import commit

    torch.manual_seed(0)
    tensor = torch.randn(4, 8, 16)
    flat = [float(v) for v in tensor.reshape(-1).tolist()]

    theirs = trainer.commit_activation(_CommitArgs(), tensor, step=7, microbatch=2)
    ours = commit(
        flat, job_id="j1", node_id="", step=7, microbatch=2,
        layer_start=0, layer_end=4, dtype="float32",
    )

    assert theirs is not None
    assert tuple(theirs["indices"]) == ours.indices
    assert theirs["count"] == ours.count
    assert theirs["values"] == pytest.approx(list(ours.values))
    assert theirs["norm"] == pytest.approx(ours.norm, rel=1e-6)


def test_a_torch_commitment_verifies_against_the_pure_checker():
    """The whole round trip: the trainer commits with torch, the orchestrator
    checks with plain floats."""
    from daemon.accounting.commit import Commitment, check

    torch.manual_seed(1)
    tensor = torch.randn(2, 6, 32)
    claim = Commitment.from_json(
        trainer.commit_activation(_CommitArgs(), tensor, step=1, microbatch=0),
        node_id="lab0",
    )
    verdict = check(claim, [float(v) for v in tensor.reshape(-1).tolist()])
    assert verdict.ok, verdict.reason


def test_a_commitment_is_made_at_float32_even_when_training_in_bfloat16():
    """`tolerance.py` says a bfloat16 comparison needs a 15% relative bound and
    that 15% "admits a great deal of dishonest work too". Upcasting a
    32-element summary costs nothing and is the difference between a check that
    means something and one that does not."""
    torch.manual_seed(2)
    tensor = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    got = trainer.commit_activation(_CommitArgs(), tensor, step=0, microbatch=0)
    assert got is not None
    assert got["dtype"] == "float32"


def test_commitments_are_off_unless_asked_for():
    torch.manual_seed(3)
    tensor = torch.randn(2, 4, 8)
    assert trainer.commit_activation(_CommitArgs(every=0), tensor, 0, 0) is None
    # And sampled by step when they are on.
    args = _CommitArgs(every=4)
    assert trainer.commit_activation(args, tensor, step=4, microbatch=0) is not None
    assert trainer.commit_activation(args, tensor, step=5, microbatch=0) is None


def test_a_commitment_carries_no_node_id():
    """The trainer does not know it and must not claim it - the orchestrator
    fills it in from the token the upload was authenticated with, so a stage
    cannot commit as another stage."""
    torch.manual_seed(4)
    got = trainer.commit_activation(_CommitArgs(), torch.randn(2, 4, 8), 0, 0)
    assert got is not None and "node_id" not in got


# ───────────── full-weight pre-training (D21, step 2) ─────────────


def _pretrain_args(tmp_path, **kw):
    base = {
        "mode": "pretrain", "optimizer": "adamw", "dtype": "bfloat16",
        "layer_start": 1, "layer_end": 3, "stage_idx": 0, "job_id": "J",
        "model_dir": str(tmp_path), "lr": 1e-3, "weight_decay": 0.0,
        "holds_embedding": False, "holds_head": False,
    }
    base.update(kw)
    return type("Args", (), base)()


def test_pretrain_unfreezes_only_this_stage(model):
    """Every stage holds the whole model object with the blocks it does not own
    replaced by Identity, but the embedding and head are real everywhere.
    Unfreezing them everywhere would put one tensor in several shards, and the
    merge has no way to know which copy was trained."""
    for i in (0, 3):
        model.layers[i] = nn.Identity()
    trainable = trainer.unfreeze_stage(model, model.layers, 1, 3)

    owned = {id(p) for i in (1, 2) for p in model.layers[i].parameters()}
    assert owned and {id(p) for p in trainable} == owned
    assert all(p.requires_grad for p in trainable)
    assert not model.embed_tokens.weight.requires_grad
    assert not model.lm_head.weight.requires_grad


def test_the_owning_stage_trains_the_embedding_and_the_head(model):
    """The other half of what `save_weights` writes.

    These were left frozen while `save_weights` wrote them, which no unit test
    could see because nothing in production ever set `holds_embedding` at all -
    the supervisor did not pass it. A from-scratch run would then train its
    blocks to read a random embedding table nobody was updating: the loss falls
    for a while, because the blocks absorb some of it, and the token
    representations are never learned.
    """
    first = trainer.unfreeze_stage(model, model.layers, 0, 2, embedding=True)
    assert model.embed_tokens.weight.requires_grad
    assert not model.lm_head.weight.requires_grad
    # `in` on a list of tensors compares elementwise and raises on a shape
    # mismatch; identity is what is being asserted anyway.
    assert any(p is model.embed_tokens.weight for p in first)

    last = Tiny()
    trainer.unfreeze_stage(last, last.layers, 2, 4, head=True)
    assert last.lm_head.weight.requires_grad
    assert not last.embed_tokens.weight.requires_grad


def test_a_middle_stage_owns_neither_end(model):
    """Every stage has the embedding and the head resident whatever it holds, so
    ownership is what the plan says and never what the module tree shows."""
    for i in (0, 3):
        model.layers[i] = nn.Identity()
    trainer.unfreeze_stage(model, model.layers, 1, 3)
    assert not model.embed_tokens.weight.requires_grad
    assert not model.lm_head.weight.requires_grad


def test_a_tied_head_is_handed_to_the_optimiser_once(model):
    """A tied model is one tensor reachable by two paths. Appending it under
    both gives the optimiser the same parameter twice, which applies its update
    twice - and tied embeddings are the default for the small models D21's
    from-scratch workload is sized for."""
    model.lm_head.weight = model.embed_tokens.weight

    trainable = trainer.unfreeze_stage(
        model, model.layers, 0, 4, embedding=True, head=True)

    ids = [id(p) for p in trainable]
    assert len(ids) == len(set(ids)), "a parameter was handed over twice"
    assert id(model.embed_tokens.weight) in ids


def test_pretrain_trains_the_base_weights_and_lora_does_not(model):
    """The point of the mode, stated as identity rather than as a count.

    A count would be the wrong assertion here: this fixture is 8-dimensional, so
    a rank-8 adapter is *larger* than the weights it adapts. LoRA is only
    parameter-efficient when rank is much smaller than the hidden size, which is
    true of every real model and not of a test double.
    """
    import copy

    full_model = copy.deepcopy(model)
    trained = {id(p) for p in trainer.unfreeze_stage(
        full_model, full_model.layers, 0, 4)}
    base_weights = {id(p) for p in full_model.layers.parameters()}
    assert trained == base_weights, "pretrain did not train the base weights"

    lora_model = copy.deepcopy(model)
    adapters = trainer.apply_lora(
        lora_model.layers, range(0, 4), 8, 16, torch.float32, mode="all-linear")
    lora_base = {id(m.base.weight)
                 for m in lora_model.modules() if isinstance(m, trainer.LoRALinear)}
    assert lora_base and not ({id(p) for p in adapters} & lora_base), \
        "lora trained a base weight"
    assert all(not p.requires_grad for p in
               (m.base.weight for m in lora_model.modules()
                if isinstance(m, trainer.LoRALinear)))


def test_a_quantised_base_is_refused_for_pretraining(tmp_path, monkeypatch):
    """A quantised weight has no gradient to take. nf4 exists so a *frozen* base
    fits (D2); saying so beats an opaque autograd error twenty minutes in."""
    args = _pretrain_args(tmp_path, dtype="nf4")
    monkeypatch.setattr(
        trainer, "load_stage",
        lambda *a, **k: (Tiny(), Tiny().layers, 4),
    )
    with pytest.raises(SystemExit, match="quantised"):
        trainer.train(args, torch.device("cpu"))


def test_the_optimizer_is_refused_rather_than_silently_downgraded(model):
    """A run that asked for 8-bit and got 32-bit does not fail - it OOMs several
    minutes in, on another machine, with no sign the flag was ignored."""
    trainable = [p for p in model.parameters()]
    args = type("A", (), {"optimizer": "nonsense", "lr": 1e-3, "weight_decay": 0.0})()
    with pytest.raises(SystemExit, match="unknown --optimizer"):
        trainer.build_optimizer(trainable, args)


def test_plain_adamw_is_the_default(model):
    args = type("A", (), {"lr": 1e-3, "weight_decay": 0.0})()
    assert isinstance(trainer.build_optimizer(list(model.parameters()), args),
                      torch.optim.AdamW)


def test_eight_bit_adamw_is_used_when_asked_for_or_refused_by_name(model):
    args = type("A", (), {"optimizer": "adamw8bit", "lr": 1e-3, "weight_decay": 0.0})()
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        with pytest.raises(SystemExit, match="bitsandbytes"):
            trainer.build_optimizer(list(model.parameters()), args)
        return
    opt = trainer.build_optimizer(list(model.parameters()), args)
    assert type(opt).__name__ == "AdamW8bit"


def test_full_weight_training_actually_moves_the_weights(model):
    """A mode that unfreezes but does not learn is the failure worth catching:
    the loss curve looks fine because the adapter path is gone and nothing says
    the gradients went nowhere."""
    trainable = trainer.unfreeze_stage(model, model.layers, 0, 4)
    before = model.layers[0].self_attn.q_proj.weight.detach().clone()
    args = type("A", (), {"optimizer": "adamw", "lr": 0.1, "weight_decay": 0.0})()
    opt = trainer.build_optimizer(trainable, args)

    x = torch.randn(2, 8)
    for _ in range(3):
        opt.zero_grad()
        out = x
        for blk in model.layers:
            out = blk.mlp.down_proj(blk.self_attn.q_proj(out))
        out.pow(2).mean().backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

    after = model.layers[0].self_attn.q_proj.weight
    assert not torch.allclose(before, after), "weights did not move"


def test_a_stage_writes_only_the_blocks_it_owns(tmp_path, model):
    """The merge refuses a tensor claimed by two shards, so a stage that writes
    somebody else's layers makes the run unmergeable."""
    for i in (0, 3):
        model.layers[i] = nn.Identity()
    trainer.unfreeze_stage(model, model.layers, 1, 3)
    out = tmp_path / "shard.safetensors"
    count, size = trainer.save_weights(
        model, model.layers, _pretrain_args(tmp_path), out)

    from daemon.models.merger import read_header

    names = {e.name for e in read_header(out)[0]}
    assert count == len(names) and size > 0
    assert names, "nothing was written"
    # The fixture registers its blocks at the top level, so names begin
    # `layers.N.` with no prefix - which is also why `merger._LAYER` anchors on
    # `(?:^|\.)` rather than assuming a `model.` prefix that real checkpoints
    # have and test doubles do not.
    assert all(n.startswith(("layers.1.", "layers.2.")) for n in names), names
    assert not any("embed" in n or "lm_head" in n for n in names)


def test_the_owning_stage_writes_the_embedding_and_head(tmp_path, model):
    trainer.unfreeze_stage(model, model.layers, 0, 4)
    out = tmp_path / "s.safetensors"
    trainer.save_weights(
        model, model.layers,
        _pretrain_args(tmp_path, layer_start=0, layer_end=4,
                       holds_embedding=True, holds_head=True),
        out)

    from daemon.models.merger import read_header

    names = {e.name for e in read_header(out)[0]}
    assert any("embed" in n for n in names), names
    assert any("lm_head" in n for n in names), names


def test_a_shard_is_written_at_the_dtype_the_run_trains_in(tmp_path, model):
    """Casting bf16 up to float32 adds no information - bf16 *is* the top 16
    bits of a float32, so the widening writes zeros into the low mantissa - and
    it doubled every shard, every checkpoint upload and every DiLoCo sync
    payload. `save_adapter` never did it; `save_weights` did."""
    from daemon.models.merger import read_header

    half = Tiny().to(torch.bfloat16)
    trainer.unfreeze_stage(half, half.layers, 0, 4)
    out = tmp_path / "bf16.safetensors"
    trainer.save_weights(
        half, half.layers, _pretrain_args(tmp_path, layer_start=0, layer_end=4), out)
    narrow = read_header(out)[0]
    assert {e.dtype for e in narrow} == {"BF16"}

    full = Tiny()
    trainer.unfreeze_stage(full, full.layers, 0, 4)
    wide_path = tmp_path / "fp32.safetensors"
    trainer.save_weights(
        full, full.layers, _pretrain_args(tmp_path, layer_start=0, layer_end=4), wide_path)
    wide = read_header(wide_path)[0]
    assert {e.dtype for e in wide} == {"F32"}

    # The point of the change, in the only quantity that scales: tensor bytes.
    # File size does not halve on a fixture this small because the safetensors
    # JSON header is a fixed cost either way - on a real 135M shard it is a few
    # kilobytes against 269 MB.
    assert sum(e.nbytes for e in narrow) * 2 == sum(e.nbytes for e in wide)


def test_a_from_scratch_artefact_holds_every_parameter(tmp_path):
    """The invariant that matters, and the one nothing checked.

    A merged full-weight artefact must contain the whole model. `model.norm` -
    the final RMSNorm - was matched by neither the embedding nor the head
    predicate, so it was never unfrozen and never written; the merged file then
    loaded it as its untouched `1.0` initialisation. Nothing says so: the model
    loads, generates, and is quietly missing a trained tensor.

    Asserted against the model's own parameter list rather than a hand-written
    set of names, so an architecture that adds a tensor is covered without
    anybody remembering to add it here.
    """
    from daemon.models.merger import read_header

    class WithNorm(Tiny):
        def __init__(self):
            super().__init__()
            # What every real decoder has and the fixture did not: a parameter
            # outside every block that belongs to neither the embedding nor the
            # head by name.
            self.norm = nn.Parameter(torch.ones(8))

    m = WithNorm()
    trainable = trainer.unfreeze_stage(
        m, m.layers, 0, 4, embedding=True, head=True)
    assert any(p is m.norm for p in trainable), "the final norm was never trained"

    out = tmp_path / "whole.safetensors"
    trainer.save_weights(
        m, m.layers,
        _pretrain_args(tmp_path, layer_start=0, layer_end=4,
                       holds_embedding=True, holds_head=True),
        out)
    written = {e.name for e in read_header(out)[0]}
    expected = {n for n, _ in m.named_parameters(recurse=True)}
    assert written == expected, f"missing {sorted(expected - written)}"


def test_a_full_weight_run_resumes_from_its_checkpoint(tmp_path, monkeypatch):
    """It used to skip the checkpoint entirely: the resume was gated on
    `not pretrain`, so `--init random` rebuilt the architecture untrained and
    the stage carried on reporting from `--start-step`. A recovery or a rollback
    restarted the run from scratch while every number said it had resumed.

    Live, one group of a three-group run discarded 99 steps and began again from
    a random initialisation - and the restart itself was spurious.
    """
    saved = Tiny()
    for prm in saved.parameters():
        with torch.no_grad():
            prm.fill_(0.25)
    trainer.unfreeze_stage(saved, saved.layers, 0, 4)
    ckpt = tmp_path / "resume.safetensors"
    trainer.save_weights(
        saved, saved.layers,
        _pretrain_args(tmp_path, layer_start=0, layer_end=4), ckpt)

    fresh = Tiny()
    assert not torch.allclose(
        fresh.layers[0].self_attn.q_proj.weight,
        saved.layers[0].self_attn.q_proj.weight,
    ), "the fixture must start somewhere else or this proves nothing"

    n = trainer.load_weights(fresh, ckpt)
    assert n, "nothing was loaded"
    assert torch.allclose(
        fresh.layers[0].self_attn.q_proj.weight,
        saved.layers[0].self_attn.q_proj.weight,
    )


def test_a_pretrain_resume_from_an_unusable_checkpoint_is_refused(tmp_path):
    """Loading nothing is the failure this exists to make visible: the run would
    train from the random initialisation and report from `--start-step`."""
    from safetensors.torch import save_file

    other = tmp_path / "wrong.safetensors"
    save_file({"something.else.entirely": torch.zeros(2, 2)}, str(other))
    assert trainer.load_weights(Tiny(), other) == 0


def test_stage_shards_merge_back_into_one_model(tmp_path, model):
    """End to end: two stages write disjoint shards and the merger accepts them.
    A hole or an overlap would be refused, so this passing is the real check."""
    from daemon.models.merger import merge_to

    shards = {}
    for idx, (lo, hi) in enumerate(((0, 2), (2, 4))):
        m = Tiny()
        for i in range(4):
            if not lo <= i < hi:
                m.layers[i] = nn.Identity()
        trainer.unfreeze_stage(m, m.layers, lo, hi)
        path = tmp_path / f"stage{idx}.safetensors"
        trainer.save_weights(
            m, m.layers,
            _pretrain_args(tmp_path, layer_start=lo, layer_end=hi, stage_idx=idx,
                           holds_embedding=(lo == 0), holds_head=(hi == 4)),
            path)
        shards[f"node-{idx}"] = path

    entries, warnings = merge_to(shards, tmp_path / "merged.safetensors", 4)
    assert not warnings, warnings
    assert {e.layer for e in entries if e.layer is not None} == {0, 1, 2, 3}


# ───────────── from scratch (D21, --init random) ─────────────


def test_random_init_without_pretrain_is_refused(tmp_path, monkeypatch):
    """Adapting randomly initialised weights trains an adapter to correct noise.
    It runs, it produces a loss curve, and the artefact is meaningless."""
    args = _pretrain_args(tmp_path, mode="lora", init="random")
    monkeypatch.setattr(
        trainer, "load_stage", lambda *a, **k: (Tiny(), Tiny().layers, 4))
    with pytest.raises(SystemExit, match="only makes sense with --mode pretrain"):
        trainer.train(args, torch.device("cpu"))


def test_from_scratch_builds_the_architecture_with_no_trained_weights(monkeypatch):
    """`from_config`, so the initialisation is the model family's own
    `_init_weights` rather than something this file invented."""
    seen = {}

    class Cfg:
        model_type = "llama"

    def fake_from_config(cfg, **kw):
        seen["cfg"] = cfg
        seen["kw"] = kw
        return Tiny()

    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", classmethod(lambda cls, *a, **k: Cfg())
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_config",
        classmethod(lambda cls, cfg, **kw: fake_from_config(cfg, **kw)),
    )
    got = trainer._from_scratch(Path("/nowhere"), {"dtype": torch.bfloat16})
    assert isinstance(got, Tiny)
    assert isinstance(seen["cfg"], Cfg)
    assert seen["kw"].get("dtype") is torch.bfloat16


def test_the_streaming_loader_is_skipped_for_a_from_scratch_run(monkeypatch, tmp_path):
    """It exists to read a checkpoint one tensor at a time. There is none, and
    letting it run would load the trained weights this run is meant not to have."""
    called = []
    monkeypatch.setattr(
        trainer, "_load_stage_streaming",
        lambda *a, **k: called.append(1) or (Tiny(), Tiny().layers, 4),
    )
    monkeypatch.setattr(trainer, "_scratch_stage", lambda *a, **k: None)
    monkeypatch.setattr(trainer, "_from_scratch", lambda *a, **k: Tiny())
    monkeypatch.setattr("daemon.models.cache.touch", lambda *a, **k: None)
    trainer.load_stage(tmp_path, torch.device("cpu"), 0, 4, "bfloat16", init="random")
    assert not called, "the streaming loader read a checkpoint for a scratch run"


def test_a_from_scratch_stage_holds_only_its_part_and_agrees_with_every_split(tmp_path, monkeypatch):
    """`--init random` built the whole model in host RAM on every stage (T15):
    a 2B pre-train at float32 is 8 GB, on a machine with 7. A stage now makes
    only what it holds, and a layer comes out the same whatever split it is in,
    because DiLoCo averages the groups from the first interval."""
    pytest.importorskip("accelerate")
    from transformers import LlamaConfig

    LlamaConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, vocab_size=128, tie_word_embeddings=True,
    ).save_pretrained(tmp_path)
    monkeypatch.setattr("daemon.models.cache.touch", lambda *a, **k: None)
    cpu = torch.device("cpu")
    before = torch.get_rng_state()
    whole, _, total = trainer.load_stage(tmp_path, cpu, 0, 4, "float32", init="random")
    assert torch.equal(torch.get_rng_state(), before), "the run's generator was drawn from"
    assert total == 4

    head, _, _ = trainer.load_stage(tmp_path, cpu, 0, 2, "float32", init="random")
    middle, mlayers, _ = trainer.load_stage(tmp_path, cpu, 1, 3, "float32", init="random")
    tail, _, _ = trainer.load_stage(tmp_path, cpu, 2, 4, "float32", init="random")
    w = dict(whole.named_parameters())
    for stage, held in ((head, (0, 1)), (middle, (1, 2)), (tail, (2, 3))):
        mine = {n: p for n, p in stage.named_parameters() if not p.is_meta}
        for n, p in mine.items():
            assert torch.equal(p, w[n]), n
        assert {int(n.split(".")[2]) for n in mine if ".layers." in n} == set(held)
    # A middle stage embeds and decodes nothing, so it holds neither.
    assert middle.get_input_embeddings().weight.is_meta
    assert isinstance(mlayers[0], nn.Identity) and isinstance(mlayers[3], nn.Identity)
    # The tied head is the embedding the first stage starts from.
    assert torch.equal(tail.get_output_embeddings().weight, head.get_input_embeddings().weight)
    # The family's own init: a norm at one, a projection at its range.
    q = w["model.layers.1.self_attn.q_proj.weight"]
    assert torch.equal(w["model.norm.weight"], torch.ones(32))
    assert 0.01 < q.std().item() < 0.03
    assert not torch.equal(q, w["model.layers.2.self_attn.q_proj.weight"])


# ───────────────────────── the generators ─────────────────────────


def test_the_generators_round_trip_and_continue_the_sequence():
    """A resume runs `manual_seed(SEED)` and starts the sequence again.

    With dropout on, that re-uses the masks the run already used at step 0 -
    worse than an arbitrary continuation, because it correlates the noise across
    exactly the boundaries a hibernating job has most of.
    """
    import json as _json
    import random as _random

    torch.manual_seed(1234)
    _random.seed(1234)
    for _ in range(3):
        torch.rand(4)
        _random.random()

    saved = trainer.rng_state()
    want_torch = torch.rand(4)
    want_python = _random.random()

    # Somebody else's run, in the same process.
    torch.manual_seed(99)
    _random.seed(99)
    torch.rand(64)
    _random.random()

    # Through JSON, because that is how it reaches a resume.
    back = trainer.restore_rng(_json.loads(_json.dumps(saved)))
    assert "torch_cpu" in back and "python" in back
    assert torch.equal(torch.rand(4), want_torch)
    assert _random.random() == want_python


def test_a_cuda_state_with_nowhere_to_go_does_not_cost_the_rest():
    """A resume onto different hardware is the ordinary case here, not the
    exception. Refusing the whole restore over a `cuda` entry that belongs to
    cards this machine has not got would throw away the CPU state that is
    perfectly usable - and restoring the first n of them would be worse, because
    a Philox offset belongs to the device that produced it."""
    torch.manual_seed(7)
    saved = trainer.rng_state()
    want = torch.rand(4)
    saved["cuda"] = ["AAAA", "BBBB", "CCCC"]     # three cards nobody here has

    torch.manual_seed(99)
    back = trainer.restore_rng(saved)
    assert "torch_cpu" in back
    assert "cuda" not in back
    assert torch.equal(torch.rand(4), want)


def test_a_checkpoint_writes_its_generators_beside_the_shard(tmp_path, model):
    """And an ordinary save does not: the file exists to be resumed from, and
    one write per step is a write per step for nothing."""
    import json as _json
    from types import SimpleNamespace

    args = SimpleNamespace(
        adapter_out=str(tmp_path / "stage0.safetensors"),
        job_id="j", stage_idx=0, mode="lora", model_dir="m",
        lora_rank=4, lora_alpha=8, lora_target_names=[],
        layer_start=0, layer_end=1,
    )
    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    trainer._write_adapter(model, args, step=20, checkpoint=True)
    rng = tmp_path / "stage0.rng.json"
    assert rng.exists()
    held = _json.loads(rng.read_text())
    assert held["torch_cpu"] and held["python"]

    rng.unlink()
    trainer._write_adapter(model, args, step=21, checkpoint=False)
    assert not rng.exists()


def test_the_spike_detector_resumes_where_its_checkpoint_left_it(tmp_path, model):
    """It restarted its EMA and its 50-step warmup at every launch, so for 50
    steps after each nightly wake only a NaN was seen (T19). Its baseline goes
    beside the shard, and comes back only on a resume at or after the step it
    was written at: a rewind's weights are not the ones it describes."""
    import json as _json
    from types import SimpleNamespace

    from daemon.scheduler.spike import SpikeDetector

    args = SimpleNamespace(
        adapter_out=str(tmp_path / "stage0.safetensors"),
        job_id="j", stage_idx=0, mode="lora", model_dir="m",
        lora_rank=4, lora_alpha=8, lora_target_names=[],
        layer_start=0, layer_end=1,
    )
    trainer.apply_lora(model.layers, range(0, 1), rank=4, alpha=8)
    seen = SpikeDetector(threshold=3.0, warmup=50)
    for i in range(80):
        seen.observe(i, 2.0)
    trainer._write_adapter(model, args, step=79, checkpoint=True, detector=seen)
    saved = _json.loads((tmp_path / "stage0.rng.json").read_text())["spike"]
    assert saved["step"] == 79 and saved["seen"] == 80

    woke = SpikeDetector(threshold=3.0, warmup=50)
    assert trainer.restore_detector(woke, saved, SimpleNamespace(start_step=80, skip_steps=0))
    assert (woke.seen, woke.ema) == (80, seen.ema)
    # Past its warmup at once: a jump the first step after the wake is seen.
    assert woke.observe(80, 9.0) is not None
    for after in (SimpleNamespace(start_step=60, skip_steps=0),   # a rewind
                  SimpleNamespace(start_step=80, skip_steps=20)):  # a spike's rollback
        fresh = SpikeDetector(threshold=3.0, warmup=50)
        assert not trainer.restore_detector(fresh, saved, after)
        assert fresh.seen == 0
    assert not trainer.restore_detector(SpikeDetector(), {"step": "x"}, SimpleNamespace(start_step=80))


def test_the_scan_guard_is_sized_on_the_holdout_and_not_on_the_lease():
    """The defect that killed O1's rerun at step 259.

    The guard was `4 * batch + width_of_span // count` - windows-of-span per
    window-requested. That is about 1 while a lease covers the whole run and
    **exactly 0 once D25 made a lease one outer-sync interval long**: a
    200-position span against a 2000-window run floors to zero. So every job
    with `sync_every` set ran with four windows of slack at batch 1, and died
    the first time four held-out windows fell together - one position in 10,000
    at holdout 0.1, which a 500-step run reaches about a fifth of the time.
    """
    # The shape O1 runs at: batch 1, holdout 0.1.
    assert trainer.scan_guard(1, 0.1) >= 40
    # Deep enough that the tail is not reachable. Four held-out in a row is
    # 1e-4; forty is 1e-40.
    assert 0.1 ** trainer.scan_guard(1, 0.1) < 1e-30
    # Scales with the batch, because a batch of eight needs eight keepers.
    assert trainer.scan_guard(8, 0.1) > trainer.scan_guard(1, 0.1)
    # Still finite for a corpus that really is almost entirely held out, which
    # is the case the guard exists to report rather than scan forever.
    assert trainer.scan_guard(1, 0.99) < 100
    # And it does not depend on the span any more, which is the whole fix: a
    # renewed lease must not narrow the slack.
    assert trainer.scan_guard(1, 0.1) == trainer.scan_guard(1, 0.1)


# ───────────────── a resume runs what is left, not the whole job again ─────────────────


def test_a_resumed_run_stops_at_the_jobs_target():
    """A 200-step job resumed at 99 used to train to 299 (ROADMAP, Sprint A),
    and under D23 it resumed every night."""
    assert trainer.remaining_steps(200, 0) == 200
    assert 99 + trainer.remaining_steps(200, 99) == 200
    # Past the target still runs once, so the launch writes its artefact.
    assert trainer.remaining_steps(200, 250) == 1


def test_the_schedule_keeps_the_jobs_horizon_across_a_resume():
    """Cosine is a function of the absolute step against the job's own length,
    so the resumed launch continues the curve rather than starting a shorter one."""
    whole = trainer.lr_schedule(1e-3, 200, 10, 0.1, kind="cosine")
    assert whole(199) == pytest.approx(1e-4, rel=1e-3)
    assert whole(99) > whole(150) > whole(199)


def test_the_served_step_is_read_once_and_absent_reads_as_ordinary(tmp_path):
    """D33. A group that fell behind is served a later step, and labels its next
    upload by it; the note is consumed so a later sync cannot reread it."""
    theirs = tmp_path / "a.global-3.safetensors"
    note = tmp_path / "a.global-3.served.json"
    note.write_text('{"outer_step": 6, "reseed": false}')
    assert trainer._read_served(theirs) == {"outer_step": 6, "reseed": False}
    assert not note.exists()
    assert trainer._read_served(theirs) == {}
    note.write_text("not json")
    assert trainer._read_served(theirs) == {}


def test_both_ends_of_an_int8_sync_agree_on_every_byte(tmp_path):
    """D34. The orchestrator quantises in numpy and the trainer in torch; the
    two are the same layout only if they agree bit for bit, both ways."""
    from safetensors.torch import load_file, save_file

    from daemon.models import diloco
    from daemon.net import codec

    torch.manual_seed(0)
    x = {
        "model.layers.0.mlp.w.weight": torch.randn(3, 64, dtype=torch.bfloat16),
        "model.layers.0.norm.weight": torch.randn(67, dtype=torch.bfloat16),
    }
    want = codec.encode(x, tuple(x))

    # Down: the orchestrator slices; the trainer decodes.
    src = tmp_path / "global.safetensors"
    save_file(x, str(src))
    down = tmp_path / "slice.safetensors"
    diloco.for_layers_int8_to(src, down, 0, 1)
    got = load_file(str(down))
    assert set(got) == set(want)
    for k in want:
        assert torch.equal(got[k], want[k]), k
    trainer._recode(down, int8=False)
    back, ref = load_file(str(down)), codec.decode(want)
    for k in x:
        assert torch.equal(back[k], ref[k]), k

    # Up: the trainer encodes; the orchestrator reads what the codec would decode.
    up = tmp_path / "upload.safetensors"
    save_file(x, str(up))
    trainer._recode(up, int8=True)
    idx = diloco._index_shards([up])
    for k in x:
        read = torch.from_numpy(diloco._read_chunk(idx[k], 0, idx[k].count).copy())
        assert torch.equal(read.reshape(x[k].shape).to(torch.bfloat16), ref[k]), k


def test_a_streamed_stage_computes_what_from_pretrained_does(tmp_path):
    """RoPE's buffers stay float32. The streamed loader used to cast them to the
    run's dtype, which `from_pretrained` never does: SmolLM2-360M's logits moved
    by up to 0.46 at bfloat16, on every streamed run since the loader existed."""
    import json

    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model(
        "llama", vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    out = tmp_path / "tiny"
    AutoModelForCausalLM.from_config(cfg).save_pretrained(out, safe_serialization=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict()))

    # The stream itself: `load_stage` falls back to `from_pretrained` without
    # accelerate, and this compared `from_pretrained` with itself (T8).
    pytest.importorskip("accelerate", reason="the streaming loader builds on meta through it")
    streamed, _, _ = trainer._load_stage_streaming(out, torch.device("cpu"), 0, 2, "bfloat16")
    reference = AutoModelForCausalLM.from_pretrained(
        out, dtype=torch.bfloat16, attn_implementation=trainer.ATTENTION_IMPL).eval()
    assert {k: v.dtype for k, v in streamed.named_buffers()} == {
        k: v.dtype for k, v in reference.named_buffers()}
    ids = torch.arange(200).remainder(128).unsqueeze(0)
    with torch.no_grad():
        assert torch.equal(streamed(input_ids=ids).logits, reference(input_ids=ids).logits)


def test_an_error_from_the_link_says_so():
    """So the coordinator waits for a machine that still answers rather than
    planning the job away from it (a cable pulled for 90 s, 2026-11-09)."""
    from daemon.net.channel import ChannelClosed

    assert trainer.link_fault(ChannelClosed("channel failed: ConnectionAbortedError(10053)"))
    assert trainer.link_fault(ConnectionResetError())
    assert trainer.link_fault(TimeoutError())
    assert not trainer.link_fault(RuntimeError("expected m1 and m2 to have the same dtype"))
    assert not trainer.link_fault(torch.cuda.OutOfMemoryError("CUDA out of memory"))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_a_later_stage_warms_up_in_the_precision_it_will_be_sent(tmp_path, dtype):
    """A float16 pipeline failed as its second stage started, node-a with
    node-b (a GTX 1650 Ti, which has no bfloat16) on 2026-11-09: the warm-up
    fed bfloat16 into float16 layers, the norm promoted it to float32, and
    `q_proj` refused it. The first stage sends its layers' dtype."""
    import json
    from types import SimpleNamespace

    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model(
        "llama", vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256,
    )
    out = tmp_path / "tiny"
    AutoModelForCausalLM.from_config(cfg).save_pretrained(out, safe_serialization=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict()))
    model, layers, _ = trainer.load_stage(out, torch.device("cpu"), 1, 2, dtype)
    compute = torch.float32 if dtype == "float32" else torch.bfloat16
    trainer.apply_lora(layers, range(1, 2), 2, 4, compute)
    args = SimpleNamespace(layer_start=1, layer_end=2, dtype=dtype)
    trainer.warm_up(model, layers, args, False, torch.device("cpu"), compute)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bitsandbytes quantises on a GPU")
@pytest.mark.parametrize("dtype", ["nf4", "int8"])
def test_a_streamed_quantised_stage_is_from_pretrained_to_the_bit(tmp_path, dtype):
    """nf4 and int8 used to go through `from_pretrained`, which quantises the
    whole model onto the card before a stage can drop a layer: every machine
    needed every shard, and a 6 GB card could not hold the tail of a 7B (int8
    until 2026-12-10, Yi-1.5-6B's tail on node-a). Streamed now, and it has to
    be the same model - weights, quantisation statistics and logits."""
    pytest.importorskip("bitsandbytes")
    import json

    from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig

    cfg = AutoConfig.for_model(
        "llama", vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    out = tmp_path / "tiny"
    AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).save_pretrained(
        out, safe_serialization=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict()))
    dev = torch.device("cuda")

    streamed, _, _ = trainer.load_stage(out, dev, 0, 4, dtype)
    reference = AutoModelForCausalLM.from_pretrained(
        out, device_map={"": 0}, attn_implementation=trainer.ATTENTION_IMPL,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=dtype == "nf4", load_in_8bit=dtype == "int8",
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    ).eval()
    assert getattr(streamed, f"is_loaded_in_{4 if dtype == 'nf4' else 8}bit")
    trainer.pin_attention(reference)
    a, b = streamed.state_dict(), reference.state_dict()
    assert set(a) == set(b)
    assert all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)
    ids = torch.arange(64, device=dev).unsqueeze(0)
    with torch.no_grad():
        assert torch.equal(streamed(input_ids=ids).logits, reference(input_ids=ids).logits)

    back, layers, _ = trainer.load_stage(out, dev, 2, 4, dtype)
    assert isinstance(layers[0], torch.nn.Identity) and not isinstance(layers[3], torch.nn.Identity)


# ───────────────────────── a corpus the pool already built ─────────────────────


def _asking(tmp_path, monkeypatch, capsys, answer):
    """Run `_await_shared_corpus` with a supervisor that does `answer(want)`
    the first time the trainer sleeps. Returns the events it emitted."""
    import json as _json

    want = tmp_path / "corpora" / "0123456789abcdef0123456789abcdef.bin"
    slept = []

    def sleep(_s):
        if not slept:
            answer(want)
        slept.append(1)

    monkeypatch.setattr(trainer.time, "sleep", sleep)
    trainer._await_shared_corpus(SimpleNamespace(job_id="j", stage_idx=0), want)
    out = capsys.readouterr().out
    return want, [_json.loads(line) for line in out.splitlines() if line], slept


def test_a_stage_asks_for_the_corpus_and_takes_the_one_it_is_handed(
    tmp_path, monkeypatch, capsys
):
    """The supervisor placing the file is the whole answer: `prepare` runs next
    and finds it, which is a cache hit and not a build."""
    want, events, _ = _asking(tmp_path, monkeypatch, capsys, lambda w: w.write_bytes(b"ids"))
    assert events == [{"event": "corpus_want", "job_id": "j", "stage": 0,
                       "corpus": want.name, "want": str(want)}]
    assert want.read_bytes() == b"ids"


def test_a_stage_told_to_build_stops_waiting_and_clears_the_marker(
    tmp_path, monkeypatch, capsys
):
    """The marker is consumed. Left behind, the next run of this stage would
    read it as an answer to a question it has not asked yet."""
    want, _, _ = _asking(
        tmp_path, monkeypatch, capsys, lambda w: w.with_suffix(".build").touch()
    )
    assert not want.exists() and not want.with_suffix(".build").exists()


def test_a_marker_from_an_earlier_run_is_not_an_answer(tmp_path, monkeypatch, capsys):
    want = tmp_path / "corpora" / "0123456789abcdef0123456789abcdef.bin"
    want.parent.mkdir(parents=True)
    want.with_suffix(".build").touch()
    _, events, slept = _asking(tmp_path, monkeypatch, capsys, lambda w: w.write_bytes(b"ids"))
    assert slept, "it returned on the stale marker without asking"
    assert events[0]["event"] == "corpus_want"


def test_a_stage_that_has_the_corpus_asks_nobody(tmp_path, monkeypatch, capsys):
    want = tmp_path / "corpora" / "0123456789abcdef0123456789abcdef.bin"
    want.parent.mkdir(parents=True)
    want.write_bytes(b"ids")
    monkeypatch.setattr(trainer.time, "sleep", lambda _s: pytest.fail("it waited"))
    trainer._await_shared_corpus(SimpleNamespace(job_id="j", stage_idx=0), want)
    assert capsys.readouterr().out == ""


def test_a_stage_nobody_answers_builds_its_own(tmp_path, monkeypatch, capsys):
    """A supervisor that never answers must cost a wait, not the job."""
    monkeypatch.setattr(trainer, "CORPUS_WAIT_S", 0.0)
    want, events, _ = _asking(tmp_path, monkeypatch, capsys, lambda w: None)
    assert len(events) == 1 and not want.exists()


def test_a_stage_given_only_its_leased_windows_trains_on_the_same_batches(tmp_path, monkeypatch):
    """D25, N6. The pool holds the corpus and sends the leased windows; the
    stage must read exactly what it would have read out of the whole file -
    through the lease, past it into the next pass, and after a renewal."""
    import json as _json

    from daemon.data import spans
    from daemon.data.store import Corpus

    (tmp_path / "c.jsonl").write_text(
        "\n".join(_json.dumps({"text": f"doc {i} " * 40}) for i in range(200)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )
    dataset = _json.dumps({"source": "file:c.jsonl", "holdout": 0.2, "seed": 3})
    lease = {"span_start": 10, "span_end": 34, "span_epoch": 1, "microbatches": 1}

    def read(packed, renew):
        rows = [[w.ids for w in packed[i]] for i in range(12)]
        packed.update_lease(*renew)
        return rows + [[w.ids for w in packed[i]] for i in range(12, 20)]

    whole, held_whole = trainer.training_batches(
        _corpus_args(tmp_path, dataset=dataset, **lease), tmp_path, count=20, batch=2, seq=16
    )
    pool = next((tmp_path / "corpora").glob("*.bin"))

    # The supervisor, answering from the pool's copy as the coordinator would.
    asked = []

    def supervisor(**e):
        if e.get("event") not in ("corpus_want", "span_want"):
            return
        asked.append(e)
        with Corpus(pool) as corpus:
            if e["event"] == "corpus_want":
                start, end, epoch = e["lease"]
                blob = spans.leased(corpus, e["width"], e["seed"], start, end, epoch, e["wrap"])
                into = e["span"]
            elif "held" in e:
                blob = spans.held(corpus, e["width"], e["seed"], e["holdout"], e["held"])
                into = e["want"]
            else:
                blob = spans.leased(
                    corpus, e["width"], e["seed"], e["start"], e["end"], e["epoch"], e["wrap"]
                )
                into = e["want"]
        with open(into, "wb") as f:
            f.write(blob)

    monkeypatch.setattr(trainer, "emit", supervisor)
    elsewhere = tmp_path / "laptop"
    leased, held_leased = trainer.training_batches(
        _corpus_args(tmp_path, dataset=dataset, corpus_share=True,
                     corpus_dir=str(elsewhere), **lease),
        tmp_path, count=20, batch=2, seq=16,
    )

    renew = (34, 58, 1)
    assert read(leased, renew) == read(whole, renew)
    assert [w.ids for w in held_leased] == [w.ids for w in held_whole] and held_whole
    assert not list(elsewhere.glob("*.bin")), "the corpus itself was never fetched"
    # One span for the lease and its wrap, one for the held-out set, one renewal.
    assert [e["event"] for e in asked] == ["corpus_want", "span_want", "span_want"], asked
    assert sorted(f.name.split(".", 1)[1] for f in elsewhere.glob("*.span")) == [
        "1.34-58.span", "held.span",
    ]


def test_a_resumed_stage_starts_where_its_lease_had_got_to():
    """A lease is one outer interval from its first step, or the whole run from
    step 0 with no outer sync, and a stage resumed inside it read its head again
    and never reached its end (T6)."""
    into = trainer.into_lease
    # Twenty steps an interval, four positions a step.
    assert into(0, 20, 1.0, 4) == 0
    assert into(40, 20, 1.0, 4) == 0
    assert into(45, 20, 1.0, 4) == 5 * 4
    # At 1.5 updates a step, seven steps into the interval took ten updates (D35).
    assert into(47, 20, 1.5, 4) == 10 * 4
    # A one-group run with no outer sync holds one lease for the whole run, so
    # a wake at step 300 is 300 steps into it.
    assert into(300, 0, 1.0, 4) == 1200
    assert into(-1, 0, 1.0, 4) == 0


def test_a_window_that_is_all_prompt_is_never_trained_on():
    """An instruction record whose prompt fills the window scores nothing, so a
    micro-batch of such windows has a NaN loss by design, which the detector
    reads as a divergence and rolls the job back (T7)."""
    from types import SimpleNamespace

    from daemon.data.corpus import IGNORE_INDEX, Window

    def window(k: int) -> Window:
        ids = tuple(range(k, k + 9))
        if k % 3:
            # All prompt. Position 0 is dropped by the causal shift, so a label
            # there scores nothing either.
            return Window(ids=ids, labels=(ids[0],) + (IGNORE_INDEX,) * 8)
        return Window(ids=ids, labels=ids)

    stream = trainer.Batches(
        lambda k: (window(k), k), count=6, batch=2, held_out=lambda *_: False,
        spec=SimpleNamespace(holdout=0.0, seed=0),
    )
    rows = [stream[i] for i in range(len(stream))]
    assert all(any(x != IGNORE_INDEX for x in w.labels[1:]) for row in rows for w in row)
    assert [w.ids[0] for w in rows[0]] == [0, 3]


def test_a_generate_spec_is_read_from_its_file(tmp_path):
    """The supervisor sends the spec as a file: 256 prompts of 16,000
    characters are megabytes, and one argument over 128 KiB fails the spawn
    on every worker (W5)."""
    import json
    from types import SimpleNamespace

    spec = {"prompts": ["x" * 16_000] * 256, "max_new_tokens": 8}
    path = tmp_path / "generate-j.json"
    path.write_text(json.dumps(spec))
    assert trainer.generate_spec(SimpleNamespace(generate_file=str(path), generate="")) == spec
    assert trainer.generate_spec(SimpleNamespace(generate_file="", generate='{"prompts": ["hi"]}')) == {
        "prompts": ["hi"],
    }
    assert trainer.generate_spec(SimpleNamespace(generate_file="", generate="")) == {}


def test_a_sync_that_timed_out_leaves_no_upload_behind_at_the_next(tmp_path, monkeypatch):
    """Only a sync that completed removed its upload, so every one that timed
    out over the relay left a stage-sized `.sync-N` beside the adapter until
    the run ended (T12)."""
    def save(model, path, model_dir):
        Path(path).write_bytes(b"w" * 64)
        return 1, 64

    monkeypatch.setattr(trainer, "save_adapter", save)
    monkeypatch.setattr(trainer, "emit", lambda **_: None)
    args = SimpleNamespace(
        adapter_out=str(tmp_path / "j-stage0.safetensors"), job_id="j", stage_idx=0, mode="lora",
        model_dir="m", sync_codec="none", sync_timeout=0.05, layer_start=0, layer_end=2,
    )
    (tmp_path / "k-stage0.sync-3.safetensors").write_bytes(b"another job's")
    assert trainer.outer_sync(args, None, None, 3) is False
    assert (tmp_path / "j-stage0.sync-3.safetensors").exists()
    assert trainer.outer_sync(args, None, None, 4) is False
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ["j-stage0.sync-4.safetensors", "k-stage0.sync-3.safetensors"]


def test_a_checkpoint_lands_where_a_resume_looks_for_its_moments():
    """Counted from the launch, a checkpoint fell on a sync interval's last step
    only when the launch did, and a resume from the sync's weights at boundary
    `b` looks for the stage's moments at `b - 1` (T14)."""
    def due(start, steps, every, sync):
        args = SimpleNamespace(start_step=start, steps=steps, checkpoint_every=every, sync_every=sync)
        return [start + s for s in range(steps) if trainer._checkpoint_due(args, s)]

    # A sync every 50 and a checkpoint every 20: one each interval, at its end.
    assert due(0, 200, 20, 50) == [49, 99, 149]
    # Woken at step 59 of a sync every 10: on the boundaries, not 20 from 59.
    assert due(59, 60, 20, 10) == [59, 79, 99]
    # With no sync, every 20 absolute steps, whatever the step it resumed at.
    assert due(30, 40, 20, 0) == [39, 59]
    # Never the last step, and never when checkpoints are off.
    assert due(0, 40, 20, 0) == [19]
    assert due(0, 40, 0, 10) == []



def test_a_rollback_s_skip_stops_at_the_end_of_its_lease():
    """200 steps of skip against a 20-step lease wrapped it ten times and read
    epoch e+10's positions (T6b)."""
    skip = trainer.skipped_into_lease
    # Eighty positions a lease, twenty into it.
    assert skip(20, 16, 80) == 36
    assert skip(20, 800, 80) == 80
    assert skip(80, 40, 80) == 80
    assert skip(20, 0, 80) == 20


@pytest.mark.parametrize("model_type,extra,legacy", [
    ("qwen3_moe", {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
                   "decoder_sparse_step": 1}, False),
    ("qwen2_moe", {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
                   "shared_expert_intermediate_size": 32, "decoder_sparse_step": 1}, False),
    ("mixtral", {"num_local_experts": 4, "num_experts_per_tok": 2}, True),
])
def test_a_streamed_moe_stage_reads_a_checkpoint_of_one_tensor_per_expert(
    tmp_path, model_type, extra, legacy,
):
    """transformers 5 holds an MoE layer's experts fused, `gate_up_proj` of
    [experts, 2 x intermediate, hidden] and `down_proj`, while a checkpoint on
    the Hub keeps one tensor per expert and, for Mixtral, the older module
    names. The streamed loader matched keys one to one, so not one expert was
    loaded (T8)."""
    import json

    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model(
        model_type, vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, **extra,
    )
    torch.manual_seed(0)
    fused = AutoModelForCausalLM.from_config(cfg).state_dict()
    if not any(k.endswith("experts.gate_up_proj") for k in fused):
        pytest.skip("this transformers keeps experts as modules")
    names = ("w1", "w3", "w2") if legacy else ("gate_proj", "up_proj", "down_proj")
    hub: dict[str, torch.Tensor] = {}
    for k, v in fused.items():
        if k.endswith("experts.gate_up_proj"):
            pre = k[: -len("gate_up_proj")]
            half = v.shape[1] // 2
            for e in range(v.shape[0]):
                hub[f"{pre}{e}.{names[0]}.weight"] = v[e, :half].clone()
                hub[f"{pre}{e}.{names[1]}.weight"] = v[e, half:].clone()
        elif k.endswith("experts.down_proj"):
            pre = k[: -len("down_proj")]
            for e in range(v.shape[0]):
                hub[f"{pre}{e}.{names[2]}.weight"] = v[e].clone()
        else:
            hub[k] = v.clone()
    if legacy:
        hub = {k.replace(".mlp.", ".block_sparse_moe."): v for k, v in hub.items()}
    out = tmp_path / model_type
    out.mkdir()
    save_file({k: v.contiguous() for k, v in hub.items()}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(cfg.to_dict()))

    pytest.importorskip("accelerate", reason="the streaming loader builds on meta through it")
    streamed, _, _ = trainer._load_stage_streaming(out, torch.device("cpu"), 0, 2, "float32")
    reference = AutoModelForCausalLM.from_pretrained(
        out, dtype=torch.float32, attn_implementation=trainer.ATTENTION_IMPL).eval()
    for k, v in reference.state_dict().items():
        assert torch.equal(streamed.state_dict()[k], v), k
    ids = torch.arange(40).remainder(128).unsqueeze(0)
    with torch.no_grad():
        assert torch.equal(streamed(input_ids=ids).logits, reference(input_ids=ids).logits)


def test_weight_decay_leaves_norms_biases_and_the_ends_alone():
    """T9 asked for decay excluding norms, biases and embeddings; one group
    over everything pulled every RMSNorm gain toward zero (review, 2026-11-08)."""
    lin, norm, emb = nn.Linear(8, 8), nn.LayerNorm(8), nn.Embedding(16, 8)
    trainable = [lin.weight, lin.bias, norm.weight, emb.weight]
    groups = trainer.decay_groups(trainable, 0.1, {id(emb.weight)})
    decayed = {id(p) for g in groups if g["weight_decay"] for p in g["params"]}
    assert decayed == {id(lin.weight)}
    assert sum(len(g["params"]) for g in groups) == 4
    assert len(trainer.decay_groups(trainable, 0.0, set())) == 1


def test_labels_no_row_of_the_head_can_score_are_refused_before_the_loss():
    """The last stage took labels from the stage before it unchecked: out of
    range, CUDA's cross-entropy is a device-side assert that takes the honest
    stage's context with it (wire review, 2026-11-08)."""
    import torch

    from daemon.data.corpus import IGNORE_INDEX
    from daemon.net.wire import WireError

    trainer.labels_in_range(torch.tensor([[1, 2, IGNORE_INDEX, 99]]), 100)
    trainer.labels_in_range(torch.full((2, 4), IGNORE_INDEX), 100)
    for bad in (torch.tensor([[1, 100]]), torch.tensor([[-5, 1]]), torch.tensor([[1.0, 2.0]])):
        with pytest.raises(WireError):
            trainer.labels_in_range(bad, 100)


def test_held_out_windows_are_only_ones_that_score_a_token():
    """The evaluation after training read held-out windows unfiltered, where
    training's own evaluation drops the all-prompt ones: one batch of them is a
    NaN loss, and a good instruction fine-tune was reported diverged (data
    review, 2026-11-08)."""
    from types import SimpleNamespace

    class Prompted:
        def window(self, wid, width):
            # Even windows are all prompt; odd ones answer in their last token.
            return list(range(width)), [False] * (width - 1) + [wid % 2 == 1]

    spec = SimpleNamespace(holdout=0.5, seed=1)
    held = trainer.select_held_out(Prompted(), 64, 8, spec)
    assert held and all(trainer.teaches(w) for w in held)
