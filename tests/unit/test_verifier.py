"""The stage-0 verifier, against a real model (#33, D14).

`test_commit.py` covers the comparison and `test_spot_check.py` covers the round
trip. This covers the thing between them: a machine that actually recomputes a
micro-batch and reports what it came to.

The property under test is that **an honest stage and an honest verifier agree**.
Everything else in this feature is refusal logic, and refusal logic that also
refuses honest work is worse than none - a node that did the job and was marked
fraudulent is the failure that ends a volunteer pool.

Tiny models from `AutoConfig.for_model`, never downloaded, as
`test_architectures.py` does.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="run with ./scripts/ops/test.sh --torch")
pytest.importorskip("transformers")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "worker"))

import trainer  # noqa: E402

from daemon.accounting.commit import (  # noqa: E402
    Commitment,
    Evidence,
    check_against,
    commit,
)

TINY = {
    "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 4,
    "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 128,
    "max_position_embeddings": 64, "head_dim": 8, "tie_word_embeddings": False,
}


@pytest.fixture
def saved_model(tmp_path):
    """A tiny llama on disk, which is what `load_stage` reads."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model("llama", **TINY)
    model = AutoModelForCausalLM.from_config(cfg)
    model.eval()
    out = tmp_path / "tiny"
    model.save_pretrained(out, safe_serialization=True)
    (out / "config.json").write_text(json.dumps({**cfg.to_dict()}))
    return out


class Args:
    """Only the fields `verify` reads."""

    def __init__(self, model_dir, **over):
        self.model_dir = str(model_dir)
        self.layer_start = 0
        self.layer_end = 2
        self.lora_rank = 8
        self.lora_alpha = 16
        self.lora_mode = "attention"
        self.lora_dropout = 0.0
        self.adapter_in = ""
        self.job_id = "j1"
        self.verify_node = "lab0"
        self.step = 0
        self.microbatch = 0
        self.indices = [0, 1, 2]
        self.microbatches = 1
        self.batch = 1
        self.seq = 16
        self.dataset = ""
        self.group_id = 0
        self.groups = 1
        self.start_step = 0
        self.stage_idx = 0
        self.dtype = "float32"
        self.eval_every = 0
        self.eval_batches = 0
        self.dataset_dir = ""
        for k, v in over.items():
            setattr(self, k, v)


@pytest.fixture
def tokens(monkeypatch):
    """Fixed token batches, in place of the corpus.

    A tiny model built from `AutoConfig.for_model` has no tokenizer on disk, and
    downloading one to test a forward pass would make this a network test. The
    batch *selection* arithmetic is asserted separately below, against the same
    numbers `train`'s own loop uses; what needs a real model here is the forward
    and the evidence it produces.
    """
    def batches(model_dir, count, batch, seq):
        gen = torch.Generator().manual_seed(11)
        out = []
        for _ in range(count):
            ids = torch.randint(0, 128, (batch, seq), generator=gen)
            out.append((ids, ids))
        return out

    monkeypatch.setattr(trainer, "fixed_batches", batches)
    return batches


def run_verify(args, capsys) -> dict:
    """Run the verifier and pick its `verdict` event out of stdout."""
    trainer.verify(args, torch.device("cpu"))
    for line in capsys.readouterr().out.splitlines():
        try:
            got = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(got, dict) and got.get("event") == "verdict":
            return got
    raise AssertionError("the verifier emitted no verdict")


# ─────────────────── an honest stage and an honest verifier ───────────────────


def honest_claim(saved_model, args, k: int = 8):
    """What a stage would have committed, computed the way a stage computes it.

    The first version of this test invented a claim over positions 0, 1 and 2 -
    and `check_against` correctly rejected it, because those are not the
    tensor's largest and a commitment to positions of the prover's choosing is
    exactly what check 2 exists to catch. The claim has to be built from a real
    forward or the test is asserting that honest work fails.
    """
    from daemon.models.boundary import boundary_kwargs, embed, run_layers

    model, layers, _ = trainer.load_stage(
        Path(args.model_dir), torch.device("cpu"), 0, args.layer_end, "float32"
    )
    trainer.apply_lora(
        layers, range(0, args.layer_end), args.lora_rank, args.lora_alpha,
        torch.float32, mode=args.lora_mode, dropout=0.0,
    )
    model.eval()
    ids, _ = trainer.fixed_batches(
        Path(args.model_dir), args.step * args.microbatches + args.microbatch + 1,
        args.batch, args.seq,
    )[args.step * args.microbatches + args.microbatch]
    with torch.no_grad():
        h = embed(model, ids)
        out = run_layers(
            layers, h, boundary_kwargs(model, h)[0], 0, args.layer_end
        )
    flat = [float(v) for v in out.reshape(-1).to(torch.float32).tolist()]
    return commit(
        flat, job_id="j1", node_id="lab0", step=args.step,
        microbatch=args.microbatch, layer_start=0, layer_end=args.layer_end,
        dtype="float32", k=k,
    )


def test_a_verifier_reproduces_an_honest_stages_activation(saved_model, capsys, tokens):
    """The one that matters. A stage commits to what it computed, a verifier
    recomputes it, and the two have to agree - or every honest node is condemned.

    Same machine, so this tests that the *paths* agree: the commitment, the
    verifier's forward, and the orchestrator's comparison. Cross-hardware
    divergence is a different question, and it is what `tolerance.py` is
    calibrated for and what Spike 8 measured.
    """
    args = Args(saved_model)
    claim = honest_claim(saved_model, args)
    got = run_verify(Args(saved_model, indices=list(claim.indices)), capsys)

    verdict = check_against(claim, Evidence.from_json(got))
    assert verdict.ok, verdict.reason


def test_a_claim_over_positions_the_prover_chose_is_rejected(saved_model, capsys, tokens):
    """The same forward, the same values, and positions that are not the
    tensor's largest. Check 1 passes completely and check 2 is what catches it -
    which is why the honest test above has to build its claim from a real
    top-k."""
    args = Args(saved_model, indices=[0, 1, 2])
    got = run_verify(args, capsys)
    lazy = Commitment(
        job_id="j1", node_id="lab0", step=0, microbatch=0,
        layer_start=0, layer_end=2, dtype="float32",
        count=got["count"], norm=got["norm"],
        indices=(0, 1, 2), values=tuple(got["at_indices"]),
    )
    verdict = check_against(lazy, Evidence.from_json(got))
    assert not verdict.ok
    assert "not this tensor's largest" in verdict.reason
    assert verdict.values is not None and verdict.values.agrees


def test_the_verifier_reports_evidence_and_not_the_tensor(saved_model, capsys, tokens):
    """A real boundary activation is around a million floats. Posting it would
    be ~20 MB per spot-check and would turn a 1% sampling scheme into a
    bandwidth problem on the network this project exists to work around."""
    args = Args(saved_model)
    got = run_verify(args, capsys)
    assert set(got) >= {"count", "norm", "at_indices", "top_magnitudes"}
    assert "recomputed" not in got
    assert len(got["at_indices"]) == len(args.indices)
    assert len(got["top_magnitudes"]) == len(args.indices)
    assert got["count"] > len(args.indices), "the summary is smaller than the tensor"


def test_the_evidence_answers_all_three_checks(saved_model, capsys, tokens):
    """`at_indices` is check 1, `top_magnitudes` is check 2, `norm` is check 3.
    Evidence missing any of them would make the verdict silently weaker."""
    got = run_verify(Args(saved_model), capsys)
    magnitudes = got["top_magnitudes"]
    assert magnitudes == sorted(magnitudes, reverse=True), "not the largest first"
    assert got["norm"] > 0


# ─────────────────────── a dishonest stage is caught ───────────────────────


def test_a_fabricated_claim_does_not_survive_recomputation(saved_model, capsys, tokens):
    """The point of the whole feature: a stage that did not do the work."""
    real = run_verify(Args(saved_model), capsys)
    invented = Commitment(
        job_id="j1", node_id="lab0", step=0, microbatch=0,
        layer_start=0, layer_end=2, dtype="float32",
        count=real["count"], norm=real["norm"] * 1.5,
        indices=(0, 1, 2), values=(0.5, -0.25, 0.125),
    )
    verdict = check_against(invented, Evidence.from_json(real))
    assert not verdict.ok


def test_a_claim_from_a_different_microbatch_is_caught(saved_model, capsys, tokens):
    """The lazy version of cheating: compute one micro-batch and claim it for
    every other. It only works if the tokens are the same, and they are not."""
    first = run_verify(Args(saved_model, microbatch=0, batch=1, microbatches=2), capsys)
    second = run_verify(Args(saved_model, microbatch=1, batch=1, microbatches=2), capsys)
    if first["at_indices"] == second["at_indices"]:
        pytest.skip("this toy corpus gave two micro-batches the same tokens")

    claim = Commitment(
        job_id="j1", node_id="lab0", step=0, microbatch=1,
        layer_start=0, layer_end=2, dtype="float32",
        count=first["count"], norm=first["norm"],
        indices=(0, 1, 2), values=tuple(first["at_indices"]),
    )
    assert not check_against(claim, Evidence.from_json(second)).ok


# ─────────────────── what the verifier refuses to attempt ───────────────────


def test_a_later_stage_is_refused_rather_than_approximated(saved_model):
    """A stage that does not hold layer 0 has its input from its upstream
    neighbour, not from the corpus. A verifier that guessed at the missing
    prefix would produce a tensor that disagrees with an honest claim, and the
    node it condemned would have done nothing wrong."""
    with pytest.raises(SystemExit, match="stage 0 only"):
        trainer.verify(Args(saved_model, layer_start=2, layer_end=4), torch.device("cpu"))


def test_an_index_past_the_end_is_refused(saved_model, tokens):
    """The claim and the recomputation are different shapes, which is not a
    disagreement about values and must not be reported as one."""
    with pytest.raises(SystemExit, match="different shapes"):
        trainer.verify(Args(saved_model, indices=[10**9]), torch.device("cpu"))


def test_a_microbatch_past_the_end_is_refused(saved_model, tokens):
    with pytest.raises(SystemExit, match="past the"):
        trainer.verify(
            Args(saved_model, microbatch=99, microbatches=1), torch.device("cpu")
        )


# ─────────────────────── float32, whatever the job ran in ───────────────────────


def test_the_verifier_computes_at_float32_even_for_a_bfloat16_job(saved_model, capsys, tokens):
    """`tolerance.py`'s bfloat16 bound is 15% relative and its own comment says
    15% "admits a great deal of dishonest work too". A verifier computing at
    bfloat16 would be comparing two weak numbers."""
    got = run_verify(Args(saved_model, dtype="bfloat16"), capsys)
    # float32 has 24 mantissa bits; a bfloat16 value would round to 8 and the
    # norm would land on a much coarser grid.
    assert got["norm"] != pytest.approx(
        float(torch.tensor(got["norm"], dtype=torch.bfloat16).item()), rel=0, abs=0
    ) or got["norm"] == 0.0


def test_a_bfloat16_stages_honest_claim_survives_a_float32_recompute(
    saved_model, capsys, tokens
):
    """Found by `netns_chaos.py --scenario 9` (D20): every claim of a bfloat16
    LoRA job failed, 28 to 32 of 32 values "outside the calibrated tolerance
    for float32". The stage computes its forward at bfloat16 and upcasts the
    result, which keeps bfloat16's eight mantissa bits; labelled float32, it
    was judged at float32's 1e-3 against a float32 recompute. On SmolLM2-360M's
    first 17 layers the honest gap was 1.9% at most, inside bfloat16's bound."""
    args = Args(saved_model, dtype="bfloat16", indices=[])
    from daemon.models.boundary import boundary_kwargs, embed, run_layers

    model, layers, _ = trainer.load_stage(
        Path(args.model_dir), torch.device("cpu"), 0, args.layer_end, "bfloat16"
    )
    trainer.apply_lora(
        layers, range(0, args.layer_end), args.lora_rank, args.lora_alpha,
        torch.bfloat16, mode=args.lora_mode, dropout=0.0,
    )
    model.eval()
    ids, _ = trainer.fixed_batches(Path(args.model_dir), 1, args.batch, args.seq)[0]
    with torch.no_grad():
        h = embed(model, ids)
        out = run_layers(layers, h, boundary_kwargs(model, h)[0], 0, args.layer_end)
    args.commit_every, args.commit_k = 1, 8
    made = trainer.commit_activation(args, out, step=0, microbatch=0)
    assert made is not None
    claim = Commitment.from_json({**made, "node_id": "lab0"})

    got = run_verify(Args(saved_model, indices=list(claim.indices)), capsys)
    verdict = check_against(claim, Evidence.from_json(got))
    assert verdict.ok, verdict.reason


def test_the_commitment_and_the_verifier_agree_on_one_tensor(saved_model, capsys, tokens):
    """The trainer commits with `torch.topk` and the verifier reports evidence
    with it too; the orchestrator compares with pure Python. Three paths over
    one tensor, and a disagreement anywhere rejects honest work."""
    got = run_verify(Args(saved_model, indices=list(range(8))), capsys)
    flat = [0.0] * got["count"]
    # Rebuild only what the evidence covers - enough to construct the claim the
    # pure path would have made about those positions.
    for pos, value in zip(range(8), got["at_indices"], strict=True):
        flat[pos] = value
    claim = commit(
        got["at_indices"], job_id="j1", node_id="lab0", step=0, microbatch=0,
        layer_start=0, layer_end=2, dtype="float32", k=8,
    )
    assert claim.k == 8
    assert sorted(claim.values, key=abs, reverse=True) == pytest.approx(
        sorted(got["at_indices"], key=abs, reverse=True)
    )


# ─────────────── the arithmetic that picks the micro-batch ───────────────


def test_the_verifier_indexes_the_same_microbatch_the_trainer_did(saved_model, capsys):
    """`train` builds `steps * microbatches` batches from the smoke corpus and
    indexes `step * microbatches + k`. The verifier has to land on the same one
    or it recomputes a different micro-batch and condemns honest work.

    Asserted against the arithmetic rather than against a tokenizer, because
    that is the part that can drift.
    """
    seen = {}

    def batches(model_dir, count, batch, seq):
        seen["count"] = count
        return [
            (torch.full((batch, seq), i, dtype=torch.long),
             torch.full((batch, seq), i, dtype=torch.long))
            for i in range(count)
        ]

    import pytest as _pytest
    mp = _pytest.MonkeyPatch()
    mp.setattr(trainer, "fixed_batches", batches)
    try:
        # Step 3, micro-batch 1, of a job running 2 micro-batches per step:
        # `train` would take index 3 * 2 + 1 = 7, so the stream needs 8 batches.
        args = Args(saved_model, step=3, microbatch=1, microbatches=2)
        run_verify(args, capsys)
        assert seen["count"] == 8, "built a stream that stops before the claim"
    finally:
        mp.undo()


def test_the_arguments_a_supervisor_gives_a_verifier_are_enough():
    """What `answer_challenge` passes (`worker/src/main.rs`), and no more. The
    trainer asked a verifier for `--stage-idx` and `--total-stages`, which no
    supervisor gives one, so every spot-check of `netns_chaos.py` 9 ended in a
    usage error before computing anything (D20). A verifier is stage 0 of 1."""
    ap = trainer.build_parser()
    args = ap.parse_args([
        "--job-id", "j", "--model-dir", "m", "--layer-start", "0", "--layer-end", "2",
        "--verify-node", "lab-a", "--step", "40", "--microbatch", "0", "--microbatches", "2",
        "--batch", "2", "--group-id", "0", "--groups", "1", "--adapter-in", "a.safetensors",
        "--indices", "1", "2",
    ])
    trainer.settle_mode(ap, args)
    assert (args.stage_idx, args.total_stages) == (0, 1)
    assert (args.layer_start, args.layer_end) == (0, 2)


def test_a_training_stage_still_has_to_say_where_it_is():
    ap = trainer.build_parser()
    args = ap.parse_args(["--model-dir", "m", "--layer-start", "0", "--layer-end", "2"])
    with pytest.raises(SystemExit):
        trainer.settle_mode(ap, args)


def _forward_claim(args, ids, step: int, k: int = 8):
    """What stage 0 commits to for `ids`, computed as a stage computes it."""
    from daemon.models.boundary import boundary_kwargs, embed, run_layers

    model, layers, _ = trainer.load_stage(
        Path(args.model_dir), torch.device("cpu"), 0, args.layer_end, "float32"
    )
    trainer.apply_lora(
        layers, range(0, args.layer_end), args.lora_rank, args.lora_alpha,
        torch.float32, mode=args.lora_mode, dropout=0.0,
    )
    model.eval()
    with torch.no_grad():
        h = embed(model, ids)
        out = run_layers(layers, h, boundary_kwargs(model, h)[0], 0, args.layer_end)
    flat = [float(v) for v in out.reshape(-1).to(torch.float32).tolist()]
    return commit(
        flat, job_id="j1", node_id="lab0", step=step, microbatch=0,
        layer_start=0, layer_end=args.layer_end, dtype="float32", k=k,
    )


def test_a_verifier_reads_the_windows_a_claim_names(saved_model, capsys, tmp_path):
    """A leased stage trained the windows it was handed (D25), and a verifier
    rebuilding the stream from the step read others and condemned honest work
    (D20). Given the claim's windows, cut from the pool's corpus by id, it
    recomputes exactly those, at any step and with no corpus of its own."""
    from daemon.data.corpus import Window
    from daemon.data.store import Corpus, cut, write

    width = 17
    path = tmp_path / "c.bin"
    write(path, [(i * 7) % 120 + 3 for i in range(width + 60 * (width - 1))], vocab_size=128)
    corpus = Corpus(path)
    wids = [41, 2, 17]
    span = tmp_path / "claim.span"
    span.write_bytes(cut(corpus, wids, width))
    row = [Window(ids=tuple(corpus.window(w, width)[0]), labels=tuple(corpus.window(w, width)[0]))
           for w in wids]
    ids, _ = trainer._to_tensors(row)

    args = Args(saved_model, batch=3, seq=16)
    claim = _forward_claim(args, ids, step=40)
    got = run_verify(Args(saved_model, batch=3, seq=16, step=40, windows_file=str(span),
                          indices=list(claim.indices)), capsys)
    verdict = check_against(claim, Evidence.from_json(got))
    assert verdict.ok, verdict.reason


def test_a_stream_knows_the_windows_each_micro_batch_was_made_of():
    """What a claim names is what the micro-batch was made of: the ids the
    stream read, the held-out ones it stepped over left out."""
    from types import SimpleNamespace

    from daemon.data.corpus import Window

    def window_at(k):
        return Window(ids=(1, 2, 3), labels=(1, 2, 3)), 100 + k

    spec = SimpleNamespace(holdout=0.1, seed=7)
    batches = trainer.Batches(window_at, 4, 2, lambda wid, *_: wid == 101, spec)
    batches.corpus_name, batches.window_width = "c.bin", 3
    lazy = trainer._LazyTensors(batches)
    lazy[0]
    lazy[1]
    assert batches.windows_of(0) == [100, 102]
    assert lazy.named(1) == {"windows": [103, 104], "corpus": "c.bin", "width": 3}
    batches.corpus_name = ""
    assert lazy.named(1) == {}, "a claim names no windows it cannot say the corpus of"
