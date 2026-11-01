"""Unit tests for small-model evaluator (daemon/evals/evaluator.py)."""

from __future__ import annotations

import math
from typing import Any
from unittest.mock import MagicMock

import pytest

from daemon.evals.evaluator import (
    BenchmarkCounts,
    MicroEvalReport,
    chance_threshold,
    compute_perplexity,
    evaluate_benchmark,
    evaluate_problem,
    evaluate_question,
    load_micro_eval_questions,
    score_choice,
)


def test_load_micro_eval_questions() -> None:
    questions = load_micro_eval_questions()
    assert len(questions) == 100

    arc = [q for q in questions if q["benchmark"] == "arc_easy"]
    hella = [q for q in questions if q["benchmark"] == "hellaswag"]

    assert len(arc) == 50
    assert len(hella) == 50

    for q in questions:
        assert "id" in q
        assert "question" in q and len(q["question"]) > 0
        assert "choices" in q and len(q["choices"]) >= 2
        assert "answer" in q and 0 <= q["answer"] < len(q["choices"])
        assert "source" in q
        src = q["source"]
        assert isinstance(src, dict)
        assert src.get("dataset")
        assert src.get("split")
        assert src.get("row") is not None


def test_chance_threshold_and_evaluate_problem() -> None:
    # 4-choice, 50 items: p=0.25, SE=sqrt(0.1875/50) ~= 0.06124, p - 2*SE ~= 0.1275
    thresh_50 = chance_threshold(k_choices=4, n_items=50, se_mult=2.0)
    assert 0.127 < thresh_50 < 0.128

    # 4-choice, 100 items: p=0.25, SE=sqrt(0.1875/100) ~= 0.0433, p - 2*SE ~= 0.1634
    thresh_100 = chance_threshold(k_choices=4, n_items=100, se_mult=2.0)
    assert 0.163 < thresh_100 < 0.164

    # Normal evaluation metrics -> no problem
    report_ok = MicroEvalReport(
        correct=45,
        total=100,
        by_benchmark={
            "arc_easy": BenchmarkCounts(correct=25, total=50),
            "hellaswag": BenchmarkCounts(correct=20, total=50),
        },
    )
    assert evaluate_problem(eval_loss=2.0, perplexity=7.39, micro_eval=report_ok) == {}

    # Explicit diverged flag -> eval-diverged
    prob_flag = evaluate_problem(diverged=True)
    assert prob_flag["code"] == "eval-diverged"

    # Diverged loss (> 50.0) -> eval-diverged
    prob_loss = evaluate_problem(eval_loss=60.0)
    assert prob_loss["code"] == "eval-diverged"
    assert prob_loss["kind"] == "one-action"

    # Diverged loss (inf or nan) -> eval-diverged
    prob_inf = evaluate_problem(eval_loss=float("inf"))
    assert prob_inf["code"] == "eval-diverged"
    prob_nan = evaluate_problem(eval_loss=float("nan"))
    assert prob_nan["code"] == "eval-diverged"

    # Degraded accuracy below threshold (e.g. 5/50 = 0.10 < 0.1275) -> eval-degraded
    report_deg = MicroEvalReport(
        correct=10,
        total=100,
        by_benchmark={
            "arc_easy": BenchmarkCounts(correct=5, total=50),
            "hellaswag": BenchmarkCounts(correct=5, total=50),
        },
    )
    prob_deg = evaluate_problem(
        eval_loss=2.5,
        perplexity=12.0,
        micro_eval=report_deg,
    )
    assert prob_deg["code"] == "eval-degraded"
    assert prob_deg["kind"] == "one-action"


def test_score_choice_bpe_boundary_merge() -> None:
    """Verifies score_choice encodes context and continuation separately and concatenates IDs.

    With BPE, tokenizing prompt and completion together can cause cross-boundary character
    merges that shift token alignment. Separate encoding and ID concatenation guarantees
    the prompt is an exact prefix and completion token targets match prediction logits.
    """
    torch = pytest.importorskip("torch")

    class MergeMockTokenizer:
        """Simulates a BPE tokenizer where boundary merge occurs if tokenized jointly."""

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            clean = text.strip()
            if clean == "Question":
                return [1, 10]
            if clean == "Answer":
                return [20, 21]
            if text == " Answer":
                return [20, 21]
            # If naive joint encoding was used: cross-boundary merge shifts tokenization
            if "Question" in text and "Answer" in text:
                return [1, 99, 21]
            return [1] + [ord(c) for c in text]

    mock_tok = MergeMockTokenizer()
    mock_model = MagicMock()
    mock_model.parameters.return_value = iter([torch.empty(1)])

    captured_inputs: list[list[int]] = []

    def forward_fn(input_ids: Any) -> Any:
        captured_inputs.append(input_ids[0].tolist())
        seq_len = input_ids.shape[1]
        out = MagicMock()
        # Flat uniform logits
        out.logits = torch.zeros((1, seq_len, 256))
        return out

    mock_model.side_effect = forward_fn

    score = score_choice(mock_model, mock_tok, "Question", "Answer", alpha=1.0)
    assert score is not None
    assert not math.isinf(score)

    # Context [1, 10] + Continuation [20, 21] = [1, 10, 20, 21]
    assert len(captured_inputs) == 1
    assert captured_inputs[0] == [1, 10, 20, 21]


def test_score_choice_length_normalization() -> None:
    torch = pytest.importorskip("torch")

    # Mock tokenizer: tokens equal to characters / indices
    mock_tok = MagicMock()
    mock_tok.encode.side_effect = lambda text, add_special_tokens=True: [1] + [ord(c) for c in text]

    # Mock model returning uniform logits across vocabulary of 256
    mock_model = MagicMock()
    vocab_size = 256

    def forward_fn(input_ids: Any) -> Any:
        seq_len = input_ids.shape[1]
        out = MagicMock()
        # Flat logits: all zeros -> log_softmax is -ln(256) for each token
        out.logits = torch.zeros((1, seq_len, vocab_size))
        return out

    mock_model.side_effect = forward_fn
    mock_model.parameters.return_value = iter([torch.empty(1)])

    prompt = "Question?"
    choice_short = "A"  # 1 token
    choice_long = "ABCD"  # 4 tokens

    # With alpha=0.0 (no length normalization), longer answer has strictly more negative log prob
    score_short_unnorm = score_choice(mock_model, mock_tok, prompt, choice_short, alpha=0.0)
    score_long_unnorm = score_choice(mock_model, mock_tok, prompt, choice_long, alpha=0.0)
    assert score_long_unnorm < score_short_unnorm

    # With alpha=1.0 (standard length normalization), per-token uniform log prob produces identical scores
    score_short_norm = score_choice(mock_model, mock_tok, prompt, choice_short, alpha=1.0)
    score_long_norm = score_choice(mock_model, mock_tok, prompt, choice_long, alpha=1.0)
    assert math.isclose(score_short_norm, score_long_norm, rel_tol=1e-5)


def test_evaluate_question_and_benchmark() -> None:
    torch = pytest.importorskip("torch")

    mock_tok = MagicMock()
    mock_tok.encode.side_effect = lambda text, add_special_tokens=True: [1] + [ord(c) for c in text]

    # Model that prefers choice "Paris"
    mock_model = MagicMock()
    mock_model.parameters.return_value = iter([torch.empty(1)])

    def forward_fn(input_ids: Any) -> Any:
        seq_len = input_ids.shape[1]
        out = MagicMock()
        logits = torch.zeros((1, seq_len, 256))
        # Boost logit for token 'P'
        logits[:, :, ord("P")] += 10.0
        out.logits = logits
        return out

    mock_model.side_effect = forward_fn

    q = {
        "id": "test_001",
        "benchmark": "arc_easy",
        "question": "What is the capital of France?",
        "choices": ["London", "Berlin", "Paris", "Rome"],
        "answer": 2,
    }
    pred_idx, is_correct = evaluate_question(mock_model, mock_tok, q)
    assert pred_idx == 2
    assert is_correct is True

    summary = evaluate_benchmark(mock_model, mock_tok, [q])
    assert summary["total"] == 1
    assert summary["correct"] == 1
    assert summary["accuracy"] == 1.0
    assert "arc_easy" in summary["by_benchmark"]
    assert summary["by_benchmark"]["arc_easy"]["accuracy"] == 1.0


def test_compute_perplexity() -> None:
    torch = pytest.importorskip("torch")

    mock_tok = MagicMock()
    mock_tok.encode.return_value = [1, 10, 20, 30]

    mock_model = MagicMock()
    mock_model.parameters.return_value = iter([torch.empty(1)])

    out = MagicMock()
    out.loss = torch.tensor(2.0)
    mock_model.return_value = out

    loss, ppl = compute_perplexity(mock_model, mock_tok, "some text string")
    assert math.isclose(loss, 2.0, rel_tol=1e-4)
    assert math.isclose(ppl, math.exp(2.0), rel_tol=1e-4)


def test_fixed_bytes_exported_from_topology() -> None:
    from daemon.scheduler.topology import ModelProfile, fixed_bytes

    prof = ModelProfile(
        name="test-model",
        hidden_size=256,
        per_layer_bytes=(100, 100),
        per_layer_kv_bytes=(10, 10),
        embedding_bytes=50,
        lm_head_bytes=50,
    )
    b = fixed_bytes(prof, idx=0, last=0, tokens=128, loss_chunk=64, generate=True)
    assert b > 0


def test_eval_deadline_calculation() -> None:
    from daemon.node.workers import WorkerRegistry
    from daemon.scheduler.jobs import Job, JobQueue
    from daemon.scheduler.topology import ModelProfile

    prof = ModelProfile(
        name="test-model",
        hidden_size=256,
        per_layer_bytes=(100, 100),
        per_layer_kv_bytes=(10, 10),
        embedding_bytes=50,
        lm_head_bytes=50,
    )
    job = Job(
        job_id="test-job",
        model_name="test-model",
        profile=prof,
        eval_batches=4,
    )
    jq = JobQueue(WorkerRegistry())
    # Benchmark questions count dynamically + 120s load budget + 180s floor
    deadline_s = jq._eval_deadline_seconds(job, "node-1")
    assert deadline_s >= 180.0


def test_evaluator_heartbeat_draining_advances_evaluator_without_drop() -> None:
    import time

    from daemon.node.workers import WorkerRegistry, WorkerReport
    from daemon.scheduler.failure import NodeHealth
    from daemon.scheduler.jobs import Job, JobQueue, JobState
    from daemon.scheduler.topology import ModelProfile

    registry = WorkerRegistry()
    registry.register(WorkerReport(node_id="node-1", tier=1, vram_free_gb=16.0))
    registry.register(WorkerReport(node_id="node-2", tier=1, vram_free_gb=16.0))

    prof = ModelProfile(
        name="SmolLM2-135M",
        hidden_size=256,
        per_layer_bytes=(100, 100),
        per_layer_kv_bytes=(10, 10),
        embedding_bytes=50,
        lm_head_bytes=50,
    )

    jq = JobQueue(registry)
    job = Job(
        job_id="job-eval-drain",
        model_name="SmolLM2-135M",
        profile=prof,
        state=JobState.DONE,
        evaluator="node-1",
        eval_candidates=["node-1", "node-2"],
        evaluator_assigned_at=time.time(),
        eval_deadline=time.time() + 600.0,
    )
    jq._jobs[job.job_id] = job

    # 1. Healthy: status is HEALTHY -> no handover
    assert registry.detector.status("node-1") is NodeHealth.HEALTHY
    jq._check_evaluator_health(job)
    assert job.evaluator == "node-1"
    assert job.eval_candidates == ["node-1", "node-2"]

    # 2. Suspect: heartbeats delayed so status is SUSPECT -> waits within deadline
    now = time.monotonic()
    node_state = registry.detector._nodes["node-1"]
    node_state.last_seen = now - 85.0
    assert registry.detector.status("node-1") is NodeHealth.SUSPECT
    jq._check_evaluator_health(job)
    assert job.evaluator == "node-1"
    assert job.eval_candidates == ["node-1", "node-2"]

    # 3. Yielded: status is YIELDED -> waits within deadline
    registry.detector.set_yielded("node-1", True, reason="battery")
    assert registry.detector.status("node-1") is NodeHealth.YIELDED
    jq._check_evaluator_health(job)
    assert job.evaluator == "node-1"
    registry.detector.set_yielded("node-1", False)

    # 4. Heartbeats stopped: node-1 phi passes drain threshold -> status is DRAINING
    node_state.last_seen = now - 200.0
    assert registry.detector.status("node-1") is NodeHealth.DRAINING

    # Calling health check advances to fallback evaluator node-2
    jq._check_evaluator_health(job)
    assert job.evaluator == "node-2"
    assert job.eval_candidates == ["node-2"]

    # Crucially: node-1 was NOT dropped from registry (no drop() called)
    assert registry.report("node-1") is not None


def test_trainer_requires_stage_args_unless_eval() -> None:
    import sys
    from unittest.mock import patch

    trainer = pytest.importorskip("trainer", reason="run with ./scripts/ops/test.sh --torch")

    # 1. Missing stage args without --eval raises SystemExit (parser.error)
    with (
        patch.object(sys, "argv", ["trainer.py", "--model-dir", "/tmp", "--device", "cpu"]),
        pytest.raises(SystemExit),
    ):
        trainer.main()

    # 2. Stage range start >= end in load_stage raises SystemExit
    from pathlib import Path
    from unittest.mock import MagicMock

    import torch
    mock_model = MagicMock()
    with (
        patch("daemon.models.cache.touch"),
        patch.object(trainer, "find_decoder_layers", return_value=(None, [object()] * 4)),
        patch.object(trainer, "pin_attention"),
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model),
        patch.object(trainer, "_load_stage_streaming", return_value=None),
        pytest.raises(SystemExit, match=r"layers \[2:2\] outside a 4-layer model"),
    ):
        trainer.load_stage(Path("/tmp"), torch.device("cpu"), start=2, end=2, dtype="float32")

