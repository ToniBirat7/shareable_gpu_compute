"""Post-training evaluation and quality verification (D14, D21, docs/design/EVALS.md).

Evaluates trained models or adapters on:
1. Held-out perplexity (log-loss over unseen token windows).
2. Curated multiple-choice micro-benchmarks (ARC-Easy, HellaSwag) via
   length-normalized log-likelihood scoring.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

try:
    from pydantic import BaseModel, Field, model_validator
except ImportError:
    class BaseModel:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

        def model_dump(self) -> dict[str, Any]:
            return self.__dict__

    def Field(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        return kwargs.get("default")

    def model_validator(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        return lambda fn: fn

from daemon import problems

BENCHMARK_PATH = Path(__file__).parent / "benchmarks" / "micro_eval.json"

# Loss and perplexity divergence thresholds
DIVERGENCE_LOSS_THRESHOLD = 50.0
DIVERGENCE_PERPLEXITY_THRESHOLD = 10000.0


class BenchmarkCounts(BaseModel):
    correct: int = Field(ge=0, le=10000)
    total: int = Field(ge=0, le=10000)

    @model_validator(mode="after")
    def check_counts(self) -> BenchmarkCounts:
        if self.correct > self.total:
            raise ValueError(f"correct ({self.correct}) cannot exceed total ({self.total})")
        return self


class MicroEvalReport(BaseModel):
    correct: int = Field(ge=0, le=10000)
    total: int = Field(ge=0, le=10000)
    by_benchmark: dict[Literal["arc_easy", "hellaswag"], BenchmarkCounts] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_counts(self) -> MicroEvalReport:
        if self.correct > self.total:
            raise ValueError(f"correct ({self.correct}) cannot exceed total ({self.total})")
        return self


def chance_threshold(k_choices: int = 4, n_items: int = 50, se_mult: float = 2.0) -> float:
    """Statistical lower bound: chance expectation minus `se_mult` standard errors.

    Under random guessing on a k-choice task, accuracy follows Binomial(n, 1/k)/n.
    Performance falling below p - 2*SE indicates severe model degradation
    (e.g., collapsed representations, broken token mapping, or inverted logits),
    distinguishing true degradation from expected binomial sampling variance.
    """
    if n_items <= 0 or k_choices <= 0:
        return 0.0
    p = 1.0 / k_choices
    se = math.sqrt(p * (1.0 - p) / n_items)
    return max(0.0, p - se_mult * se)


def evaluate_problem(
    eval_loss: float | None = None,
    perplexity: float | None = None,
    micro_eval: MicroEvalReport | None = None,
    diverged: bool = False,
) -> dict[str, str]:
    """Determine if evaluation metrics indicate divergence or degradation."""
    if diverged:
        return problems.say("eval-diverged")

    if eval_loss is not None and (
        math.isnan(eval_loss) or math.isinf(eval_loss) or eval_loss > DIVERGENCE_LOSS_THRESHOLD
    ):
        return problems.say("eval-diverged")

    if perplexity is not None and (
        math.isnan(perplexity) or math.isinf(perplexity) or perplexity > DIVERGENCE_PERPLEXITY_THRESHOLD
    ):
        return problems.say("eval-diverged")

    if micro_eval is not None:
        # Check by_benchmark breakdowns (arc_easy, hellaswag)
        for _, bm in micro_eval.by_benchmark.items():
            if bm.total > 0:
                acc = bm.correct / bm.total
                if acc < chance_threshold(k_choices=4, n_items=bm.total, se_mult=2.0):
                    return problems.say("eval-degraded")

        # Check overall aggregate accuracy
        if micro_eval.total > 0:
            agg_acc = micro_eval.correct / micro_eval.total
            if agg_acc < chance_threshold(k_choices=4, n_items=micro_eval.total, se_mult=2.0):
                return problems.say("eval-degraded")

    return {}


def load_micro_eval_questions(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Loads curated micro-eval questions from JSON.

    Each question is a dictionary with:
        id: unique item identifier (e.g. "arc_easy/ACTAAP_2013_5_16")
        benchmark: benchmark name ("arc_easy", "hellaswag")
        question: question or context text prompt
        choices: candidate answer completion strings
        answer: 0-based integer index of ground-truth answer
        source: metadata indicating dataset provenance
    """
    target = Path(path) if path is not None else BENCHMARK_PATH
    if not target.is_file():
        raise FileNotFoundError(f"micro_eval questions not found at {target}")
    with open(target, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"expected list of questions in {target}, got {type(data)}")
    return data


def score_choice(
    model: Any,
    tokenizer: Any,
    prompt: str,
    completion: str,
    alpha: float = 1.0,
    device: Any = None,
) -> float:
    """Computes length-normalized log-likelihood of candidate completion given prompt.

    LL_norm(A_k | C) = (1 / |A_k|^alpha) * sum_{t=1}^{|A_k|} ln P(a_{k,t} | C, a_{k,<t})
    """
    import torch

    prompt_clean = prompt.strip()
    completion_clean = completion.strip()
    if not completion_clean:
        return -float("inf")

    # Encode context (prompt) with special tokens (BOS)
    context_ids = tokenizer.encode(prompt_clean, add_special_tokens=True)

    # Standard causal LM evaluation prefix whitespace: continuation starts with a space
    cont_text = f" {completion_clean}"

    # Encode continuation without special tokens to avoid spurious BOS tokens
    continuation_ids = tokenizer.encode(cont_text, add_special_tokens=False)

    continuation_len = len(continuation_ids)
    if continuation_len <= 0:
        return -float("inf")

    context_len = len(context_ids)
    if context_len <= 0:
        return -float("inf")

    # Concatenate context and continuation IDs directly so context is an exact prefix,
    # preventing cross-boundary BPE merge shifts (lm-evaluation-harness pattern)
    full_ids = list(context_ids) + list(continuation_ids)
    full_len = len(full_ids)

    dev = device
    if dev is None:
        try:
            dev = next(model.parameters()).device
        except Exception:
            dev = torch.device("cpu")

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=dev)

    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits  # (1, full_len, vocab_size)

        # Logit at index t-1 predicts token at index t.
        # Continuation tokens are at indices [context_len, full_len),
        # so predicting logits are at indices [context_len - 1, full_len - 1).
        logits_slice = logits[0, context_len - 1 : full_len - 1, :]
        targets = torch.tensor(continuation_ids, dtype=torch.long, device=dev)

        log_probs = torch.log_softmax(logits_slice, dim=-1)
        token_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        sum_log_prob = float(token_log_probs.sum().item())

    norm_factor = math.pow(continuation_len, alpha) if alpha > 0.0 else 1.0
    return sum_log_prob / norm_factor


def evaluate_question(
    model: Any,
    tokenizer: Any,
    question: dict[str, Any],
    alpha: float = 1.0,
    device: Any = None,
) -> tuple[int, bool]:
    """Scores all candidate choices for a question and returns (predicted_idx, is_correct)."""
    prompt = question["question"]
    choices = question["choices"]
    ground_truth = int(question["answer"])

    best_score = -float("inf")
    best_idx = 0

    for idx, choice in enumerate(choices):
        score = score_choice(model, tokenizer, prompt, choice, alpha=alpha, device=device)
        if score > best_score:
            best_score = score
            best_idx = idx

    return best_idx, best_idx == ground_truth


def evaluate_benchmark(
    model: Any,
    tokenizer: Any,
    questions: list[dict[str, Any]],
    alpha: float = 1.0,
    device: Any = None,
) -> dict[str, Any]:
    """Runs evaluation over a list of multiple-choice questions.

    Returns summary dictionary with total accuracy and per-benchmark breakdowns:
    {
        "accuracy": float,
        "correct": int,
        "total": int,
        "by_benchmark": {
            "arc_easy": {"accuracy": float, "correct": int, "total": int}, ...
        }
    }
    """
    total = len(questions)
    if total == 0:
        return {"accuracy": 0.0, "correct": 0, "total": 0, "by_benchmark": {}}

    total_correct = 0
    by_benchmark: dict[str, dict[str, int]] = {}

    for q in questions:
        bm = q.get("benchmark", "unknown")
        if bm not in by_benchmark:
            by_benchmark[bm] = {"correct": 0, "total": 0}
        by_benchmark[bm]["total"] += 1

        _, is_correct = evaluate_question(model, tokenizer, q, alpha=alpha, device=device)
        if is_correct:
            total_correct += 1
            by_benchmark[bm]["correct"] += 1

    summary: dict[str, Any] = {
        "accuracy": round(total_correct / total, 4),
        "correct": total_correct,
        "total": total,
        "by_benchmark": {},
    }
    for bm, counts in by_benchmark.items():
        c = counts["correct"]
        t = counts["total"]
        summary["by_benchmark"][bm] = {
            "accuracy": round(c / t, 4) if t > 0 else 0.0,
            "correct": c,
            "total": t,
        }

    return summary


def compute_perplexity(
    model: Any,
    tokenizer: Any,
    text: str,
    max_seq_len: int = 512,
    device: Any = None,
) -> tuple[float, float]:
    """Computes held-out cross-entropy loss and perplexity on unseen text.

    PPL = exp(cross_entropy_loss)
    Returns (loss, perplexity).
    """
    import torch

    tokens = tokenizer.encode(text, add_special_tokens=True)
    if len(tokens) < 2:
        return 0.0, 1.0

    if len(tokens) > max_seq_len:
        tokens = tokens[:max_seq_len]

    dev = device
    if dev is None:
        try:
            dev = next(model.parameters()).device
        except Exception:
            dev = torch.device("cpu")

    input_ids = torch.tensor([tokens], dtype=torch.long, device=dev)
    labels = input_ids.clone()

    with torch.no_grad():
        outputs = model(input_ids, labels=labels)
        loss = float(outputs.loss.item())

    ppl = math.exp(loss) if loss < 100.0 else float("inf")
    return round(loss, 5), round(ppl, 5)
