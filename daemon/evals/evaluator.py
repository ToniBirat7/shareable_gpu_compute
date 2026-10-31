"""Post-training evaluation and quality verification (D14, D21, docs/design/EVALS.md).

Evaluates trained models or adapters on:
1. Held-out perplexity (log-loss over unseen token windows).
2. Curated multiple-choice micro-benchmarks (ARC-Easy, HellaSwag, PIQA) via
   length-normalized log-likelihood scoring.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

BENCHMARK_PATH = Path(__file__).parent / "benchmarks" / "micro_eval.json"


def load_micro_eval_questions(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Loads curated micro-eval questions from JSON.

    Each question is a dictionary with:
        id: unique item identifier (e.g. "arc_001")
        benchmark: benchmark name ("arc_easy", "hellaswag", "piqa")
        question: question or context text prompt
        choices: candidate answer completion strings
        answer: 0-based integer index of ground-truth answer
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
    full_text = f"{prompt_clean} {completion_clean}"

    prompt_ids = tokenizer.encode(prompt_clean, add_special_tokens=True)
    full_ids = tokenizer.encode(full_text, add_special_tokens=True)

    # Number of tokens belonging strictly to completion
    prompt_len = len(prompt_ids)
    full_len = len(full_ids)
    num_completion_tokens = full_len - prompt_len

    if num_completion_tokens <= 0:
        return -float("inf")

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

        # Logits at index t-1 predict token at index t
        logits_slice = logits[0, prompt_len - 1 : full_len - 1, :]
        targets = input_ids[0, prompt_len:full_len]

        log_probs = torch.log_softmax(logits_slice, dim=-1)
        token_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        sum_log_prob = float(token_log_probs.sum().item())

    norm_factor = math.pow(num_completion_tokens, alpha) if alpha > 0.0 else 1.0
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
