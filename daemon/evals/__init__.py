"""Small-model evaluation and quality guards (D14, D21, docs/design/EVALS.md)."""

from daemon.evals.evaluator import (
    compute_perplexity,
    evaluate_benchmark,
    evaluate_question,
    load_micro_eval_questions,
    score_choice,
)

__all__ = [
    "compute_perplexity",
    "evaluate_benchmark",
    "evaluate_question",
    "load_micro_eval_questions",
    "score_choice",
]
