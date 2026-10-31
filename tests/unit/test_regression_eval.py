"""Unit tests for regression eval script (scripts/ops/regression_eval.py)."""

from __future__ import annotations

from scripts.ops.regression_eval import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    GOLDEN_EVAL_LOSSES,
    check_trajectory,
)


def test_check_trajectory_passes_on_golden() -> None:
    losses = [(g, s, val) for (g, s), val in sorted(GOLDEN_EVAL_LOSSES.items())]
    passed, logs = check_trajectory(losses, GOLDEN_EVAL_LOSSES, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    assert passed
    assert any("PASS: group 0 loss decreased" in log for log in logs)
    assert any("PASS: group 1 loss decreased" in log for log in logs)


def test_check_trajectory_fails_when_loss_does_not_decrease() -> None:
    # Loss for group 0 increases from step 3 to step 7
    flat_losses = [
        (0, 3, 5.40),
        (0, 7, 5.50),
        (1, 3, 5.48),
        (1, 7, 5.39),
    ]
    passed, logs = check_trajectory(flat_losses, GOLDEN_EVAL_LOSSES)
    assert not passed
    assert any("FAIL: group 0 loss did not decrease" in log for log in logs)


def test_check_trajectory_fails_on_numerical_drift() -> None:
    # Loss that diverges by more than tolerance
    drifted_losses = [(g, s, val + 0.1) for (g, s), val in sorted(GOLDEN_EVAL_LOSSES.items())]
    passed, logs = check_trajectory(drifted_losses, GOLDEN_EVAL_LOSSES, atol=1e-4, rtol=1e-3)
    assert not passed
    assert any("FAIL: group" in log for log in logs)


def test_check_trajectory_fails_on_missing_step() -> None:
    incomplete = [(0, 3, 5.51509), (1, 3, 5.48638)]
    passed, logs = check_trajectory(incomplete, GOLDEN_EVAL_LOSSES)
    assert not passed
    assert any("missing eval" in log for log in logs)
