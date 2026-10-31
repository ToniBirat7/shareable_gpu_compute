"""Unit tests for regression eval script (scripts/ops/regression_eval.py)."""

from __future__ import annotations

import pytest

from scripts.ops.regression_eval import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    GOLDEN_LOSSES,
    check_trajectory,
    run_micro_job,
)


def test_micro_job_runs_and_decreases_loss() -> None:
    pytest.importorskip("torch", reason="run with ./scripts/ops/test.sh --torch")
    pytest.importorskip("transformers", reason="run with ./scripts/ops/test.sh --torch")
    losses = run_micro_job("cpu", steps=5)
    assert len(losses) == 5
    # Step 1 loss should be greater than step 5 loss
    assert losses[0][1] > losses[-1][1]


def test_check_trajectory_passes_on_golden() -> None:
    # Build exact matching loss sequence
    losses = [(step, val) for step, val in sorted(GOLDEN_LOSSES.items())]
    passed, logs = check_trajectory(losses, GOLDEN_LOSSES, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    assert passed
    assert any("PASS: loss decreased" in log for log in logs)


def test_check_trajectory_fails_when_loss_does_not_decrease() -> None:
    # Flat loss curve
    flat_losses = [(step, 5.5) for step in sorted(GOLDEN_LOSSES)]
    passed, logs = check_trajectory(flat_losses, GOLDEN_LOSSES)
    assert not passed
    assert any("FAIL: loss dropped only" in log for log in logs)


def test_check_trajectory_fails_on_numerical_drift() -> None:
    # Loss that diverges by more than tolerance
    drifted_losses = [(step, val + 0.1) for step, val in sorted(GOLDEN_LOSSES.items())]
    passed, logs = check_trajectory(drifted_losses, GOLDEN_LOSSES, atol=1e-4, rtol=1e-3)
    assert not passed
    assert any("FAIL: step" in log for log in logs)
