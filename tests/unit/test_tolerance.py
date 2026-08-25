"""Tests for D14's tolerance comparison.

The property that matters is asymmetric. Letting an honest peer fail is the
expensive mistake: a heterogeneous pool is the whole point of the project, and
D14 exists because Spike 2b measured two honest CPUs disagreeing by 1.49e-08.
Letting a dishonest one pass costs credits. So these check both directions and
say which is which.
"""

from __future__ import annotations

import math

import pytest

from daemon.accounting.tolerance import (
    TOLERANCES,
    compare,
    required_rtol,
    tolerance_for,
)


def test_spike_2b_divergence_is_accepted():
    """1.49e-08 between an AMD Ryzen 5 6600H and an Intel i7-12700H, both
    honest. If this fails the pool rejects every heterogeneous node."""
    assert compare([1.0, 0.5], [1.0 + 1.49e-08, 0.5], "float32").agrees


def test_the_measured_cpu_versus_cuda_divergence_is_accepted():
    """2.15e-06 on an RTX 3060 against the same machine's CPU: 144x the
    cross-CPU figure, and the reason the defaults are not Spike 2b's."""
    assert compare([0.005258, 1.0], [0.005258 + 2.146e-06, 1.0], "float32").agrees


def test_a_wrong_answer_is_rejected():
    assert not compare([1.0], [1.5], "float32").agrees


def test_a_subtly_scaled_gradient_is_rejected():
    """The cheat worth catching: plausible-looking work scaled by a constant,
    which no amount of honest float reordering produces."""
    honest = [0.1, 0.2, 0.3, 0.4]
    scaled = [x * 1.01 for x in honest]
    assert not compare(scaled, honest, "float32").agrees


def test_every_element_must_pass_not_just_the_worst():
    """An earlier version compared the single largest absolute difference
    against its own basis. An element with a small basis and a moderate
    difference fails element-wise and never appears in that comparison."""
    a = [1.0, 1e-9]
    b = [1.0, 1.0]
    d = compare(a, b, "float32")
    assert d.violations == 1
    assert not d.agrees


def test_the_violation_count_is_reported_not_just_a_verdict():
    """Two elements out of sixteen thousand is a different situation from all of
    them, and a bare boolean cannot tell anyone which they have."""
    d = compare([1.0, 5.0, 3.0], [1.0, 1.0, 3.0], "float32")
    assert (d.violations, d.count) == (1, 3)


def test_bfloat16_is_looser_than_float32_because_the_format_is():
    a32, r32 = tolerance_for("float32")
    a16, r16 = tolerance_for("bfloat16")
    assert a16 > a32 and r16 > r32


def test_an_uncalibrated_precision_is_refused_not_defaulted():
    """A precision nobody has measured has no tolerance. Inventing one would be
    verifying against a number somebody made up."""
    with pytest.raises(ValueError, match="no calibrated tolerance"):
        tolerance_for("float8_e4m3")


def test_nothing_to_compare_is_not_agreement():
    """A verifier handed nothing has verified nothing."""
    with pytest.raises(ValueError, match="nothing to compare"):
        compare([], [], "float32")


def test_a_nan_is_a_broken_answer_not_a_distant_one():
    with pytest.raises(ValueError, match="non-finite"):
        compare([float("nan")], [1.0], "float32")


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError):
        compare([1.0, 2.0], [1.0], "float32")


# ───────────────────────── calibration ─────────────────────────


def test_required_rtol_is_the_smallest_that_would_admit_the_pair():
    """Relative to the reference, which is `b`: 0.02 apart on a value of 1.02
    is 1.96%, not 2%. The distinction matters when the number is going into a
    production tolerance."""
    a, b = [1.0, 2.0], [1.02, 2.0]
    need = required_rtol(a, b, atol=0.0)
    assert need == pytest.approx(0.02 / 1.02)
    assert compare(a, b, "bfloat16").agrees == (TOLERANCES["bfloat16"][1] >= need)


def test_a_difference_against_zero_cannot_be_covered_by_any_rtol():
    """Only atol can reach it, and if atol did not, widening the relative term
    forever will not either. Returning a finite number would send someone
    chasing a tolerance that does not exist."""
    assert math.isinf(required_rtol([1.0], [0.0], atol=0.5))


def test_a_pair_already_inside_atol_needs_no_rtol():
    assert required_rtol([1.0], [1.0 + 1e-9], atol=1e-6) == 0.0
