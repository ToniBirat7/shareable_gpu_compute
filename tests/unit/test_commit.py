"""Commitments, and what each of the three checks actually catches (#33, D14).

The tests that matter here are the **attacks**. A commitment scheme that only
accepts honest work is easy; the question is what it rejects, and each rejection
below corresponds to one of the three checks and to a specific way of not doing
the work.

The honest-disagreement tests matter just as much in the other direction. D14
rejects hashing because an honest peer on different hardware produces different
bits - Spike 2b measured 1.49e-08 between two consumer x86 chips, and Spike 8
measured 2.15e-06 between a CPU and an RTX 3060. A scheme that flagged those
would flag every heterogeneous node, and a heterogeneous pool is the project.

No torch. That is deliberate and it is the same split `adapter.py` and `wire.py`
already make: the orchestrator has to run this and does not have a tensor
library.
"""

from __future__ import annotations

import math
import random

import pytest

from daemon.accounting.commit import (
    DEFAULT_K,
    MAX_K,
    CommitError,
    Commitment,
    check,
    commit,
    l2,
)
from daemon.accounting.tolerance import FLOAT32_RTOL

WHERE = {
    "job_id": "j1", "node_id": "lab0", "step": 7, "microbatch": 2,
    "layer_start": 0, "layer_end": 4,
}


def activation(n: int = 512, seed: int = 1) -> list[float]:
    """Something shaped like a hidden state: mostly small, a few large."""
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def jitter(values: list[float], rel: float, seed: int = 99) -> list[float]:
    """The same answer computed on different hardware: every element moved by a
    little, proportionally, which is what a different reduction order does."""
    rng = random.Random(seed)
    return [v * (1.0 + rng.uniform(-rel, rel)) for v in values]


# ───────────────────── what an honest peer looks like ─────────────────────


def test_the_same_tensor_verifies_against_itself():
    flat = activation()
    assert check(commit(flat, **WHERE), flat).ok


def test_an_honest_peer_on_other_hardware_still_verifies():
    """The whole reason this is a tolerance and not a hash. Spike 8 measured
    2.15e-06 between a CPU and an RTX 3060 at float32; this is well inside the
    calibrated rtol and must pass."""
    flat = activation()
    claim = commit(flat, **WHERE)
    verdict = check(claim, jitter(flat, FLOAT32_RTOL / 10))
    assert verdict.ok, verdict.reason


def test_two_honest_peers_may_order_near_ties_differently():
    """The reason check 1 looks up the *prover's* indices rather than taking the
    verifier's own top-k. Two nearly-equal values can swap places between
    machines, and demanding the same index set would fail an honest peer for
    running on different hardware."""
    flat = activation()
    # Two elements as close as float32 can distinguish, at the top.
    flat[10] = 100.0
    flat[11] = 100.0 * (1 + 1e-9)
    claim = commit(flat, **WHERE)
    # On the verifier they land the other way round.
    other = list(flat)
    other[10], other[11] = flat[11], flat[10]
    assert check(claim, other).ok


def test_a_commitment_survives_a_round_trip_through_json():
    """It crosses HTTP from a machine the orchestrator does not control."""
    claim = commit(activation(), **WHERE)
    again = Commitment.from_json(claim.as_json())
    assert again == claim


# ───────────────────── check 1: the committed values ─────────────────────


def test_a_tensor_that_is_simply_different_is_rejected():
    flat = activation()
    claim = commit(flat, **WHERE)
    verdict = check(claim, activation(seed=2))
    assert not verdict.ok
    assert "outside the calibrated tolerance" in verdict.reason


def test_divergence_far_beyond_the_tolerance_is_rejected():
    flat = activation()
    claim = commit(flat, **WHERE)
    verdict = check(claim, jitter(flat, 0.5))
    assert not verdict.ok
    assert verdict.values is not None and verdict.values.violations > 0


# ───────── check 2: they have to be the largest, not just correct ─────────


def test_a_prover_that_chose_its_own_positions_is_rejected():
    """**The attack check 1 alone cannot see**, and the reason top-k is by
    magnitude rather than by the prover's choice.

    A lazy prover computes k elements carefully and commits to those. Every one
    of its committed values is right, so check 1 passes completely. What gives
    it away is that those values are not the tensor's largest.
    """
    flat = activation()
    honest = commit(flat, **WHERE)
    # Same tensor, but committed at k small positions instead of the top ones.
    smallest = sorted(range(len(flat)), key=lambda i: abs(flat[i]))[:honest.k]
    lazy = Commitment(
        **{**WHERE, "dtype": "float32"},
        count=len(flat), norm=honest.norm,
        indices=tuple(sorted(smallest)),
        values=tuple(flat[i] for i in sorted(smallest)),
    )

    verdict = check(lazy, flat)
    assert not verdict.ok
    assert "not this tensor's largest" in verdict.reason
    # And the values themselves were right, which is exactly the point.
    assert verdict.values is not None and verdict.values.agrees


def test_inflated_values_are_rejected_even_though_they_are_the_largest():
    """A prover claiming larger magnitudes than it computed fails check 1 first,
    but the magnitude check is what would catch it if the values happened to
    land at positions the verifier does not hold."""
    flat = activation()
    claim = commit(flat, **WHERE)
    inflated = Commitment(
        job_id=claim.job_id, node_id=claim.node_id, step=claim.step,
        microbatch=claim.microbatch, layer_start=claim.layer_start,
        layer_end=claim.layer_end, dtype=claim.dtype, count=claim.count,
        norm=claim.norm, indices=claim.indices,
        values=tuple(v * 2 for v in claim.values),
    )
    assert not check(inflated, flat).ok


# ───────── check 3: the part of the tensor nobody committed to ─────────


def test_a_tensor_that_agrees_at_k_positions_and_nowhere_else_is_rejected():
    """**The attack checks 1 and 2 cannot see.** A prover computes the k largest
    elements honestly and fills the rest with noise: every committed value is
    right and they really are the largest, so both earlier checks pass. The norm
    is a whole-tensor property and no partial computation produces it."""
    flat = activation()
    claim = commit(flat, **WHERE)

    forged = [0.0] * len(flat)
    for i in claim.indices:
        forged[i] = flat[i]
    # The rest is noise rather than zeros, so this is not simply a sparse
    # tensor - and *small* noise, deliberately. The first version of this test
    # used a wider spread than the real tensor, which pushed forged elements
    # above the committed ones and made check 2 fire first: it was asserting
    # that check 3 catches this while check 2 was doing the catching.
    rng = random.Random(5)
    kept = set(claim.indices)
    for i in range(len(forged)):
        if i not in kept:
            forged[i] = rng.gauss(0.0, 0.3)

    verdict = check(claim, forged)
    assert not verdict.ok
    assert "norm" in verdict.reason
    assert verdict.values is not None and verdict.values.agrees
    assert verdict.magnitudes is not None and verdict.magnitudes.agrees


def test_a_norm_within_the_tolerance_is_accepted():
    """It has to be relative and it has to be loose enough for honest float
    error, or check 3 would reject every heterogeneous peer on its own."""
    flat = activation()
    claim = commit(flat, **WHERE)
    verdict = check(claim, jitter(flat, FLOAT32_RTOL / 100))
    assert verdict.ok, verdict.reason


# ───────────────────── malformed, rather than dishonest ─────────────────────


def test_a_recomputation_of_a_different_shape_is_not_a_disagreement():
    """Answering a challenge with a different tensor is the wrong work, not
    distant work, and no tolerance can express it."""
    claim = commit(activation(), **WHERE)
    verdict = check(claim, activation(n=256))
    assert not verdict.ok
    assert "different tensor" in verdict.reason


def test_a_non_finite_recomputation_is_refused():
    flat = activation()
    claim = commit(flat, **WHERE)
    broken = list(flat)
    broken[0] = math.nan
    assert not check(claim, broken).ok


@pytest.mark.parametrize("bad", [
    {"indices": (), "values": ()},
    {"indices": (1, 1), "values": (0.5, 0.5)},
    {"indices": (0, 99999), "values": (0.5, 0.5)},
    {"indices": (0, 1), "values": (0.5,)},
    {"count": 0},
    {"values": (math.nan, 0.5), "indices": (0, 1)},
    {"norm": math.inf},
    {"dtype": "float8"},
])
def test_a_malformed_commitment_is_refused_at_the_door(bad):
    """These arrive over HTTP from machines the orchestrator does not control,
    so they are refused where they land rather than by whatever reads them next."""
    good = {
        **WHERE, "dtype": "float32", "count": 512, "norm": 1.0,
        "indices": (0, 1), "values": (0.5, 0.25),
    }
    with pytest.raises(CommitError):
        Commitment(**{**good, **bad}).validate()


def test_committing_to_nothing_is_refused():
    with pytest.raises(CommitError):
        commit([], **WHERE)
    with pytest.raises(CommitError):
        commit(activation(), k=0, **WHERE)


def test_k_is_clamped_to_the_tensor_rather_than_failing():
    """A tensor smaller than k is not an error - a small model has small
    boundaries - and a commitment to all of it is a complete one."""
    flat = activation(n=8)
    claim = commit(flat, k=DEFAULT_K, **WHERE)
    assert claim.k == 8
    assert check(claim, flat).ok


def test_an_absurd_k_is_refused_rather_than_truncated():
    """A commitment nobody could check is worse than none, because it looks like
    verification."""
    claim = commit(activation(n=MAX_K + 10), k=MAX_K, **WHERE)
    with pytest.raises(CommitError):
        Commitment(
            job_id="j", node_id="n", step=0, microbatch=0, layer_start=0,
            layer_end=1, dtype="float32", count=claim.count, norm=1.0,
            indices=tuple(range(MAX_K + 1)),
            values=tuple(0.0 for _ in range(MAX_K + 1)),
        ).validate()


# ───────────────────────── the summary itself ─────────────────────────


def test_the_norm_is_accumulated_without_losing_low_bits():
    """`math.fsum` rather than a running total: the number is compared against
    another machine's version of it, so the comparison should be measuring that
    machine's arithmetic and not ours."""
    values = [1e8] + [1.0] * 10000
    naive = math.sqrt(sum(v * v for v in values))
    assert l2(values) == pytest.approx(math.sqrt(math.fsum(v * v for v in values)))
    # Not a claim that naive is wrong here, only that we are not relying on it.
    assert abs(l2(values) - naive) < 1.0


def test_a_commitment_is_the_same_twice_on_one_machine():
    """The tie-break is the index, so nothing depends on sort stability or on
    dictionary order. A commitment that varied run to run could not be checked
    against a stored one at all."""
    flat = activation()
    flat[3] = flat[4] = 50.0     # an exact tie, at the top
    assert commit(flat, **WHERE) == commit(flat, **WHERE)


def test_bfloat16_uses_its_own_much_weaker_tolerance():
    """The issue is explicit that this is weak: eight mantissa bits need a 15%
    rtol to admit honest disagreement, and 15% admits a great deal of dishonest
    work. Worth a test so the number is visible rather than buried."""
    flat = activation()
    claim = commit(flat, dtype="bfloat16", **WHERE)
    # 10% off passes at bfloat16 and would be nowhere near passing at float32.
    assert check(claim, jitter(flat, 0.10, seed=3)).ok
    strict = commit(flat, dtype="float32", **WHERE)
    assert not check(strict, jitter(flat, 0.10, seed=3)).ok
