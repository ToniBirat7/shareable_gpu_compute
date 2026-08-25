"""How different two honest peers' answers are allowed to be (D14).

D14 rejects hashing outright, and the reason is measured rather than theoretical.
Spike 2b ran the same computation on an AMD Ryzen 5 6600H and an Intel i7-12700H
and got gradients differing by up to **1.49e-08**, which is 0.125 ULP at
float32, while the same code on one machine was bit-exact. Different BLAS
microkernels and SIMD paths reorder floating-point reductions, and float addition
is not associative. **An honest peer on different hardware produces different
bits**, so a hash comparison would flag every heterogeneous node as a cheat, and
a heterogeneous pool is the entire point of this project.

So verification is a tolerance, and the tolerance has to be a measurement.
`scripts/ops/calibrate_tolerance.py` produces it; this module is what consumes
it, and what the calibration is calibrating.

The comparison is `|a - b| <= atol + rtol * |b|`, the same shape numpy and torch
use. Both terms are needed and they cover different failures: `rtol` scales with
magnitude, which is what floating-point error actually does, and `atol` keeps a
gradient that is legitimately near zero from failing a purely relative test.

**Defaults are a floor, not an answer.** They come from two consumer x86 CPUs at
float32, which is the mildest pairing anyone will actually hit: bf16 carries
eight mantissa bits against float32's twenty-four, and two different CUDA
architectures pick different reduction trees again. Calibrate against the
hardware you have, and treat a pool that has never been calibrated as unverified
rather than as verified by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Measured, not derived. `scripts/ops/calibrate_tolerance.py` on an RTX 3060
# (sm_86) against the same machine's x86 CPU, four decoder layers, 16384
# gradient elements:
#
#   float32   cpu vs cuda   max_abs 2.15e-06   needed rtol 3.98e-04
#   bfloat16  cpu vs cuda   max_abs 3.13e-02   needed rtol 7.20e-02
#
# The float32 figure is **144x** Spike 2b's cross-CPU 1.49e-08. Two consumer x86
# chips disagreeing is the mildest pairing there is; a GPU rearranges reductions
# far more aggressively than a CPU does, and D14's "expect more again across
# CUDA architectures" is now a number rather than an expectation.
#
# Each is roughly doubled, because a measured maximum from one pairing is a
# sample and not a bound.
FLOAT32_ATOL = 1.0e-06
FLOAT32_RTOL = 1.0e-03

# **Verification at bfloat16 is weak, and this is what that looks like.** Eight
# explicit mantissa bits leave about three decimal digits, so admitting honest
# CPU-vs-GPU disagreement takes a 15% relative tolerance, and a 15% tolerance
# admits a great deal of dishonest work too. A pool that cares about
# verification should spot-check at float32 even when it trains at bfloat16.
BFLOAT16_ATOL = 2.0e-02
BFLOAT16_RTOL = 1.5e-01

# Never measured. float16 has bfloat16's exponent range problem in reverse and
# nobody has run the harness on it, so this is bfloat16's figure scaled by the
# mantissa ratio and should be treated as a placeholder.
TOLERANCES: dict[str, tuple[float, float]] = {
    "float32": (FLOAT32_ATOL, FLOAT32_RTOL),
    "float16": (2.0e-03, 1.5e-02),
    "bfloat16": (BFLOAT16_ATOL, BFLOAT16_RTOL),
}


@dataclass(frozen=True)
class Divergence:
    """How far apart two answers were, and whether that is acceptable."""

    count: int
    max_abs: float
    max_rel: float
    atol: float
    rtol: float
    # How many elements failed the element-wise test, which is the only test
    # that means anything. An earlier version compared the single worst absolute
    # difference against its own basis, which is not the same thing at all: an
    # element with a small basis and a moderate difference fails element-wise
    # and never appears in that comparison.
    violations: int = 0

    @property
    def agrees(self) -> bool:
        return self.violations == 0

    def as_json(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "max_abs": self.max_abs,
            "max_rel": self.max_rel,
            "atol": self.atol,
            "rtol": self.rtol,
            "violations": self.violations,
            "agrees": self.agrees,
        }


def tolerance_for(dtype: str) -> tuple[float, float]:
    """The (atol, rtol) pair for a precision. Unknown precisions are refused.

    Refused rather than defaulted. A precision nobody has calibrated has no
    tolerance, and inventing one would be verifying against a number somebody
    made up.
    """
    if dtype not in TOLERANCES:
        raise ValueError(
            f"no calibrated tolerance for {dtype!r}; "
            f"known: {', '.join(sorted(TOLERANCES))}"
        )
    return TOLERANCES[dtype]


def required_rtol(a: list[float], b: list[float], atol: float) -> float:
    """The smallest rtol that would admit this pair, at a given atol.

    What a calibration run is actually for. A harness that only reports
    "outside the tolerance" leaves whoever ran it to work out the number by
    hand, and the number is the deliverable.
    """
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        d = abs(x - y) - atol
        scale = abs(y)
        if d <= 0:
            continue
        if scale == 0:
            # No relative term can cover a difference against zero. Only atol
            # can, and it did not, so this pair cannot be admitted by widening
            # rtol at all.
            return math.inf
        worst = max(worst, d / scale)
    return worst


def compare(a: list[float], b: list[float], dtype: str = "float32") -> Divergence:
    """Do two peers' answers agree closely enough to have come from honest work?

    Plain sequences of floats rather than tensors, so this is testable without
    torch and usable by the orchestrator, which does not have it.
    """
    if len(a) != len(b):
        raise ValueError(f"cannot compare {len(a)} values against {len(b)}")
    atol, rtol = tolerance_for(dtype)
    if not a:
        # No values is not agreement. A verifier handed nothing has verified
        # nothing, and returning "agrees" would let an empty answer pass.
        raise ValueError("nothing to compare")

    max_abs = 0.0
    max_rel = 0.0
    violations = 0
    for x, y in zip(a, b, strict=True):
        if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
            # A NaN never equals anything, including itself, so a tolerance
            # cannot express this. It is a broken answer, not a distant one.
            raise ValueError("cannot compare non-finite values")
        d = abs(x - y)
        scale = abs(y)
        max_abs = max(max_abs, d)
        if scale > 0:
            max_rel = max(max_rel, d / scale)
        # Element-wise, the way allclose does it. Every element has to pass;
        # a summary statistic passing says nothing about the ones that did not.
        if d > atol + rtol * scale:
            violations += 1
    return Divergence(
        count=len(a), max_abs=max_abs, max_rel=max_rel,
        atol=atol, rtol=rtol, violations=violations,
    )
