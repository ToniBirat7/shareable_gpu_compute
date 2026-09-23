"""The vectorised outer step is the interpreted one, to the bit.

D28 moved the DiLoCo arithmetic from a Python loop to numpy because the loop was
97% of an outer step. The one thing that change must not do is move a single
weight: a job that started before it resumes after it, and its global weights
and momentum are carried across. So the loop is kept here, verbatim, as the
reference, and the vectorised kernels are compared against it byte for byte.
"""

from __future__ import annotations

import struct
from array import array

import numpy as np
import pytest

from daemon.models import diloco

MU = 0.9


def _ref_advance(theta, local, m, mu):
    """The loop as it was before D28."""
    updated = array("f", bytes(4 * len(theta)))
    squares = 0.0
    for i in range(len(theta)):
        pseudo = theta[i] - local[i]
        squares += pseudo * pseudo
        mi = mu * m[i] + pseudo
        m[i] = mi
        updated[i] = theta[i] - (diloco.OUTER_NESTEROV * mi + diloco.OUTER_GRADIENT * pseudo)
    return updated, squares


def _ref_bf16(values) -> bytes:
    words = array("I")
    words.frombytes(values.tobytes())
    out = array("H")
    for bits in words:
        if (bits & 0x7FFF0000) == 0x7F800000:
            out.append((bits >> 16) & 0xFFFF)
            continue
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFFFFFF
        out.append((rounded >> 16) & 0xFFFF)
    return out.tobytes()


def _ref_mean(parts):
    acc = array("f", bytes(4 * len(parts[0])))
    for part in parts:
        for i in range(len(acc)):
            acc[i] += part[i]
    for i in range(len(acc)):
        acc[i] /= len(parts)
    return acc


@pytest.fixture
def rng():
    return np.random.default_rng(20260923)


def test_the_outer_step_matches_the_loop_it_replaced(rng):
    n = 4099
    theta = rng.standard_normal(n).astype(np.float32)
    local = (theta + 1e-3 * rng.standard_normal(n)).astype(np.float32)
    m0 = (1e-3 * rng.standard_normal(n)).astype(np.float32)

    ref_m = array("f", m0.tobytes())
    ref_u, ref_sq = _ref_advance(array("f", theta.tobytes()), array("f", local.tobytes()),
                                 ref_m, MU)
    m = m0.copy()
    got_u, got_sq = diloco._advance(theta, local, m, MU)

    assert got_u.tobytes() == ref_u.tobytes()
    assert m.tobytes() == ref_m.tobytes()
    # The drift is a sum, and a pairwise sum is not a sequential one in the
    # last bits. It is reported, never fed back, so close is what it needs.
    assert got_sq == pytest.approx(ref_sq, rel=1e-12)


def test_the_mean_of_the_groups_matches_the_loop(rng):
    parts = [rng.standard_normal(3001).astype(np.float32) for _ in range(5)]
    ref = _ref_mean([array("f", p.tobytes()) for p in parts])
    acc = np.zeros(3001, dtype=np.float32)
    for p in parts:
        acc = diloco._accumulate(acc, p)
    assert diloco._mean(acc, len(parts)).tobytes() == ref.tobytes()


def test_rounding_to_bfloat16_matches_the_loop_including_the_edges(rng):
    edges = np.array([
        0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan,
        np.finfo(np.float32).max, np.finfo(np.float32).tiny, 1e-45,
        # Exactly half-way between two bf16 values, both parities.
        struct.unpack("<f", struct.pack("<I", 0x3F808000))[0],
        struct.unpack("<f", struct.pack("<I", 0x3F818000))[0],
        # Rounding that carries into the exponent.
        struct.unpack("<f", struct.pack("<I", 0x3FFFFFFF))[0],
    ], dtype=np.float32)
    values = np.concatenate([edges, rng.standard_normal(5000).astype(np.float32) * 1e3])
    assert diloco._narrow(values, "BF16") == _ref_bf16(array("f", values.tobytes()))


def test_widening_bfloat16_is_placing_the_bits_high(rng):
    halves = rng.integers(0, 1 << 16, size=2048, dtype=np.uint16)
    got = diloco._wide(halves.tobytes(), "BF16").view(np.uint32)
    assert (got == halves.astype(np.uint32) << 16).all()


def test_the_public_helpers_still_speak_array():
    """Callers outside the module - tests, the benchmark - build tensors with
    `array('f')`, and must not have to learn numpy to keep doing so."""
    blob = diloco.from_floats(array("f", [1.0, 2.5]), "BF16")
    back = diloco.to_floats(blob, "BF16")
    assert isinstance(back, array) and list(back) == [1.0, 2.5]
