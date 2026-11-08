"""int8 at a training boundary (D32): what `daemon/net/codec.py` promises.

That it halves the bytes, that the rounding is bounded per token rather than
per tensor, that anything which is not an activation or a gradient passes
untouched, and that it survives the real wire. Whether a run can see the
rounding is `scripts/ops/bench_boundary.py`'s question, not a unit test's.
"""

from __future__ import annotations

import socket

import pytest

torch = pytest.importorskip("torch")

from daemon.net import codec, wire  # noqa: E402
from daemon.net.channel import Channel  # noqa: E402


def _roundtrip(tensors, names=("h",)):
    return codec.decode(codec.encode(tensors, names))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_the_error_is_bounded_by_half_a_step_of_each_tokens_own_scale(dtype):
    x = torch.randn(2, 16, 64, dtype=dtype)
    back = _roundtrip({"h": x})["h"]
    assert back.dtype == dtype and back.shape == x.shape
    step = x.float().abs().amax(dim=-1, keepdim=True) / 127
    # Half a step from rounding, plus the scale's own rounding to the dtype
    # and, for float16, the decoded value's: half an ulp of the block's largest
    # value is 127 * 2^-11, about 0.062 of a step.
    slack = 0.5 + {torch.bfloat16: 0.51, torch.float16: 0.07}.get(dtype, 0.001)
    assert ((back.float() - x.float()).abs() <= step * slack).all()


def test_a_massive_activation_does_not_flatten_the_rest_of_its_token():
    """The defect per-token scaling had (2026-09-28). SmolLM2-1.7B's residual
    stream carries values of 41,216 beside ordinary ones near 1; one scale for
    the token rounded everything else in it to zero and cost +0.028 held-out
    loss. Per block, only the outlier's own 32 values share its scale."""
    x = torch.randn(4, 8, 256)
    x[0, 0, 7] = 40_000.0                    # one outlier, in one token
    back = _roundtrip({"h": x})["h"]
    rest = (back[0, 0, 32:] - x[0, 0, 32:]).norm() / x[0, 0, 32:].norm()
    assert rest < 0.01, "the other blocks of the outlier's own token were lost"
    assert abs(float(back[0, 0, 7]) - 40_000.0) < 40_000 / 127


def test_a_width_that_is_not_a_multiple_of_the_block_gets_one_scale_per_row():
    x = torch.randn(2, 3, 50)
    enc = codec.encode({"h": x}, ("h",))
    assert enc["h" + codec.SCALE].shape == (2, 3, 1)
    assert (codec.decode(enc)["h"] - x).abs().max() <= x.abs().max() / 127


def test_labels_positions_and_names_not_asked_for_pass_untouched():
    labels = torch.randint(0, 1000, (2, 16))
    other = torch.randn(3, 4)
    enc = codec.encode({"h": torch.randn(2, 16, 8), "labels": labels, "x": other}, ("h",))
    assert enc["labels"] is labels and enc["x"] is other
    assert enc["h"].dtype == torch.int8 and "h" + codec.SCALE in enc


def test_a_tensor_that_is_not_finite_is_sent_as_it_is():
    """A diverging run must be seen diverging, not quantised into zeros."""
    x = torch.randn(2, 4, 8)
    x[1, 2, 3] = float("inf")
    enc = codec.encode({"h": x}, ("h",))
    assert enc["h"] is x and len(enc) == 1


def test_a_float16_gradient_too_small_for_a_float16_scale_is_sent_as_it_is():
    """A float16 pipeline's gradients are small: a block whose largest value is
    under about 4e-6 has a scale float16 cannot hold, it rounded to zero, was
    replaced by one, and the whole block arrived as zeros; under about 8e-3 the
    scale was subnormal and lost its precision. Sent as it is, it arrives as
    float16 held it (D80, 2026-11-09: float16 crosses the wire since T29)."""
    x = (torch.randn(2, 4, 64) * 1e-6).to(torch.float16)
    assert x.abs().max() > 0
    enc = codec.encode({"t": x}, ("t",))
    assert enc["t"] is x and len(enc) == 1
    assert torch.equal(codec.decode(enc)["t"], x)
    # One tiny block among ordinary ones sends the whole tensor as it is: a
    # frame has one encoding per name.
    mixed = torch.randn(2, 4, 64).to(torch.float16)
    mixed[1, 2, :32] = 1e-6
    enc = codec.encode({"t": mixed}, ("t",))
    assert enc["t"] is mixed and torch.equal(codec.decode(enc)["t"], mixed)
    # Ordinary float16 values are still encoded.
    y = torch.randn(2, 4, 64).to(torch.float16)
    assert codec.encode({"t": y}, ("t",))["t"].dtype == torch.int8


def test_an_all_zero_token_decodes_to_zeros():
    x = torch.zeros(1, 3, 8)
    x[0, 1] = torch.randn(8)
    back = _roundtrip({"h": x})["h"]
    assert torch.equal(back[0, 0], torch.zeros(8)) and torch.equal(back[0, 2], torch.zeros(8))


def test_a_plain_frame_decodes_as_itself():
    """Receivers have no setting: a stage that sent nothing encoded is read
    exactly as it was before the codec existed."""
    h = torch.randn(2, 3, 4)
    assert codec.decode({"h": h})["h"] is h


def test_a_scale_that_does_not_fit_its_values_is_refused():
    enc = codec.encode({"h": torch.randn(2, 3, 4)}, ("h",))
    enc["h" + codec.SCALE] = torch.ones(5, 1)
    with pytest.raises(wire.WireError):
        codec.decode(enc)


def test_over_a_channel_it_is_about_half_the_bytes_of_bf16():
    a, b = socket.socketpair()
    ca, cb = Channel(a), Channel(b)
    try:
        h = torch.randn(4, 128, 512, dtype=torch.bfloat16)
        ca.send_tensors({"h": h})
        assert torch.equal(cb.recv_tensors("h")["h"], h)
        plain = cb.bytes_received
        ca.send_tensors(codec.encode({"h": h}, ("h",)))
        back = codec.decode(cb.recv_tensors("h"))["h"]
        encoded = cb.bytes_received - plain
        # 1 byte a value plus a 2-byte scale per 32, against 2 bytes a value.
        assert encoded < plain * 0.54
        assert (back.float() - h.float()).norm() / h.float().norm() < 0.01
    finally:
        ca.close()
        cb.close()


@pytest.mark.parametrize("scale", [
    torch.tensor(2.0),                                   # 0-d: `shape[-1]` raised IndexError
    torch.full((4, 1), 300, dtype=torch.int64),          # decoded as int64
    torch.full((4, 1), 300.0, dtype=torch.float64),      # decoded as float64
    torch.full((4, 1), 44, dtype=torch.uint8),           # 300 wrapped to 44, silently
])
def test_a_scale_that_is_not_one_is_refused_as_a_wire_error(scale):
    """The peer's scale decided the decoded dtype and was never checked, and a
    0-d one beside a 1-d tensor raised `IndexError` (wire review, 2026-11-08).
    Each is a crash or a wrong value on a stage that did nothing wrong."""
    h = torch.ones(4, 8, dtype=torch.int8) if scale.dim() else torch.ones(8, dtype=torch.int8)
    with pytest.raises(wire.WireError):
        codec.decode({"h": h, "h" + codec.SCALE: scale})
