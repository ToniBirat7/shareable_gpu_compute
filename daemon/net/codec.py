"""int8 at a pipeline boundary: half the bytes of bf16, a quarter of float32.

On Wi-Fi a pre-training pipeline is network-bound. `research/WIRED_LINKS.md`
§4 puts a 3-stage 1.7B run at 0.18-0.49 of its compute speed, and the wire
format is no longer what costs (D30: the codec is 42 us per 4 MB). What is
left is the number of bytes, and the only way to have fewer is to send less
precise ones.

**Why int8 with a scale per row, and nothing cleverer.** Bian et al. (2024,
arXiv 2401.07788) measured quantisation at a model-parallel boundary directly:
activations kept baseline quality down to 4 bits, gradients degraded below 6
and collapsed at 4, and error feedback did not help. TAH-Quant (2025, arXiv
2506.01352) reaches 3-4 bits on activations, but only with Hadamard rotations
and per-tile bit budgets. Eight bits in both directions is the point both
papers agree is safe, and it needs no state, no calibration and no change to
the model. `scripts/ops/bench_boundary.py` measures it on this project's
models before anything turns it on (D32).

**One scale per row of the last dimension** - per token for an activation,
per token for its gradient. A token's hidden vector is where the outliers
live: a few channels in a transformer's residual stream run 10-100x the rest,
so one scale for the whole tensor would spend most of its 256 levels on them
and round every other channel to zero. Per row, the overhead is one scale per
`hidden` values, 0.1% at h=2048.

**The frame is not changed.** An encoded tensor travels as two ordinary kind-4
tensors, `name` as int8 and `name~scale` in the original dtype, so the scale
also says what to decode back to. `decode` recognises the pair by name, so a
receiver needs no setting: whether to compress is only ever the sender's
choice, and a stage that sends plain tensors is read exactly as before.

**A tensor that is not finite is sent as it is.** A diverging run can produce
an Inf, and `wire.py` deliberately does not refuse one; quantising it would
turn it into NaNs and zeros and hide the divergence. Checking costs one
reduction the host copy synchronises on anyway.
"""

from __future__ import annotations

from typing import Any

SCALE = "~scale"
CODECS = ("none", "int8")

_LEVELS = 127     # symmetric: -127..127, so negating a value never overflows


def encode(tensors: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    """`tensors` with each of `names` replaced by its int8 values and scales.

    Only floating-point tensors are encoded; labels, positions and token ids
    pass through, because rounding an index is not compression.
    """
    import torch

    out: dict[str, Any] = {}
    for name, t in tensors.items():
        if name not in names or not t.is_floating_point() or t.dim() == 0:
            out[name] = t
            continue
        x = t.detach()
        absmax = x.abs().amax(dim=-1, keepdim=True).float()
        if not bool(torch.isfinite(absmax).all()):
            out[name] = t
            continue
        # Rounded to the wire dtype *before* it divides, so the receiver
        # multiplies by exactly the scale the sender divided by.
        scale = (absmax / _LEVELS).to(t.dtype)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        q = torch.round(x.float() / scale.float()).clamp_(-_LEVELS, _LEVELS)
        out[name] = q.to(torch.int8)
        out[name + SCALE] = scale
    return out


def decode(tensors: dict[str, Any], device: Any = None) -> dict[str, Any]:
    """Undo `encode`, and move every tensor to `device` on the way.

    Moved first and dequantised there, so the bytes that cross the PCIe bus are
    the int8 ones and the arithmetic runs on the GPU rather than the CPU that is
    also feeding the socket.
    """
    import torch

    out: dict[str, Any] = {}
    for name, t in tensors.items():
        if name.endswith(SCALE):
            continue
        t = t.to(device) if device is not None else t
        scale = tensors.get(name + SCALE)
        if scale is None:
            out[name] = t
            continue
        scale = scale.to(device) if device is not None else scale
        if t.dtype != torch.int8 or t.shape[:-1] != scale.shape[:-1]:
            from daemon.net.wire import WireError

            raise WireError(
                f"{name!r} is {t.dtype}{list(t.shape)} with a scale of "
                f"{list(scale.shape)}; not an int8 encoding"
            )
        out[name] = (t.float() * scale.float()).to(scale.dtype)
    return out
