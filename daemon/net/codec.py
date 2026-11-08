"""int8 at a pipeline boundary: half the bytes of bf16, a quarter of float32.

On Wi-Fi a pre-training pipeline is network-bound. `research/WIRED_LINKS.md`
§4 puts a 3-stage 1.7B run at 0.18-0.49 of its compute speed, and the wire
format is no longer what costs (D30: the codec is 42 us per 4 MB). What is
left is the number of bytes, and the only way to have fewer is to send less
precise ones.

**Why int8 with a scale per block, and nothing cleverer.** Bian et al. (2024,
arXiv 2401.07788) measured quantisation at a model-parallel boundary directly:
activations kept baseline quality down to 4 bits, gradients degraded below 6
and collapsed at 4, and error feedback did not help. TAH-Quant (2025, arXiv
2506.01352) reaches 3-4 bits on activations, but only with Hadamard rotations
and per-tile bit budgets. Eight bits in both directions is the point both
papers agree is safe, and it needs no state, no calibration and no change to
the model. `scripts/ops/bench_boundary.py` measures it on this project's
models before anything turns it on (D32).

**One scale per block of 32 values along the last dimension.** A trained
transformer's residual stream has "massive activations": a few channels of a
few tokens run to tens of thousands. Measured at the cuts of SmolLM2-1.7B the
largest was 41,216, and a typical token's largest value is about 60 times its
median. One scale per token spends the 256 levels on that one channel and
rounds the rest of the token to zero: +0.028 held-out loss on SmolLM2-1.7B at
four stages and +0.013 on SmolLM2-360M, before any training. Blocks of 32
confine an outlier to its block: -0.0000 and -0.0001, which is nothing. The
first measurement (D32, 135M from scratch) could not see this, because a young
model has not grown the outliers yet. The scales cost 2 bytes per 32 values,
so a bf16 boundary sends 1.0625 bytes a value instead of 2. A last dimension
that is not a multiple of 32 gets one scale per row.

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
BLOCK = 32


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
        h = x.shape[-1]
        block = BLOCK if h % BLOCK == 0 else h
        x = x.reshape(*x.shape[:-1], h // block, block)
        absmax = x.abs().amax(dim=-1, keepdim=True).float()
        if not bool(torch.isfinite(absmax).all()):
            out[name] = t
            continue
        # A scale the wire dtype holds only as a subnormal, or not at all, is
        # sent as the tensor itself. In float16 a block whose largest value is
        # under about 8e-3 had an imprecise scale, and under about 4e-6 one of
        # zero, replaced by one: the block arrived as zeros. bfloat16 and
        # float32 reach 1e-38, so only a float16 pipeline's gradients get here
        # (D80, 2026-11-09). One such block sends the whole tensor unencoded,
        # since a frame has one encoding per name, and gradients are small: a
        # float16 boundary with int8 asked for mostly sends float16. Correct,
        # at twice the bytes; bfloat16 was the faster precision on every card
        # measured, Turing included, and keeps the codec.
        if bool(((absmax > 0) & (absmax / _LEVELS < torch.finfo(t.dtype).tiny)).any()):
            out[name] = t
            continue
        # Rounded to the wire dtype *before* it divides, so the receiver
        # multiplies by exactly the scale the sender divided by.
        scale = (absmax / _LEVELS).to(t.dtype)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        q = torch.round(x.float() / scale.float()).clamp_(-_LEVELS, _LEVELS)
        out[name] = q.to(torch.int8).reshape(t.shape)
        out[name + SCALE] = scale.squeeze(-1)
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
        # The scale decides the dtype decoded to, so it is one `encode` makes:
        # a peer's int64 or float64 scale was a crash on this stage, a uint8
        # one a wrong value, and a 0-d one an `IndexError` (review, 2026-11-08).
        if (t.dtype != torch.int8 or t.dim() == 0 or scale.dim() == 0
                or scale.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                or t.shape[:-1] != scale.shape[:-1]
                or scale.shape[-1] == 0 or t.shape[-1] % scale.shape[-1]):
            from daemon.net.wire import WireError

            raise WireError(
                f"{name!r} is {t.dtype}{list(t.shape)} with a scale of "
                f"{list(scale.shape)}; not an int8 encoding"
            )
        blocks = scale.shape[-1]
        q = t.reshape(*t.shape[:-1], blocks, t.shape[-1] // blocks)
        out[name] = (q.float() * scale.float().unsqueeze(-1)).to(scale.dtype).reshape(t.shape)
    return out
