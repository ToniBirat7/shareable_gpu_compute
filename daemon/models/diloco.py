"""DiLoCo outer sync: what makes a second data-parallel group worth having (#31).

D6 says 100 devices are ~10 groups of 10 stages, data-parallel across groups,
with DiLoCo-style outer sync between them. Everything except the outer sync was
built. Until now `grep -rn diloco` found a spike and two docstrings saying it is
not here.

**What that cost, precisely.** `corpus.shard()` gives group `g` every `G`-th
window, and the trainer calls it - so the groups already train *different* data.
But nothing all-reduces, so their adapters diverge, and `#12` picks one group and
discards the rest. A job at G=2 therefore trains on **half the corpus and throws
the other half away**. That is worse than the redundancy `#12` reports, and this
module is what turns it into data parallelism.

## The algorithm

DiLoCo, unchanged from the paper and from Spike 4 which validated it here:

    every H inner steps:
        pseudo-gradient   D = theta_outer - mean over groups of theta_g
        momentum          m = 0.9 * m + D
        outer update      theta_outer = theta_outer - (0.7 * m + 0.3 * D)
        every group is then reset to theta_outer

The outer step is Nesterov-momentum SGD on the pseudo-gradient. `0.7 * m + 0.3 *
D` is the Nesterov lookahead; plain momentum would use `m` alone and converges
measurably worse in the paper's ablation.

Spike 4 measured the whole thing: 2 groups x 2 stages tracked a single-process
baseline to within 0.68% of the distance travelled, with **15x less
coordination** than per-step sync.

## Averaged by parameter name, never by stage index

This is the part that is easy to get wrong and impossible to notice afterwards.

`topology._assign_layers` runs **once per group**, sized against each machine's
own free VRAM. Two groups on unlike hardware therefore split the model at
different places: stage 1 of group 0 may hold layers 9-27 while stage 1 of group
1 holds 12-30. Averaging the shards that arrived from "stage 1" would average
layer 9 against layer 12 - producing a file that loads perfectly, trains onward,
and is not the model anyone asked for.

PEFT's key convention already carries the layer:
`base_model.model.model.layers.{i}.{proj}.lora_{A,B}.weight`. Averaging by name
is therefore correct for any split, and needs no change to the planner and no
constraint on which machines may share a job. Heterogeneous groups are the point
of D16's anchoring, not an edge case.

## No torch, and no numpy either

The orchestrator has neither, for the reason `adapter.py` gives: the half of the
system that only moves bytes should not need a tensor library. So the arithmetic
here is stdlib.

That is cheaper than it sounds. **bfloat16 is the top 16 bits of float32** - not
a related format, the same bits truncated - so widening is a byte interleave and
`array('f')` does the sums at C speed. Narrowing back rounds to nearest even,
because truncating instead biases every value toward zero and does it *every*
outer step, which is a slow drift in one direction rather than noise.

A rank-8 adapter for an 8B model is about 1.86 MB, so an outer step is single
digit milliseconds of arithmetic against minutes of training. Nothing here needs
to be fast; it needs to be right, and to be readable by someone checking whether
it is.
"""

from __future__ import annotations

import struct
from array import array
from dataclasses import dataclass

from daemon.models.adapter import AdapterError, Tensor, read, write
from daemon.utils.logging import get_logger

log = get_logger(__name__)

# The outer optimiser, measured rather than adopted.
#
# The paper uses momentum 0.9, and Spike 10 says that is wrong for us. On a
# data-limited problem the degradation is monotonic in the momentum - 0.0 gives
# 0.0876 held-out, 0.3 gives 0.0882, 0.6 gives 0.1141, 0.9 gives 0.1811 - and
# plain averaging won at every sync interval (5, 10, 20, 40) and at every run
# length tried, including 400 outer steps. So this is not the "too few outer
# steps for momentum to warm up" story it first looked like.
#
# The likely reason, and it is a property of the workload rather than of the
# algorithm: with a small corpus the groups converge to *different* optima, so
# the pseudo-gradient is dominated by disagreement between them rather than by
# consistent progress in one direction. Momentum accumulates that disagreement
# and overshoots. DiLoCo was measured on LLM pre-training, where data is
# effectively unlimited, nothing overfits, and the pseudo-gradient really does
# point the same way for hundreds of outer steps. Fine-tuning a LoRA on a
# student's dataset is the opposite regime.
#
# **The evidence is one synthetic problem.** It is a rank-4 linear map, not a
# language model, and the mechanism above is an explanation rather than a
# measurement. A real multi-GPU run should check it; until then the conservative
# choice is the one that measured better rather than the one that is published.
#
# At momentum 0 this is exactly plain averaging: `m = D`, and
# `0.7 * D + 0.3 * D` is `D`, so the update lands on the groups' mean. The
# Nesterov machinery stays because turning it back on is then one constant.
OUTER_MOMENTUM = 0.0
OUTER_NESTEROV = 0.7
OUTER_GRADIENT = 0.3

# What this module knows how to average. Anything else is refused rather than
# guessed at: a dtype misread as another is not an error, it is different
# numbers.
SUPPORTED_DTYPES = ("BF16", "F32")


class SyncError(AdapterError):
    """The groups cannot be averaged into one set of weights."""


# ───────────────────────── float bytes, without numpy ─────────────────────────


def to_floats(data: bytes, dtype: str) -> array[float]:
    """Tensor bytes as an `array('f')`, whatever precision they arrived in."""
    if dtype == "F32":
        if len(data) % 4:
            raise SyncError(f"{len(data)} bytes is not a whole number of float32")
        out = array("f")
        out.frombytes(data)
        return out
    if dtype == "BF16":
        if len(data) % 2:
            raise SyncError(f"{len(data)} bytes is not a whole number of bfloat16")
        # bf16 is float32 with the low 16 bits of mantissa dropped, so widening
        # is placing each pair of bytes in the high half of a float32 and
        # leaving the low half zero. Little-endian: the high half is bytes 2-3.
        wide = bytearray(len(data) * 2)
        wide[2::4] = data[0::2]
        wide[3::4] = data[1::2]
        out = array("f")
        out.frombytes(bytes(wide))
        return out
    raise SyncError(f"cannot average {dtype}; expected one of {', '.join(SUPPORTED_DTYPES)}")


def from_floats(values: array[float], dtype: str) -> bytes:
    """The inverse, rounding to nearest even on the way down to bfloat16."""
    if dtype == "F32":
        return values.tobytes()
    if dtype != "BF16":
        raise SyncError(f"cannot write {dtype}")

    raw = values.tobytes()
    words = array("I")
    words.frombytes(raw)
    out = array("H")
    for bits in words:
        # Round to nearest, ties to even, on the 16 bits being discarded. The
        # cheap alternative is truncation, which always moves a value toward
        # zero - a bias, applied at every outer step, in the same direction
        # each time. Over hundreds of syncs that is drift, not noise.
        if (bits & 0x7FFF0000) == 0x7F800000:
            # Inf or NaN: the exponent is already saturated, and rounding the
            # mantissa here could turn an Inf into a NaN.
            out.append((bits >> 16) & 0xFFFF)
            continue
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFFFFFF
        out.append((rounded >> 16) & 0xFFFF)
    return out.tobytes()


def _finite(values: array[float]) -> bool:
    """Is every value a real number? One NaN from one group poisons the average
    for every group, at every future step, because the outer weights are fed
    back in. Worth one pass to refuse."""
    # NaN is the only value that is not equal to itself; the comparisons catch
    # the infinities.
    return all(v == v and v != float("inf") and v != float("-inf") for v in values)


# ───────────────────────────── the outer step ─────────────────────────────


@dataclass(frozen=True)
class Update:
    """One completed outer step: the new global weights, and what went into them."""

    blob: bytes
    groups: tuple[int, ...]
    tensors: int
    #: Root-mean-square of the pseudo-gradient, over every parameter - that is,
    #: how far the groups' *average* has moved away from the global weights
    #: since the last outer step.
    #:
    #: Not the spread between groups, which is a different number and the one
    #: the name first suggests: two groups either side of the global weights by
    #: the same distance disagree with each other and have a pseudo-gradient of
    #: zero. This is the quantity the outer optimiser actually steps along, so
    #: it is the one worth reporting - a run where it falls toward zero is one
    #: where the inner steps have stopped moving the average anywhere.
    drift: float


def average(shards: dict[int, list[bytes]]) -> dict[str, Tensor]:
    """Mean of every group's weights, keyed by parameter name.

    `shards` is group id -> that group's stage shards. A group contributes each
    parameter exactly once; a parameter appearing twice within one group means
    two of its stages claimed the same layer, which `merge()` also refuses and
    for the same reason - one set of weights would silently win.

    Every group must carry every parameter. A group missing a layer would drag
    that layer's average toward whatever the others hold by a factor of
    `(G-1)/G`, which is not an average of anything and is invisible in the
    output.
    """
    if not shards:
        raise SyncError("no groups to average")

    per_group: dict[int, dict[str, Tensor]] = {}
    for group_id, blobs in sorted(shards.items()):
        merged: dict[str, Tensor] = {}
        for blob in blobs:
            tensors, _ = read(blob)
            for t in tensors:
                if t.name in merged:
                    raise SyncError(
                        f"group {group_id} sent {t.name} from two stages; one set "
                        "of weights would silently win"
                    )
                merged[t.name] = t
        if not merged:
            raise SyncError(f"group {group_id} sent no weights")
        per_group[group_id] = merged

    groups = sorted(per_group)
    names = set(per_group[groups[0]])
    for g in groups[1:]:
        if set(per_group[g]) != names:
            missing = sorted(names - set(per_group[g]))
            extra = sorted(set(per_group[g]) - names)
            raise SyncError(
                f"group {g} does not hold the same parameters as group {groups[0]}: "
                + (f"missing {_first(missing)}; " if missing else "")
                + (f"unexpected {_first(extra)}" if extra else "")
                + " - averaging an incomplete group silently scales those weights down"
            )

    out: dict[str, Tensor] = {}
    n = len(groups)
    for name in sorted(names):
        first = per_group[groups[0]][name]
        total = to_floats(first.data, first.dtype)
        for g in groups[1:]:
            t = per_group[g][name]
            if t.dtype != first.dtype or t.shape != first.shape:
                raise SyncError(
                    f"{name}: group {g} has {t.dtype}{list(t.shape)} but group "
                    f"{groups[0]} has {first.dtype}{list(first.shape)}"
                )
            other = to_floats(t.data, t.dtype)
            for i, v in enumerate(other):
                total[i] += v
        for i in range(len(total)):
            total[i] /= n
        out[name] = Tensor(
            name=name, dtype=first.dtype, shape=first.shape,
            data=from_floats(total, first.dtype),
        )
    return out


def outer_step(
    outer: dict[str, Tensor],
    momentum: dict[str, array[float]],
    shards: dict[int, list[bytes]],
) -> tuple[dict[str, Tensor], dict[str, array[float]], float]:
    """One DiLoCo outer step. Returns the new outer weights, momentum and drift.

    `momentum` is carried across steps in float32 whatever the weights are.
    Keeping it at the weights' precision would quantise it on every step, and a
    momentum buffer is exactly the thing that must accumulate small values -
    rounding it to bfloat16 each time discards the contributions it exists to
    accumulate.
    """
    mean = average(shards)
    if set(mean) != set(outer):
        raise SyncError(
            "the groups' parameters do not match the global weights; a job whose "
            "adapter targets changed mid-run cannot be synced"
        )

    new_outer: dict[str, Tensor] = {}
    new_momentum: dict[str, array[float]] = {}
    squares = 0.0
    count = 0

    for name in sorted(outer):
        theta = to_floats(outer[name].data, outer[name].dtype)
        local = to_floats(mean[name].data, mean[name].dtype)
        prior = momentum.get(name)
        # Copied, never updated in place. Two callers depend on this being a
        # pure function: a step that raises part-way through must not leave the
        # caller's buffer half-advanced, and the caller that keeps the old
        # momentum to compare against the new one would otherwise be holding the
        # same object under two names.
        if prior is None or len(prior) != len(theta):
            m = array("f", bytes(4 * len(theta)))
        else:
            m = array("f", prior)

        updated = array("f", bytes(4 * len(theta)))
        for i in range(len(theta)):
            pseudo = theta[i] - local[i]
            squares += pseudo * pseudo
            mi = OUTER_MOMENTUM * m[i] + pseudo
            m[i] = mi
            updated[i] = theta[i] - (OUTER_NESTEROV * mi + OUTER_GRADIENT * pseudo)
        count += len(theta)

        if not _finite(updated):
            raise SyncError(
                f"{name}: the outer step produced a non-finite value. One group "
                "diverged, and applying this would spread that to every group."
            )
        new_momentum[name] = m
        new_outer[name] = Tensor(
            name=name, dtype=outer[name].dtype, shape=outer[name].shape,
            data=from_floats(updated, outer[name].dtype),
        )

    drift = (squares / count) ** 0.5 if count else 0.0
    return new_outer, new_momentum, drift


def apply(
    outer_blob: bytes,
    momentum_blob: bytes,
    shards: dict[int, list[bytes]],
) -> tuple[Update, bytes]:
    """The whole outer step over serialised state. Returns the update and the
    new momentum blob to store beside it.

    Serialised because the orchestrator has to survive a restart mid-job (that
    was v0.2.0's whole theme) and losing the momentum buffer silently changes
    the optimiser to plain SGD for the rest of the run.
    """
    outer, _ = read(outer_blob)
    outer_by_name = {t.name: t for t in outer}
    momentum = _read_momentum(momentum_blob) if momentum_blob else {}

    new_outer, new_momentum, drift = outer_step(outer_by_name, momentum, shards)
    blob = write(
        [new_outer[name] for name in sorted(new_outer)],
        metadata={"format": "pt"},
    )
    update = Update(
        blob=blob,
        groups=tuple(sorted(shards)),
        tensors=len(new_outer),
        drift=drift,
    )
    return update, _write_momentum(new_momentum)


def seed(shards: dict[int, list[bytes]]) -> bytes:
    """The starting global weights, for the first outer step.

    The mean of the groups rather than group 0's copy. Every group starts from
    the same seeded LoRA initialisation, so at the first sync these are near
    identical and it makes little difference - but only *near*, because the
    groups have already trained H steps by then, and picking one group would
    make an arbitrary choice load-bearing on the first step of every run.
    """
    mean = average(shards)
    return write([mean[name] for name in sorted(mean)], metadata={"format": "pt"})


def for_layers(
    blob: bytes, start: int, end: int, *, embedding: bool = False, head: bool = False,
) -> bytes:
    """The slice of the global weights a stage holding `[start, end)` needs.

    A stage is sent its own layers and no more. The alternative - handing every
    stage the whole adapter - multiplies the return traffic by the number of
    stages for no gain, and this is the direction that scales with G x P.

    `embedding` and `head` add back the tensors that belong to no block, for the
    one stage the plan says owns each. They default off because a LoRA run has
    none: D2 freezes the base, so the embedding is never trained and never
    averaged. A full-weight run trains it on exactly one stage, and that stage
    getting blocks back without it would leave every group carrying its own
    embedding against averaged blocks - two halves of a model drawn from
    different trajectories, which is worse than not syncing at all.
    """
    tensors, _ = read(blob)
    mine = [t for t in tensors if t.layer is not None and start <= t.layer < end]
    if embedding or head:
        for t in tensors:
            if t.layer is not None:
                continue
            # Mirrors the trainer's `_positional`, and exhaustively for the same
            # reason: a tensor matched by neither end is one no stage takes back
            # from the average, so it drifts away from the weights around it.
            is_embed = "embed" in t.name or "wte" in t.name
            if is_embed if embedding else (head and not is_embed):
                mine.append(t)
    if not mine:
        raise SyncError(f"the global weights hold nothing for layers [{start}, {end})")
    return write(mine, metadata={"format": "pt"})


# ────────────────────────── momentum, serialised ──────────────────────────
#
# Its own tiny format rather than safetensors: a momentum buffer is not a
# tensor anybody loads, it has no dtype question (always float32) and no shape
# question (always flat), and reusing the adapter format would put something in
# the store that looks loadable and is not.

_MOMENTUM_MAGIC = b"DSCPMOM1"


def _write_momentum(momentum: dict[str, array[float]]) -> bytes:
    parts = [_MOMENTUM_MAGIC, struct.pack("<I", len(momentum))]
    for name in sorted(momentum):
        raw = name.encode("utf-8")
        parts.append(struct.pack("<HI", len(raw), len(momentum[name])))
        parts.append(raw)
        parts.append(momentum[name].tobytes())
    return b"".join(parts)


def _read_momentum(blob: bytes) -> dict[str, array[float]]:
    if not blob.startswith(_MOMENTUM_MAGIC):
        raise SyncError("stored momentum has the wrong magic; it is not ours")
    pos = len(_MOMENTUM_MAGIC)
    (count,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    out: dict[str, array[float]] = {}
    for _ in range(count):
        name_len, values = struct.unpack_from("<HI", blob, pos)
        pos += 6
        name = blob[pos : pos + name_len].decode("utf-8")
        pos += name_len
        buf = array("f")
        buf.frombytes(blob[pos : pos + 4 * values])
        if len(buf) != values:
            raise SyncError(f"stored momentum for {name} is truncated")
        pos += 4 * values
        out[name] = buf
    return out


def _first(names: list[str], n: int = 3) -> str:
    """Name a few rather than all of them; a 36-layer mismatch is 500 names."""
    shown = ", ".join(names[:n])
    return shown if len(names) <= n else f"{shown} and {len(names) - n} more"
