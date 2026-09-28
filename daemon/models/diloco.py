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

## numpy, and why it now has to be

This was stdlib, for the reason `adapter.py` gives: the half of the system that
only moves bytes should not need a tensor library. For a rank-8 adapter that was
right - single-digit milliseconds against minutes of training.

For D21's other workload it was the bottleneck. A full-weight outer step is one
pass per parameter per group, and O2 measured the interpreted loop at about
290 ns a parameter: **97% of a 108 s outer step at 362M**, 2.9% bytes, and about
660 s projected at 1.7B and three groups - longer than the training it
synchronises, with every trainer waiting on it. No cable shortens that. D29
records the reversal.

The arithmetic is unchanged to the bit. Each operation is done in float64 and
stored to float32 at exactly the points the loop stored to an `array('f')`,
because that loop did Python (double) arithmetic on float32 storage. Keeping the
rounding identical is what lets a job that started before this change resume
after it without its weights moving, and it is what the equivalence test checks.

**bfloat16 is the top 16 bits of float32** - not a related format, the same bits
truncated - so widening is a shift. Narrowing back rounds to nearest even,
because truncating instead biases every value toward zero and does it *every*
outer step, which is a slow drift in one direction rather than noise.
"""

from __future__ import annotations

import json
import re
import struct
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from daemon.models.adapter import AdapterError, Tensor, read, write
from daemon.models.merger import read_header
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

# Bytes per stored value, for seeking to one parameter's slice of a shard
# without reading the tensors around it.
_WIDTH = {"BF16": 2, "F32": 4}

# Bytes moved per read when slicing the global weights for one stage. The same
# 8 MB `merger.py` copies in, and for the same reason: a slice is bytes, not
# arithmetic, so the buffer is the only memory it needs.
_COPY = 8 * 1024 * 1024

# `layers.<n>.` anywhere in a parameter name. Matches both conventions - a
# full-weight `model.layers.3.mlp...` and an adapter's
# `base_model.model.model.layers.3...lora_A.weight`.
_LAYER_IN_NAME = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class SyncError(AdapterError):
    """The groups cannot be averaged into one set of weights."""


# ───────────────────────── float bytes ─────────────────────────


def _wide(data: bytes, dtype: str) -> np.ndarray:
    """Tensor bytes as a writable float32 array, whatever precision they arrived in."""
    if dtype == "F32":
        if len(data) % 4:
            raise SyncError(f"{len(data)} bytes is not a whole number of float32")
        return np.frombuffer(data, dtype="<f4").astype(np.float32)
    if dtype == "BF16":
        if len(data) % 2:
            raise SyncError(f"{len(data)} bytes is not a whole number of bfloat16")
        # bf16 is float32 with the low 16 bits of mantissa dropped, so widening
        # is placing each half-word in the high half of a word.
        return (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    raise SyncError(f"cannot average {dtype}; expected one of {', '.join(SUPPORTED_DTYPES)}")


def _narrow(values: np.ndarray, dtype: str) -> bytes:
    """The inverse, rounding to nearest even on the way down to bfloat16."""
    if dtype == "F32":
        return np.ascontiguousarray(values, dtype="<f4").tobytes()
    if dtype != "BF16":
        raise SyncError(f"cannot write {dtype}")
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    # Round to nearest, ties to even, on the 16 bits being discarded. The cheap
    # alternative is truncation, which always moves a value toward zero - a
    # bias, applied at every outer step, in the same direction each time. Over
    # hundreds of syncs that is drift, not noise. uint32 addition wraps, which
    # is the `& 0xFFFFFFFF` the scalar version needed.
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    # Inf or NaN: the exponent is already saturated, and rounding the mantissa
    # could turn an Inf into a NaN.
    special = (bits & np.uint32(0x7FFF0000)) == np.uint32(0x7F800000)
    return np.where(special, bits >> 16, rounded >> 16).astype("<u2").tobytes()


def to_floats(data: bytes, dtype: str) -> array[float]:
    """Tensor bytes as an `array('f')`, whatever precision they arrived in."""
    out = array("f")
    out.frombytes(_wide(data, dtype).tobytes())
    return out


def from_floats(values: array[float], dtype: str) -> bytes:
    """The inverse, rounding to nearest even on the way down to bfloat16."""
    return _narrow(np.frombuffer(values, dtype=np.float32), dtype)


def _finite(values: np.ndarray) -> bool:
    """Is every value a real number? One NaN from one group poisons the average
    for every group, at every future step, because the outer weights are fed
    back in. Worth one pass to refuse."""
    return bool(np.isfinite(values).all())


def _accumulate(total: np.ndarray, part: np.ndarray) -> np.ndarray:
    """`total + part`, rounded to float32 the way `total[i] += v` did."""
    return (total.astype(np.float64) + part.astype(np.float64)).astype(np.float32)


def _mean(total: np.ndarray, n: int) -> np.ndarray:
    return (total.astype(np.float64) / n).astype(np.float32)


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
        total = _wide(first.data, first.dtype)
        for g in groups[1:]:
            t = per_group[g][name]
            if t.dtype != first.dtype or t.shape != first.shape:
                raise SyncError(
                    f"{name}: group {g} has {t.dtype}{list(t.shape)} but group "
                    f"{groups[0]} has {first.dtype}{list(first.shape)}"
                )
            total = _accumulate(total, _wide(t.data, t.dtype))
        out[name] = Tensor(
            name=name, dtype=first.dtype, shape=first.shape,
            data=_narrow(_mean(total, n), first.dtype),
        )
    return out


def _advance(
    theta: np.ndarray, local: np.ndarray, m: np.ndarray,
    mu: float | None = None,
) -> tuple[np.ndarray, float]:
    """One Nesterov outer step over a run of values. Mutates `m` in place.

    Extracted so the streaming path and the in-memory one share it exactly.
    Two implementations of this arithmetic would differ subtly and the symptom
    would be a run that converges slightly worse, which nothing would attribute
    to a serialisation change. **`mu` therefore only has to be threaded here**,
    and there is no second copy for it to disagree with.

    **`None` and not `OUTER_MOMENTUM` as the default.** A default argument is
    evaluated once, when the function is defined, so writing the constant there
    freezes the value at import and quietly severs it from the module attribute
    everything else reads - including the tests that set it. The symptom would
    be a run that ignored its own configuration and converged slightly
    differently, which nothing would attribute to a signature change.
    """
    if mu is None:
        mu = OUTER_MOMENTUM
    # Float64 throughout, stored to float32 where the loop stored to `array('f')`
    # - `m` and `updated` - and not before: `updated` uses the double `mi`, not
    # the rounded `m`, exactly as the loop did.
    t = theta.astype(np.float64)
    pseudo = t - local.astype(np.float64)
    mi = mu * m.astype(np.float64) + pseudo
    m[:] = mi.astype(np.float32)
    updated = (t - (OUTER_NESTEROV * mi + OUTER_GRADIENT * pseudo)).astype(np.float32)
    return updated, float(np.dot(pseudo, pseudo))


def outer_step(
    outer: dict[str, Tensor],
    momentum: dict[str, array[float]],
    shards: dict[int, list[bytes]],
    mu: float | None = None,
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
        theta = _wide(outer[name].data, outer[name].dtype)
        local = _wide(mean[name].data, mean[name].dtype)
        prior = momentum.get(name)
        # Copied, never updated in place. Two callers depend on this being a
        # pure function: a step that raises part-way through must not leave the
        # caller's buffer half-advanced, and the caller that keeps the old
        # momentum to compare against the new one would otherwise be holding the
        # same object under two names.
        if prior is None or len(prior) != len(theta):
            m = np.zeros(len(theta), dtype=np.float32)
        else:
            m = np.frombuffer(prior, dtype=np.float32).copy()

        updated, sq = _advance(theta, local, m, mu)
        squares += sq
        count += len(theta)

        if not _finite(updated):
            raise SyncError(
                f"{name}: the outer step produced a non-finite value. One group "
                "diverged, and applying this would spread that to every group."
            )
        kept = array("f")
        kept.frombytes(m.tobytes())
        new_momentum[name] = kept
        new_outer[name] = Tensor(
            name=name, dtype=outer[name].dtype, shape=outer[name].shape,
            data=_narrow(updated, outer[name].dtype),
        )

    drift = (squares / count) ** 0.5 if count else 0.0
    return new_outer, new_momentum, drift


def apply(
    outer_blob: bytes,
    momentum_blob: bytes,
    shards: dict[int, list[bytes]],
    mu: float | None = None,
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

    new_outer, new_momentum, drift = outer_step(outer_by_name, momentum, shards, mu)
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


# How many float32 values are held at once, per buffer. Peak memory for a
# streamed outer step is about `(G + 3) * 4 * CHUNK_ELEMS` - roughly 25 MB at
# three groups - **whatever the model is**, because the chunk is taken inside a
# tensor rather than at its boundary.
#
# Per-*tensor* streaming is the tempting simplification and it is not enough:
# SmolLM2-135M's embedding is 56.6 MB in bf16, so the working copies come to
# 679 MB at G=3, and a 1-2B model's is several gigabytes on an orchestrator with
# 7 GB of RAM. The embedding is always the largest tensor and always the one
# that breaks it.
CHUNK_ELEMS = 1 << 20


@dataclass(frozen=True)
class _Where:
    """Where one parameter's bytes are, without having read them."""

    path: Path
    begin: int
    dtype: str
    shape: tuple[int, ...]
    count: int


def _index_shards(paths: list[Path]) -> dict[str, _Where]:
    """One group's parameters, located across the stage shards that hold them.

    A group contributes each parameter exactly once, for the reason `average`
    gives: two stages claiming one tensor means the layer ranges overlap and one
    set of weights would silently win.
    """
    out: dict[str, _Where] = {}
    for path in sorted(paths):
        for e in read_header(path)[0]:
            if e.name in out:
                raise SyncError(
                    f"{e.name} came from two stages of one group; one set of "
                    "weights would silently win"
                )
            width = _WIDTH.get(e.dtype)
            if width is None:
                raise SyncError(
                    f"{e.name} is {e.dtype}; only {', '.join(SUPPORTED_DTYPES)} "
                    "can be averaged"
                )
            out[e.name] = _Where(
                path=path, begin=e.begin, dtype=e.dtype,
                shape=tuple(e.shape), count=e.nbytes // width,
            )
    return out


def _read_chunk(where: _Where, start: int, n: int) -> np.ndarray:
    """`n` values of one parameter, from `start`, widened to float32."""
    width = _WIDTH[where.dtype]
    with where.path.open("rb") as fh:
        fh.seek(where.begin + start * width)
        raw = fh.read(n * width)
    if len(raw) != n * width:
        raise SyncError(f"{where.path.name} is truncated reading {where.begin}")
    return _wide(raw, where.dtype)


def apply_to(
    outer_path: Path,
    momentum_path: Path | None,
    shards: dict[int, list[Path]],
    out_weights: Path,
    out_momentum: Path,
    mu: float | None = None,
) -> tuple[int, float]:
    """One outer step, streamed. Returns `(tensors, drift)`.

    The same arithmetic as `apply` - both call `_advance` - over files rather
    than blobs. `apply` parses every group's whole model, the previous global
    weights and the momentum buffer into memory at once, which is four or five
    copies of the model: fine for a LoRA adapter of a few megabytes, and at
    D21's 1-2B it is tens of gigabytes on a machine with seven.

    Written to temporary names and renamed, so an interrupted step leaves the
    previous global weights in place rather than a short file with a valid
    header - which would load as a model and be a different one.
    """
    if not shards:
        raise SyncError("no groups to average")

    groups = {g: _index_shards(paths) for g, paths in sorted(shards.items())}
    names = sorted(next(iter(groups.values())))
    for g, idx in groups.items():
        if sorted(idx) != names:
            missing = sorted(set(names) ^ set(idx))
            raise SyncError(
                f"group {g} does not carry the same parameters as the others "
                f"({_first(missing)}); averaging it would drag those toward the "
                "rest by (G-1)/G, which is not an average of anything"
            )

    outer = _index_shards([outer_path])
    if sorted(outer) != names:
        raise SyncError(
            "the groups' parameters do not match the global weights; a job whose "
            "adapter targets changed mid-run cannot be synced"
        )
    # An empty file is "no momentum yet", which is what the first outer step
    # after a `seed` leaves behind - `apply` says the same with
    # `if momentum_blob else {}`. Reading it as a record stream fails on the
    # magic, which would make the second outer step of every run an error.
    prior = (
        _momentum_index(momentum_path)
        if momentum_path is not None
        and momentum_path.exists()
        and momentum_path.stat().st_size
        else {}
    )

    header, offset = {}, 0
    for name in names:
        w = outer[name]
        header[name] = {
            "dtype": w.dtype, "shape": list(w.shape),
            "data_offsets": [offset, offset + w.count * _WIDTH[w.dtype]],
        }
        offset += w.count * _WIDTH[w.dtype]
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)

    squares, count = 0.0, 0
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    w_tmp = out_weights.with_suffix(out_weights.suffix + ".partial")
    m_tmp = out_momentum.with_suffix(out_momentum.suffix + ".partial")
    with w_tmp.open("wb") as wf, m_tmp.open("wb") as mf:
        wf.write(struct.pack("<Q", len(raw)))
        wf.write(raw)
        mf.write(_MOMENTUM_MAGIC)
        mf.write(struct.pack("<I", len(names)))
        for name in names:
            w = outer[name]
            enc = name.encode("utf-8")
            mf.write(struct.pack("<HI", len(enc), w.count))
            mf.write(enc)
            have = prior.get(name)
            for start in range(0, w.count, CHUNK_ELEMS):
                n = min(CHUNK_ELEMS, w.count - start)
                theta = _read_chunk(w, start, n)
                local = np.zeros(n, dtype=np.float32)
                for idx in groups.values():
                    local = _accumulate(local, _read_chunk(idx[name], start, n))
                local = _mean(local, len(groups))
                # A momentum buffer whose length disagrees is one from a
                # different model; starting it at zero is what `outer_step`
                # does and is right for a parameter that has just appeared.
                m = (
                    _read_momentum_chunk(momentum_path, have, start, n)
                    if have is not None and have[1] == w.count
                    else np.zeros(n, dtype=np.float32)
                )
                updated, sq = _advance(theta, local, m, mu)
                squares += sq
                count += n
                if not _finite(updated):
                    raise SyncError(
                        f"{name}: the outer step produced a non-finite value. One "
                        "group diverged, and applying this would spread that to "
                        "every group."
                    )
                wf.write(_narrow(updated, w.dtype))
                mf.write(m.astype("<f4").tobytes())
    w_tmp.replace(out_weights)
    m_tmp.replace(out_momentum)
    return len(names), (squares / count) ** 0.5 if count else 0.0


def seed_to(shards: dict[int, list[Path]], out: Path) -> int:
    """The starting global weights, streamed. Returns the tensor count.

    The mean of the groups rather than group 0's copy, for the reason `seed`
    gives: they are near identical at the first sync but only *near*, having
    already trained H steps, and picking one would make an arbitrary choice
    load-bearing on the first step of every run.

    Streamed for the reason `apply_to` is. `average` builds every group's whole
    model as float32 arrays and the mean besides - on the live 135M run the
    first outer step took node-c from 1.1 GB to 4.0 GB of resident memory, and
    that is the *cheap* half of a step. At D21's 1-2B it is the whole machine.
    """
    if not shards:
        raise SyncError("no groups to average")
    groups = {g: _index_shards(paths) for g, paths in sorted(shards.items())}
    names = sorted(next(iter(groups.values())))
    for g, idx in groups.items():
        if sorted(idx) != names:
            raise SyncError(
                f"group {g} does not carry the same parameters as the others "
                f"({_first(sorted(set(names) ^ set(idx)))})"
            )

    first = groups[min(groups)]
    header, offset = {}, 0
    for name in names:
        w = first[name]
        header[name] = {
            "dtype": w.dtype, "shape": list(w.shape),
            "data_offsets": [offset, offset + w.count * _WIDTH[w.dtype]],
        }
        offset += w.count * _WIDTH[w.dtype]
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".partial")
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        for name in names:
            w = first[name]
            for start in range(0, w.count, CHUNK_ELEMS):
                n = min(CHUNK_ELEMS, w.count - start)
                acc = np.zeros(n, dtype=np.float32)
                for idx in groups.values():
                    acc = _accumulate(acc, _read_chunk(idx[name], start, n))
                fh.write(_narrow(_mean(acc, len(groups)), w.dtype))
    tmp.replace(out)
    return len(names)


def for_layers_to(
    weights: Path, out: Path, start: int, end: int, *,
    embedding: bool = False, head: bool = False,
) -> int:
    """`for_layers`, from a file to a file. Returns the tensor count.

    The last path on the orchestrator that held a whole model: `for_layers`
    parses the global weights to slice them, so serving one stage its share read
    every group's worth of parameters into memory. At 135M that is 269 MB per
    fetch and three stages fetch at once; at D21's 1-2B it is gigabytes, on a
    machine with seven.

    Copied a chunk at a time rather than parsed, because a slice needs no
    arithmetic - only the header says which bytes belong to whom.
    """
    entries, _ = read_header(weights)
    want = []
    for e in entries:
        m = _LAYER_IN_NAME.search(e.name)
        if m is not None:
            if start <= int(m.group(1)) < end:
                want.append(e)
            continue
        is_embed = "embed" in e.name or "wte" in e.name
        if is_embed if embedding else (head and not is_embed):
            want.append(e)
    if not want:
        raise SyncError(f"the global weights hold nothing for layers [{start}, {end})")

    header, offset = {}, 0
    for e in sorted(want, key=lambda x: x.name):
        header[e.name] = {
            "dtype": e.dtype, "shape": list(e.shape),
            "data_offsets": [offset, offset + e.nbytes],
        }
        offset += e.nbytes
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".partial")
    with weights.open("rb") as src, tmp.open("wb") as dst:
        dst.write(struct.pack("<Q", len(raw)))
        dst.write(raw)
        for e in sorted(want, key=lambda x: x.name):
            src.seek(e.begin)
            left = e.nbytes
            while left:
                block = src.read(min(_COPY, left))
                if not block:
                    raise SyncError(f"{weights.name} is truncated reading {e.name}")
                dst.write(block)
                left -= len(block)
    tmp.replace(out)
    return len(want)


def _momentum_index(path: Path) -> dict[str, tuple[int, int]]:
    """`name -> (byte offset of its float data, element count)`.

    The stored format is a run of records, so this is a scan of the headers
    only: it reads the names and skips the payloads rather than materialising a
    float per parameter, which for a 135M model is 538 MB of the thing this
    exists to avoid holding.
    """
    out: dict[str, tuple[int, int]] = {}
    with path.open("rb") as fh:
        if fh.read(len(_MOMENTUM_MAGIC)) != _MOMENTUM_MAGIC:
            raise SyncError("stored momentum has the wrong magic; it is not ours")
        (n,) = struct.unpack("<I", fh.read(4))
        for _ in range(n):
            name_len, values = struct.unpack("<HI", fh.read(6))
            name = fh.read(name_len).decode("utf-8")
            out[name] = (fh.tell(), values)
            fh.seek(4 * values, 1)
    return out


def _read_momentum_chunk(
    path: Path | None, where: tuple[int, int], start: int, n: int
) -> np.ndarray:
    assert path is not None
    with path.open("rb") as fh:
        fh.seek(where[0] + 4 * start)
        raw = fh.read(4 * n)
    if len(raw) != 4 * n:
        raise SyncError("stored momentum is truncated")
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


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


# ────────────────────────── Sprint H: staleness & direction ──────────────────────────

MAX_STALENESS = 4
DEFAULT_DAMPING_EXPONENT = 0.8
MIN_COSINE_ALIGNMENT = 0.0
_DIRECTION_MAGIC = b"DSCPDIR1"


def staleness_weight(staleness: int, exponent: float = DEFAULT_DAMPING_EXPONENT) -> float:
    """Polynomial damping w(s) = (1 + s)^(-exponent).

    A late update computed against older weights points somewhere the loss
    surface no longer is. Damping reduces its influence proportionally.
    """
    if staleness <= 0:
        return 1.0
    return float((1.0 + float(staleness)) ** (-exponent))


def direction_alignment(
    pseudo: dict[str, np.ndarray],
    mean_pseudo: dict[str, np.ndarray] | None,
) -> float:
    """Cosine similarity between pseudo-gradient and historical mean pseudo-gradient.

    If mean_pseudo is None or empty, returns 1.0 (no history to compare with).
    """
    if not mean_pseudo:
        return 1.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for name, a in pseudo.items():
        b = mean_pseudo.get(name)
        if b is not None and len(a) == len(b):
            af = a.astype(np.float64)
            bf = b.astype(np.float64)
            dot += float(np.dot(af, bf))
            norm_a += float(np.dot(af, af))
            norm_b += float(np.dot(bf, bf))
    denom = (norm_a * norm_b) ** 0.5
    if denom == 0.0:
        return 1.0
    return float(dot / denom)


def _write_direction(direction: dict[str, array[float]]) -> bytes:
    parts = [_DIRECTION_MAGIC, struct.pack("<I", len(direction))]
    for name in sorted(direction):
        raw = name.encode("utf-8")
        parts.append(struct.pack("<HI", len(raw), len(direction[name])))
        parts.append(raw)
        parts.append(direction[name].tobytes())
    return b"".join(parts)


def _read_direction(blob: bytes) -> dict[str, array[float]]:
    if not blob.startswith(_DIRECTION_MAGIC):
        raise SyncError("stored direction has the wrong magic; it is not ours")
    pos = len(_DIRECTION_MAGIC)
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
            raise SyncError(f"stored direction for {name} is truncated")
        pos += 4 * values
        out[name] = buf
    return out


def update_direction(
    current_direction: dict[str, array[float]] | None,
    pseudo: dict[str, np.ndarray],
    beta: float = 0.7,
) -> dict[str, array[float]]:
    """Update rolling pseudo-gradient mean with the pseudo-gradient of this step."""
    new_dir: dict[str, array[float]] = {}
    for name, p_vec in pseudo.items():
        prior = current_direction.get(name) if current_direction else None
        if prior is None or len(prior) != len(p_vec):
            updated = p_vec
        else:
            p_arr = np.frombuffer(prior, dtype=np.float32)
            updated = (beta * p_arr.astype(np.float64) + (1.0 - beta) * p_vec.astype(np.float64)).astype(np.float32)
        buf = array("f")
        buf.frombytes(updated.tobytes())
        new_dir[name] = buf
    return new_dir


def apply_late(
    outer_blob: bytes,
    late_shards: dict[int, list[bytes]],
    base_blob: bytes | None = None,
    direction_blob: bytes = b"",
    staleness: int = 1,
    exponent: float = DEFAULT_DAMPING_EXPONENT,
    min_cos: float = MIN_COSINE_ALIGNMENT,
) -> tuple[Update | None, bytes, bool, str, float, float]:
    """Merge a late group's update with staleness damping and direction gating.

    Returns:
        (update, new_direction_blob, accepted, reason, cos_sim, damping_weight)
    """
    if staleness > MAX_STALENESS:
        return (None, direction_blob, False, f"staleness {staleness} exceeds maximum {MAX_STALENESS}", 0.0, 0.0)

    late_mean = average(late_shards)
    outer_tensors, _ = read(outer_blob)
    outer_by_name = {t.name: t for t in outer_tensors}

    base_by_name = outer_by_name
    if base_blob:
        base_tensors, _ = read(base_blob)
        base_by_name = {t.name: t for t in base_tensors}

    if set(late_mean) != set(outer_by_name):
        raise SyncError("late group parameters do not match global weights")

    # 1. Compute pseudo-gradient against base weights
    pseudo_by_name: dict[str, np.ndarray] = {}
    for name in sorted(outer_by_name):
        theta_base = _wide(base_by_name[name].data, base_by_name[name].dtype)
        theta_late = _wide(late_mean[name].data, late_mean[name].dtype)
        pseudo_by_name[name] = (theta_base.astype(np.float64) - theta_late.astype(np.float64)).astype(np.float32)

    # 2. Check alignment with historical direction
    rolling_dir = _read_direction(direction_blob) if direction_blob else {}
    rolling_dir_np = {k: np.frombuffer(v, dtype=np.float32) for k, v in rolling_dir.items()}
    cos_sim = direction_alignment(pseudo_by_name, rolling_dir_np)

    if cos_sim < min_cos:
        return (
            None, direction_blob, False,
            f"pseudo-gradient anti-aligned (cos={cos_sim:.4f} < {min_cos})",
            cos_sim, 0.0,
        )

    # 3. Apply polynomial damping
    w = staleness_weight(staleness, exponent)
    new_outer: dict[str, Tensor] = {}
    for name in sorted(outer_by_name):
        theta_curr = _wide(outer_by_name[name].data, outer_by_name[name].dtype)
        p = pseudo_by_name[name]
        damped = (w * p.astype(np.float64)).astype(np.float32)
        updated = (theta_curr.astype(np.float64) - damped.astype(np.float64)).astype(np.float32)
        if not _finite(updated):
            raise SyncError(f"{name}: late merge produced non-finite values")
        new_outer[name] = Tensor(
            name=name, dtype=outer_by_name[name].dtype, shape=outer_by_name[name].shape,
            data=_narrow(updated, outer_by_name[name].dtype),
        )

    # 4. Update rolling direction
    new_dir = update_direction(rolling_dir, pseudo_by_name)
    new_dir_blob = _write_direction(new_dir)

    blob = write([new_outer[name] for name in sorted(new_outer)], metadata={"format": "pt"})
    update = Update(
        blob=blob,
        groups=tuple(sorted(late_shards)),
        tensors=len(new_outer),
        drift=float(w),
    )
    return (update, new_dir_blob, True, "merged", cos_sim, w)


def compute_direction_update(
    prior_weights: bytes | Path,
    new_weights: bytes | Path,
    direction_blob: bytes = b"",
) -> bytes:
    """Compute step pseudo-gradient between prior and new global weights, and update direction blob."""
    prior_raw = prior_weights.read_bytes() if isinstance(prior_weights, Path) else prior_weights
    new_raw = new_weights.read_bytes() if isinstance(new_weights, Path) else new_weights
    if not prior_raw or not new_raw:
        return direction_blob
    try:
        prior_tensors, _ = read(prior_raw)
        new_tensors, _ = read(new_raw)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not read weights to update direction", why=str(exc))
        return direction_blob
    prior_by_name = {t.name: t for t in prior_tensors}
    new_by_name = {t.name: t for t in new_tensors}

    pseudo: dict[str, np.ndarray] = {}
    for name in sorted(prior_by_name):
        if name in new_by_name:
            theta_prior = _wide(prior_by_name[name].data, prior_by_name[name].dtype)
            theta_new = _wide(new_by_name[name].data, new_by_name[name].dtype)
            pseudo[name] = (theta_prior.astype(np.float64) - theta_new.astype(np.float64)).astype(np.float32)

    rolling_dir = _read_direction(direction_blob) if direction_blob else {}
    new_dir = update_direction(rolling_dir, pseudo)
    return _write_direction(new_dir)

