"""Collecting the thing a fine-tuning job exists to produce.

Until now a job produced a loss curve and nothing else. A student booked the
department's GPUs, watched a number go down, and was left with no model. The
adapter is the output; everything else is telemetry about making it.

Per D2's Petals ownership split, **workers hold frozen base layers and never
update them; the submitter owns the adapter weights.** So each stage trains
adapters only for the layers it holds, and the finished artefact is those shards
put back together in layer order and handed to whoever submitted the job.

The format is read and written here directly rather than through the
`safetensors` library. Three reasons, in order:

- `safetensors.torch` needs torch, and the orchestrator does not have it. That
  is the same constraint that made `daemon/net/wire.py` split in two, and the
  same answer: the half that only moves bytes should not need a tensor library.
- Merging disjoint shards is byte-slicing. Deserialising tensors to concatenate
  dictionaries and then reserialising them is work with no purpose.
- It makes the merge unit-testable in an image that has never installed torch,
  which is where every other bug in this repo's ML path went unnoticed.

The layout, from the specification: 8 bytes of little-endian length, that many
bytes of UTF-8 JSON header, then one contiguous byte buffer. Every entry in the
header carries `data_offsets` relative to the start of that buffer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

# A merged adapter for an 8B model at rank 8 is about 20 MB, which is what this
# was sized for. A **full-weight** shard is not: SmolLM2-135M at bfloat16 is
# 269 MB, so D21's own first workload missed the old 268 MB cap by one megabyte.
#
# Raised because the upload no longer buffers. `_stream_to_file` writes the body
# straight to disk a chunk at a time, so what the cap protects is now disk and
# the downstream readers, not the orchestrator's memory during the POST.
#
# **4 GB**, and what sets it is now disk rather than memory. Every path that
# once held a whole model streams: both uploads, the outer step, the seed, the
# artefact merge, the checkpoint freeze, and the per-stage slice a worker
# fetches. Peak on the orchestrator is a chunk, not a model.
#
# So the number is a disk budget. node-c has ~40 GB free and a job at G groups
# holds G shards, G sync shards, the global weights, the momentum at float32,
# and a resume point - call it 3G + 3 shard-sized files. At 4 GB and three
# groups that is ~48 GB, which is more than node-c has, so **the cap is not the
# only thing standing between a job and a full disk**: `provision` refuses below
# 12 GB free and nothing yet refuses a *job* on that basis. That is the next
# limit to hit, and it will be a disk-full error rather than an OOM.
#
# 4 GB reaches a ~2B model at bfloat16, which is the top of D21's pre-training
# band. Above that the shard is no longer the unit that binds.
MAX_ADAPTER_BYTES = 4 * 1024 * 1024 * 1024

# PEFT's key convention, which is what makes the output loadable by anyone else:
#   base_model.model.model.layers.{i}.self_attn.{target}.lora_{A,B}.weight
_KEY = re.compile(
    # The optional trailing part is Adam's moments, which are keyed off the same
    # tensor: `...lora_A.weight.exp_avg`. Letting them carry a layer index means
    # `merge()` assembles an optimiser checkpoint with exactly the overlap and
    # completeness guarantees it gives an adapter, rather than needing a second
    # implementation of both. An adapter file never has keys of this shape, so
    # nothing else changes.
    r"(?:^|\.)layers\.(\d+)\..*\.lora_(A|B)\.weight(?:\.\w+)?$"
)

# A full-weight shard (D21's `--mode pretrain`) has no `lora_` in it: the keys
# are the module paths the model itself reports, `model.layers.3.mlp.up_proj.weight`.
# Without this every such tensor answered `layer is None`, so `for_layers` found
# nothing for any range and returned 409 to every DiLoCo fetch of a pre-training
# run - after the upload and the averaging had both succeeded.
#
# Tried second, never first. Where the LoRA convention applies it is the more
# specific answer, and an adapter file's keys match both.
_WEIGHT_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class AdapterError(ValueError):
    """A shard that cannot be trusted to be part of the model it claims."""


@dataclass(frozen=True)
class Tensor:
    """One entry of a safetensors header, plus the bytes it points at."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data: bytes

    @property
    def layer(self) -> int | None:
        m = _KEY.search(self.name) or _WEIGHT_KEY.search(self.name)
        return int(m.group(1)) if m else None


def read(blob: bytes) -> tuple[list[Tensor], dict[str, str]]:
    """Parse a safetensors file. Raises rather than guessing on anything odd."""
    if len(blob) < 8:
        raise AdapterError("too short to be a safetensors file")
    n = int.from_bytes(blob[:8], "little")
    # Checked before slicing, not after: a corrupt length would otherwise be a
    # silent empty header rather than an error.
    if n <= 0 or 8 + n > len(blob):
        raise AdapterError(f"header length {n} does not fit in {len(blob)} bytes")
    try:
        header = json.loads(blob[8 : 8 + n].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AdapterError(f"header is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise AdapterError("header is not an object")

    body = blob[8 + n :]
    metadata = header.pop("__metadata__", {}) or {}
    if not isinstance(metadata, dict):
        raise AdapterError("__metadata__ is not an object")

    out: list[Tensor] = []
    for name, spec in header.items():
        try:
            begin, end = spec["data_offsets"]
            dtype, shape = spec["dtype"], tuple(spec["shape"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AdapterError(f"{name}: malformed header entry") from exc
        if not 0 <= begin <= end <= len(body):
            raise AdapterError(f"{name}: offsets [{begin}, {end}] fall outside the data")
        out.append(Tensor(name=name, dtype=dtype, shape=shape, data=body[begin:end]))
    return out, {str(k): str(v) for k, v in metadata.items()}


def write(tensors: list[Tensor], metadata: dict[str, str] | None = None) -> bytes:
    """Serialise back. Order is preserved, which keeps a merge reproducible."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    for t in tensors:
        header[t.name] = {
            "dtype": t.dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(t.data)],
        }
        offset += len(t.data)
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # The spec asks for 8-byte alignment of the data section. Nothing here reads
    # the tensors in place, but a consumer that memory-maps them will.
    pad = (-len(raw)) % 8
    raw += b" " * pad
    return len(raw).to_bytes(8, "little") + raw + b"".join(t.data for t in tensors)


# Metadata keys that survive a merge, by being unioned across the shards.
#
# Only the optimiser's scalars, and only because they are keyed by parameter
# while the shards hold disjoint parameters, so a union is exactly right. An
# adapter's own metadata is deliberately not merged: `base_model` from two
# shards is one value or a contradiction, never a union.
#
# Without this the merged resume copy carried the moments and not the step
# counts, so every recovery restored Adam's moments and corrected them for a
# history of zero steps. Found on hardware, where it first showed up as a
# crash: the merged file had no `__metadata__` at all.
MERGED_METADATA = ("scalars",)


def merge(shards: dict[str, bytes], num_layers: int) -> tuple[bytes, list[str]]:
    """Put the stage shards back together in layer order.

    Returns the merged file and any warnings about it.

    Two things are checked, and both are refusals rather than warnings, because
    both produce a file that loads perfectly and is a different model than the
    one that was trained:

    - **No layer may be claimed twice.** Two stages holding the same layer means
      the plan overlapped, and one of the two sets of weights would silently win.
    - **Every layer must be present.** A missing layer loads as the untouched
      base, so a partial adapter is not a partial result, it is a wrong one.
    """
    seen: dict[int, str] = {}
    collected: list[tuple[int, str, Tensor]] = []
    warnings: list[str] = []

    carried: dict[str, dict[str, Any]] = {key: {} for key in MERGED_METADATA}
    for node_id, blob in sorted(shards.items()):
        tensors, metadata = read(blob)
        for key in MERGED_METADATA:
            if key in metadata:
                try:
                    carried[key].update(json.loads(metadata[key]))
                except (json.JSONDecodeError, TypeError, ValueError):
                    warnings.append(f"{node_id}: {key} metadata is not an object")
        layers = {t.layer for t in tensors if t.layer is not None}
        for layer in sorted(layers):
            if layer in seen:
                raise AdapterError(
                    f"layer {layer} is in shards from both {seen[layer]} and {node_id}; "
                    "one set of weights would silently win"
                )
            seen[layer] = node_id
        for t in tensors:
            if t.layer is None:
                warnings.append(f"{node_id}: {t.name} has no layer index and was kept as is")
            collected.append((t.layer if t.layer is not None else -1, t.name, t))

    missing = sorted(set(range(num_layers)) - set(seen))
    if missing:
        raise AdapterError(
            f"no adapter weights for layer(s) {_summarise(missing)}; a partial adapter "
            "loads as the untouched base for those layers, which is a different model"
        )

    # Layer order, then name, so the same set of shards always produces the same
    # bytes. A reproducible artefact is worth the sort.
    collected.sort(key=lambda x: (x[0], x[1]))
    kept = {key: json.dumps(value) for key, value in carried.items() if value}
    return write([t for _, _, t in collected], kept or None), warnings


def _summarise(values: list[int]) -> str:
    """`0, 1, 2, 7` as `0-2, 7`. A 36-layer gap should not print 36 numbers."""
    if not values:
        return ""
    runs: list[tuple[int, int]] = [(values[0], values[0])]
    for v in values[1:]:
        if v == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], v)
        else:
            runs.append((v, v))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def peft_config(
    base_model: str, rank: int, alpha: int, targets: tuple[str, ...]
) -> dict[str, Any]:
    """The `adapter_config.json` that makes the file loadable by anyone else.

    Written to PEFT's schema deliberately. An adapter only this project can load
    is not an artefact a student can take anywhere, and the whole point of
    handing it back is that they can.
    """
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": list(targets),
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "modules_to_save": None,
        "init_lora_weights": True,
    }
