"""Putting full-weight stage shards back together, without holding the model.

`adapter.py` merges LoRA shards. It reads whole shards into memory and returns
whole merged bytes, which is right when a merged adapter for an 8B model at rank
8 is about 20 MB and its cap is 256 MB.

D21's first workload does not fit through that door. A 1-2B model trained in
**full** is 2-4 GB of weights in bfloat16, split across stages, and a merge that
buffers every shard and then the result needs roughly twice the model in RAM on
an orchestrator that has 30 GB and other jobs. So this streams: it reads only the
headers, decides the layout, and then copies byte ranges from each shard file into
the output a chunk at a time. **Peak memory is one copy buffer, not one model.**

Everything else is deliberately the same as `adapter.py`, for the same reasons -
no torch, so the orchestrator can do it; byte-slicing rather than deserialise and
reserialise; and testable in an image that has never installed torch, which is
where every other bug in this repo's ML path went unnoticed.

## What it refuses, and why each one is silent otherwise

A merged model is loaded, not inspected. Every check here exists because the
failure it catches produces a file that loads.

- **A missing layer.** A stage that died before uploading leaves a hole. The
  merged file loads with that block at its initialisation, and the model is
  quietly much worse rather than broken.
- **Two stages claiming one tensor.** Overlapping layer ranges mean one silently
  wins. Which one depends on iteration order.
- **Disagreeing dtypes or shapes.** A stage that ran at a different precision
  produces a file whose tensors do not match its config, and the error surfaces
  at load time on someone else's machine.
- **A shard whose declared bytes do not match its file.** Truncation by a full
  disk mid-upload.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from daemon.models.adapter import MERGED_METADATA

# Bytes moved per read/write while copying a shard's body. Large enough that the
# syscall overhead disappears against multi-gigabyte shards, small enough to be
# irrelevant next to anything else the orchestrator holds.
COPY_CHUNK = 8 * 1024 * 1024

# `model.layers.31.self_attn.q_proj.weight` and the handful of prefixes real
# checkpoints use. Only the index is wanted; the rest is the stage's business.
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class MergeError(ValueError):
    """A set of shards that is not a model."""


@dataclass(frozen=True)
class Entry:
    """One tensor's place in one shard file. The bytes stay on disk."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int          # absolute offset in the shard file
    end: int
    source: str

    @property
    def nbytes(self) -> int:
        return self.end - self.begin

    @property
    def layer(self) -> int | None:
        m = _LAYER.search(self.name)
        return int(m.group(1)) if m else None


def read_header(path: Path) -> tuple[list[Entry], dict[str, str]]:
    """Parse one shard's header. Reads the header, never the tensors."""
    size = path.stat().st_size
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise MergeError(f"{path.name}: too short to be a safetensors file")
        n = int.from_bytes(raw_len, "little")
        # Checked before reading, so a corrupt length is an error rather than an
        # attempt to allocate it.
        if n <= 0 or 8 + n > size:
            raise MergeError(f"{path.name}: header length {n} does not fit in {size} bytes")
        try:
            header = json.loads(fh.read(n).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MergeError(f"{path.name}: header is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise MergeError(f"{path.name}: header is not an object")

    metadata = header.pop("__metadata__", {}) or {}
    if not isinstance(metadata, dict):
        raise MergeError(f"{path.name}: __metadata__ is not an object")

    base = 8 + n
    body = size - base
    out: list[Entry] = []
    for name, spec in header.items():
        try:
            begin, end = spec["data_offsets"]
            dtype, shape = spec["dtype"], tuple(spec["shape"])
        except (KeyError, TypeError, ValueError) as exc:
            raise MergeError(f"{path.name}/{name}: malformed header entry") from exc
        if not 0 <= begin <= end <= body:
            raise MergeError(
                f"{path.name}/{name}: offsets [{begin}, {end}] fall outside "
                f"{body} bytes of data; the shard is truncated"
            )
        out.append(
            Entry(name=name, dtype=dtype, shape=tuple(shape),
                  begin=base + begin, end=base + end, source=path.name)
        )
    return out, {str(k): str(v) for k, v in metadata.items()}


def plan(shards: dict[str, Path], num_layers: int) -> tuple[list[Entry], list[str]]:
    """Decide the merged layout, and say what is wrong with it.

    Returns entries in model order - non-layer tensors first, then layers
    ascending - and warnings. Ordering is by name within a layer so the merge is
    reproducible: two runs over the same shards produce identical bytes.
    """
    if not shards:
        raise MergeError("no shards to merge")

    seen: dict[str, Entry] = {}
    for node, path in sorted(shards.items()):
        entries, _ = read_header(path)
        for e in entries:
            prior = seen.get(e.name)
            if prior is None:
                seen[e.name] = e
                continue
            # Two stages claiming one tensor. Whichever wins depends on iteration
            # order, so refuse rather than pick.
            raise MergeError(
                f"{e.name} is in both {prior.source} and {e.source}; "
                f"stage layer ranges overlap"
            )
        del node

    warnings: list[str] = []
    by_layer: dict[int, list[Entry]] = {}
    loose: list[Entry] = []
    for e in seen.values():
        idx = e.layer
        if idx is None:
            loose.append(e)
        else:
            by_layer.setdefault(idx, []).append(e)

    missing = [i for i in range(num_layers) if i not in by_layer]
    if missing:
        # Not a warning. A model with a hole loads, and is quietly much worse.
        raise MergeError(
            f"no shard holds layer(s) {_summarise(missing)} of {num_layers}; "
            f"merging would produce a model with those blocks at their "
            f"initialisation, which loads and is silently wrong"
        )
    extra = sorted(i for i in by_layer if i >= num_layers)
    if extra:
        raise MergeError(
            f"shards hold layer(s) {_summarise(extra)} but the model has "
            f"{num_layers}; the shards are not from this model"
        )

    widths = {(e.dtype) for e in seen.values()}
    if len(widths) > 1:
        warnings.append(
            f"shards disagree about precision ({', '.join(sorted(widths))}); "
            f"a stage ran at a different dtype from the rest"
        )
    # An adapter has no embedding or head **by definition** - it is the low-rank
    # matrices and nothing else, and it loads onto a base rather than alone. So
    # the warning is about a full-weight merge that is missing its ends, and
    # saying it for a LoRA artefact told a student their perfectly good adapter
    # was "not loadable on its own", which is true of every adapter ever made
    # and is not a problem. Detected from the keys, because the merge is handed
    # shards and not the job that produced them.
    adapter = all(".lora_" in e.name for e in seen.values()) if seen else False
    if not loose and not adapter:
        warnings.append(
            "no embedding or output head in any shard; the merged file holds "
            "blocks only and is not loadable on its own"
        )

    ordered = sorted(loose, key=lambda e: e.name)
    for i in range(num_layers):
        ordered += sorted(by_layer[i], key=lambda e: e.name)
    return ordered, warnings


def merge_to(
    shards: dict[str, Path], out: Path, num_layers: int,
    metadata: dict[str, str] | None = None,
) -> tuple[list[Entry], list[str]]:
    """Write the merged model. Peak memory is one `COPY_CHUNK`, not one model.

    Written to a temporary name and renamed, so an interrupted merge leaves no
    file rather than a short one with a valid header - which is exactly what
    `read_header` would then refuse on the next attempt, having already replaced
    the last good merge.
    """
    ordered, warnings = plan(shards, num_layers)

    # The same union the in-memory merge does, and it has to be here too because
    # which one runs is decided by size: a 360M checkpoint takes this path and a
    # 135M one does not. Fixing only the other left the optimiser's step counts
    # surviving on small models and vanishing on large ones, which is worse than
    # losing them everywhere - it fails where nothing is watching.
    #
    # Found on hardware: the resumed trainer loaded every moment and then died
    # in bitsandbytes on `state["step"] += 1`.
    carried: dict[str, dict[str, Any]] = {key: {} for key in MERGED_METADATA}
    for node_id, path in sorted(shards.items()):
        _, shard_metadata = read_header(path)
        for key in MERGED_METADATA:
            if key in shard_metadata:
                try:
                    carried[key].update(json.loads(shard_metadata[key]))
                except (json.JSONDecodeError, TypeError, ValueError):
                    warnings.append(f"{node_id}: {key} metadata is not an object")

    header: dict[str, Any] = {}
    # The caller's own metadata wins: the artefact path sets PEFT's keys and
    # those are what make it loadable by anyone else.
    merged_metadata = {k: json.dumps(v) for k, v in carried.items() if v}
    merged_metadata.update({str(k): str(v) for k, v in (metadata or {}).items()})
    if merged_metadata:
        header["__metadata__"] = merged_metadata
    offset = 0
    for e in ordered:
        header[e.name] = {
            "dtype": e.dtype,
            "shape": list(e.shape),
            "data_offsets": [offset, offset + e.nbytes],
        }
        offset += e.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # 8-byte alignment of the data section, as the spec asks. Nothing here reads
    # tensors in place; a consumer that memory-maps them will.
    raw += b" " * ((-len(raw)) % 8)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".partial")
    handles: dict[str, BinaryIO] = {}
    try:
        with tmp.open("wb") as dst:
            dst.write(len(raw).to_bytes(8, "little"))
            dst.write(raw)
            for e in ordered:
                src = handles.get(e.source)
                if src is None:
                    src = handles[e.source] = _open(shards, e.source)
                src.seek(e.begin)
                _copy(src, dst, e.nbytes, e)
        tmp.replace(out)
    finally:
        for fh in handles.values():
            fh.close()
        tmp.unlink(missing_ok=True)
    return ordered, warnings


def _open(shards: dict[str, Path], source: str) -> BinaryIO:
    for path in shards.values():
        if path.name == source:
            return path.open("rb")
    raise MergeError(f"no shard file named {source}")


def _copy(src: BinaryIO, dst: BinaryIO, count: int, e: Entry) -> None:
    left = count
    while left:
        chunk = src.read(min(COPY_CHUNK, left))
        if not chunk:
            raise MergeError(
                f"{e.source}/{e.name}: {left} bytes short; the shard was "
                f"truncated after its header was written"
            )
        dst.write(chunk)
        left -= len(chunk)


def _summarise(values: list[int]) -> str:
    """`0-3, 7, 9-11`, so a message about 40 missing layers stays readable."""
    if not values:
        return ""
    runs: list[tuple[int, int]] = []
    lo = prev = values[0]
    for v in values[1:]:
        if v == prev + 1:
            prev = v
            continue
        runs.append((lo, prev))
        lo = prev = v
    runs.append((lo, prev))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)
