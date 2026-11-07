"""What a checkpoint is, written down beside it.

A frozen checkpoint is a merged safetensors file and, if the run kept them, a
merged optimiser file. Everything a stage needs in order to *read* those is
already in their headers: names, dtypes, shapes, byte ranges. So this does not
restate them for their own sake.

**It records what the files cannot say about themselves**: which step they are
(the step a resume from them runs first, T18),
which plan produced them, which machine contributed each layer, and whether the
optimiser half exists at all. That is the difference between a directory of
tensors and a checkpoint - and it is exactly what a stage needs on a morning
when the pool has come back in a different shape (D23).

**The index is also there to be read instead of the data.** A 2B checkpoint is
several gigabytes; answering "does this hold layer 17" by opening it is the
thing `adapter_shards()` already taught this project not to do. The tensor table
duplicates the header on purpose, and `disagreements()` exists so the
duplication is checked rather than trusted.

Pure Python, and deliberately: the orchestrator has no tensor library, and a
worker deciding what to load should not need one either to find out.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

VERSION = 1

# `model.layers.31.self_attn.q_proj.weight`, and the prefixes real checkpoints
# put in front of it. Kept identical to `merger._LAYER` on purpose: a manifest
# that disagreed with the merge about which layer a tensor is in would be worse
# than no manifest.
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class ManifestError(ValueError):
    """A manifest that is not one, or one that does not match its files."""


def layer_of(name: str) -> int | None:
    """The decoder layer this tensor belongs to, or None if it is an end."""
    m = _LAYER.search(name)
    return int(m.group(1)) if m else None


def positional(name: str) -> tuple[bool, bool]:
    """Which end owns a non-layer tensor: `(embedding_side, head_side)`.

    The same rule as the trainer's `_positional`, and the trainer imports it
    from here so there is one of it. Two copies of this were how `model.norm`
    was lost once already: it was never unfrozen, never written, and loaded from
    the artefact at its untouched `1.0` initialisation, which is a model that
    loads perfectly and generates.

    **Exhaustive by construction.** Everything outside a decoder block belongs to
    exactly one end - the embedding side if it is named like one, the head side
    otherwise. A sweep-to-the-tail rule cannot drop a tensor an architecture
    adds; the worst it can do is put an embedding-adjacent one at the wrong end,
    which the merge still assembles completely.
    """
    if ".layers." in name:
        return False, False
    if "embed" in name or "wte" in name:
        return True, False
    return False, True


def owns(
    name: str, layer_start: int, layer_end: int, *,
    holds_embedding: bool, holds_head: bool,
) -> bool:
    """Would a stage with this range load this tensor?

    Half-open, like every other range in this project. This is the whole of the
    resharding rule: a stage asks the manifest which names it wants and takes
    those, whatever arrangement wrote them.
    """
    idx = layer_of(name)
    if idx is not None:
        return layer_start <= idx < layer_end
    embed, head = positional(name)
    return (embed and holds_embedding) or (head and holds_head)


def wanted_by(manifest: dict[str, Any], stage: dict[str, Any]) -> list[str]:
    """Every tensor name a stage holding `stage`'s range should read.

    `stage` is one entry of a plan's `stages`: `layer_start`, `layer_end`,
    `holds_embedding`, `holds_head`.
    """
    return sorted(
        name for name in manifest.get("tensors", {})
        if owns(
            name, int(stage["layer_start"]), int(stage["layer_end"]),
            holds_embedding=bool(stage.get("holds_embedding")),
            holds_head=bool(stage.get("holds_head")),
        )
    )


def covers(manifest: dict[str, Any], plan: list[dict[str, Any]]) -> list[str]:
    """What a proposed stage split would get wrong against this checkpoint.

    Returns the complaints, empty for a split that reads every tensor exactly
    once. This is the check that makes "any arrangement reconstructible from any
    other" a statement somebody can test rather than hope for: a split that
    leaves a tensor unread loses it at the next writeback, and one that reads a
    tensor twice puts it in two shards, which `merger.plan` refuses.
    """
    names = set(manifest.get("tensors", {}))
    seen: dict[str, int] = {}
    for stage in plan:
        for name in wanted_by(manifest, stage):
            seen[name] = seen.get(name, 0) + 1

    out = []
    unread = sorted(names - set(seen))
    if unread:
        out.append(f"{len(unread)} tensor(s) no stage reads, first {unread[0]}")
    twice = sorted(n for n, c in seen.items() if c > 1)
    if twice:
        out.append(f"{len(twice)} tensor(s) more than one stage reads, first {twice[0]}")
    return out


def build(
    *, job_id: str, step: int, mode: str, num_layers: int,
    entries: Any, groups: dict[int, list[str]] | None = None,
    stages: list[dict[str, Any]] | None = None,
    optimizer: str = "", optimizer_tensors: int = 0,
    sources: dict[str, str] | None = None,
    created_at: float | None = None,
) -> dict[str, Any]:
    """The manifest for one frozen checkpoint.

    `entries` is what `merger.plan`/`merger.merge_to` already worked out - the
    merge computes this table to do its job, so building the index from anything
    else would be a second opinion about the same file.

    `sources` maps a shard's **file name** to the node that uploaded it, because
    `Entry.source` is the file and the merged checkpoint has no other record of
    who trained what. Without it the provenance is still written, as the file
    name, which is true and less useful.
    """
    by_file = sources or {}
    tensors: dict[str, Any] = {}
    for e in entries:
        tensors[e.name] = {
            "dtype": e.dtype,
            "shape": list(e.shape),
            "bytes": e.nbytes,
            "layer": e.layer,
            # Which machine's shard this came out of. The merged file cannot
            # say, and on a morning after a re-plan it is the only record of who
            # trained what.
            "from": by_file.get(e.source, e.source),
        }
    return {
        "version": VERSION,
        "job_id": job_id,
        "step": step,
        "mode": mode,
        "num_layers": num_layers,
        "created_at": created_at if created_at is not None else time.time(),
        "plan": {
            "groups": {str(g): sorted(n) for g, n in sorted((groups or {}).items())},
            "stages": stages or [],
        },
        "optimizer": {
            "kind": optimizer,
            "tensors": optimizer_tensors,
            "present": optimizer_tensors > 0,
        },
        "tensors": tensors,
    }


def write(path: Path, manifest: dict[str, Any]) -> Path:
    """Write it beside the shard, atomically.

    Renamed into place for the reason the corpus and every merge are: a manifest
    truncated by a crash is valid-looking JSON right up to the point it is not,
    and the reader that finds it has no way to tell.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".partial-{_pid()}")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    tmp.replace(path)
    return path


def read(path: Path) -> dict[str, Any]:
    """Read one back, refusing anything that is not a manifest of this shape."""
    try:
        got = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"{path.name}: {exc}") from exc
    if not isinstance(got, dict) or "tensors" not in got:
        raise ManifestError(f"{path.name}: not a checkpoint manifest")
    version = got.get("version")
    if version != VERSION:
        # Refused rather than read optimistically. A manifest is an index into
        # somebody else's bytes, and reading a layout it does not describe is
        # the one failure that produces a model rather than an error.
        raise ManifestError(
            f"{path.name}: manifest version {version}, this reads {VERSION}"
        )
    return got


def disagreements(manifest: dict[str, Any], entries: Any) -> list[str]:
    """Where the manifest and the file it describes do not match.

    The tensor table duplicates the safetensors header so a reader need not open
    a multi-gigabyte file to answer questions about it. Duplication that nothing
    checks is how two sources for one fact drift, so this is the check.
    """
    held = {e.name: e for e in entries}
    said = manifest.get("tensors", {})
    out = []
    for name in sorted(set(said) - set(held)):
        out.append(f"{name}: in the manifest and not in the file")
    for name in sorted(set(held) - set(said)):
        out.append(f"{name}: in the file and not in the manifest")
    for name in sorted(set(said) & set(held)):
        e, s = held[name], said[name]
        if list(e.shape) != list(s.get("shape", [])):
            out.append(f"{name}: shape {list(e.shape)} against {s.get('shape')}")
        if e.dtype != s.get("dtype"):
            out.append(f"{name}: dtype {e.dtype} against {s.get('dtype')}")
    return out


def _pid() -> int:
    import os

    return os.getpid()
