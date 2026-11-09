"""D15: a capped, LRU-evicted model cache, and a number a student can see.

The decision says a laptop must not silently fill up with base models. A single
8B at 4-bit is about 5 GB and several across a term is tens of gigabytes on a
machine somebody uses for coursework; students uninstall over a surprise 50 GB,
and that is a rational response to software that took their disk without asking.

Two limits, because they fail differently.

**A cap** is the promise: never more than this, whatever else is on the disk.
It is what a person agrees to when they install a worker.

**A floor** is the safety net: never take the last of the disk, however small
the cap. A 40 GB cap on a machine with 12 GB free would honour the cap and fill
the disk, and a full disk is not a slow laptop, it is a broken one.

Eviction is by last **use**, not last download. A model fetched in September and
used every week is what the pool needs resident; one fetched yesterday for a job
that failed is not. Use is recorded when a stage loads weights, so the timestamp
means what the name says.

Nothing here deletes anything on import or on a timer. Eviction happens when a
download is about to need room, so a machine that is simply sitting there keeps
whatever it has - the cache is a cache, not a quota enforced against an idle
disk.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from daemon.utils.logging import get_logger

log = get_logger(__name__)

# Never take the disk below this, whatever the cap says. Ten percent is enough
# for the OS to keep working and for one more shard to land while eviction runs.
DISK_FLOOR = 0.10

# Where a model's last use is recorded, inside its own directory so that moving
# or deleting the directory takes the record with it.
USED_MARKER = ".dscp-used"


class CacheError(RuntimeError):
    """The cache cannot make room for what was asked of it."""

    def __init__(self, message: str, need_bytes: int = 0) -> None:
        super().__init__(message)
        self.need_bytes = need_bytes


@dataclass(frozen=True)
class Entry:
    name: str
    path: Path
    bytes: int
    used_at: float

    def as_json(self) -> dict[str, object]:
        return {
            "name": self.name, "bytes": self.bytes, "used_at": self.used_at,
            "gb": round(self.bytes / 1e9, 2),
        }


def directory_bytes(path: Path) -> int:
    """What a model actually occupies. Walked rather than summed from a manifest,
    because a half-finished download is real bytes on a real disk."""
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            try:
                total += child.stat().st_size
            except OSError:
                # A file that vanished mid-walk. Counting it as zero is closer
                # to the truth than failing the whole measurement.
                continue
    return total


def touch(model_dir: Path) -> None:
    """Record that this model was used. Called when a stage loads weights."""
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / USED_MARKER).write_text(str(time.time()), encoding="utf-8")
    except OSError as exc:
        # Never fatal: failing to note a use should not fail the run that made
        # it. The cost is that this model looks older than it is.
        log.warning("could not record model use", model=model_dir.name, error=str(exc))


def last_used(model_dir: Path) -> float:
    """When this model was last loaded, falling back to the directory's mtime.

    The fallback matters for models that were put there by hand, which is how
    every model on this pool arrived before there was a downloader.
    """
    marker = model_dir / USED_MARKER
    try:
        if marker.exists():
            return float(marker.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        pass
    try:
        return model_dir.stat().st_mtime
    except OSError:
        return 0.0


def entries(root: Path) -> list[Entry]:
    """Everything in the cache, oldest use first."""
    if not root.exists():
        return []
    found = [
        Entry(name=d.name, path=d, bytes=directory_bytes(d), used_at=last_used(d))
        for d in sorted(root.iterdir())
        if d.is_dir() and not d.name.startswith(".")
    ]
    return sorted(found, key=lambda e: e.used_at)


def usage(root: Path, cap_gb: float = 0.0) -> dict[str, object]:
    """What D15 asks to be visible: the number, the cap, and what is in there."""
    rows = entries(root)
    total = sum(e.bytes for e in rows)
    free = shutil.disk_usage(root).free if root.exists() else 0
    return {
        "root": str(root),
        "models": [e.as_json() for e in sorted(rows, key=lambda e: -e.bytes)],
        "count": len(rows),
        "bytes": total,
        "gb": round(total / 1e9, 2),
        "cap_gb": cap_gb,
        "free_gb": round(free / 1e9, 2),
        "over_cap": bool(cap_gb) and total > cap_gb * 1e9,
    }


def make_room(
    root: Path, need_bytes: int, cap_gb: float = 0.0, *, keep: str = "",
    floor: float | None = None,
) -> list[str]:
    """Evict least-recently-used models until `need_bytes` fits. Returns the names.

    `keep` is the model being fetched: evicting it to make room for itself is
    the kind of thing a cache does exactly once before somebody notices.

    Raises rather than half-evicting when even an empty cache would not fit.
    Deleting every model a machine has and *then* failing is strictly worse than
    failing first, because the models were the useful part.
    """
    if need_bytes <= 0:
        return []
    # Read here rather than as a default argument. A module constant used as a
    # default is bound once, at definition, so `DISK_FLOOR` could not be changed
    # by anything afterwards - which made the floor untestable except against
    # whatever the developer's disk happened to have free, and made every fetch
    # test fail on a machine above 90% full with a message about gigabytes.
    floor = DISK_FLOOR if floor is None else floor
    root.mkdir(parents=True, exist_ok=True)
    total = shutil.disk_usage(root).total
    reserve = int(total * floor)

    candidates = [e for e in entries(root) if e.name != keep]
    reclaimable = sum(e.bytes for e in candidates)

    def shortfall() -> int:
        """How much more room is needed, under whichever limit binds first."""
        used = sum(e.bytes for e in entries(root))
        free = shutil.disk_usage(root).free
        by_disk = need_bytes - (free - reserve)
        by_cap = (used + need_bytes) - int(cap_gb * 1e9) if cap_gb else 0
        return max(by_disk, by_cap, 0)

    want = shortfall()
    if want > reclaimable:
        raise CacheError(
            f"need {want / 1e9:.1f} GB more for {keep or 'this model'} and only "
            f"{reclaimable / 1e9:.1f} GB is evictable. Raise DSCP_MAX_CACHE_GB, "
            f"free disk, or fetch a smaller model - nothing has been deleted.",
            need_bytes=want,
        )

    evicted: list[str] = []
    for entry in candidates:
        if shortfall() <= 0:
            break
        shutil.rmtree(entry.path, ignore_errors=True)
        evicted.append(entry.name)
        log.info(
            "evicted a model to make room",
            model=entry.name, freed_gb=round(entry.bytes / 1e9, 2),
            last_used_days_ago=round((time.time() - entry.used_at) / 86400, 1),
            for_model=keep,
        )
    return evicted


def index_shards(model_dir: Path) -> tuple[set[str], int]:
    """The shard files a model claims, and their total size, from its own index.

    `model.safetensors.index.json` carries **no hashes** - it is a map from
    tensor name to file plus a `total_size`. It is still the authority on *which*
    files must be present and how many bytes they come to, which is an
    independent check on a manifest fetched from somewhere else: a download that
    satisfies the manifest but not the index is missing a shard.

    Empty for a single-file model, which has no index.
    """
    index = model_dir / "model.safetensors.index.json"
    if not index.exists():
        return set(), 0
    try:
        got = json.loads(index.read_text(encoding="utf-8"))
        shards = set(got["weight_map"].values())
        total = int(got.get("metadata", {}).get("total_size", 0))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise CacheError(f"{index} is not a usable weight index: {exc}") from exc
    return shards, total
