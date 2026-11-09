"""A campus-LAN mirror for base model weights (#34, D8).

Thirty laptops fine-tuning the same 8B model each pull the same ~5 GB from
huggingface.co, over the same campus uplink, at the same time - 150 GB of
identical bytes to fetch one model. That is the half of #30 that was left open,
and it is the thing a real deployment hits before anything else in v1.0.

## Why the orchestrator serves this, and not a peer

D8's relay would let a worker that already has the weights serve them to its
neighbours, which is the better answer at scale. It is not the answer today,
because the pool is **not fully connected**: the measured three-machine matrix
has node-a unable to dial node-b at all, and node-c unable to dial anyone. A
peer-to-peer mirror on that network reaches whoever happens to be dialable.

The orchestrator is the one host every worker already reaches - it has to be,
or the worker could not have got its assignment - and it is already the point
every group meets at for the outer sync (#31). So it is the honest place for
this until the relay exists. The relay does not become unnecessary; it becomes
an optimisation over a path that already works.

## What it is, exactly

Two HTTP paths, shaped like the Hub's, because `daemon/models/fetch.py` already
speaks them and `DSCP_MODEL_MIRROR` already points it somewhere else:

    GET  <base>/api/models/<org>/<model>?blobs=true
    GET  <base>/<org>/<model>/resolve/<rev>/<file>     (with Range; main or the listing's sha)

So a worker needs no new code path to use the mirror, and the mirror needs no
protocol of its own. Setting `DSCP_MODEL_MIRROR=http://orchestrator:8000/mirror`
is the entire client-side change.

## What the mirror is not trusted for

Nothing. The worker verifies every file against the sha256 in the manifest, and
the manifest is the Hub's. A mirror can therefore **withhold** a model but
cannot substitute one - the same property `DSCP_RELEASE_BASE` has in #28, and
for the same reason: the bytes and the thing that vouches for them come from
different places.

That matters here because the mirror is a directory on a machine an operator
administers, and "an operator put the wrong weights in the cache" is a much more
likely accident than an attack.

## Cold cache

A file nobody has asked for yet is not on disk. The mirror starts fetching it
and answers **503 with Retry-After** rather than holding thirty connections open
for the length of a 5 GB transfer; the fetcher waits and asks again. Warming a
model deliberately - `python -m daemon.models.mirror warm <repo>` - is the
recommended operator step before a lab session, and makes the cold path rare.

On a closed network with no route to the Hub at all, a pre-seeded cache
directory is the whole story: the mirror serves what is there and says plainly
when something is not.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from daemon.models.cache import CacheError
from daemon.models.fetch import (
    HUB,
    MANIFEST,
    FetchError,
    File,
    fetch,
)
from daemon.models.fetch import listing as fetch_listing
from daemon.problems import say
from daemon.utils.logging import get_logger

log = get_logger(__name__)

# How much of a file to put on the wire at a time. Large enough that a 5 GB
# shard is not a million iterations, small enough that one request does not
# hold a megabyte per connection with thirty of them open.
CHUNK = 1 << 20

# What a cold client is told to wait. Long enough that thirty workers do not
# spin against a warming mirror, short enough that a small file's fetch is not
# followed by a minute of nobody asking.
RETRY_AFTER_S = 30


def upstream() -> str:
    """Where the mirror itself fetches from.

    Deliberately **not** `DSCP_MODEL_MIRROR`. That variable points a *client* at
    a mirror, and the mirror is a client of the Hub - reading it here makes the
    mirror ask itself for anything it does not have, which on an orchestrator
    host that sets it once for everything is a request that hangs until it times
    out rather than an error anybody can read.
    """
    return os.environ.get("DSCP_MIRROR_UPSTREAM", HUB).rstrip("/")


class MirrorError(RuntimeError):
    """The mirror cannot serve this, and says which of the two reasons it is."""


def cache_root() -> Path:
    """Where mirrored models live.

    Separate from `DSCP_MODEL_DIR`, which is a *worker's* cache and is under
    D15's cap. This one is a server's, it is not evicted, and an operator sizes
    it deliberately - evicting a model thirty machines are about to ask for is
    the opposite of what a mirror is for.

    Under `$DSCP_HOME` when the agent started this coordinator: its working
    directory is whatever the agent's was, not a place to keep gigabytes.
    """
    home = os.environ.get("DSCP_HOME")
    default = f"{home}/data/mirror" if home else "data/mirror"
    return Path(os.environ.get("DSCP_MIRROR_DIR", default)).expanduser()


# What the Hub allows in each half of a repository id. Anything else is refused
# before it touches a path: a NUL or a 3,000-character name raised in the file
# system and answered 500.
REPO_PART = re.compile(r"[A-Za-z0-9._-]{1,96}")


def _model_dir(repo: str) -> Path:
    # `org/model` becomes `org/model` on disk. Flattening to the last component
    # would collide two organisations publishing the same model name, which is
    # common enough on the Hub to be worth two directories.
    org, _, name = repo.partition("/")
    if not all(REPO_PART.fullmatch(p) and p not in (".", "..") for p in (org, name)):
        raise MirrorError(f"{repo[:200]!r} is not a usable repository id")
    return cache_root() / org / name


# One warm per repository at a time. Thirty workers asking for a cold model
# would otherwise start thirty identical downloads through one uplink, which is
# the exact problem this module exists to remove.
_warming: dict[str, threading.Thread] = {}
_lock = threading.Lock()
# Why the last warm of a repository failed: the message, the catalogue's
# entry, the status to answer with, and when. Held for `FAILED_HOLD_S`, so the
# requests that follow hear it rather than "fetching it now" until a worker
# gives up; after that the next request tries again (D112).
_failed: dict[str, tuple[str, dict[str, str] | None, int, float]] = {}
FAILED_HOLD_S = 60
# D86: models at once. Each is a whole model through the one uplink, and a
# request past this is answered "come back" like any other cold one.
MAX_WARMING = 2


def failed(repo: str) -> tuple[str, dict[str, str] | None, int] | None:
    """Why the last warm of `repo` failed, if it did in the last `FAILED_HOLD_S`."""
    with _lock:
        got = _failed.get(repo)
    if got is None or time.monotonic() - got[3] > FAILED_HOLD_S:
        return None
    return got[0], got[1], got[2]


def is_warming(repo: str) -> bool:
    with _lock:
        thread = _warming.get(repo)
        return thread is not None and thread.is_alive()


def cached_manifest(repo: str) -> list[File]:
    """The manifest from the cache, or empty if this model has never been seen."""
    path = _model_dir(repo) / MANIFEST
    if not path.exists():
        return []
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
        return [File(**f) for f in got["files"]]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise MirrorError(f"{path} is not a usable manifest: {exc}") from exc


def cached_revision(repo: str) -> str:
    """The commit the cached copy is of, or "" for one fetched before that was kept."""
    path = _model_dir(repo) / MANIFEST
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    revision = got.get("revision", "") if isinstance(got, dict) else ""
    return revision if isinstance(revision, str) else ""


def listing(repo: str) -> dict[str, Any]:
    """The Hub's `?blobs=true` answer, from the cache or from upstream.

    Cached first and deliberately: on a closed network there is no upstream, and
    a mirror that cannot answer this cannot be used at all even when it holds
    every byte of the model.
    """
    files = cached_manifest(repo)
    revision = cached_revision(repo)
    where = "cache"
    if not files:
        revision, files = fetch_listing(repo, upstream())   # raises FetchError with the reason
        where = "upstream"
    log.info("mirror served a manifest", repo=repo, source=where, files=len(files))
    return {
        "id": repo,
        # The commit its files are of, so a worker fetches them at it (T13b);
        # left out where the mirror's copy predates recording one.
        **({"sha": revision} if revision else {}),
        "siblings": [
            {
                "rfilename": f.name,
                "size": f.size,
                # `lfs` only where there is a digest. A small config file is not
                # an LFS object on the Hub either, and inventing one here would
                # make `File.verifiable` true for something with no sha256.
                **({"lfs": {"sha256": f.sha256, "size": f.size}} if f.sha256 else {}),
            }
            for f in files
        ],
    }


def local_file(repo: str, name: str) -> Path:
    """Where one file of one model sits, refusing anything that escapes the cache."""
    parts = name.split("/")
    if (not name or name.startswith("/") or ".." in parts or "\x00" in name
            or any(len(p.encode()) > 255 for p in parts)):
        raise MirrorError(f"{name[:200]!r} is not a file this mirror will serve")
    path = (_model_dir(repo) / name).resolve()
    root = cache_root().resolve()
    if root not in path.parents:
        raise MirrorError(f"{name!r} resolves outside the mirror directory")
    return path


def warm(repo: str, *, cap_gb: float = 0.0) -> dict[str, Any]:
    """Fetch a whole model into the cache, verified. Safe to re-run.

    This is `fetch()` - the same code a worker runs - pointed at the mirror's
    directory. Deliberately the same: a second implementation of "get a model
    and check it" is a second place for the check to be wrong, and the check is
    the only reason anyone can trust what this serves.
    """
    org, _, name = repo.partition("/")
    root = cache_root() / org
    root.mkdir(parents=True, exist_ok=True)
    return fetch(repo, root, cap_gb=cap_gb, name=name, base=upstream())


def warm_in_background(repo: str) -> bool:
    """Start a warm if one is not already running. Returns whether it started.

    The answer to a request for a file the mirror does not have. Fetching it
    inline would hold the connection for the length of a multi-gigabyte transfer
    and do it once per waiting worker.
    """
    with _lock:
        existing = _warming.get(repo)
        if existing is not None and existing.is_alive():
            return False
        if sum(t.is_alive() for t in _warming.values()) >= MAX_WARMING:
            return False

        def run() -> None:
            try:
                got = warm(repo)
                log.info("mirror warmed a model", repo=repo, **{
                    k: v for k, v in got.items() if k in ("downloaded", "files")
                })
                with _lock:
                    _failed.pop(repo, None)
            except CacheError as exc:
                # The coordinator's disk, which only its operator can free.
                log.error("mirror has no room for a model", repo=repo, error=str(exc))
                with _lock:
                    _failed[repo] = (str(exc), say(
                        "mirror-no-room", repo=repo, need=f"{exc.need_bytes / 1e9:.1f} GB",
                    ), 507, time.monotonic())
            except (FetchError, MirrorError, OSError) as exc:
                # Logged and remembered, not raised: a mirror that crashed its
                # own process over one bad repository id would take the
                # orchestrator with it.
                log.error("mirror could not warm a model", repo=repo, error=str(exc))
                with _lock:
                    _failed[repo] = (str(exc), getattr(exc, "problem", None), 502, time.monotonic())

        thread = threading.Thread(target=run, name=f"warm-{repo}", daemon=True)
        _warming[repo] = thread
        thread.start()
        return True


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    """`bytes=start-end` against a file of `size`, or None for the whole thing.

    Only a single range, which is all `fetch.py` ever asks for and all a resume
    needs. A multipart range response is a different content type and a
    different parser on both ends, for no gain here.
    """
    if not header or not header.startswith("bytes="):
        return None
    spec = header[len("bytes="):].strip()
    if "," in spec:
        raise MirrorError("this mirror serves one range at a time")
    start_s, _, end_s = spec.partition("-")
    try:
        if not start_s:
            # `bytes=-N`: the last N bytes.
            length = int(end_s)
            if length <= 0:
                raise MirrorError("a suffix range must be positive")
            start, end = max(size - length, 0), size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else size - 1
    except ValueError as exc:
        raise MirrorError(f"{header!r} is not a byte range: {exc}") from exc
    if start >= size or start > end:
        raise MirrorError(f"range {start}-{end} is outside a {size} byte file")
    return start, min(end, size - 1)


def read_range(path: Path, start: int, end: int) -> Iterator[bytes]:
    """Yield `[start, end]` inclusive, a chunk at a time."""
    remaining = end - start + 1
    with path.open("rb") as fh:
        fh.seek(start)
        while remaining > 0:
            block = fh.read(min(CHUNK, remaining))
            if not block:
                return
            remaining -= len(block)
            yield block


def status() -> dict[str, Any]:
    """What the mirror holds, for `/health` and for an operator."""
    root = cache_root()
    models: list[dict[str, Any]] = []
    if root.exists():
        for org in sorted(p for p in root.iterdir() if p.is_dir()):
            for model in sorted(p for p in org.iterdir() if p.is_dir()):
                files = [f for f in model.rglob("*") if f.is_file()]
                models.append({
                    "repo": f"{org.name}/{model.name}",
                    "files": len(files),
                    "gb": round(sum(f.stat().st_size for f in files) / 1e9, 2),
                    "manifest": (model / MANIFEST).exists(),
                })
    with _lock:
        warming = sorted(r for r, t in _warming.items() if t.is_alive())
    return {
        "root": str(root),
        "models": models,
        "gb": round(sum(m["gb"] for m in models), 2),
        "warming": warming,
    }


def main() -> int:
    """`python -m daemon.models.mirror warm <repo>` / `... status`."""
    import argparse

    ap = argparse.ArgumentParser(description="the campus model mirror (#34)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("warm", help="fetch a model into the mirror, verified")
    w.add_argument("repo", help="a Hugging Face repo id, e.g. Qwen/Qwen3-4B")
    w.add_argument("--cap-gb", type=float, default=0.0)
    sub.add_parser("status", help="what the mirror holds")
    args = ap.parse_args()

    if args.cmd == "status":
        print(json.dumps(status(), indent=2))
        return 0
    try:
        got = warm(args.repo, cap_gb=args.cap_gb)
    except (FetchError, MirrorError) as exc:
        print(f"error: {exc}")
        return 1
    print(json.dumps({k: v for k, v in got.items()}, indent=2))
    return 0


def as_json(f: File) -> dict[str, Any]:
    return asdict(f)


if __name__ == "__main__":
    raise SystemExit(main())
