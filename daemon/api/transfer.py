"""Moving files in and out of the coordinator: a job's shard folder, an upload
streamed to disk under a cap and checked against its declared SHA-256, an
upload resumed from the part already held, and each file's digest worked out
once per version.

No routes: the artefact, the outer sync, the replica and the handover share
these. Split out of `daemon/api/orchestrator.py` (W25).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import itertools
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from starlette.requests import ClientDisconnect

from daemon.api import orchestrator as orch
from daemon.store.sqlite import Store
from daemon.utils.logging import get_logger

log = get_logger(__name__)


class _TooLarge(Exception):
    def __init__(self, read: int):
        super().__init__(f"body exceeded the limit after {read} bytes")
        self.read = read


def _shard_dir(job_id: str) -> Path:
    """Where a job's uploaded shards live: beside the store, like a corpus.

    **Not in the database.** SQLite holds a BLOB in memory to hand it back, so a
    full-weight shard was paid for twice - once buffering the upload and again
    on every read - and five aborted jobs left 1.65 GB in a file the
    orchestrator opens on startup. The bytes here are never interpreted by
    SQLite; the row is a pointer and a size.
    """
    if orch._store is None or orch._store.path == ":memory:":
        base = Path(tempfile.gettempdir()) / "dscp-shards"
    else:
        base = Path(orch._store.path).resolve().parent / "shards"
    return base / job_id


async def _stream_to_file(request: Request, dest: Path, limit: int) -> int:
    """Write a request body to `dest`, refusing as soon as it passes `limit`.

    The same shape as the corpus upload, and for the same reason: the cap has to
    apply *while* reading. `_read_capped` accumulates a `list[bytes]` and joins
    it, so a 500 MB shard was 500 MB of orchestrator memory before anything
    looked at it - on a machine with 7 GB, with three groups uploading at once.

    Renamed into place only once it is whole, so a merge can never read a
    half-written shard. A truncated safetensors file does not fail to parse in
    any obvious way: the header declares offsets the body does not reach.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    claimed = request.headers.get("content-length")
    if claimed is not None and claimed.isdigit() and int(claimed) > limit:
        raise _TooLarge(int(claimed))
    want = _upload_digest(request)
    if want is not None:
        return await _stream_verified(request, dest, limit, want)
    # A sender that declares no digest is one from before there was one.
    size = 0
    fd, temp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise _TooLarge(size)
                handle.write(chunk)
        os.replace(temp, dest)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)
    return size


_SHA256 = re.compile(r"[0-9a-f]{64}")
_CONTENT_RANGE = re.compile(r"bytes (\d+)-\d+/\d+")
# Which request is writing each part. A connection that was cut can outlive the
# retry that replaces it, and two handlers appending to one file is a damaged
# file. Only while it writes: a probe or an upload that ended left its entry
# behind for good (D14).
_part_owner: dict[str, int] = {}
_part_seq = itertools.count(1)
# A part nobody has written to for this long is one its sender gave up on. A
# cut sender asks again within minutes, and gives up after a few tries.
PART_TTL_S = 3600.0


def _upload_digest(request: Request) -> str | None:
    """The SHA-256 a sender declares for its body, or None when it declares none."""
    want = request.headers.get("x-dscp-sha256")
    if want is None:
        return None
    if not _SHA256.fullmatch(want):
        # It becomes part of a file name, so it is a digest or it is refused.
        raise HTTPException(status_code=422, detail="x-dscp-sha256 is not a SHA-256")
    return want


def _part_of(dest: Path, want: str) -> Path:
    return dest.with_name(f"{dest.name}.{want[:32]}.part")


def _held(request: Request, dest: Path) -> int | None:
    """How much of an upload was kept, when that is what the request asks.

    A sender whose upload was cut asks with `content-range: bytes */<total>` and
    no body, then sends from there. Asking takes the part away from whichever
    request was writing it, so the answer cannot grow after it is given.
    """
    if not request.headers.get("content-range", "").startswith("bytes */"):
        return None
    want = _upload_digest(request)
    if want is None:
        raise HTTPException(
            status_code=422, detail="a resumed upload names its file by x-dscp-sha256"
        )
    part = _part_of(dest, want)
    _part_owner.pop(str(part), None)
    return part.stat().st_size if part.exists() else 0


_digests: dict[tuple[str, int, int], str] = {}
_digests_lock = threading.Lock()


def _file_digest(path: Path) -> str:
    """`_sha256_of`, once per version of a file (T12).

    Keyed by path, size and change time rather than written beside the file:
    the store rotates checkpoints and would leave a note behind, and a file
    replaced in place has a new change time. A whole checkpoint is the model,
    and it was read once for every stage that asked and again for every range.
    """
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    with _digests_lock:
        if key in _digests:
            return _digests[key]
    digest = _sha256_of(path)
    with _digests_lock:
        if len(_digests) >= 64:
            _digests.clear()
        _digests[key] = digest
    return digest


def _sha256_of(path: Path, digest: Any = None) -> str:
    digest = digest or hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return str(digest.hexdigest())


def _resumed_from(request: Request) -> int:
    """Where in its file a resumed upload's body starts: 0 for a whole one.

    Only a sender that names its file by digest can resume; any other's
    `content-range` is read by nothing.
    """
    header = request.headers.get("content-range")
    if header is None or _upload_digest(request) is None:
        return 0
    match = _CONTENT_RANGE.fullmatch(header)
    if match is None:
        raise HTTPException(status_code=422, detail=f"cannot read content-range {header!r}")
    return int(match.group(1))


async def _stream_verified(request: Request, dest: Path, limit: int, want: str) -> int:
    """`_stream_to_file` for a sender that declares its body's SHA-256.

    Two things the plain path cannot do. A body that does not hash to what was
    declared is refused before `dest` exists, so nothing downstream reads it.
    And a body that stops arriving is kept, under a name made from the digest,
    so the sender continues from where it stopped (`content-range`) and the
    digest is still checked over the whole file. On Wi-Fi a transfer is rarely
    wrong and often cut.
    """
    part = _part_of(dest, want)
    mine = _part_owner[str(part)] = next(_part_seq)
    now = time.time()
    for other in dest.parent.iterdir():
        if other == part or other.suffix != ".part":
            continue
        # One part per destination: a part for other bytes is a file nobody
        # will finish. And names carry the step, so a part its sender gave up
        # on was never replaced by the next step's upload: up to 4 GB each (D14).
        with contextlib.suppress(FileNotFoundError):
            if (other.name.startswith(dest.name + ".")
                    or now - other.stat().st_mtime > PART_TTL_S):
                other.unlink(missing_ok=True)
    try:
        return await _receive_part(request, dest, part, mine, limit, want)
    finally:
        if _part_owner.get(str(part)) == mine:
            del _part_owner[str(part)]


async def _receive_part(
    request: Request, dest: Path, part: Path, mine: int, limit: int, want: str,
) -> int:
    start = _resumed_from(request)
    held = part.stat().st_size if part.exists() else 0
    if start and start != held:
        raise HTTPException(status_code=409, detail={"held": held})
    digest = hashlib.sha256()
    if start:
        await asyncio.to_thread(_sha256_of, part, digest)
    size = start
    try:
        # Unbuffered, so the file's length is what was kept at any moment.
        with part.open("ab" if start else "wb", buffering=0) as handle:
            async for chunk in request.stream():
                if _part_owner.get(str(part)) != mine:
                    raise HTTPException(
                        status_code=409, detail="a newer request took this upload over"
                    )
                size += len(chunk)
                if size > limit:
                    raise _TooLarge(size)
                handle.write(chunk)
                digest.update(chunk)
    except _TooLarge:
        part.unlink(missing_ok=True)
        raise
    except ClientDisconnect as exc:
        # The ordinary way a transfer ends on Wi-Fi, so it is said in one line
        # and not as a traceback. Nobody is left to read the answer.
        log.info("upload cut", file=dest.name, kept=size, resumed_from=start)
        raise HTTPException(status_code=400, detail="the connection went away") from exc
    if digest.hexdigest() != want:
        # Removed, or the next try would continue from bytes known to be wrong.
        part.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail=f"the body's SHA-256 is not the one declared ({size} bytes); nothing was kept",
        )
    os.replace(part, dest)
    log.info("upload checked", file=dest.name, bytes=size, resumed_from=start)
    return size


async def _read_capped(request: Request, limit: int) -> bytes:
    """Read a request body, refusing as soon as it passes `limit`.

    `await request.body()` buffers the whole thing and only then hands it over
    to be measured, and uvicorn imposes no default body cap - so a 4 GB POST to
    this endpoint was 4 GB of orchestrator memory before the 413 that rejected
    it. The check has to happen while reading, not after.

    The `content-length` header is not trusted to do this. It is the client's
    claim about the client's own body, so believing it would let a machine send
    a small number and a large body, which is exactly the shape of request this
    is meant to stop. It is used only to refuse early, before a byte is read,
    when the claim is *already* over the limit and honest.
    """
    claimed = request.headers.get("content-length")
    if claimed is not None and claimed.isdigit() and int(claimed) > limit:
        raise _TooLarge(int(claimed))
    chunks: list[bytes] = []
    read = 0
    async for chunk in request.stream():
        read += len(chunk)
        if read > limit:
            # Stop reading. Whatever the peer still has queued is discarded when
            # the connection closes under the 413.
            raise _TooLarge(read)
        chunks.append(chunk)
    return b"".join(chunks)



_file_digests: dict[tuple[str, int, int], str] = {}


def _digest_of(path: Path) -> str:
    """A file's SHA-256, worked out once for each version of it."""
    info = path.stat()
    key = (str(path), info.st_size, info.st_mtime_ns)
    if key not in _file_digests:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        for old in [k for k in _file_digests if k[0] == key[0]]:
            del _file_digests[old]
        _file_digests[key] = h.hexdigest()
    return _file_digests[key]


def _size_and_digest(path: Path) -> tuple[int, str] | None:
    """A listed file's size and digest, or None when it went since it was
    listed: the store keeps two shards a stage and deletes the older as a
    newer lands, at any moment between a folder read and its files'."""
    try:
        return path.stat().st_size, _digest_of(path)
    except FileNotFoundError:
        return None


def _job_files(store: Store, job_id: str) -> list[Path]:
    """The files the database names for one job: everything whole in its folder."""
    folder = Path(store.path).resolve().parent / "shards" / job_id
    if not folder.is_dir():
        return []
    return sorted(
        f for f in folder.iterdir()
        if f.is_file() and not f.name.endswith((".partial", ".part"))
    )
