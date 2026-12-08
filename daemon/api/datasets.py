"""Uploaded datasets (`file:<id>`): a submitter's JSONL, stored once under its
content's digest beside the coordinator's database, listed, and fetched by the
machines that build a job's corpus from it.

Split out of `daemon/api/orchestrator.py` (W25); the coordinator's own state is
read through that module at call time.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse

from daemon.api import auth, transfer
from daemon.api import orchestrator as orch
from daemon.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter()


# The upload half of #19's decision. The other half - a streamed Hugging Face
# dataset - needs nothing here: the worker fetches it, and the orchestrator only
# ever carries the name.
#
# Files land on disk beside the store rather than in it. A corpus is bytes
# nothing here parses, it can be far larger than a row should be, and SQLite
# would hold the whole thing in memory to hand it back. The id is derived from
# the content, so the same corpus uploaded twice is stored once and a job that
# names one gets exactly the bytes that were uploaded under that name.

# Large enough for a real fine-tuning corpus, small enough that a mistake is not
# a disk. Anything bigger belongs on the Hub, which is what the streaming path
# is for.
MAX_DATASET_BYTES = 2 * 1024 * 1024 * 1024


_scratch_datasets: Path | None = None
_scratch_lock = threading.Lock()


def _dataset_dir() -> Path:
    """Beside the store, so one path configures both. `:memory:` gets a temp
    directory of this process's own, removed when it exits: a run that is
    deliberately keeping nothing. One shared path kept a corpus one run wrote,
    and the next run's test of an absent corpus found it."""
    global _scratch_datasets
    if orch._store is None or orch._store.path == ":memory:":
        # Requests run on threads: two making one each would lose an upload.
        with _scratch_lock:
            if _scratch_datasets is None:
                _scratch_datasets = Path(tempfile.mkdtemp(prefix="dscp-datasets-"))
                atexit.register(shutil.rmtree, _scratch_datasets, ignore_errors=True)
            return _scratch_datasets
    return Path(orch._store.path).resolve().parent / "datasets"


@router.post("/datasets")
async def upload_dataset(request: Request) -> dict[str, Any]:
    """Store a corpus and return the id a job names it by.

    Streamed to disk with a running hash, so the cap applies while reading and a
    corpus larger than memory is fine. The id is the content hash: uploading the
    same corpus twice is idempotent, and a job's `file:<id>` cannot silently
    come to mean different bytes.
    """
    auth.require_operator(request)
    directory = _dataset_dir()
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.blake2b(digest_size=16)
    size = 0
    fd, temp = tempfile.mkstemp(dir=directory, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_DATASET_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"over the {MAX_DATASET_BYTES} byte limit; stopped "
                               f"reading at {size}. A corpus this large belongs on "
                               f"the Hub - name it with `hf:` instead.",
                    )
                digest.update(chunk)
                handle.write(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="empty body")
        dataset_id = f"{digest.hexdigest()}.jsonl"
        # Renamed into place only once it is complete, so a job can never read a
        # half-uploaded corpus - the failure would be a truncated last document
        # and a loss curve that looks fine.
        os.replace(temp, directory / dataset_id)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)

    log.info("dataset uploaded", dataset_id=dataset_id, bytes=size)
    return {"dataset_id": dataset_id, "bytes": size, "source": f"file:{dataset_id}"}


@router.get("/datasets/{dataset_id}")
def download_dataset(dataset_id: str, request: Request) -> Response:
    node = auth.verify_worker(request)
    """The corpus itself, for a worker that was assigned a job naming it."""
    if orch._private_dataset(dataset_id):
        orch._lab_only(node, orch.PRIVATE_TIER_1)
    directory = _dataset_dir()
    try:
        path = (directory / dataset_id).resolve()
        found = path.is_relative_to(directory.resolve()) and path.exists()
    except (ValueError, OSError):  # a NUL, or a name too long to be a file
        found = False
    if not found:
        raise HTTPException(status_code=404, detail=f"no dataset {dataset_id}")
    # From the file, with its digest, so a worker streams it to disk, continues
    # a transfer that was cut, and checks the whole before a trainer reads it.
    return FileResponse(
        path,
        media_type="application/x-ndjson",
        headers={
            "content-disposition": f'attachment; filename="{dataset_id}"',
            "x-dscp-sha256": _sha256_beside(path),
        },
    )


def _sha256_beside(path: Path) -> str:
    """A file's SHA-256, worked out once and kept beside it."""
    beside = path.with_name(path.name + ".sha256")
    if beside.exists():
        return beside.read_text().strip()
    digest = transfer._sha256_of(path)
    beside.write_text(digest)
    return digest


@router.get("/datasets")
def list_datasets(request: Request) -> dict[str, Any]:
    auth.require_operator(request)
    directory = _dataset_dir()
    if not directory.exists():
        return {"count": 0, "datasets": []}
    rows = [
        {"dataset_id": f.name, "bytes": f.stat().st_size}
        for f in sorted(directory.iterdir())
        if f.is_file() and f.suffix == ".jsonl"
    ]
    return {"count": len(rows), "datasets": rows}
