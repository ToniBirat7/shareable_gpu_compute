"""Handing the pool back to the machine that made it (D37).

A stand-in that coordinated while the maker was away gives back the database
and every job's files, sealed under a key it shares with the maker alone, and
then stops serving. Split out of `daemon/api/orchestrator.py` (W25); the
coordinator's own state is read through that module at call time.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import secrets
import shutil
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from daemon.api import devices, transfer
from daemon.api import orchestrator as orch
from daemon.models import election
from daemon.models import pool as pools
from daemon.scheduler.jobs import TERMINAL
from daemon.store.sqlite import Store
from daemon.utils.logging import audit, get_logger

log = get_logger(__name__)
router = APIRouter()


class HandoverBody(BaseModel):
    at: int
    ephemeral: str
    signature: str


# Set from the moment this machine starts handing the pool back to the one that
# made it. From then it answers only what keeps the pool's machines waiting
# for the pool and what the maker fetches, and it stops serving when the maker
# says it has everything or after HANDOVER_WAIT_S (`daemon/coordinator.py`).
handed_back: dict[str, Any] = {}
HANDOVER_WAIT_S = 600.0


def _link_or_copy(src: Path, dest: Path) -> None:
    """`dest` as `src` is now; FileNotFoundError when `src` is gone."""
    try:
        os.link(src, dest)
    except FileNotFoundError:
        raise
    except OSError:
        shutil.copy2(src, dest)


def _hand_files(store: Store, into: Path) -> tuple[list[str], dict[tuple[str, str], Path]]:
    """Every job's files, linked into `into` as they are now: whatever the pool
    goes on to write replaces a file and leaves the linked one as it was.
    Returns the jobs that are not over and the files by (job, name)."""
    shutil.rmtree(into, ignore_errors=True)
    files: dict[tuple[str, str], Path] = {}
    running: list[str] = []
    for job in orch._jobs.all():
        if job.state not in TERMINAL:
            running.append(job.job_id)
        for f in transfer._job_files(store, job.job_id):
            dest = into / job.job_id / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                _link_or_copy(f, dest)
            except FileNotFoundError:
                # Replaced since the folder was read (`_size_and_digest`): its newer
                # shard is in the same folder.
                continue
            files[(job.job_id, f.name)] = dest
    return sorted(running), files


# The requests already answered, by their half of the key exchange, while they
# are recent enough to be answered at all. A request the maker sent is
# readable by whoever is on the path, and answered again it handed over again
# under a new token: the maker's own fetch then failed, and the stand-in was
# kept from coordinating for as long as anybody repeated it (review, 2026-11-08).
_handover_asked: dict[str, float] = {}
_handover_asked_lock = threading.Lock()


@router.post("/pool/handover")
def pool_handover(body: HandoverBody, request: Request) -> dict[str, Any]:
    """Give the pool back to the machine that made it (D37).

    Only a machine in the pool's place answers, and only a request the pool's
    own key signed in the last two minutes: that key is the owner, and a
    machine that has it is the machine that made the pool. The answer is this
    machine's state, sealed to that machine alone, and from the moment it is
    asked this machine coordinates nothing: two coordinators of one pool is
    what the whole of D37 is there to prevent.

    The state names every job file this machine holds, with its size and
    digest, and a token the maker fetches them with (`/pool/handover/files`):
    inside the sealed state, so nobody can change the list or use the token.
    Asked again, it hands over again, with a new token: the first maker's
    fetch may have failed half way.
    """
    if not devices._prove_limit.allow(orch._caller(request)):
        raise HTTPException(status_code=429, detail="too many requests; slow down")
    pool = orch.get_pool()
    if not isinstance(pool, election.Regent) or orch._store is None or orch._store.path == ":memory:":
        raise HTTPException(status_code=409, detail="this machine made the pool; there is nothing to give back")
    try:
        # The request is checked before anything is copied.
        ephemeral = election.check_asked(pool, body.model_dump())
    except pools.PoolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    now = time.time()
    with _handover_asked_lock:
        for seen, at in list(_handover_asked.items()):
            if now - at > 2 * election.HANDOVER_SKEW_S:
                del _handover_asked[seen]
        if ephemeral in _handover_asked:
            raise HTTPException(
                status_code=403,
                detail="that request for the pool was answered already; the maker asks again with a new one",
            )
        _handover_asked[ephemeral] = now
    # Nothing is taken in from here: what the copy below misses would be lost.
    handed_back.update(at=time.time(), done=False)
    folder = Path(orch._store.path).resolve().parent / "handover"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.db"
            term, seq, _ = orch._store.snapshot(state)
            running, files = _hand_files(orch._store, folder)
            token = secrets.token_hex(32)
            listed: list[dict[str, Any]] = [
                {"job_id": j, "name": n, "bytes": p.stat().st_size, "sha256": transfer._file_digest(p)}
                for (j, n), p in sorted(files.items())
            ]
            manifest = {"token": token, "running": running, "files": listed}
            # A table of the copy's own, which the maker reads and drops.
            with contextlib.closing(sqlite3.connect(state)) as copy:
                copy.execute("CREATE TABLE handover (manifest TEXT NOT NULL)")
                copy.execute("INSERT INTO handover (manifest) VALUES (?)", (json.dumps(manifest),))
                copy.commit()
            answer, key = election.hand_over(pool, body.model_dump(), state.read_bytes())
    except BaseException:
        handed_back.clear()
        raise
    handed_back.update(term=term, seq=seq, at=time.time(), token=token, key=key, files=files,
                       folder=folder)
    audit().info("pool handed back", term=term, seq=seq, files=len(files),
                 bytes=sum(f["bytes"] for f in listed))
    return answer


def _handing(request: Request) -> dict[str, Any]:
    """The handover a request names by its token, or 404."""
    token = request.headers.get("authorization", "").removeprefix("Bearer ")
    held = str(handed_back.get("token", ""))
    if not held or not hmac.compare_digest(token.encode(), held.encode()):
        raise HTTPException(status_code=404, detail="nothing is being handed over to that")
    return handed_back


@router.get("/pool/handover/files/{job_id}/{name}")
def pool_handover_file(job_id: str, name: str, request: Request) -> StreamingResponse:
    """One of the files a handover's state lists, sealed under the key that
    handover shares with the maker alone (`election.seal_file`)."""
    held = _handing(request)
    # Looked up in what was linked, never joined to a folder: a name is not a path.
    path = held["files"].get((job_id, name))
    if path is None:
        raise HTTPException(status_code=404, detail=f"no file {name} of {job_id} was handed over")
    return StreamingResponse(election.seal_file(held["key"], job_id, name, path),
                             media_type="application/octet-stream")


@router.post("/pool/handover/done")
def pool_handover_done(request: Request) -> dict[str, Any]:
    """The maker has every file: this machine stops serving.

    Said under the handover's key (`election.done_proof`), not by the token
    alone: the token is readable by whoever is on the path, and a `done` from
    them stopped this machine before the maker had what it needs."""
    held = _handing(request)
    proof = request.headers.get("x-dscp-done", "")
    if not hmac.compare_digest(proof.encode(), election.done_proof(held["key"], held["token"]).encode()):
        raise HTTPException(status_code=403, detail="that is not the maker saying it has every file")
    held["done"] = True
    return {"ok": True}


def reset() -> None:
    """Forget the requests already answered: they were of the pool being replaced."""
    with _handover_asked_lock:
        _handover_asked.clear()
