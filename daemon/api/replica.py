"""The pool's state for a machine that may stand in (D37): the database as a
file, who would coordinate next, and the files an unfinished job needs.

Split out of `daemon/api/orchestrator.py` (W25). The coordinator's own state
(the store, the registry, the job queue, the pool) is read through that module
at call time, since `reset_state` and `configure_pool` rebind it.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from daemon.api import auth, datasets, transfer
from daemon.api import orchestrator as orch
from daemon.models import pool as pools
from daemon.models import succession
from daemon.scheduler.failure import NodeHealth
from daemon.scheduler.jobs import TERMINAL
from daemon.store.sqlite import Store
from daemon.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter()


# How often a copy of the database is made at most. Training writes a row a
# step, so without this every machine that asks would be handed a new copy.
REPLICA_MIN_S = 10.0
_replica_lock = threading.Lock()
# The copy on offer: its file, term, sequence, digest, and when it was made.
_replica: tuple[Path, int, int, str, float] | None = None

# What a standby holds of one job's files at most. A LoRA job's are megabytes;
# a full-weight job's global weights are the model, rewritten at every outer
# close, and sending that to every machine every close would cost the pool
# more than the sync it protects.
REPLICA_JOB_MAX_BYTES = int(float(os.environ.get("DSCP_REPLICA_MAX_GB", "2")) * 1e9)


@router.get("/replica")
def replica(request: Request, node_id: str = "", have: str = "") -> Response:
    """The pool's state as a file, for a machine that may have to stand in (D37).

    Any machine of the pool may ask, with the copy it holds as `have`
    (`<term>.<seq>`). 202 `current` when that is the one on offer; otherwise a
    consistent copy of the database with its term, sequence and digest. A
    machine asks at every heartbeat, so what it holds is at most that old.

    It is the database and not the files it names: the weights of an
    unfinished job are fetched by digest, separately (U2).

    Over the sealed port only, where the pool has one. Everything a
    coordinator knows is in this file.
    """
    global _replica
    node = auth.verify_worker(request, node_id)
    store = _standby(request)
    with _replica_lock:
        now = time.monotonic()
        stale = _replica is None or (now - _replica[4] >= REPLICA_MIN_S and store.changed())
        if stale:
            folder = Path(store.path).parent / "replica-out"
            scratch = folder / "next.db"
            term, seq, digest = store.snapshot(scratch, roster=_roster())
            # Named by what it is, so one being read is never the one replaced.
            path = folder / f"{term}-{seq}.db"
            scratch.replace(path)
            for old in folder.glob("*.db"):
                if old != path and (_replica is None or old != _replica[0]):
                    old.unlink(missing_ok=True)
            _replica = (path, term, seq, digest, now)
            log.info("replica made", term=term, seq=seq, bytes=path.stat().st_size)
        path, term, seq, digest, _ = _replica  # type: ignore[misc]
    # What it says it holds is what the succession order ranks it by, and it
    # can hold no copy newer than the one on offer: a number past that put any
    # machine first, and one past 64 bits made every machine's roster
    # unreadable (`Entry.replica` is two u64s), so nobody could stand in.
    held = have.split(".")
    if len(held) == 2 and all(part.isascii() and part.isdigit() and len(part) <= 20 for part in held):
        orch._registry.set_replica_held(node, *min((int(held[0]), int(held[1])), (term, seq)))
    if have == f"{term}.{seq}":
        return JSONResponse(status_code=202, content={"state": "current", "term": term, "seq": seq})
    return FileResponse(
        path,
        media_type="application/octet-stream",
        headers={"x-dscp-sha256": digest, "x-dscp-term": str(term), "x-dscp-seq": str(seq)},
    )


def _standby(request: Request) -> Store:
    """What a machine of the pool would stand in with, once it has shown its token."""
    if orch._store is None or orch._store.path == ":memory:":
        raise HTTPException(
            status_code=404,
            detail="this coordinator keeps no database, so there is nothing to stand in with",
        )
    if orch.get_pool().sealed_port and request.url.scheme != "https":
        raise HTTPException(
            status_code=403,
            detail=f"the pool's state is given over the sealed port only ({orch.get_pool().sealed_port})",
        )
    return orch._store


def _roster() -> list[dict[str, Any]]:
    """Every machine that is here now and has a key, with what ranks it (D37).

    Here now, because a ballot comes from a machine that is running. With a
    key, because a ballot is a signature and a machine enrolled by the shared
    secret alone has nothing to sign with.
    """
    out: list[dict[str, Any]] = []
    for view in orch._registry.snapshot():
        report = view.report
        if view.health in (NodeHealth.DRAINING, NodeHealth.UNKNOWN) or orch._store is None:
            continue
        device = orch._store.device_by_node(report.node_id)
        if device is None or device.get("refused_at"):
            continue
        facts = orch._registry.standby_of(report.node_id)
        free = (orch._registry.storage_of(report.node_id) or {}).get("free_bytes")
        out.append({
            "id": device["device_id"],
            "node_id": report.node_id,
            "public_key": bytes(device["public_key"]).hex(),
            "tier": report.tier,
            "wired": any(e.kind == "wired" for e in report.endpoints),
            "battery": bool(facts.get("battery")),
            "dialable": orch._registry.dialable_of(report.node_id),
            "free_gb": round(free / 1e9, 1) if isinstance(free, int) else 0.0,
            "replica": list(facts.get("replica", (0, 0))),
            "boot_at": int(facts.get("boot_at", 0)),
            # Where the others would find it, if it were the one.
            "host": report.host,
            "addrs": [e.addr for e in report.endpoints],
        })
    for entry in out:
        # The pool's word that it may, given while the pool can still speak,
        # and only to a machine that could. Anything else in a row is a claim;
        # this is the part a machine cannot make for itself.
        # A machine that took the pool over repeats the pool's word where it
        # holds one that is still good, and gives none of its own.
        if succession.able(entry):
            with contextlib.suppress(pools.PoolError):
                entry["may_coordinate"] = orch.get_pool().may_coordinate(
                    entry["id"], bytes.fromhex(entry["public_key"]),
                )
    return sorted(out, key=lambda e: e["id"])


def _word(roster: list[dict[str, Any]]) -> dict[str, Any]:
    """The pool's signature over who is in it, made again only when that
    changes.

    Every machine asks at its own heartbeat, and each has to hold the same
    word: a machine refuses a claim counted against an older list than its
    own, so a word signed afresh for each asker would have every machine
    refusing every other's.
    """
    ids = sorted(e["id"] for e in roster)
    if orch._roster_word is None or orch._roster_word["ids"] != ids:
        orch._roster_word = orch.get_pool().roster_word(ids)
    return orch._roster_word


@router.get("/replica/roster")
def replica_roster(request: Request, node_id: str = "") -> dict[str, Any]:
    """Who is in the pool now, and the order they would coordinate in (D37).

    The same rows are in the copy of the database (`roster`), for the machine
    that takes over; this is them for the machines that would vote, which
    compute the same order themselves (`daemon/succession.json`).
    """
    auth.verify_worker(request, node_id)
    _standby(request)
    roster = _roster()
    return {
        "roster": roster,
        # What a majority is a majority of (`models/election.py`).
        "word": _word(roster),
        "order": succession.rank(roster),
        "unable": succession.unable(roster),
    }


@router.get("/replica/files")
def replica_files(request: Request, node_id: str = "") -> dict[str, Any]:
    """What the database's rows point at, for every job that is not over (D37).

    A copy of the database knows every job and holds none of their weights:
    the rows name files on this machine's disk. These are those files, each
    with its size and digest, so a standby fetches the ones it lacks and
    nothing twice. A finished job's are not listed: its artefact is fetched by
    whoever wants it, and a successor has nothing to resume.

    A job whose files pass `DSCP_REPLICA_MAX_GB` (2) is in `left_out` with
    its size, not in `files`: a standby knows it does not hold that job.
    """
    node = auth.verify_worker(request, node_id)
    store = _standby(request)
    # A laptop may stand in (D37), and holds no private job's files (D12): it
    # is told it does not hold that job, as for one too large to copy.
    lab = not auth.enabled() or orch._is_lab(node)
    files: list[dict[str, Any]] = []
    left_out: list[dict[str, Any]] = []
    for job in orch._jobs.all():
        if job.state in TERMINAL:
            continue
        found = [(f, held) for f in transfer._job_files(store, job.job_id) if (held := transfer._size_and_digest(f))]
        total = sum(size for _, (size, _) in found)
        if total > REPLICA_JOB_MAX_BYTES or (orch._private(job) and not lab):
            left_out.append({"job_id": job.job_id, "bytes": total})
            continue
        files.extend(
            {"path": f"shards/{job.job_id}/{f.name}", "bytes": size, "sha256": digest}
            for f, (size, digest) in found
        )
    for f in _uploaded_datasets(private=lab):
        if held := transfer._size_and_digest(f):
            files.append({"path": f"datasets/{f.name}", "bytes": held[0], "sha256": held[1]})
    return {"files": files, "left_out": left_out}


def _uploaded_datasets(private: bool = True) -> list[Path]:
    """The uploaded datasets (`file:<id>`) of every job that is not over,
    which a stand-in could not lease new windows of without (U2). Each is
    capped at `MAX_DATASET_BYTES` when it is uploaded. `private=False` leaves
    out any a private job reads (D12)."""
    out: dict[str, Path] = {}
    directory = datasets._dataset_dir()
    for job in orch._jobs.all():
        if job.state in TERMINAL or not job.dataset:
            continue
        name = orch._uploaded_name(job)
        if name and (private or not orch._private_dataset(name)):
            # Found by listing the folder and never by joining the name to it.
            match = [f for f in directory.glob("*.jsonl") if f.name == name and f.is_file()]
            if match:
                out[name] = match[0]
    return [out[n] for n in sorted(out)]


@router.get("/replica/datasets/{dataset_id}")
def replica_dataset(dataset_id: str, request: Request, node_id: str = "") -> Response:
    """One of the uploaded datasets `/replica/files` lists, with its digest."""
    node = auth.verify_worker(request, node_id)
    _standby(request)
    lab = not auth.enabled() or orch._is_lab(node)
    match = [f for f in _uploaded_datasets(private=lab) if f.name == dataset_id]
    if not match:
        raise HTTPException(status_code=404, detail=f"no dataset {dataset_id} of an unfinished job")
    return FileResponse(match[0], media_type="application/x-ndjson",
                        headers={"x-dscp-sha256": transfer._file_digest(match[0])})


@router.get("/replica/files/{job_id}/{name}")
def replica_file(job_id: str, name: str, request: Request, node_id: str = "") -> Response:
    """One of the files `/replica/files` lists, with its digest."""
    node = auth.verify_worker(request, node_id)
    store = _standby(request)
    job = orch._jobs.get(job_id)
    if job is not None and orch._private(job):
        orch._lab_only(node, orch.PRIVATE_TIER_1)
    # Found by listing the folder and never by joining the name to it, which
    # is what keeps a name from being a path.
    match = [f for f in transfer._job_files(store, job_id) if f.name == name] if job else []
    held = transfer._size_and_digest(match[0]) if match else None
    if held is None or job is None or job.state in TERMINAL:
        raise HTTPException(status_code=404, detail=f"no file {name} of an unfinished job {job_id}")
    return FileResponse(
        match[0], media_type="application/octet-stream",
        headers={"x-dscp-sha256": held[1]},
    )


def reset() -> None:
    """Forget the copy on offer: it was of the database being closed."""
    global _replica
    with _replica_lock:
        _replica = None
