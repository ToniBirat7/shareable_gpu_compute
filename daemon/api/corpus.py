"""Built corpora, shared (D37): one machine builds a corpus, the rest fetch it.

Split out of `daemon/api/orchestrator.py` (W25). State the coordinator owns
(the job queue, the dataset folder) is read through that module at call time,
never copied at import: `reset_state` rebinds it, and tests patch it there.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from daemon.accounting.commit import MAX_WINDOWS as MAX_CLAIM_WINDOWS
from daemon.api import auth, datasets, transfer
from daemon.api import orchestrator as orch
from daemon.data import prepare as corpora
from daemon.data import spans
from daemon.data.source import DatasetSpec
from daemon.data.store import Corpus
from daemon.scheduler.jobs import Job
from daemon.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter()

# ───────────────────────── built corpora, shared (D37) ─────────────────────────
#
# A dataset becomes a corpus on a machine that has the tokeniser, and it used to
# become one on *every* machine that reads data: each downloaded the dataset,
# tokenised it and wrote the same file. Now one builds it and the rest fetch it,
# so only one machine in a pool needs the internet and the minutes.
#
# The name is the one `daemon/data/prepare.py::cache_key` computes - a hash of
# the spec, the tokeniser's vocabulary and the window width - so the asker has
# already decided exactly which bytes it wants and nothing here has to. What
# this adds is who builds: the first machine to ask for a corpus nobody has is
# told to build it, and every later one is told to wait.
#
# **A corpus is trusted as far as the machine that built it.** Any enrolled
# worker may be the builder, which is the trust an averaged gradient from that
# machine already gets. The digest protects the transfer, not the contents.

# How long a machine told to build is waited for. Its trainer dying takes the
# claim with it only through this, so it bounds how long a job waits on a
# builder that is gone; the next asker inherits the build.
CORPUS_CLAIM_S = 1800.0
# How long a build here may take to say which corpus it builds, and to build
# it; past either it is stopped. With no deadline, one hung before it said its
# name had every corpus nobody held answered "wait", and one hung after held a
# claim that never lapses (D22). Six hours is past any corpus a coordinator
# builds from one dataset.
CORPUS_NAME_S = 300.0
CORPUS_BUILD_S = 6 * 3600.0

_CORPUS_NAME = re.compile(r"[0-9a-f]{32}\.bin")
_corpus_claims: dict[str, tuple[str, float]] = {}
_corpus_lock = threading.Lock()
# Who holds a claim when the builder is this process. Not a name a machine can
# register under, so no worker is ever taken for it.
COORDINATOR = "the coordinator"
# Builds started here whose corpus has no name yet: the few seconds it takes a
# process to load a tokeniser. A machine that asks in them is told to wait.
_corpus_pending = 0


def _corpus_path(name: str) -> Path:
    """Where a shared corpus lives. 404 for any name `cache_key` cannot produce,
    which is also what keeps a name from being a path."""
    if not _CORPUS_NAME.fullmatch(name):
        raise HTTPException(status_code=404, detail=f"no corpus {name}")
    return datasets._dataset_dir() / "corpora" / name


@router.get("/corpora/{name}")
def fetch_corpus(
    name: str, request: Request, node_id: str = "", probe: bool = False,
) -> Response:
    """The corpus, or what the asker should do about there not being one.

    202 with `state: build` makes the asker the builder; `state: wait` means
    somebody else is and it should ask again. The same machine asking twice
    keeps its claim, so a supervisor that restarts is not told to wait for
    itself.

    `probe` asks only whether it is here - no bytes and no claim - which is what
    a machine that already holds the corpus asks before sending it.
    """
    node = auth.verify_worker(request, node_id)
    path = _corpus_path(name)
    if orch._private_corpus(name):
        orch._lab_only(node, orch.PRIVATE_TIER_1)
    if probe:
        return JSONResponse(
            status_code=200 if path.exists() else 202,
            content={"state": "ready" if path.exists() else "absent"},
        )
    if path.exists():
        corpora.used(path)
        return FileResponse(
            path,
            media_type="application/octet-stream",
            headers={"x-dscp-sha256": path.with_suffix(".sha256").read_text().strip()},
        )
    now = time.monotonic()
    # A Tier 2 machine is told to build and holds no claim: what it builds it
    # keeps (`share_corpus`), so nobody waits on it.
    claims = not auth.enabled() or orch._is_lab(node)
    with _corpus_lock:
        # A lapsed claim is one nobody holds; kept, there was one per name
        # ever asked for (D15). The coordinator's own build never lapses.
        for other, (_, at) in list(_corpus_claims.items()):
            if now - at > CORPUS_CLAIM_S:
                del _corpus_claims[other]
        holder, since = _corpus_claims.get(name, ("", 0.0))
        if not holder and _corpus_pending:
            # A build started here may be this corpus; it says within seconds.
            holder = COORDINATOR
        elif not holder or holder == node or now - since > CORPUS_CLAIM_S:
            if claims:
                _corpus_claims[name] = (node, now)
            holder = node
    state = "build" if holder == node else "wait"
    log.info("corpus asked for", corpus=name, node_id=node, state=state, builder=holder)
    return JSONResponse(status_code=202, content={"state": state, "builder": holder})


def _job_windows(job: Job) -> tuple[int, int]:
    """The window width and seed a job's trainers read its corpus at."""
    try:
        seed = DatasetSpec.from_json(json.loads(job.dataset)).seed if job.dataset else -1
    except (ValueError, TypeError, KeyError):
        seed = -1
    return job.seq_len + 1, seed



@router.get("/corpora/{name}/span")
def fetch_span(
    name: str, request: Request, node_id: str = "", job_id: str = "",
    width: int = Query(ge=2, le=1 << 20), seed: int = 0,
    start: int = -1, end: int = -1, epoch: int = Query(0, ge=0),
    wrap: int = Query(0, ge=0), held: int = Query(0, ge=0),
    holdout: float = Query(0.0, ge=0.0, lt=1.0), windows: str = "",
) -> Response:
    """The windows a machine is about to train on, cut out of a corpus (D25).

    Three askings. `held` is the held-out set every group evaluates on.
    `start` and `end` are positions of `epoch`, with the first `wrap` of the
    next pass after them. Neither, and it is the lease this machine's group
    holds in `job_id`, issued now if it has none - which is how a stage that
    started before the corpus was built gets a span and not the corpus.

    202 where there is no span to send, saying why: `absent` when the corpus is
    not here, `whole` when the corpus is what to fetch - no lease to cut, or
    one so large that a span of it would be most of the file.

    A fourth, `windows`: those ids, in that order, which a verifier recomputes
    a claim from (D20).
    """
    node = auth.verify_worker(request, node_id)
    path = _corpus_path(name)
    if orch._private_corpus(name):
        orch._lab_only(node, orch.PRIVATE_TIER_1)

    def told(state: str) -> Response:
        return JSONResponse(status_code=202, content={"state": state})

    if not path.exists():
        return told("absent")
    try:
        with Corpus(path) as corpus:
            if windows:
                try:
                    wids = [int(w) for w in windows.split(",")]
                except ValueError:
                    raise HTTPException(status_code=422, detail="windows are ids") from None
                total = corpus.windows(width)
                if len(wids) > MAX_CLAIM_WINDOWS or any(not 0 <= w < total for w in wids):
                    raise HTTPException(
                        status_code=422,
                        detail=f"at most {MAX_CLAIM_WINDOWS} windows, each below {total}")
                blob = spans.chosen(corpus, wids, width)
            elif held:
                blob = spans.held(corpus, width, seed, holdout, held)
            else:
                if start < 0:
                    job = orch._jobs.get(job_id) if job_id else None
                    gid = orch._jobs.group_of(job, node) if job is not None else None
                    if job is None or gid is None:
                        return told("whole")
                    if job.corpus_windows <= 0 and (width, seed) == _job_windows(job):
                        # Built here, so no stage has reported its size yet.
                        # At the job's own width and seed only: the query is
                        # the asker's, and the first count is the ledger's.
                        orch._jobs.note_corpus(job, {"windows": corpus.windows(width), "seed": seed})
                    lease = orch._jobs.lease_for(job, gid, node)
                    if lease is None:
                        return told("whole")
                    start, end, epoch = lease.read_from, lease.end, lease.epoch
                # A span that is most of the corpus saves nothing and is built in memory.
                if (end - start) * 2 > corpus.windows(width):
                    return told("whole")
                blob = spans.leased(corpus, width, seed, start, end, epoch, wrap)
    except spans.TooLarge:
        return told("whole")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    corpora.used(path)
    return Response(
        content=blob, media_type="application/octet-stream",
        headers={"x-dscp-sha256": hashlib.sha256(blob).hexdigest()},
    )


def _python_with_transformers(home: Path) -> str | None:
    """A Python on this machine that can tokenise: this one, or the training
    runtime's. The interpreter the binary builds for the coordinator cannot."""
    if importlib.util.find_spec("transformers") is not None:
        return sys.executable
    runtime = home / "runtime"
    if not runtime.is_dir():
        return None
    # The worker's rule (`python_path_in`): never a dot-prefixed one, which is
    # a runtime still being staged.
    for candidate in sorted(runtime.iterdir()):
        python = candidate / "bin" / "python3"
        if not candidate.name.startswith(".") and python.exists():
            return str(python)
    return None


def _corpus_builder(job: Job, scratch: Path) -> list[str] | None:
    """The command that builds this job's corpus on this machine, or None.

    It can be built here when the dataset is an upload, so the file is already
    here; the model's tokeniser is in this machine's `models/`; and some Python
    here has `transformers`. Anything else is built by a worker, as before.
    """
    if not job.dataset or not str(json.loads(job.dataset).get("source", "")).startswith("file:"):
        return None
    # A name, or a Hub id `org/name`; anything else is not looked up.
    parts = Path(job.model_name).parts
    if not 1 <= len(parts) <= 2 or Path(job.model_name).is_absolute() or ".." in parts:
        return None
    home = Path(os.environ.get("DSCP_HOME") or Path.home() / ".dscp")
    # Where a worker on this machine keeps its models, said the way it says it,
    # and looked up as it looks: a Hub id's own folder, or the copy kept under
    # its basename (U19, `local_model_dir` in worker/src/main.rs).
    models = Path(os.environ.get("DSCP_MODEL_DIR") or home / "models").expanduser()
    exact = models / job.model_name
    model_dir = exact if exact.exists() else models / parts[-1]
    if not any((model_dir / f).exists() for f in ("tokenizer.json", "tokenizer_config.json")):
        return None
    python = _python_with_transformers(home)
    if python is None:
        return None
    return [
        python, "-m", "daemon.data.build",
        "--spec", job.dataset, "--model-dir", str(model_dir),
        "--uploads", str(datasets._dataset_dir()), "--into", str(scratch),
        "--width", str(job.seq_len + 1),
    ]


def _build_corpus_here(job: Job) -> bool:
    """Start building this job's corpus on this machine, if it can be built here."""
    global _corpus_pending
    # Beside `corpora/`, so the finished file is renamed into it on one filesystem.
    scratch = datasets._dataset_dir() / "corpora-building" / job.job_id
    try:
        command = _corpus_builder(job, scratch)
    except (OSError, ValueError):
        command = None
    if command is None:
        return False
    with _corpus_lock:
        _corpus_pending += 1
    threading.Thread(
        target=_run_corpus_build, args=(job.job_id, command, scratch),
        name=f"corpus-{job.job_id}", daemon=True,
    ).start()
    return True


def _run_corpus_build(job_id: str, command: list[str], scratch: Path) -> None:
    """Run the builder, hold the claim while it runs, and place what it built.

    The claim does not lapse while this process is alive to release it: a build
    that takes an hour is still a build, and a second one beside it helps nobody.
    Whatever happens the claim goes at the end, so a build that fails here hands
    the work to the next machine that asks, at once.
    """
    global _corpus_pending
    name, pending, error = "", True, ""
    stops: list[threading.Timer] = []
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            # `daemon` is imported from where this process got it.
            cwd=str(Path(__file__).resolve().parents[2]),
        )
        stops = [
            threading.Timer(CORPUS_NAME_S, lambda: None if name else proc.kill()),
            threading.Timer(CORPUS_BUILD_S, proc.kill),
        ]
        for stop in stops:
            stop.daemon = True
            stop.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                said = json.loads(line)
            except ValueError:
                continue
            if not isinstance(said, dict):
                continue
            error = str(said.get("error", error))
            candidate = f"{said.get('key', '')}.bin"
            if name or not _CORPUS_NAME.fullmatch(candidate):
                continue
            with _corpus_lock:
                holder, since = _corpus_claims.get(candidate, ("", 0.0))
                taken = _corpus_path(candidate).exists() or (
                    bool(holder) and time.monotonic() - since <= CORPUS_CLAIM_S
                )
                if not taken:
                    _corpus_claims[candidate] = (COORDINATOR, float("inf"))
                _corpus_pending -= 1
                pending = False
            # Named before the file is there to be asked for (D12).
            orch._jobs.name_corpus(job_id, candidate)
            if taken:
                # It is here already, or a machine is building it: one is enough.
                proc.terminate()
                break
            name = candidate
        code = proc.wait()
        built = scratch / name
        if not name:
            log.info("corpus not built here", job_id=job_id, why=error or "already had or claimed")
        elif code != 0 or not built.exists():
            log.warning("corpus build here failed", job_id=job_id, corpus=name, code=code, why=error)
        else:
            dest = _corpus_path(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            size = built.stat().st_size
            # The digest first, as when a machine sends one: a corpus is served
            # the moment it has its name, and it is served with its digest.
            dest.with_suffix(".sha256").write_text(transfer._sha256_of(built))
            os.replace(built, dest)
            corpora.trim(dest.parent, keep=dest, in_use=orch._corpora_in_use())
            log.info("corpus built here", job_id=job_id, corpus=name, bytes=size)
    except OSError as exc:
        log.warning("corpus build here failed", job_id=job_id, corpus=name, why=str(exc))
    finally:
        for stop in stops:
            stop.cancel()
        with _corpus_lock:
            if pending:
                _corpus_pending -= 1
            if name and _corpus_claims.get(name, ("", 0.0))[0] == COORDINATOR:
                del _corpus_claims[name]
        shutil.rmtree(scratch, ignore_errors=True)


@router.put("/corpora/{name}")
async def share_corpus(
    name: str, request: Request, node_id: str = "", job_id: str = "",
) -> dict[str, Any]:
    """Take a built corpus from the machine that built it.

    The first one stored stays: the name already fixes the bytes, so a second
    upload could only be the same file or a wrong one.

    From a Tier 1 machine only. Nothing here can tell the right bytes from
    wrong ones, the name being a hash of the inputs and not of the file, and
    every group of every job on the dataset trains on what is stored: one
    laptop's upload would choose all of their data. A Tier 2 machine builds
    its own and keeps it. `job_id` is the job it was built for, named before
    the file is, so a private job's corpus is never served unmarked (D12).
    """
    node = auth.verify_worker(request, node_id)
    path = _corpus_path(name)
    orch._lab_only(node, (
        "a corpus every group trains on is taken from a Tier 1 machine only: "
        "its bytes cannot be checked against its name, so a Tier 2 machine "
        "builds its own and keeps it"
    ))
    if job_id:
        orch._jobs.name_corpus(job_id, name)
    if path.exists():
        return {"stored": False, "bytes": path.stat().st_size}
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            async for chunk in request.stream():
                size += len(chunk)
                if size > datasets.MAX_DATASET_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"over the {datasets.MAX_DATASET_BYTES} byte limit; a corpus "
                               f"this large is built by each machine that reads it",
                    )
                digest.update(chunk)
                handle.write(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="empty body")
        # The digest first: a corpus with no digest beside it cannot be served,
        # and one renamed into place is served the moment it exists.
        path.with_suffix(".sha256").write_text(digest.hexdigest())
        os.replace(temp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)
    with _corpus_lock:
        _corpus_claims.pop(name, None)
    # A corpus that goes is not lost: the next machine to ask is told to build.
    corpora.trim(path.parent, keep=path, in_use=orch._corpora_in_use())
    log.info("corpus shared", corpus=name, bytes=size, node_id=node)
    return {"stored": True, "bytes": size}


@router.delete("/corpora/{name}")
def release_corpus(name: str, request: Request, node_id: str = "") -> dict[str, bool]:
    """A builder that cannot build says so, and the next asker inherits at once.

    Without this a trainer that died building held its claim for
    `CORPUS_CLAIM_S`, and every other machine in the job waited that long.
    Only the holder's own claim: a name is not enough to take another's.
    """
    node = auth.verify_worker(request, node_id)
    _corpus_path(name)
    with _corpus_lock:
        held = _corpus_claims.get(name, ("", 0.0))[0] == node
        if held:
            del _corpus_claims[name]
    if held:
        log.info("corpus claim given up", corpus=name, node_id=node)
    return {"released": held}


def reset() -> None:
    """Forget every claim and pending build: they were of a pool being replaced."""
    global _corpus_pending
    with _corpus_lock:
        _corpus_claims.clear()
        _corpus_pending = 0
