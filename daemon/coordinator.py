"""The coordinator: the orchestrator surface served on its own.

    python -m daemon.coordinator                       # 127.0.0.1:8000
    python -m daemon.coordinator --host 0.0.0.0 --port 8123

It lives in `daemon/` so that the worker binary, which carries this package
(`worker/build.rs`), carries the coordinator too: `dscp coordinator` runs this
module with nothing else on the machine (D36). `scripts/ops/orchestrator.py`
is the same thing from a checkout.

`daemon/main.py` starts everything: a hivemind DHT, the model loader, the 3200
line inference API. That is right for a node that serves inference, and wrong
for what people need the orchestrator for, which is running workers against it
and serving the dashboard. Neither needs a GPU.

Same router, same `/api/v1` prefix, same module-level state. Nothing here is a
second implementation; it is the same one with less around it.

Bind to 0.0.0.0 when real workers on the LAN have to reach it. The default is
loopback because without `DSCP_ENROLMENT_SECRET` this has no authentication at
all (see the router's docstring), and a campus network is not the place to
discover that by accident.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import re
import shutil
import socket
import tempfile
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import daemon.api.orchestrator as orch
from daemon import first_contact
from daemon.api import auth, handover
from daemon.api.artefact import router as artefact_router
from daemon.api.corpus import router as corpus_router
from daemon.api.datasets import router as datasets_router
from daemon.api.devices import router as devices_router
from daemon.api.handover import router as handover_router
from daemon.api.orchestrator import router
from daemon.api.release import router as release_router
from daemon.api.replica import router as replica_router
from daemon.api.sync import router as sync_router
from daemon.config import get_settings
from daemon.models import election
from daemon.models.pool import Pool, PoolError
from daemon.store.sqlite import Store, StoreDamaged
from daemon.utils.logging import audit, configure
from daemon.utils.memory import one_malloc_arena

# Beside the ledger the inference daemon already keeps, and separate from it:
# that one meters GPU-seconds for inference, which is precisely what D14 rejects
# for training.
DEFAULT_DB = "data/orchestrator.db"


def pool_for(db_path: str | None, key_path: str | None, name: str, port: int,
             host: str = "", successor: str | None = None, device_key: str | None = None,
             held_roster: str | None = None) -> Pool:
    """This pool's key: where it was told to be, else beside the database it
    belongs with, else one that lasts as long as a database kept in memory.

    With `successor`, this machine did not make the pool and has no key of
    it: it coordinates on its own key and the claim in that file (D37).
    """
    if successor:
        import json

        from daemon.models.election import Regent

        if not device_key:
            raise SystemExit("--successor needs --device-key, this machine's own key")
        held = json.loads(Path(held_roster).read_text()) if held_roster else {}
        return Regent(
            Path(device_key).read_bytes()[:32], json.loads(Path(successor).read_text()),
            held.get("roster"), name, port, host,
        )
    if key_path:
        return Pool.load_or_create(key_path, name, port, host)
    if db_path and db_path != ":memory:":
        return Pool.load_or_create(
            Path(db_path).resolve().parent / "pool.key", name, port, host
        )
    return Pool.ephemeral(name, port, host)


# What the process ends with when the pool is coordinated by another machine
# at a later term. The unit does not start it again on this one
# (`RestartPreventExitStatus`): asked again in ten seconds, the answer is the same.
# A Mac's LaunchAgent can only spare a clean exit from being started again, so
# it asks for 0 instead (`DSCP_MOVED_ON_EXIT`, `worker/src/login.rs`).
MOVED_ON = int(os.environ.get("DSCP_MOVED_ON_EXIT", "3"))
# How often the machine that made the pool asks whether it still coordinates it.
ASK_EVERY_S = 60.0

# What a stand-in answers while it hands the pool back.
HANDING_ANSWERS = ("/api/v1/pool/handover", "/api/v1/workers/heartbeat", "/health", "/api/v1/health")

# Every JSON route reads its whole body before its handler runs, and so before
# any credential is looked at: one 300 MB POST to an open route took this
# process from 83 MB to 983 MB, and answered it. The largest body a route here
# takes is a progress report carrying a generate job's answers, about 8 MB.
MAX_BODY = 16 * 1024 * 1024
# The routes that take files. Each streams to disk under a cap of its own.
STREAMED = re.compile(
    r"^/api/v1/(jobs/[^/]+/adapter|jobs/[^/]+/sync/[^/]+(/share)?|datasets|corpora/[^/]+)$")


class BodyCap:
    """Refuses a body over `MAX_BODY` before anything reads it. A declared
    length is answered 413 at once; a chunked body is cut off where it passes
    the cap, which the app sees as the client going away."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or STREAMED.match(scope["path"]):
            await self.app(scope, receive, send)
            return
        length = dict(scope["headers"]).get(b"content-length", b"0")
        if not length.isdigit() or int(length) > MAX_BODY:
            await JSONResponse(status_code=413, content={
                "detail": f"a request body here is at most {MAX_BODY >> 20} MB"})(scope, receive, send)
            return
        seen = 0

        async def capped() -> Any:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > MAX_BODY:
                    return {"type": "http.disconnect"}
            return message

        await self.app(scope, capped, send)


_moved: tuple[election.Tally, str] | None = None
# What is serving, so that it can be told to stop. Not by a signal: uvicorn
# raises a signal it caught again once it has stopped, and the process would
# end before it said why or set its claim aside.
_serving: list[uvicorn.Server] = []


def _stop_serving() -> None:
    for server in _serving:
        server.should_exit = True


def reclaim(pool: Pool, db_path: str) -> int:
    """Take the pool back from the machine that coordinated it in this one's
    place (D37). Returns the term this machine coordinates at from here.

    Its state is fetched first, sealed to this machine: whatever happened
    while this one was away happened there. This machine's own database is
    kept beside it, not overwritten.
    """
    import json
    import sqlite3
    import urllib.request

    db = Path(db_path)
    part = db.with_suffix(".reclaimed")
    fetched = db.with_suffix(".reclaimed.json")
    found = moved_on(pool, db_path, elected_only=False)
    if found is None and fetched.is_file() and part.is_file():
        # Fetched in full and the stand-in told, and then this machine stopped
        # (the reply to `done` lost, a crash) before it put the state in place.
        # The stand-in has stopped and set its own aside, so this is the
        # pool's state and nowhere else is (review, 2026-11-08).
        return _install_reclaimed(db, part, fetched)
    if found is None:
        raise SystemExit("nobody coordinates this pool in this machine's place: there is "
                         "nothing to take back. Start it as usual: dscp coordinator")
    counted, base = found
    asked, mine = election.ask_back(pool)
    req = urllib.request.Request(f"{base}/api/v1/pool/handover", data=json.dumps(asked).encode(),
                                 headers={"content-type": "application/json"})
    try:
        # The stand-in reads every job file it holds before it answers.
        with urllib.request.urlopen(req, timeout=600) as resp:  # noqa: S310
            answer = json.loads(resp.read())
    except OSError as exc:
        raise SystemExit(f"the machine at {base} did not hand the pool back: {exc}") from exc
    try:
        state, key = election.taken_back(pool.pool_id, counted, mine, asked, answer)
    except PoolError as exc:
        raise SystemExit(str(exc)) from exc
    fetched.unlink(missing_ok=True)
    part.write_bytes(state)
    with contextlib.closing(sqlite3.connect(part)) as check:
        if check.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SystemExit("the pool's state arrived damaged; this machine's own is untouched")
        try:
            listed = json.loads(check.execute("SELECT manifest FROM handover").fetchone()[0])
        except sqlite3.OperationalError as exc:
            raise SystemExit("the stand-in runs another version and listed no files; "
                             "this machine's own state is untouched") from exc
        check.execute("DROP TABLE handover")
        check.commit()
    said = {"authorization": f"Bearer {listed['token']}"}

    def fetch(job_id: str, name: str) -> Any:
        url = f"{base}/api/v1/pool/handover/files/{quote(job_id)}/{quote(name)}"
        return urllib.request.urlopen(urllib.request.Request(url, headers=said), timeout=120)  # noqa: S310

    shards = db.resolve().parent / "shards"
    try:
        staged = take_files(listed, shards, key, fetch)
        # Kept before the stand-in is told, so that whatever stops this machine
        # between that and the install below, asking again finishes it.
        _write_synced(fetched, json.dumps({
            "listed": listed, "staged": str(staged), "term": counted.term, "at": base,
        }).encode())
        # Told before this machine coordinates: a stand-in that never hears it
        # takes the pool up again, and this one must not then hold it too.
        proof = {**said, "x-dscp-done": election.done_proof(key, listed["token"])}
        urllib.request.urlopen(urllib.request.Request(  # noqa: S310
            f"{base}/api/v1/pool/handover/done", data=b"", headers=proof, method="POST"), timeout=30).close()
    except (OSError, PoolError) as exc:
        raise SystemExit(f"the pool's files did not all come back from {base} ({exc}); this "
                         "machine's own state is untouched. Ask again within ten minutes: "
                         "dscp coordinator reclaim") from exc
    return _install_reclaimed(db, part, fetched)


def _write_synced(path: Path, data: bytes) -> None:
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temp, path)


def _install_reclaimed(db: Path, part: Path, fetched: Path) -> int:
    """The state `reclaim` fetched, put in place at the next term. This
    machine's own database and shards are kept beside it."""
    said = json.loads(fetched.read_text())
    listed, term = said["listed"], int(said["term"])
    put_files(listed, Path(said["staged"]), db.resolve().parent / "shards")
    for suffix in ("", "-wal", "-shm"):
        old = Path(f"{db}{suffix}")
        if old.exists():
            old.rename(f"{db}{suffix}.before-reclaim")
    part.rename(db)
    store = Store(db)
    try:
        store.raise_term(term + 1)
    finally:
        store.close()
    fetched.unlink(missing_ok=True)
    audit().info("pool taken back", term=term + 1, from_term=term, at=said.get("at", ""),
                 files=len(listed["files"]))
    return term + 1


def _plain(name: str) -> str:
    """A job's id or a file's name from the stand-in's list, which is never a path."""
    if not name or name != Path(name).name or name.startswith("."):
        raise PoolError(f"the stand-in listed {name!r}, which is not a file's name")
    return name


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def take_files(listed: dict[str, Any], shards: Path, key: bytes,
               fetch: Callable[[str, str], Any]) -> Path:
    """Every file the stand-in listed, beside `shards` and not in it, each
    checked against the size and digest its sealed state gave. A file this
    machine already holds as listed is not fetched again. Returns the folder.

    Nothing in `shards` changes: until every file is here and whole, this
    machine's own state is what it was.
    """
    staging = shards.parent / "shards.reclaim"
    shutil.rmtree(staging, ignore_errors=True)
    for job_id in listed["running"]:
        _plain(job_id)
    for f in listed["files"]:
        job_id, name = _plain(f["job_id"]), _plain(f["name"])
        dest = staging / job_id / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        have = shards / job_id / name
        if have.is_file() and have.stat().st_size == f["bytes"] and _sha256(have) == f["sha256"]:
            try:
                os.link(have, dest)
            except OSError:
                shutil.copy2(have, dest)
            continue
        part = dest.with_name(f"{name}.part")
        with fetch(job_id, name) as answer, part.open("wb") as out:
            election.open_file(key, job_id, name, answer.read, out)
        if part.stat().st_size != f["bytes"] or _sha256(part) != f["sha256"]:
            raise PoolError(f"{job_id}/{name} is not the file the stand-in listed")
        part.rename(dest)
        print(f"  fetched {job_id}/{name} ({f['bytes']} bytes)", flush=True)
    return staging


def put_files(listed: dict[str, Any], staging: Path, shards: Path) -> None:
    """The fetched files, in their places. A job that is not over keeps only
    the stand-in's: a file of the same name this machine had from before is
    from before, and a row pointed at it would resume the job from the past.
    This machine's own are kept aside, as its database is."""
    aside = shards.parent / "shards.before-reclaim"
    for job_id in map(_plain, listed["running"]):
        if (shards / job_id).exists():
            shutil.rmtree(aside / job_id, ignore_errors=True)
            aside.mkdir(parents=True, exist_ok=True)
            (shards / job_id).rename(aside / job_id)
    for folder in sorted(staging.iterdir()) if staging.is_dir() else []:
        dest = shards / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in folder.iterdir():
            os.replace(f, dest / f.name)
    shutil.rmtree(staging, ignore_errors=True)


def hand_back_done(db_path: str | None, claim_path: str | None) -> None:
    """After the pool is handed back: this machine is a machine of the pool
    again. Its claim and its database are set aside, so its agent neither
    starts a coordinator on them again nor takes the pool over with them."""
    home = os.environ.get("DSCP_HOME")
    if db_path and db_path != ":memory:":
        shutil.rmtree(Path(db_path).resolve().parent / "handover", ignore_errors=True)
    for path in filter(None, (claim_path, db_path,
                              db_path and f"{db_path}-wal", db_path and f"{db_path}-shm",
                              home and f"{home}/data/replica/elected.json")):
        with contextlib.suppress(OSError):
            Path(path).rename(f"{path}.handed")


async def _handed() -> None:
    """Stop serving once the maker says it has every file of the pool it
    asked for back. A maker that asked and never said so has not taken the
    pool: after `HANDOVER_WAIT_S` this machine takes in what it is sent again,
    and the maker asks again if it still wants it."""
    import time

    while True:
        await asyncio.sleep(0.5)
        held = handover.handed_back
        if held.get("done"):
            await asyncio.sleep(1.0)
            _stop_serving()
            return
        if held and time.time() - held["at"] > handover.HANDOVER_WAIT_S:
            shutil.rmtree(held.get("folder") or "", ignore_errors=True)
            held.clear()
            audit().info("pool not taken back", waited_s=handover.HANDOVER_WAIT_S)
            print("  the machine that made the pool asked for it back and did not take it; "
                  "this machine coordinates it still", flush=True)


def moved_on(pool: Pool, db_path: str | None, elected_only: bool = True) -> tuple[election.Tally, str] | None:
    """Whether the pool is coordinated by another machine now, at a later
    term than this one's (D37): the machine that made it, back after being
    away, or a stand-in, after the others chose again without it.

    Asked of the machines in the last copy of the database, which is where
    this machine knows them from after a restart.
    """
    if not pool.port or not db_path or db_path == ":memory:" or not Path(db_path).is_file():
        return None
    store = Store(db_path)
    try:
        term, roster = store.replica_state()[0], store.roster()
    finally:
        store.close()
    # A stand-in's copy can be older than the claim it serves by.
    term = max(term, int((pool.claim or {}).get("term", 0)))
    return election.moved_on(pool.pool_id, roster, pool.port, term, elected_only=elected_only)


def said(found: tuple[election.Tally, str], maker: bool = True) -> str:
    counted, base = found
    if not maker:
        return (
            f"this pool is coordinated at {base} since term {counted.term}, chosen by "
            f"{counted.votes} of {counted.of} of its machines.\n"
            "This machine coordinated it in its maker's place, and does not now: the "
            "machines that followed the other would not come back to an earlier term."
        )
    return (
        f"this pool is coordinated at {base} since term {counted.term}, chosen by "
        f"{counted.votes} of {counted.of} of its machines while this one was away.\n"
        "This machine made the pool and does not coordinate it now: the machines that "
        "followed the other would not come back to an earlier term.\n"
        "To take it back, a person here runs: dscp coordinator reclaim"
    )


async def _watch(pool: Pool, db_path: str | None) -> None:
    """Stop serving the moment the others are found to have chosen one of
    themselves: a coordinator cut off with a minority must not go on
    coordinating it when the network comes back."""
    global _moved
    while True:
        await asyncio.sleep(ASK_EVERY_S)
        found = await asyncio.to_thread(election.moved_on, pool.pool_id, orch.last_roster(),
                                        pool.port, orch.term())
        if found:
            _moved = found
            audit().info("pool moved on", term=found[0].term, at=found[1],
                              votes=found[0].votes, of=found[0].of)
            _stop_serving()
            return


# Sent with every answer. The static pages carry inline scripts (Next's
# export), so scripts and styles allow them; what may be fetched is this origin
# and the Hub, which the job form reads a model's config from.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "; ".join((
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "font-src 'self' data:",
        "connect-src 'self' https://huggingface.co",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    )),
}


def create_app(db_path: str | None = DEFAULT_DB, web_dir: str | None = None,
               pool: Pool | None = None, reclaimed: bool = False) -> FastAPI:
    """The orchestrator's app. `web_dir`, when it holds the dashboard's static
    export (`DSCP_EXPORT=1 next build`), is served at `/` from the same port."""
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Before the router serves anything. An orchestrator that came up open
        # for even a second is one that was open on a shared network.
        cfg = get_settings()
        auth.configure(cfg.enrolment_secret, cfg.operator_token, cfg.machine_rpm)
        orch.configure_pool(pool)
        orch.start(db_path)
        if pool is not None and pool.claim is not None:
            orch.took_over(pool)
        elif reclaimed:
            orch.reclaimed()
        asks = []
        # Whoever coordinates asks whether the others chose another since.
        if pool is not None and pool.port:
            asks.append(asyncio.create_task(_watch(pool, db_path)))
        if pool is not None and pool.claim is not None:
            asks.append(asyncio.create_task(_handed()))
        try:
            yield
        finally:
            for task in asks:
                task.cancel()
            orch.stop()

    app = FastAPI(title="DSCP Orchestrator", version="0.1.0", lifespan=lifespan)
    app.include_router(router, prefix="/api/v1", tags=["orchestrator"])
    app.include_router(corpus_router, prefix="/api/v1", tags=["corpus"])
    app.include_router(replica_router, prefix="/api/v1", tags=["replica"])
    app.include_router(handover_router, prefix="/api/v1", tags=["handover"])
    app.include_router(devices_router, prefix="/api/v1", tags=["devices"])
    app.include_router(sync_router, prefix="/api/v1", tags=["sync"])
    app.include_router(artefact_router, prefix="/api/v1", tags=["artefact"])
    app.include_router(datasets_router, prefix="/api/v1", tags=["datasets"])
    app.include_router(release_router, prefix="/api/v1", tags=["release"])
    # OpenAI's paths, at the root where every client expects them (Q2).
    from daemon.api.openai import router as openai_router
    from daemon.api.openai import unreadable

    app.include_router(openai_router, tags=["openai"])
    # The campus model mirror (#34). A worker fetches every model from
    # `$DSCP_ORCHESTRATOR/mirror`, so without it a model not already on the
    # machine cannot be fetched at all. Its own prefix, because its file route
    # ends in a greedy `{filename:path}`.
    from daemon.api.mirror import mirror_router

    app.include_router(mirror_router, prefix="/mirror", tags=["mirror"])

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        if request.url.path.startswith("/v1/"):
            return unreadable(exc.errors())

        def _clean(obj: Any) -> Any:
            if isinstance(obj, float) and (math.isinf(obj) or math.isnan(obj)):
                return str(obj)
            if isinstance(obj, dict):
                return {k: _clean(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_clean(v) for v in obj]
            return obj

        return JSONResponse(
            status_code=422,
            content={"detail": _clean(jsonable_encoder(exc.errors()))},
        )
    # One origin when this serves the pages (D36), and the API is then nobody
    # else's to read from a browser: with `*`, any page anyone on the network
    # opened could read the fleet and call the open routes (UI review,
    # 2026-11-08). In development the pages are a separate origin, and only
    # then is CORS on. Never `allow_credentials`: the dashboard sends its token
    # in a header it sets itself, and a cookie would let any page drive this.
    pages = bool(web_dir and (Path(web_dir) / "index.html").is_file())
    if not pages:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def _headers(request: Request, call_next: Any) -> Any:
        """What a browser is told about every answer: never sniff a type, never
        frame a page (a framed dashboard is a clickjacked operator), and what a
        page may load. The operator's token lives in this origin's storage, so
        the policy is what limits a script that ever got in."""
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    @app.middleware("http")
    async def _handing_back(request: Request, call_next: Any) -> Any:
        """Once the pool is being handed back, what this machine took in would
        be lost: it is refused. Heartbeats are answered, or the pool's
        machines would count the handover as silence and choose another."""
        if handover.handed_back and not request.url.path.startswith(HANDING_ANSWERS):
            return JSONResponse(status_code=503, content={
                "detail": "this machine is handing the pool back to the machine that made it"})
        return await call_next(request)

    # Last, so it is outermost: nothing reads a body before it is measured.
    app.add_middleware(BodyCap)

    # The same check the router serves at /api/v1/health, mounted at the path
    # `scripts/ops/pool.sh` and every other `curl -f` already uses. It used to
    # be a hardcoded dict, so a wedged dispatcher answered exactly like a
    # working one and the pool script reported the orchestrator up.
    @app.get("/health")
    def health(response: Response) -> dict[str, Any]:
        return orch.health(response)

    # Last, so `/api/v1` and `/health` are matched first and the pages take
    # whatever is left. One port and one origin: the page needs no address to
    # be told, and no CORS to reach the API it was served beside (D36).
    if pages:
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


# How long an idle keep-alive connection is held open, in seconds.
#
# uvicorn's own default, written down rather than inherited, because a worker's
# HTTP client has to keep its connection pool *below* this number and something
# has to state it. reqwest holds a pooled connection for 90 s by default, so
# every request made more than KEEPALIVE_S after the previous one was handed a
# socket this server had already closed and failed as "error sending request for
# url" - which reads like a dead network on a network that is idle and fine.
# `worker/src/client.rs`'s POOL_IDLE_TIMEOUT is checked against this value by a
# test there, so raising it here cannot silently break the pairing.
KEEPALIVE_S = 5

class _Second(uvicorn.Server):
    """A second listener for the same app. The first one owns the signals."""

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


def _listener(host: str, port: int, wait_s: float = 0.0) -> socket.socket:
    """`_bind`, tried again for up to `wait_s` while the port is still held:
    a stand-in that has just handed the pool back takes a moment to let go."""
    import time

    until = time.monotonic() + wait_s
    while True:
        try:
            return _bind(host, port)
        except OSError:
            if time.monotonic() >= until:
                raise
            time.sleep(0.5)


def _bind(host: str, port: int) -> socket.socket:
    """Every address, both families, on one socket, when asked for every address.

    uvicorn binds `::` through asyncio, which sets IPV6_V6ONLY and so refuses
    every IPv4 client; binding `0.0.0.0` refuses the IPv6 link-local address a
    worker on a bare cable reaches this machine by. Wire + Wi-Fi needs both at
    once, so the socket is made here and handed over.
    """
    if host in ("::", "0.0.0.0", "") and socket.has_dualstack_ipv6():
        return socket.create_server(("", port), family=socket.AF_INET6, dualstack_ipv6=True)
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    return socket.create_server((host, port), family=family)


def sealed(app: FastAPI, pool: Pool, host: str, port: int) -> tuple[uvicorn.Server, socket.socket] | None:
    """The same app over TLS on the pool's own key (4.15), or why not.

    Beside the plain port and not instead of it: a browser cannot check a
    certificate against a pool's id, so the page stays where it is, and a
    machine from before this still finds the pool where it left it. A port
    that cannot be had is said and is not a reason for the pool to be down.
    """
    try:
        sock = _listener(host, port)
    except OSError as exc:
        print(f"  sealed: no, port {port} cannot be had ({exc.strerror})", flush=True)
        return None
    cert, key = pool.certificate()
    with tempfile.TemporaryDirectory() as tmp:
        # Read once by `load()` below, and gone before a request is served.
        os.chmod(tmp, 0o700)
        (Path(tmp) / "cert.pem").write_bytes(cert)
        fd = os.open(Path(tmp) / "key.pem", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(key)
        config = uvicorn.Config(
            app, log_level="info", timeout_keep_alive=KEEPALIVE_S, lifespan="off",
            ssl_certfile=str(Path(tmp) / "cert.pem"), ssl_keyfile=str(Path(tmp) / "key.pem"),
        )
        config.load()
    pool.sealed_port = port
    return _Second(config), sock


def page_names(cert_pem: bytes) -> list[str]:
    """The DNS names a certificate answers for, which is where a browser has to
    go for it to be accepted: the subject alternative names, else the common name."""
    from cryptography import x509
    from cryptography.x509.oid import NameOID

    cert = x509.load_pem_x509_certificate(cert_pem)
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        names = san.value.get_values_for_type(x509.DNSName)
    except x509.ExtensionNotFound:
        names = [str(a.value) for a in cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)]
    return [str(n) for n in names]


def owned(app: FastAPI, host: str, port: int, cert: Path, key: Path,
          home: Path | None) -> tuple[uvicorn.Server, socket.socket] | None:
    """The same app over HTTPS on a certificate the pool's owner supplies, or why not.

    This is the page's answer to a browser, which cannot check a pool's own key
    (4.15): a certificate for a name a campus already vouches for. It is a third
    listener beside the plain one and the pool-keyed one, which workers pin and
    which this changes nothing about. A certificate that cannot be read, a key
    that is not its key, or a port that cannot be had is said and is not a
    reason for the pool to be down.

    The names it answers for are written to `page.json` beside the coordinator's
    other files, so `dscp coordinator link` can print an address a browser accepts.
    """
    record = (home / "coordinator" / "page.json") if home is not None else None
    if record is not None:
        record.unlink(missing_ok=True)
    try:
        cert_pem = cert.read_bytes()
        names = page_names(cert_pem)
        config = uvicorn.Config(
            app, log_level="info", timeout_keep_alive=KEEPALIVE_S, lifespan="off",
            ssl_certfile=str(cert), ssl_keyfile=str(key),
        )
        config.load()
    except Exception as exc:  # a PEM that is not one, a key that does not match, a missing file
        print(f"  page certificate: not used ({type(exc).__name__}: {exc})", flush=True)
        return None
    try:
        sock = _listener(host, port)
    except OSError as exc:
        print(f"  page certificate: not used, port {port} cannot be had ({exc.strerror})", flush=True)
        return None
    if record is not None:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"port": port, "names": names}))
    print(f"  page certificate: port {port}, for {', '.join(names) or 'no name'}", flush=True)
    return _Second(config), sock


async def _serve(first: uvicorn.Server, sock: socket.socket,
                 others: list[tuple[uvicorn.Server, socket.socket]],
                 discovery: list[socket.socket] | None = None, port: int = 47615) -> None:
    _serving[:] = [first, *(o[0] for o in others)]
    running = [asyncio.create_task(o[0].serve(sockets=[o[1]])) for o in others]
    discovery_task = asyncio.create_task(first_contact.serve(discovery, port)) if discovery else None
    try:
        await first.serve(sockets=[sock])
    finally:
        for o in others:
            o[0].should_exit = True
        for task in running:
            await task
        if discovery_task:
            discovery_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await discovery_task


def _home() -> Path | None:
    """`$DSCP_HOME`, which the binary sets for the coordinator it starts."""
    home = os.environ.get("DSCP_HOME")
    return Path(home) if home else None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--db", default=DEFAULT_DB,
                   help="SQLite file for jobs and credits; ':memory:' to keep nothing")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--log-format", default="text", choices=["text", "json"])
    p.add_argument("--log-file", default=None,
                   help="also write JSON lines here; the audit trail survives a restart")
    p.add_argument("--web", default=os.environ.get("DSCP_WEB_DIR"),
                   help="the dashboard's static export, served at / (default: $DSCP_WEB_DIR)")
    p.add_argument("--pool-key", default=None,
                   help="this pool's signing key, made on first start (default: beside --db)")
    p.add_argument("--successor", default=None,
                   help="a claim to this pool, for a machine that did not make it (D37)")
    p.add_argument("--device-key", default=None,
                   help="with --successor: this machine's own key, which it answers on")
    p.add_argument("--held-roster", default=None,
                   help="with --successor: the roster this machine kept, with the pool's words")
    p.add_argument("--reclaim", action="store_true",
                   help="take the pool back from the machine coordinating it in this one's place")
    p.add_argument("--tls-port", type=int, default=0,
                   help="also answer here over TLS on the pool's own key; 0 for not")
    p.add_argument("--page-cert", default=None,
                   help="a certificate (PEM) the owner supplies, to serve the page over HTTPS with")
    p.add_argument("--page-key", default=None, help="the private key (PEM) of --page-cert")
    p.add_argument("--page-port", type=int, default=0,
                   help="where the page is served over HTTPS (default: two above --port)")
    p.add_argument("--pool-name", default=os.environ.get("DSCP_POOL_NAME") or socket.gethostname(),
                   help="what a joining machine is shown (default: this machine's name)")
    args = p.parse_args()
    configure(level=args.log_level, fmt=args.log_format, file=args.log_file)
    one_malloc_arena()
    print(f"orchestrator on http://{args.host}:{args.port}/api/v1", flush=True)
    print(f"  jobs and credits: {args.db}", flush=True)
    if args.db != ":memory:" and Path(args.db).is_file():
        try:
            Store(args.db).close()
        except StoreDamaged as exc:
            # Said once, with what to restore: raised inside the start it was
            # a traceback the unit restarted on forever (D16).
            raise SystemExit(str(exc)) from None
    try:
        pool = pool_for(args.db, args.pool_key, args.pool_name, args.port, args.host,
                        args.successor, args.device_key, args.held_roster)
    except PoolError as exc:
        raise SystemExit(f"this machine cannot coordinate that pool: {exc}") from exc
    print(f"  pool: {pool.name} ({pool.pool_id})", flush=True)
    if pool.claim is not None:
        print(f"  in place of the machine that made it, at term {pool.claim['term']}", flush=True)
    if args.reclaim:
        if pool.claim is not None:
            raise SystemExit("only the machine that made the pool can take it back")
        print(f"  taken back, at term {reclaim(pool, args.db)}", flush=True)
    found = moved_on(pool, args.db)
    if found:
        if pool.claim is not None:
            hand_back_done(args.db, args.successor)
        print(said(found, maker=pool.claim is None), flush=True)
        return MOVED_ON
    app = create_app(args.db, args.web, pool, reclaimed=bool(args.reclaim))
    if any(getattr(r, "name", "") == "web" for r in app.routes):
        print(f"  web page: http://{args.host}:{args.port}/", flush=True)
    sock = _listener(args.host, args.port, wait_s=60.0 if args.reclaim else 0.0)
    if args.host in ("::", "0.0.0.0", "") and sock.family == socket.AF_INET6:
        print("  listening on every address, IPv4 and IPv6", flush=True)
    others = []
    second = sealed(app, pool, args.host, args.tls_port) if args.tls_port else None
    if second:
        print(f"  sealed: port {args.tls_port}, TLS on this pool's key", flush=True)
        others.append(second)
    if args.page_cert or args.page_key:
        if not (args.page_cert and args.page_key):
            print("  page certificate: not used (it needs both --page-cert and --page-key)", flush=True)
        elif page := owned(app, args.host, args.page_port or args.port + 2,
                           Path(args.page_cert), Path(args.page_key), _home()):
            others.append(page)
    first = uvicorn.Server(uvicorn.Config(app, log_level="info", timeout_keep_alive=KEEPALIVE_S))
    discovery = first_contact.open_sockets(first_contact.DISCOVERY_PORT)
    asyncio.run(_serve(first, sock, others, discovery, args.port))
    if handover.handed_back.get("done"):
        hand_back_done(args.db, args.successor)
        print(f"  handed the pool back to the machine that made it, at term {handover.handed_back['term']}",
              flush=True)
        return MOVED_ON
    if _moved:
        if pool.claim is not None:
            # Set aside as after a handover, so its agent neither starts it
            # again nor takes the pool over with them.
            hand_back_done(args.db, args.successor)
        print(said(_moved, maker=pool.claim is None), flush=True)
        return MOVED_ON
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
