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
import os
import socket
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import daemon.api.orchestrator as orch
from daemon.api import auth
from daemon.api.orchestrator import router
from daemon.config import get_settings
from daemon.models.pool import Pool, PoolError
from daemon.utils.logging import configure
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


def create_app(db_path: str | None = DEFAULT_DB, web_dir: str | None = None,
               pool: Pool | None = None) -> FastAPI:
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
        try:
            yield
        finally:
            orch.stop()

    app = FastAPI(title="DSCP Orchestrator", version="0.1.0", lifespan=lifespan)
    app.include_router(router, prefix="/api/v1", tags=["orchestrator"])
    # OpenAI's paths, at the root where every client expects them (Q2).
    from daemon.api.openai import router as openai_router

    app.include_router(openai_router, tags=["openai"])
    # The dashboard is a separate origin in development, so without this every
    # fetch from it fails in the browser and nowhere else.
    # `allow_origins=["*"]` because the dashboard is a separate origin in
    # development and every fetch from it fails without this. Deliberately
    # **without** `allow_credentials`: with it, any page a user visits could
    # drive this orchestrator using their browser's stored credentials. The
    # dashboard sends its token in a header it sets itself, which CORS with
    # `*` permits and a cookie would not be.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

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
    if web_dir and (Path(web_dir) / "index.html").is_file():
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


def _listener(host: str, port: int) -> socket.socket:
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


async def _serve(first: uvicorn.Server, sock: socket.socket,
                 second: tuple[uvicorn.Server, socket.socket] | None) -> None:
    other = asyncio.create_task(second[0].serve(sockets=[second[1]])) if second else None
    try:
        await first.serve(sockets=[sock])
    finally:
        if second and other:
            second[0].should_exit = True
            await other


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
    p.add_argument("--tls-port", type=int, default=0,
                   help="also answer here over TLS on the pool's own key; 0 for not")
    p.add_argument("--pool-name", default=os.environ.get("DSCP_POOL_NAME") or socket.gethostname(),
                   help="what a joining machine is shown (default: this machine's name)")
    args = p.parse_args()
    configure(level=args.log_level, fmt=args.log_format, file=args.log_file)
    one_malloc_arena()
    print(f"orchestrator on http://{args.host}:{args.port}/api/v1", flush=True)
    print(f"  jobs and credits: {args.db}", flush=True)
    try:
        pool = pool_for(args.db, args.pool_key, args.pool_name, args.port, args.host,
                        args.successor, args.device_key, args.held_roster)
    except PoolError as exc:
        raise SystemExit(f"this machine cannot coordinate that pool: {exc}") from exc
    print(f"  pool: {pool.name} ({pool.pool_id})", flush=True)
    if pool.claim is not None:
        print(f"  in place of the machine that made it, at term {pool.claim['term']}", flush=True)
    app = create_app(args.db, args.web, pool)
    if any(getattr(r, "name", "") == "web" for r in app.routes):
        print(f"  web page: http://{args.host}:{args.port}/", flush=True)
    sock = _listener(args.host, args.port)
    if args.host in ("::", "0.0.0.0", "") and sock.family == socket.AF_INET6:
        print("  listening on every address, IPv4 and IPv6", flush=True)
    second = sealed(app, pool, args.host, args.tls_port) if args.tls_port else None
    if second:
        print(f"  sealed: port {args.tls_port}, TLS on this pool's key", flush=True)
    first = uvicorn.Server(uvicorn.Config(app, log_level="info", timeout_keep_alive=KEEPALIVE_S))
    asyncio.run(_serve(first, sock, second))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
