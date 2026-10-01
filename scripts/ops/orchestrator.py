#!/usr/bin/env python3
"""Serve the orchestrator surface on its own, without the inference-era daemon.

`daemon/main.py` starts everything: a hivemind DHT, the model loader, the 3200
line inference API. That is right for a node that serves inference, and wrong
for the two things people actually need the orchestrator for right now, which
are running workers against it and developing the dashboard. Neither needs a
GPU, and `docker compose up daemon-bootstrap` reserves one and fails without
hivemind installed.

Same router, same `/api/v1` prefix, same module-level state. Nothing here is a
second implementation; it is the same one with less around it.

    uv run scripts/ops/orchestrator.py            # 127.0.0.1:8000
    uv run scripts/ops/orchestrator.py --port 8123 --host 0.0.0.0

Bind to 0.0.0.0 when real workers on the LAN have to reach it. The default is
loopback because this has no authentication at all (see the router's docstring),
and a campus network is not the place to discover that by accident.
"""

from __future__ import annotations

import argparse
import socket
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import daemon.api.orchestrator as orch  # noqa: E402
from daemon.api import auth  # noqa: E402
from daemon.api.orchestrator import router  # noqa: E402
from daemon.config import get_settings  # noqa: E402
from daemon.utils.logging import configure  # noqa: E402
from daemon.utils.memory import one_malloc_arena  # noqa: E402

# Beside the ledger the inference daemon already keeps, and separate from it:
# that one meters GPU-seconds for inference, which is precisely what D14 rejects
# for training.
DEFAULT_DB = "data/orchestrator.db"


def create_app(db_path: str | None = DEFAULT_DB) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Before the router serves anything. An orchestrator that came up open
        # for even a second is one that was open on a shared network.
        cfg = get_settings()
        auth.configure(cfg.enrolment_secret, cfg.operator_token)
        orch.start(db_path)
        try:
            yield
        finally:
            orch.stop()

    app = FastAPI(title="DSCP Orchestrator", version="0.1.0", lifespan=lifespan)
    app.include_router(router, prefix="/api/v1", tags=["orchestrator"])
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
    args = p.parse_args()
    configure(level=args.log_level, fmt=args.log_format, file=args.log_file)
    one_malloc_arena()
    print(f"orchestrator on http://{args.host}:{args.port}/api/v1", flush=True)
    print(f"  jobs and credits: {args.db}", flush=True)
    app = create_app(args.db)
    if args.host in ("::", "0.0.0.0", "") and socket.has_dualstack_ipv6():
        # Every address, both families, on one socket. uvicorn binds `::`
        # through asyncio, which sets IPV6_V6ONLY and so refuses every IPv4
        # client; binding `0.0.0.0` refuses the IPv6 link-local address a
        # worker on a bare cable reaches this machine by. Wire + Wi-Fi needs
        # both at once, so the socket is made here and handed over.
        sock = socket.create_server(("", args.port), family=socket.AF_INET6,
                                    dualstack_ipv6=True)
        print("  listening on every address, IPv4 and IPv6", flush=True)
        uvicorn.run(app, fd=sock.fileno(), log_level="info", timeout_keep_alive=KEEPALIVE_S)
        return 0
    uvicorn.run(
        app, host=args.host, port=args.port, log_level="info",
        timeout_keep_alive=KEEPALIVE_S,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
