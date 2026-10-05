"""DSCP daemon entry point."""

from __future__ import annotations

import argparse
import logging
import os
import sys

import uvicorn

from daemon.config import get_settings
from daemon.utils.logging import configure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DSCP Compute Daemon")
    parser.add_argument(
        "--role",
        choices=["bootstrap", "peer"],
        default="bootstrap",
        help="Node role: 'bootstrap' starts a fresh DHT, 'peer' joins an existing one",
    )
    parser.add_argument("--port", type=int, help="DHT port (overrides DSCP_PORT)")
    parser.add_argument(
        "--bootstrap",
        metavar="MULTIADDR",
        help="Bootstrap peer multiaddr (overrides DSCP_BOOTSTRAP_PEERS)",
    )
    parser.add_argument("--api-port", type=int, help="FastAPI port (overrides DSCP_API_PORT)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Propagate CLI overrides into env so pydantic-settings picks them up
    if args.port:
        os.environ["DSCP_PORT"] = str(args.port)
    if args.api_port:
        os.environ["DSCP_API_PORT"] = str(args.api_port)
    if args.bootstrap:
        os.environ["DSCP_BOOTSTRAP_PEERS"] = args.bootstrap

    cfg = get_settings()

    configure(level=cfg.log_level, fmt=cfg.log_format, file=cfg.log_file)

    logger = logging.getLogger("dscp")
    logger.info("=" * 60)
    logger.info("DSCP Node starting")
    logger.info("  role        : %s", args.role)
    logger.info("  node_id     : %s", cfg.node_id)
    logger.info("  dht port    : %d", cfg.port)
    logger.info("  api port    : %d", cfg.api_port)
    logger.info("  bootstrap   : %s", cfg.bootstrap_peers or "none (I am bootstrap)")
    logger.info("=" * 60)

    from daemon.api import auth
    from daemon.api import orchestrator as orch
    from daemon.api.server import create_app

    app = create_app()

    # `create_app` mounts the training router and deliberately does not start
    # the orchestrator behind it: the suite builds an app per test, and a
    # background thread per test is a way to make a suite flaky. That left this
    # process - the one `docker compose up daemon-bootstrap` actually runs -
    # serving 22 endpoints with `_store = None` and no dispatcher, so every
    # adapter upload answered 503 and nothing was ever re-planned or recovered.
    # The artefact a job exists to produce could not be stored.
    auth.configure(cfg.enrolment_secret, cfg.operator_token, cfg.machine_rpm)
    orch.start(str(cfg.orchestrator_db))
    logger.info("  orchestrator: %s", cfg.orchestrator_db)

    try:
        uvicorn.run(app, host="0.0.0.0", port=cfg.api_port, log_level=cfg.log_level.lower())
    except KeyboardInterrupt:
        logger.info("Daemon stopped by user")
        sys.exit(0)
    finally:
        orch.stop()


if __name__ == "__main__":
    main()
