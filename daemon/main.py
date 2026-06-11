"""DSCP daemon entry point."""

from __future__ import annotations

import argparse
import logging
import os
import sys

import uvicorn

from daemon.config import get_settings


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

    logging.basicConfig(
        level=cfg.log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger = logging.getLogger("dscp")
    logger.info("=" * 60)
    logger.info("DSCP Node starting")
    logger.info("  role        : %s", args.role)
    logger.info("  node_id     : %s", cfg.node_id)
    logger.info("  dht port    : %d", cfg.port)
    logger.info("  api port    : %d", cfg.api_port)
    logger.info("  bootstrap   : %s", cfg.bootstrap_peers or "none (I am bootstrap)")
    logger.info("=" * 60)

    from daemon.api.server import create_app

    app = create_app()

    try:
        uvicorn.run(app, host="0.0.0.0", port=cfg.api_port, log_level=cfg.log_level.lower())
    except KeyboardInterrupt:
        logger.info("Daemon stopped by user")
        sys.exit(0)


if __name__ == "__main__":
    main()
