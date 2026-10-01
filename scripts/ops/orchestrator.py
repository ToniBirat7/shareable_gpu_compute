#!/usr/bin/env python3
"""Serve the orchestrator from a checkout: `daemon/coordinator.py`, run in place.

    uv run scripts/ops/orchestrator.py            # 127.0.0.1:8000
    uv run scripts/ops/orchestrator.py --port 8123 --host 0.0.0.0

The launcher itself moved into the package so the worker binary carries it
(`dscp coordinator`, D36). This file stays because `pool.sh`, the systemd
unit, the rehearsals and `deploy.sh` all name it.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from daemon.coordinator import DEFAULT_DB, KEEPALIVE_S, create_app, main  # noqa: E402

__all__ = ["DEFAULT_DB", "KEEPALIVE_S", "create_app", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
