"""Thin wrapper that starts the heartbeat coroutine as a background asyncio task."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from daemon.node.registry import heartbeat_loop

logger = logging.getLogger(__name__)

_heartbeat_task: asyncio.Task[None] | None = None


def start_heartbeat(
    dht: Any,
    node_id: str,
    network_id: str = "dscp-mainnet",
    api_url: str = "",
) -> asyncio.Task[None]:
    global _heartbeat_task
    _heartbeat_task = asyncio.create_task(
        heartbeat_loop(dht, node_id, network_id=network_id, api_url=api_url)
    )
    _heartbeat_task.add_done_callback(_on_heartbeat_exit)
    return _heartbeat_task


def _on_heartbeat_exit(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and task.exception():
        logger.error("Heartbeat task crashed: %s", task.exception())
