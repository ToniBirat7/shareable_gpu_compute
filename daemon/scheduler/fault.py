"""Fault-tolerant task execution: race replicas, take first valid result."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


async def run_with_redundancy(
    task_fn: Callable[[str], Any],
    nodes: list[str],
    replicas: int = 2,
    timeout_seconds: float = 30.0,
) -> Any:
    """Send task to up to `replicas` nodes concurrently; return the first success."""
    if not nodes:
        raise ValueError("No nodes available for task dispatch")

    targets = nodes[:replicas]
    tasks = [asyncio.create_task(task_fn(node)) for node in targets]

    done, pending = await asyncio.wait(
        tasks,
        return_when=asyncio.FIRST_COMPLETED,
        timeout=timeout_seconds,
    )

    for t in pending:
        t.cancel()
    await asyncio.gather(*pending, return_exceptions=True)

    if not done:
        raise TimeoutError(
            f"All {len(targets)} replica(s) timed out after {timeout_seconds}s"
        )

    # Propagate the first completed task's result (or exception)
    return done.pop().result()
