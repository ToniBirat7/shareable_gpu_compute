"""Fault-tolerant task execution: race replicas, take first valid result."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


async def run_with_redundancy(
    task_fn: Callable[[str], Any],
    nodes: list[str],
    replicas: int = 2,
    timeout_seconds: float = 30.0,
) -> Any:
    """Send task to up to `replicas` nodes concurrently; return the first success.

    A replica that fails fast does not abort the race: remaining replicas keep
    running until one succeeds, the deadline passes, or every replica has failed.
    """
    if not nodes:
        raise ValueError("No nodes available for task dispatch")

    targets = nodes[:replicas]
    tasks = [asyncio.create_task(task_fn(node)) for node in targets]
    pending: set[asyncio.Task[Any]] = set(tasks)
    errors: list[BaseException] = []
    deadline = time.monotonic() + timeout_seconds

    try:
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            done, pending = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_COMPLETED,
                timeout=remaining,
            )
            if not done:
                break  # deadline reached with nothing completed
            for t in done:
                exc = t.exception()
                if exc is None:
                    return t.result()
                errors.append(exc)
                logger.warning("Replica failed, continuing with remaining replicas: %s", exc)
    finally:
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    if errors:
        raise errors[0]
    raise TimeoutError(f"All {len(targets)} replica(s) timed out after {timeout_seconds}s")
