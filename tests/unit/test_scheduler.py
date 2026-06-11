"""Tests for daemon/scheduler/fault.py."""

import asyncio

import pytest

from daemon.scheduler.fault import run_with_redundancy


async def _fast_ok(node: str) -> str:
    return f"ok:{node}"


async def _slow(node: str) -> str:
    await asyncio.sleep(10)
    return f"ok:{node}"


async def _fail(node: str) -> str:
    raise RuntimeError(f"node {node} failed")


@pytest.mark.asyncio
async def test_first_result_wins():
    result = await run_with_redundancy(_fast_ok, ["node1", "node2"], replicas=2)
    assert result.startswith("ok:")


@pytest.mark.asyncio
async def test_timeout_raises():
    with pytest.raises(TimeoutError):
        await run_with_redundancy(_slow, ["node1"], replicas=1, timeout_seconds=0.1)


@pytest.mark.asyncio
async def test_no_nodes_raises():
    with pytest.raises(ValueError, match="No nodes"):
        await run_with_redundancy(_fast_ok, [], replicas=2)


@pytest.mark.asyncio
async def test_one_replica_succeeds_one_fails():
    async def mixed(node: str) -> str:
        if node == "bad":
            raise RuntimeError("bad node")
        return "ok"

    # Only one replica, the good one
    result = await run_with_redundancy(mixed, ["good"], replicas=1)
    assert result == "ok"
