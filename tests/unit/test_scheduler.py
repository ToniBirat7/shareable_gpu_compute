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


@pytest.mark.asyncio
async def test_fast_failure_does_not_abort_race():
    """A replica that fails immediately must not cancel a slower, healthy replica.

    Regression: the old implementation returned ``done.pop().result()`` after
    FIRST_COMPLETED, so the fastest *failure* won the race and its exception
    propagated, defeating redundancy entirely.
    """

    async def mixed(node: str) -> str:
        if node == "bad":
            raise RuntimeError("bad node died instantly")
        await asyncio.sleep(0.05)
        return f"ok:{node}"

    result = await run_with_redundancy(mixed, ["bad", "good"], replicas=2, timeout_seconds=5)
    assert result == "ok:good"


@pytest.mark.asyncio
async def test_all_replicas_fail_raises_first_error():
    async def always_fail(node: str) -> str:
        raise RuntimeError(f"{node} down")

    with pytest.raises(RuntimeError, match="down"):
        await run_with_redundancy(always_fail, ["n1", "n2"], replicas=2, timeout_seconds=5)


@pytest.mark.asyncio
async def test_losing_replica_is_cancelled_and_drained():
    """The slower replica must be cancelled once a winner returns (no leaked tasks)."""
    started: list[str] = []
    cancelled: list[str] = []

    async def tracked(node: str) -> str:
        started.append(node)
        if node == "fast":
            return "ok:fast"
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(node)
            raise
        return "ok:slow"

    result = await run_with_redundancy(tracked, ["fast", "slow"], replicas=2, timeout_seconds=5)
    assert result == "ok:fast"
    assert "slow" in started
    assert cancelled == ["slow"]
