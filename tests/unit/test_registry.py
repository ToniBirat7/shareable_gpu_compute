"""Unit tests for DHT registry — directory key, discover_peers, get_peer_capabilities."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from daemon.node.registry import (
    _caps_key,
    _directory_key,
    discover_peers,
    get_peer_capabilities,
)


# ── _directory_key ───────────────────────────────────────────────────────────

def test_directory_key_default():
    assert _directory_key() == "dscp-mainnet:directory"


def test_directory_key_custom_network():
    assert _directory_key("my-net") == "my-net:directory"


def test_directory_key_differs_from_caps_key():
    assert _directory_key("net") != _caps_key("node", "net")


# ── discover_peers ───────────────────────────────────────────────────────────

CAPS_RECORD = {
    "node_id": "peer-1",
    "api_url": "http://peer-host:8001",
    "vram_free_gb": 4.5,
    "vram_total_gb": 6.0,
    "gpu_utilization_pct": 10.0,
    "cpu_count": 8,
    "ram_total_gb": 32.0,
    "ram_free_gb": 16.0,
}

DIRECTORY_ENTRIES = [{"node_id": "peer-1", "api_url": "http://peer-host:8001"}]


async def test_discover_peers_returns_caps_from_directory():
    dht = MagicMock()
    dir_data = (json.dumps(DIRECTORY_ENTRIES), None)
    caps_data = (json.dumps(CAPS_RECORD), None)

    call_count = {"n": 0}

    def mock_get(key):
        call_count["n"] += 1
        if "directory" in key:
            return dir_data
        return caps_data

    loop_mock = MagicMock()
    loop_mock.run_in_executor = AsyncMock(side_effect=lambda _, fn: fn())
    dht.get = mock_get

    with patch("daemon.node.registry.asyncio.get_event_loop", return_value=loop_mock):
        result = await discover_peers(dht)

    assert len(result) == 1
    assert result[0]["node_id"] == "peer-1"
    assert result[0]["api_url"] == "http://peer-host:8001"
    assert result[0]["vram_free_gb"] == 4.5


async def test_discover_peers_filters_trusted():
    dht = MagicMock()
    entries = [
        {"node_id": "peer-allowed", "api_url": "http://a:8001"},
        {"node_id": "peer-blocked", "api_url": "http://b:8001"},
    ]
    dir_data = (json.dumps(entries), None)

    caps_allowed = {**CAPS_RECORD, "node_id": "peer-allowed", "api_url": "http://a:8001"}
    caps_blocked = {**CAPS_RECORD, "node_id": "peer-blocked", "api_url": "http://b:8001"}

    def mock_get(key):
        if "directory" in key:
            return dir_data
        if "peer-allowed" in key:
            return (json.dumps(caps_allowed), None)
        return (json.dumps(caps_blocked), None)

    loop_mock = MagicMock()
    loop_mock.run_in_executor = AsyncMock(side_effect=lambda _, fn: fn())
    dht.get = mock_get

    with patch("daemon.node.registry.asyncio.get_event_loop", return_value=loop_mock):
        result = await discover_peers(dht, trusted_peers=["peer-allowed"])

    assert len(result) == 1
    assert result[0]["node_id"] == "peer-allowed"


async def test_discover_peers_falls_back_to_maddrs_when_directory_empty():
    dht = MagicMock()
    dht.get = MagicMock(return_value=None)  # empty directory
    dht.get_visible_maddrs = MagicMock(return_value=["/ip4/1.2.3.4/tcp/31337"])

    loop_mock = MagicMock()
    loop_mock.run_in_executor = AsyncMock(side_effect=lambda _, fn: fn())

    with patch("daemon.node.registry.asyncio.get_event_loop", return_value=loop_mock):
        result = await discover_peers(dht)

    assert len(result) == 1
    assert "multiaddr" in result[0]


async def test_discover_peers_returns_directory_entry_when_caps_missing():
    """If get_peer_capabilities returns None but entry has api_url, include the entry."""
    dht = MagicMock()
    entries = [{"node_id": "peer-x", "api_url": "http://peer-x:8001"}]

    def mock_get(key):
        if "directory" in key:
            return (json.dumps(entries), None)
        return None  # no caps record yet

    loop_mock = MagicMock()
    loop_mock.run_in_executor = AsyncMock(side_effect=lambda _, fn: fn())
    dht.get = mock_get

    with patch("daemon.node.registry.asyncio.get_event_loop", return_value=loop_mock):
        result = await discover_peers(dht)

    assert len(result) == 1
    assert result[0]["node_id"] == "peer-x"


# ── get_peer_capabilities ─────────────────────────────────────────────────────

async def test_get_peer_capabilities_returns_parsed_record():
    dht = MagicMock()
    dht.get = MagicMock(return_value=(json.dumps(CAPS_RECORD), None))

    loop_mock = MagicMock()
    loop_mock.run_in_executor = AsyncMock(side_effect=lambda _, fn: fn())

    with patch("daemon.node.registry.asyncio.get_event_loop", return_value=loop_mock):
        result = await get_peer_capabilities(dht, "peer-1")

    assert result is not None
    assert result["node_id"] == "peer-1"
    assert result["vram_free_gb"] == 4.5


async def test_get_peer_capabilities_returns_none_when_missing():
    dht = MagicMock()
    dht.get = MagicMock(return_value=None)

    loop_mock = MagicMock()
    loop_mock.run_in_executor = AsyncMock(side_effect=lambda _, fn: fn())

    with patch("daemon.node.registry.asyncio.get_event_loop", return_value=loop_mock):
        result = await get_peer_capabilities(dht, "unknown-node")

    assert result is None


async def test_get_peer_capabilities_returns_none_on_dht_error():
    dht = MagicMock()
    dht.get = MagicMock(side_effect=Exception("DHT timeout"))

    loop_mock = MagicMock()
    loop_mock.run_in_executor = AsyncMock(side_effect=lambda _, fn: fn())

    with patch("daemon.node.registry.asyncio.get_event_loop", return_value=loop_mock):
        result = await get_peer_capabilities(dht, "peer-1")

    assert result is None
