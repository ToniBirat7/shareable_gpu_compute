"""Tests for private peer discovery — network_id key scoping and trusted_peers filter."""
from __future__ import annotations

import pytest

from daemon.node.registry import _caps_key, filter_trusted


# ── _caps_key ────────────────────────────────────────────────────────────────

def test_caps_key_default_network():
    assert _caps_key("abc123") == "dscp-mainnet:node:abc123:caps"


def test_caps_key_custom_network():
    assert _caps_key("abc123", "my-private-net") == "my-private-net:node:abc123:caps"


def test_caps_key_different_networks_differ():
    assert _caps_key("node1", "net-a") != _caps_key("node1", "net-b")


def test_caps_key_same_network_same_node_identical():
    assert _caps_key("node1", "net-a") == _caps_key("node1", "net-a")


# ── filter_trusted ───────────────────────────────────────────────────────────

PEERS = [
    {"node_id": "alice", "multiaddr": "/ip4/1.2.3.4/tcp/31337"},
    {"node_id": "bob", "multiaddr": "/ip4/5.6.7.8/tcp/31337"},
    {"node_id": "carol", "multiaddr": "/ip4/9.10.11.12/tcp/31337"},
]


def test_filter_empty_allowlist_returns_all():
    assert filter_trusted(PEERS, []) == PEERS


def test_filter_allowlist_restricts():
    result = filter_trusted(PEERS, ["alice", "carol"])
    assert len(result) == 2
    node_ids = {p["node_id"] for p in result}
    assert node_ids == {"alice", "carol"}


def test_filter_unknown_node_id_excluded():
    result = filter_trusted(PEERS, ["dave"])
    assert result == []


def test_filter_single_match():
    result = filter_trusted(PEERS, ["bob"])
    assert len(result) == 1
    assert result[0]["node_id"] == "bob"


def test_filter_preserves_peer_data():
    result = filter_trusted(PEERS, ["alice"])
    assert result[0] == PEERS[0]


def test_filter_empty_peer_list():
    assert filter_trusted([], ["alice"]) == []


def test_filter_peer_without_node_id_excluded():
    peers_no_id = [{"multiaddr": "/ip4/1.2.3.4/tcp/31337"}]
    assert filter_trusted(peers_no_id, ["alice"]) == []
