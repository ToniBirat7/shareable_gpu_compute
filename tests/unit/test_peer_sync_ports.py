"""A peer sync's port follows the worker's block of ports (O15, step two).

A card after the first on one machine registers a data port 30 higher per card,
and its sync listener moves with it: the same distance above the data plane.
"""

from __future__ import annotations

from daemon.net.endpoints import Endpoint
from daemon.node.workers import WorkerReport
from daemon.scheduler import peer_sync


def report(node: str, port: int, host: str = "10.0.0.5") -> WorkerReport:
    return WorkerReport(
        node_id=node, tier=1, vram_free_gb=8.0, host=host, port=port,
        endpoints=(Endpoint(addr=host, kind="wired"),),
    )


def test_the_first_card_listens_where_it_always_did():
    assert peer_sync.sync_port(report("a", 47600)) == 47620
    assert peer_sync.sync_port(None) == 47620


def test_a_later_card_listens_the_same_distance_above_its_own_data_port():
    assert peer_sync.sync_port(report("b", 47630)) == 47650
    assert peer_sync.sync_port(report("c", 47690)) == 47710


def test_each_member_is_told_its_own_port_and_dials_its_peers_at_theirs():
    reports = {"a": report("a", 47600, "10.0.0.1"), "b": report("b", 47630, "10.0.0.2")}
    manifests = {"a": {"w": 8}, "b": {"w": 8}}
    views = peer_sync.plan([["a", "b"]], manifests, reports, {}, "tok")
    assert views["a"]["port"] == 47620
    assert views["b"]["port"] == 47650
    to_b = next(p for p in views["a"]["members"] if p["node"] == "b")
    to_a = next(p for p in views["b"]["members"] if p["node"] == "a")
    assert {c["port"] for c in to_b["candidates"]} == {47650}
    assert {c["port"] for c in to_a["candidates"]} == {47620}
