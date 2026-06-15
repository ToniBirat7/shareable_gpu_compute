"""Unit tests for PeerTracker — scoring, failure penalty, routing selection."""

from __future__ import annotations

from daemon.scheduler.peer_tracker import PeerTracker


def _peer(node_id: str, vram: float, api_url: str = "http://node:8000") -> dict:
    return {"node_id": node_id, "vram_free_gb": vram, "api_url": api_url}


def test_score_proportional_to_vram_for_unknown_peers():
    t = PeerTracker()
    high = _peer("a", 6.0)
    low = _peer("b", 2.0)
    assert t.score(high) > t.score(low)


def test_failure_halves_score_each_time():
    t = PeerTracker()
    p = _peer("a", 4.0)
    base = t.score(p)
    t.record_failure("a")
    assert t.score(p) == pytest_approx(base * 0.5)
    t.record_failure("a")
    assert t.score(p) == pytest_approx(base * 0.25)


def test_success_resets_failure_count():
    t = PeerTracker()
    p = _peer("a", 4.0)
    t.record_failure("a")
    t.record_failure("a")
    t.record_success("a", 100.0)
    # After success, failures reset → score should recover
    base_fresh = PeerTracker().score(p)
    # latency_factor shifts score slightly; failures=0
    assert t.score(p) >= base_fresh * 0.9


def test_low_latency_boosts_score():
    t = PeerTracker()
    p = _peer("a", 4.0)
    t.record_success("a", 50.0)  # fast
    fast_score = t.score(p)

    t2 = PeerTracker()
    t2.record_success("a", 450.0)  # slow
    slow_score = t2.score(p)

    assert fast_score > slow_score


def test_sorted_peers_descending():
    t = PeerTracker()
    peers = [_peer("a", 2.0), _peer("b", 5.0), _peer("c", 3.5)]
    ordered = t.sorted_peers(peers)
    scores = [t.score(p) for p in ordered]
    assert scores == sorted(scores, reverse=True)


def test_best_remote_returns_better_scoring_remote():
    t = PeerTracker()
    local = _peer("local", 2.0)
    remote = _peer("remote", 6.0)  # higher VRAM → better score
    result = t.best_remote([local, remote], local_node_id="local")
    assert result is not None
    assert result["node_id"] == "remote"


def test_best_remote_returns_none_when_local_is_better():
    t = PeerTracker()
    local = _peer("local", 6.0)
    remote = _peer("remote", 2.0)  # worse score than local
    result = t.best_remote([local, remote], local_node_id="local")
    assert result is None


def test_best_remote_returns_none_when_only_local():
    t = PeerTracker()
    local = _peer("local", 6.0)
    result = t.best_remote([local], local_node_id="local")
    assert result is None


def test_best_remote_requires_api_url():
    t = PeerTracker()
    no_url = {"node_id": "remote", "vram_free_gb": 8.0}  # no api_url
    local = _peer("local", 2.0)
    result = t.best_remote([local, no_url], local_node_id="local")
    assert result is None


def test_failure_cap_at_max():
    """Score stops halving after _MAX_FAILURES consecutive failures."""
    t = PeerTracker()
    p = _peer("a", 4.0)
    for _ in range(10):  # way past the cap
        t.record_failure("a")
    score_capped = t.score(p)
    t.record_failure("a")
    assert t.score(p) == score_capped  # no further decrease past cap


def test_zero_vram_scores_zero():
    t = PeerTracker()
    p = _peer("a", 0.0)
    assert t.score(p) == 0.0


def test_dump_returns_empty_when_no_history():
    t = PeerTracker()
    assert t.dump() == []


def test_dump_includes_all_known_nodes():
    t = PeerTracker()
    t.record_success("a", 100.0)
    t.record_success("a", 200.0)
    t.record_failure("b")
    rows = t.dump()
    assert len(rows) == 2
    node_ids = {r["node_id"] for r in rows}
    assert node_ids == {"a", "b"}
    row_a = next(r for r in rows if r["node_id"] == "a")
    assert row_a["avg_latency_ms"] == 150.0
    assert row_a["sample_count"] == 2
    assert row_a["failures"] == 0
    row_b = next(r for r in rows if r["node_id"] == "b")
    assert row_b["failures"] == 1
    assert row_b["avg_latency_ms"] is None


def test_evict_removes_history():
    t = PeerTracker()
    t.record_success("a", 50.0)
    t.record_failure("a")
    assert t.evict("a") is True
    # After eviction, peer scores as unknown (no history)
    assert t._latencies.get("a") is None
    assert t._failures.get("a") is None


def test_evict_unknown_peer_returns_false():
    t = PeerTracker()
    assert t.evict("ghost") is False


def test_evict_resets_score_to_unknown():
    t = PeerTracker()
    p = _peer("a", 4.0)
    # Give it many failures so score drops near zero
    for _ in range(5):
        t.record_failure("a")
    penalised_score = t.score(p)
    t.evict("a")
    # Score should now be _UNKNOWN_FACTOR × vram (0.8 × 4.0 = 3.2) — above penalised
    assert t.score(p) > penalised_score


# ── helper ────────────────────────────────────────────────────────────────────


def pytest_approx(v: float, rel: float = 1e-6) -> object:
    import pytest

    return pytest.approx(v, rel=rel)
