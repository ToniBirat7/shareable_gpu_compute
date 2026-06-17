"""Track per-peer latency history and failure counts for routing decisions."""

from __future__ import annotations

from collections import deque
from typing import Any

_HISTORY = 10  # rolling window size
_MAX_FAILURES = 5  # cap failure penalty at this count
_UNKNOWN_FACTOR = 0.8  # discount for peers with no history
_LAT_BASELINE = 500.0  # ms: 500 ms → factor=0.0; 0 ms → factor=1.0


class PeerTracker:
    """Maintain a latency/reliability score per peer node_id."""

    def __init__(self) -> None:
        self._latencies: dict[str, deque[float]] = {}
        self._failures: dict[str, int] = {}

    def record_success(self, node_id: str, latency_ms: float) -> None:
        if node_id not in self._latencies:
            self._latencies[node_id] = deque(maxlen=_HISTORY)
        self._latencies[node_id].append(latency_ms)
        self._failures[node_id] = 0

    def record_failure(self, node_id: str) -> None:
        self._failures[node_id] = self._failures.get(node_id, 0) + 1

    def score(self, peer: dict[str, Any]) -> float:
        """Return a routing score — higher is better.

        score = vram_free_gb × reliability_factor × latency_factor
        """
        node_id = str(peer.get("node_id", ""))
        vram = float(str(peer.get("vram_free_gb", 0)))

        # Exponential penalty per consecutive failure; capped.
        failures = min(self._failures.get(node_id, 0), _MAX_FAILURES)
        reliability = 0.5**failures

        lats = self._latencies.get(node_id)
        if lats:
            avg = sum(lats) / len(lats)
            latency_factor = max(0.0, 1.0 - avg / _LAT_BASELINE)
        else:
            latency_factor = _UNKNOWN_FACTOR

        return vram * reliability * latency_factor

    def sorted_peers(self, peers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return peers ordered from highest to lowest score."""
        return sorted(peers, key=self.score, reverse=True)

    def evict(self, node_id: str) -> bool:
        """Remove all history for node_id. Returns True if it existed."""
        had = node_id in self._latencies or node_id in self._failures
        self._latencies.pop(node_id, None)
        self._failures.pop(node_id, None)
        return had

    def dump(self) -> list[dict[str, Any]]:
        """Return all known nodes with their raw latency/failure history and score.

        Score is computed without a peer dict (vram=0), so it captures the
        reliability × latency component only. Useful for diagnostics.
        """
        node_ids = set(self._latencies) | set(self._failures)
        rows: list[dict[str, Any]] = []
        for nid in sorted(node_ids):
            lats = self._latencies.get(nid)
            failures = self._failures.get(nid, 0)
            avg_latency = round(sum(lats) / len(lats), 1) if lats else None
            reliability = round(0.5 ** min(failures, _MAX_FAILURES), 4)
            sorted_lats = sorted(lats) if lats else []
            _nl = len(sorted_lats)
            p50 = round(sorted_lats[min(int(_nl * 0.50), _nl - 1)], 1) if _nl else None
            p99 = round(sorted_lats[min(int(_nl * 0.99), _nl - 1)], 1) if _nl else None
            total_lat = round(sum(sorted_lats), 1) if _nl else None
            rows.append(
                {
                    "node_id": nid,
                    "failures": failures,
                    "avg_latency_ms": avg_latency,
                    "p50_latency_ms": p50,
                    "p99_latency_ms": p99,
                    "min_latency_ms": round(sorted_lats[0], 1) if _nl else None,
                    "max_latency_ms": round(sorted_lats[-1], 1) if _nl else None,
                    "total_latency_ms": total_lat,
                    "sample_count": len(lats) if lats else 0,
                    "reliability": reliability,
                }
            )
        return rows

    def best_remote(
        self,
        peers: list[dict[str, Any]],
        local_node_id: str,
    ) -> dict[str, Any] | None:
        """Return best remote peer only when it scores higher than the local node."""
        local = next((p for p in peers if str(p.get("node_id", "")) == local_node_id), None)
        local_score = self.score(local) if local is not None else 0.0

        remote = [
            p for p in peers if str(p.get("node_id", "")) != local_node_id and p.get("api_url")
        ]
        if not remote:
            return None
        best = max(remote, key=self.score)
        return best if self.score(best) > local_score else None
