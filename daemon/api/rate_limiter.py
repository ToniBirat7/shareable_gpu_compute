"""Sliding-window rate limiter keyed by caller identity."""

from __future__ import annotations

import time
from collections import defaultdict, deque


class RateLimiter:
    """In-memory sliding-window rate limiter.

    Thread-safe for asyncio (single-threaded event loop); not safe for
    multi-process deployments (use Redis for those).
    """

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window = window_seconds
        self._calls: dict[str, deque[float]] = defaultdict(deque)

    def _trim(self, key: str, now: float) -> deque[float]:
        q = self._calls[key]
        cutoff = now - self.window
        while q and q[0] <= cutoff:
            q.popleft()
        return q

    def is_allowed(self, key: str) -> bool:
        """Return True and record the call if within quota; False if rate-limited."""
        if self.max_requests == 0:
            return True  # unlimited
        now = time.monotonic()
        q = self._trim(key, now)
        if len(q) >= self.max_requests:
            return False
        q.append(now)
        return True

    def remaining(self, key: str) -> int:
        """Calls remaining in the current window (without consuming a slot)."""
        if self.max_requests == 0:
            return self.max_requests
        now = time.monotonic()
        q = self._trim(key, now)
        return max(0, self.max_requests - len(q))

    def caller_status(self, key: str) -> dict[str, object]:
        """Return slot usage for a caller without consuming a slot."""
        now = time.monotonic()
        q = self._trim(key, now)
        used = len(q)
        limit = self.max_requests
        return {
            "caller": key,
            "limit": limit,
            "used": used,
            "remaining": max(0, limit - used) if limit > 0 else None,
            "window_seconds": self.window,
            "unlimited": limit == 0,
        }

    def all_callers(self) -> list[dict[str, object]]:
        """Return caller_status for every tracked caller (trims stale calls first)."""
        now = time.monotonic()
        rows: list[dict[str, object]] = []
        for key in list(self._calls):
            q = self._trim(key, now)
            if not q:
                continue  # skip callers with no calls in window
            limit = self.max_requests
            rows.append(
                {
                    "caller": key,
                    "limit": limit,
                    "used": len(q),
                    "remaining": max(0, limit - len(q)) if limit > 0 else None,
                    "window_seconds": self.window,
                    "unlimited": limit == 0,
                }
            )
        return rows
