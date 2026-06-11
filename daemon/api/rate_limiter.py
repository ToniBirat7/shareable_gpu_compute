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
