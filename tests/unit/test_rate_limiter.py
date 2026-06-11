"""Tests for sliding-window rate limiter."""
from __future__ import annotations

import time

import pytest

from daemon.api.rate_limiter import RateLimiter


def test_allows_up_to_limit():
    rl = RateLimiter(max_requests=3)
    assert rl.is_allowed("a") is True
    assert rl.is_allowed("a") is True
    assert rl.is_allowed("a") is True


def test_blocks_over_limit():
    rl = RateLimiter(max_requests=3)
    for _ in range(3):
        rl.is_allowed("a")
    assert rl.is_allowed("a") is False


def test_different_keys_independent():
    rl = RateLimiter(max_requests=1)
    rl.is_allowed("alice")
    assert rl.is_allowed("alice") is False
    assert rl.is_allowed("bob") is True  # separate bucket


def test_unlimited_when_zero():
    rl = RateLimiter(max_requests=0)
    for _ in range(1000):
        assert rl.is_allowed("x") is True


def test_remaining_decrements():
    rl = RateLimiter(max_requests=5)
    assert rl.remaining("a") == 5
    rl.is_allowed("a")
    assert rl.remaining("a") == 4
    rl.is_allowed("a")
    assert rl.remaining("a") == 3


def test_remaining_never_negative():
    rl = RateLimiter(max_requests=2)
    for _ in range(10):
        rl.is_allowed("a")
    assert rl.remaining("a") == 0


def test_window_expiry(monkeypatch: pytest.MonkeyPatch):
    """After window elapses old calls no longer count."""
    now = [0.0]
    monkeypatch.setattr("daemon.api.rate_limiter.time.monotonic", lambda: now[0])

    rl = RateLimiter(max_requests=2, window_seconds=10.0)
    rl.is_allowed("a")
    rl.is_allowed("a")
    assert rl.is_allowed("a") is False  # at t=0, window full

    now[0] = 11.0  # advance past the window
    assert rl.is_allowed("a") is True  # old calls expired
