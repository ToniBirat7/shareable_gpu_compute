"""Integration tests — no GPU or Hivemind required (DSCP_LOAD_MODEL=0)."""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from starlette.testclient import TestClient


@pytest.fixture(autouse=True)
def _no_model_env(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.config import get_settings

    get_settings.cache_clear()
    # httpx.ASGITransport doesn't trigger FastAPI lifespan, so _state is shared
    # across tests. Reset mutable state here to prevent test pollution.
    from daemon.api.server import _state

    _state.rate_limiter = None
    _state.readiness = "ready"
    _state.active_tasks = 0
    _state.max_concurrent_tasks = 0
    _state.min_peers = 0
    _state.inference_timeout_s = 30.0
    _state.price_per_gpu_second = 0.001
    _state.shard_count = 0
    _state.shard_total_latency_ms = 0.0
    _state.remote_peers = []
    _state.inference_history.clear()
    _state.shard_history.clear()
    yield
    _state.readiness = "ready"
    _state.active_tasks = 0
    _state.max_concurrent_tasks = 0
    _state.min_peers = 0
    _state.inference_timeout_s = 30.0
    _state.price_per_gpu_second = 0.001
    _state.shard_count = 0
    _state.shard_total_latency_ms = 0.0
    _state.remote_peers = []
    _state.inference_history.clear()
    _state.shard_history.clear()
    get_settings.cache_clear()


@pytest.fixture
async def client():
    mock_dht = MagicMock()
    mock_dht.get_visible_maddrs.return_value = []
    mock_dht.shutdown = MagicMock()

    with (
        patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
        patch("daemon.api.server.start_heartbeat"),
    ):
        from daemon.api.server import _state, create_app

        app = create_app()
        # The transport runs no lifespan, so the mock above was never installed:
        # the DHT tests passed only when `test_ws_metrics_sends_payload`, which
        # does run the lifespan, had left its own mock on `_state` first. Nine of
        # them failed whenever it was deselected or ran later.
        before, _state.dht = _state.dht, mock_dht
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as c:
                yield c
        finally:
            _state.dht = before


async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "node_id" in data
    assert "version" in data
    assert "uptime_seconds" in data
    assert "network_id" in data
    assert "model_loaded" in data
    assert "readiness" in data
    assert "peer_count" in data
    assert "active_tasks" in data
    assert data["role"] in ("bootstrap", "peer")
    assert data["model_loaded"] is False  # DSCP_LOAD_MODEL=0
    assert isinstance(data["peer_count"], int)
    assert "shard_count" in data
    assert "inference_history_count" in data
    assert data["shard_count"] == 0
    assert data["inference_history_count"] == 0
    assert "avg_inference_latency_ms" in data
    assert data["avg_inference_latency_ms"] is None  # empty ring buffer
    assert "shard_avg_latency_ms" in data
    assert data["shard_avg_latency_ms"] is None  # empty shard ring buffer


# ── Sprint 111: GET /health adds shard_avg_latency_ms ───────────────────────


async def test_health_shard_avg_latency_ms_populated(client):
    """GET /health shard_avg_latency_ms reflects shard ring buffer mean."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "latency_ms": 40.0})
    _state.shard_history.append({"shard_id": "s2", "latency_ms": 60.0})

    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["shard_avg_latency_ms"] == 50.0


# ── Sprint 138: GET /health adds inference_timeout_s ─────────────────────────


async def test_health_includes_inference_timeout_s(client):
    """GET /health includes inference_timeout_s from live _state."""
    from daemon.api.server import _state

    _state.inference_timeout_s = 45.0
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["inference_timeout_s"] == 45.0


async def test_metrics_prometheus(client):
    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers["content-type"]
    body = resp.text
    assert "dscp_gpu_utilization_pct" in body
    assert "dscp_vram_used_gb" in body
    assert "dscp_active_tasks" in body
    assert "dscp_total_credits" in body
    assert "dscp_shards_served_total" in body
    assert "dscp_inference_history_count" in body
    assert "dscp_peer_count" in body
    assert "dscp_tracker_node_count" in body
    assert "dscp_inference_avg_latency_ms" in body
    assert "dscp_shard_history_count" in body
    assert "dscp_min_peers" in body
    assert "dscp_max_concurrent_tasks" in body
    assert "dscp_rate_limit_enabled" in body
    assert "# TYPE" in body


async def test_prometheus_p95_latency_gauge(client):
    """dscp_inference_p95_latency_ms appears when ring buffer has jobs; avg is always present."""
    from daemon.api.server import _state

    for lat in [100.0, 200.0, 300.0, 400.0, 500.0]:
        _state.inference_history.append({"latency_ms": lat})
    _state.shard_history.append({"shard_id": "x"})
    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    body = resp.text
    assert "dscp_inference_p95_latency_ms" in body
    assert "dscp_inference_avg_latency_ms 300.0" in body
    assert "dscp_shard_history_count 1" in body


async def test_prometheus_inference_p99_latency_gauge(client):
    """dscp_inference_p99_latency_ms emitted when inference ring buffer has jobs."""
    from daemon.api.server import _state

    resp = await client.get("/metrics/prometheus")
    assert "dscp_inference_p99_latency_ms" not in resp.text

    for lat in [100.0, 200.0, 300.0, 400.0, 500.0]:
        _state.inference_history.append({"latency_ms": lat})
    resp2 = await client.get("/metrics/prometheus")
    assert resp2.status_code == 200
    assert "dscp_inference_p99_latency_ms" in resp2.text


async def test_prometheus_rate_limit_enabled_gauge(client):
    """dscp_rate_limit_enabled is 0 with no rate limiter, 1 when active."""
    from daemon.api.server import RateLimiter, _state

    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    assert "dscp_rate_limit_enabled 0" in resp.text

    _state.rate_limiter = RateLimiter(max_requests=10, window_seconds=60)
    resp2 = await client.get("/metrics/prometheus")
    assert resp2.status_code == 200
    assert "dscp_rate_limit_enabled 1" in resp2.text
    _state.rate_limiter = None


async def test_prometheus_shard_p95_latency_gauge(client):
    """dscp_shard_p95_latency_ms emitted only when shard ring buffer has latency data."""
    from daemon.api.server import _state

    resp = await client.get("/metrics/prometheus")
    assert "dscp_shard_p95_latency_ms" not in resp.text

    for lat in [10.0, 20.0, 30.0, 40.0, 50.0]:
        _state.shard_history.append({"shard_id": "s", "latency_ms": lat})
    resp2 = await client.get("/metrics/prometheus")
    assert resp2.status_code == 200
    assert "dscp_shard_p95_latency_ms" in resp2.text


async def test_metrics(client):
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["active_tasks"] == 0
    assert data["vram_free_gb"] >= 0
    assert data["total_credits"] >= 0
    assert "shard_count" in data
    assert "inference_history_count" in data
    assert data["shard_count"] == 0
    assert data["inference_history_count"] == 0


async def test_peers(client):
    resp = await client.get("/peers")
    assert resp.status_code == 200
    body = resp.json()
    assert "count" in body
    assert "peers" in body
    assert isinstance(body["peers"], list)


async def test_credits(client):
    resp = await client.get("/credits")
    assert resp.status_code == 200
    data = resp.json()
    assert "node_id" in data
    assert "total_credits" in data
    assert "price_per_gpu_second" in data
    assert isinstance(data["statement"], list)
    assert isinstance(data["by_caller"], list)
    assert data["total_credits"] >= 0
    assert data["price_per_gpu_second"] > 0


async def test_inference_rate_limited_has_retry_after(client):
    """429 response includes Retry-After header."""
    from daemon.api.rate_limiter import RateLimiter
    from daemon.api.server import _state

    _state.rate_limiter = RateLimiter(max_requests=1)
    await client.post(
        "/inference",
        json={"prompt": "Hi", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "max_tokens": 5},
    )
    resp = await client.post(
        "/inference",
        json={"prompt": "Hi", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "max_tokens": 5},
    )
    assert resp.status_code == 429
    assert "retry-after" in resp.headers


async def test_inference_busy_returns_503_with_retry_after(client):
    """When active_tasks >= max_concurrent_tasks, return 503 with Retry-After."""
    from daemon.api.server import _state
    from daemon.config import Settings, get_settings

    restricted = Settings(max_concurrent_tasks=1)  # type: ignore[arg-type]
    from daemon.api.server import create_app

    mock_dht = MagicMock()
    mock_dht.get_visible_maddrs.return_value = []
    mock_dht.shutdown = MagicMock()

    with (
        patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
        patch("daemon.api.server.start_heartbeat"),
    ):
        app = create_app()
        app.dependency_overrides[get_settings] = lambda: restricted
        _state.max_concurrent_tasks = 1  # enforce cap via _state (cfg override not used)
        _state.active_tasks = 1  # simulate 1 task already running

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:
            resp = await c.post(
                "/inference",
                json={
                    "prompt": "Hi",
                    "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    "max_tokens": 5,
                },
            )

    assert resp.status_code == 503
    assert "busy" in resp.json()["detail"]
    assert "retry-after" in resp.headers


async def test_inference_rate_limited_returns_429():
    """When max_requests_per_minute=1 the second call from the same caller gets 429."""
    mock_dht = MagicMock()
    mock_dht.get_visible_maddrs.return_value = []
    mock_dht.shutdown = MagicMock()

    with (
        patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
        patch("daemon.api.server.start_heartbeat"),
    ):
        from daemon.api.rate_limiter import RateLimiter
        from daemon.api.server import _state, create_app

        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:
            # Override the rate limiter AFTER lifespan runs (lifespan uses default settings).
            _state.rate_limiter = RateLimiter(max_requests=1)

            payload = {
                "prompt": "Hello",
                "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "max_tokens": 10,
                "caller_node_id": "caller-xyz",
            }
            first = await c.post("/inference", json=payload)
            second = await c.post("/inference", json=payload)

    # First hits 503 (no model), second hits 429 (rate limited before model check)
    assert first.status_code == 503
    assert second.status_code == 429


async def test_inference_no_model_returns_503(client):
    resp = await client.post(
        "/inference",
        json={
            "prompt": "Hello world",
            "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "max_tokens": 10,
        },
    )
    assert resp.status_code == 503


_DUMMY_SHARD_PAYLOAD = {
    "task_id": "t1",
    "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "layer_start": 0,
    "layer_end": 1,
    "input_tensor_b64": "aGVsbG8=",  # "hello" — invalid tensor, but 503 fires before decode
    "caller_node_id": "",
}


async def test_shard_no_model_returns_503(client):
    resp = await client.post("/shard", json=_DUMMY_SHARD_PAYLOAD)
    assert resp.status_code == 503


async def test_shard_rate_limited_returns_429():
    """Second /shard call from same caller within 1-req window gets 429."""
    mock_dht = MagicMock()
    mock_dht.get_visible_maddrs.return_value = []
    mock_dht.shutdown = MagicMock()

    with (
        patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
        patch("daemon.api.server.start_heartbeat"),
    ):
        from daemon.api.rate_limiter import RateLimiter
        from daemon.api.server import _state, create_app

        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:
            _state.rate_limiter = RateLimiter(max_requests=1)
            payload = {**_DUMMY_SHARD_PAYLOAD, "caller_node_id": "peer-abc"}
            first = await c.post("/shard", json=payload)
            second = await c.post("/shard", json=payload)

    assert first.status_code == 503  # no model, but passes rate check
    assert second.status_code == 429  # rate limited before model check
    assert second.headers.get("x-ratelimit-remaining") == "0"
    assert second.headers.get("x-ratelimit-limit") == "1"
    assert second.headers.get("x-ratelimit-reset") == "60"


async def test_shard_untrusted_caller_returns_403():
    """When trusted_peers is set, unknown shard callers get 403."""
    from daemon.config import Settings, get_settings

    restricted = Settings(trusted_peers=["trusted-peer-456"])  # type: ignore[arg-type]

    mock_dht = MagicMock()
    mock_dht.get_visible_maddrs.return_value = []
    mock_dht.shutdown = MagicMock()

    with (
        patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
        patch("daemon.api.server.start_heartbeat"),
    ):
        from daemon.api.server import create_app

        app = create_app()
        app.dependency_overrides[get_settings] = lambda: restricted

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:
            resp = await c.post(
                "/shard",
                json={**_DUMMY_SHARD_PAYLOAD, "caller_node_id": "unknown-peer"},
            )

    assert resp.status_code == 403
    assert "trusted_peers" in resp.json()["detail"]


async def test_inference_untrusted_caller_returns_403():
    """When trusted_peers is non-empty, callers not in the list get 403."""
    from daemon.config import Settings, get_settings

    restricted = Settings(trusted_peers=["trusted-node-id-123"])  # type: ignore[arg-type]

    mock_dht = MagicMock()
    mock_dht.get_visible_maddrs.return_value = []
    mock_dht.shutdown = MagicMock()

    with (
        patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
        patch("daemon.api.server.start_heartbeat"),
    ):
        from daemon.api.server import create_app

        app = create_app()
        # Override the FastAPI dependency so get_settings() returns our restricted config.
        # We use dependency_overrides instead of patching to avoid MagicMock signature issues.
        from daemon.config import get_settings

        app.dependency_overrides[get_settings] = lambda: restricted

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:
            resp = await c.post(
                "/inference",
                json={
                    "prompt": "Hello",
                    "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    "max_tokens": 10,
                    "caller_node_id": "unknown-node",
                },
            )
    assert resp.status_code == 403, f"Expected 403, got {resp.status_code}: {resp.text}"
    assert "trusted_peers" in resp.json()["detail"]


async def test_request_id_echoed_in_response(client):
    resp = await client.get("/health", headers={"X-Request-ID": "test-req-123"})
    assert resp.headers.get("x-request-id") == "test-req-123"


async def test_request_id_auto_generated(client):
    resp = await client.get("/health")
    assert "x-request-id" in resp.headers
    assert len(resp.headers["x-request-id"]) > 0


async def test_live_returns_200(client):
    resp = await client.get("/live")
    assert resp.status_code == 200
    assert resp.json()["status"] == "alive"


async def test_node_stop_returns_200(client):
    with patch("os.kill"):
        resp = await client.post("/node/stop")
    assert resp.status_code == 200
    assert resp.json() == {"status": "stopping"}


async def test_ready_returns_503_when_model_not_loaded(client):
    from daemon.api.server import _state

    _state.readiness = "starting"
    resp = await client.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["status"] == "starting"


async def test_ready_returns_200_when_ready(client):
    from daemon.api.server import _state

    _state.readiness = "ready"
    resp = await client.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"


async def test_models_lists_supported(client):
    resp = await client.get("/models")
    assert resp.status_code == 200
    data = resp.json()
    assert "configured" in data
    assert "loaded" in data
    assert "quantization" in data
    assert isinstance(data["models"], list)
    assert len(data["models"]) > 0
    names = [m["name"] for m in data["models"]]
    assert "TinyLlama/TinyLlama-1.1B-Chat-v1.0" in names
    for m in data["models"]:
        assert "total_layers" in m
        assert "min_vram_gb" in m


async def test_security_headers_on_every_response(client):
    """Every response carries X-Content-Type-Options and X-Frame-Options."""
    for path in ["/health", "/live", "/ready", "/metrics", "/config"]:
        resp = await client.get(path)
        assert resp.headers.get("x-content-type-options") == "nosniff", path
        assert resp.headers.get("x-frame-options") == "DENY", path


async def test_config_returns_node_settings(client):
    """GET /config returns sanitized node configuration."""
    resp = await client.get("/config")
    assert resp.status_code == 200
    data = resp.json()
    assert "node_id" in data
    assert "network_id" in data
    assert "model_name" in data
    assert "quantization" in data
    assert "max_requests_per_minute" in data
    assert "max_concurrent_tasks" in data
    assert "trusted_peers_count" in data
    assert "bootstrap_peers_count" in data
    # Sensitive fields must NOT be present
    assert "bootstrap_peers" not in data
    assert "trusted_peers" not in data
    assert "db_path" not in data
    assert "model_cache_dir" not in data


async def test_config_schema_returns_patchable_fields(client):
    """GET /config/schema returns all patchable fields with type + bounds + current value."""
    resp = await client.get("/config/schema")
    assert resp.status_code == 200
    data = resp.json()
    fields = {f["name"]: f for f in data["fields"]}
    assert "max_requests_per_minute" in fields
    assert "max_concurrent_tasks" in fields
    assert "min_peers" in fields
    assert "log_level" in fields
    assert fields["max_requests_per_minute"]["minimum"] == 1
    assert fields["max_concurrent_tasks"]["minimum"] == 0
    assert fields["min_peers"]["minimum"] == 0
    assert "enum" in fields["log_level"]
    assert "current" in fields["max_requests_per_minute"]


async def test_config_schema_includes_inference_timeout(client):
    """GET /config/schema includes inference_timeout_s with current live value."""
    resp = await client.get("/config/schema")
    assert resp.status_code == 200
    fields = {f["name"]: f for f in resp.json()["fields"]}
    assert "inference_timeout_s" in fields
    assert fields["inference_timeout_s"]["type"] == "number"
    assert fields["inference_timeout_s"]["current"] == 30.0


async def test_patch_config_inference_timeout(client):
    """PATCH /config with inference_timeout_s updates _state.inference_timeout_s live."""
    from daemon.api.server import _state

    resp = await client.patch("/config", json={"inference_timeout_s": 60.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["inference_timeout_s"] == 60.0
    assert _state.inference_timeout_s == 60.0


async def test_patch_config_inference_timeout_invalid(client):
    """PATCH /config with inference_timeout_s <= 0 returns 422."""
    resp = await client.patch("/config", json={"inference_timeout_s": 0.0})
    assert resp.status_code == 422


async def test_inference_waiting_for_peers_returns_503(client):
    from daemon.api.server import _state

    _state.readiness = "waiting-for-peers"
    resp = await client.post(
        "/inference",
        json={"prompt": "Hi", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "max_tokens": 5},
    )
    assert resp.status_code == 503
    assert "waiting-for-peers" in resp.json()["detail"]


async def test_inference_empty_prompt_returns_422(client):
    resp = await client.post(
        "/inference",
        json={"prompt": "", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "max_tokens": 10},
    )
    assert resp.status_code == 422


async def test_inference_max_tokens_too_large_returns_422(client):
    resp = await client.post(
        "/inference",
        json={
            "prompt": "Hi",
            "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "max_tokens": 9999,
        },
    )
    assert resp.status_code == 422


async def test_inference_max_tokens_zero_returns_422(client):
    resp = await client.post(
        "/inference",
        json={"prompt": "Hi", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "max_tokens": 0},
    )
    assert resp.status_code == 422


async def test_inference_stream_no_model_returns_503(client):
    resp = await client.post(
        "/inference/stream",
        json={
            "prompt": "Hello",
            "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "max_tokens": 10,
        },
    )
    assert resp.status_code == 503


async def test_inference_stream_waiting_for_peers_returns_503(client):
    from daemon.api.server import _state

    _state.readiness = "waiting-for-peers"
    resp = await client.post(
        "/inference/stream",
        json={"prompt": "Hi", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "max_tokens": 5},
    )
    assert resp.status_code == 503
    assert "waiting-for-peers" in resp.json()["detail"]


async def test_inference_rate_limit_headers_on_200(client):
    """200 /inference includes X-RateLimit-* headers."""
    from unittest.mock import AsyncMock, MagicMock

    from daemon.api.server import _state
    from daemon.scheduler.dispatcher import InferenceResult

    mock_result = InferenceResult(
        job_id="t1", text="hi", latency_ms=10.0, node_path=[], output_hash="abc"
    )
    orig_model = _state.model
    orig_tokenizer = _state.tokenizer
    orig_disp = _state.dispatcher
    _state.model = MagicMock()
    _state.tokenizer = MagicMock()
    mock_disp = MagicMock()
    mock_disp.dispatch = AsyncMock(return_value=mock_result)
    mock_disp.tracker = MagicMock()
    mock_disp.tracker.best_remote = MagicMock(return_value=None)
    _state.dispatcher = mock_disp
    try:
        resp = await client.post(
            "/inference",
            json={"prompt": "Hi", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "max_tokens": 5},
        )
    finally:
        _state.model = orig_model
        _state.tokenizer = orig_tokenizer
        _state.dispatcher = orig_disp

    assert resp.status_code == 200
    assert "x-ratelimit-limit" in resp.headers
    assert "x-ratelimit-remaining" in resp.headers
    assert resp.headers["x-ratelimit-reset"] == "60"


async def test_inference_rate_limit_headers_on_429(client):
    """429 /inference includes X-RateLimit-Remaining: 0 and correct limit."""
    from daemon.api.rate_limiter import RateLimiter
    from daemon.api.server import _state

    _state.rate_limiter = RateLimiter(max_requests=1)
    # Consume the one allowed slot
    await client.post(
        "/inference",
        json={"prompt": "Hi", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "max_tokens": 5},
    )
    resp = await client.post(
        "/inference",
        json={"prompt": "Hi", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "max_tokens": 5},
    )
    assert resp.status_code == 429
    assert resp.headers.get("x-ratelimit-remaining") == "0"
    assert resp.headers.get("x-ratelimit-limit") == "1"
    assert resp.headers.get("x-ratelimit-reset") == "60"


def test_ws_metrics_sends_payload():
    """WebSocket /ws/metrics emits at least one valid metrics frame."""
    mock_dht = MagicMock()
    mock_dht.get_visible_maddrs.return_value = []
    mock_dht.shutdown = MagicMock()

    with (
        patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
        patch("daemon.api.server.start_heartbeat"),
    ):
        from daemon.api.server import create_app

        app = create_app()
        with TestClient(app) as tc, tc.websocket_connect("/ws/metrics") as ws:
            frame = ws.receive_json()

    assert "gpu_utilization_pct" in frame
    assert "vram_used_gb" in frame
    assert "vram_free_gb" in frame
    assert "total_credits" in frame
    assert "uptime_seconds" in frame


@pytest.mark.skipif(
    os.getenv("DSCP_GPU_TEST") != "1",
    reason="Requires 2x RTX 3060 (6 GB): set DSCP_GPU_TEST=1",
)
async def test_two_node_tinyllama():
    """Full 2-node subprocess integration test — requires actual GPU hardware."""
    import asyncio
    import subprocess
    import sys
    import time

    procs: list[subprocess.Popen] = []

    async def wait_for_health(url: str, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(f"{url}/health", timeout=2)
                if resp.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1)
        pytest.fail(f"{url} did not become healthy within {timeout}s")

    try:
        env_base = {**os.environ}

        p0 = subprocess.Popen(
            [sys.executable, "-m", "daemon.main", "--role=bootstrap"],
            env={**env_base, "DSCP_PORT": "31400", "DSCP_API_PORT": "18000"},
        )
        procs.append(p0)
        await wait_for_health("http://localhost:18000")

        p1 = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "daemon.main",
                "--role=peer",
                "--bootstrap=/ip4/127.0.0.1/tcp/31400",
            ],
            env={**env_base, "DSCP_PORT": "31401", "DSCP_API_PORT": "18001"},
        )
        procs.append(p1)
        await wait_for_health("http://localhost:18001")

        resp = httpx.post(
            "http://localhost:18000/inference",
            json={
                "prompt": "Hello, my name is",
                "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "max_tokens": 20,
            },
            timeout=120,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["text"]) > 0, "Expected non-empty inference output"
        assert data["latency_ms"] > 0

        metrics = httpx.get("http://localhost:18000/metrics").json()
        assert metrics["active_tasks"] == 0
        assert metrics["vram_used_gb"] > 0

    finally:
        for p in procs:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


# ── Sprint 31: PATCH /config (live config updates) ──────────────────────────


async def test_patch_config_updates_rate_limit(client):
    """PATCH /config max_requests_per_minute → reflected in GET /config."""
    resp = await client.patch("/config", json={"max_requests_per_minute": 999})
    assert resp.status_code == 200
    data = resp.json()
    assert data["max_requests_per_minute"] == 999

    resp2 = await client.get("/config")
    assert resp2.json()["max_requests_per_minute"] == 999


async def test_patch_config_updates_concurrency_cap(client):
    """PATCH /config max_concurrent_tasks → reflected in _state and GET /config."""
    from daemon.api.server import _state

    resp = await client.patch("/config", json={"max_concurrent_tasks": 7})
    assert resp.status_code == 200
    assert resp.json()["max_concurrent_tasks"] == 7
    assert _state.max_concurrent_tasks == 7


async def test_patch_config_invalid_log_level_returns_422(client):
    """PATCH /config with invalid log_level → 422."""
    resp = await client.patch("/config", json={"log_level": "NONSENSE"})
    assert resp.status_code == 422


async def test_patch_config_negative_max_requests_returns_422(client):
    """PATCH /config max_requests_per_minute < 1 → 422 (Pydantic ge=1)."""
    resp = await client.patch("/config", json={"max_requests_per_minute": 0})
    assert resp.status_code == 422


async def test_patch_config_negative_max_concurrent_tasks_returns_422(client):
    """PATCH /config max_concurrent_tasks < 0 → 422 (Pydantic ge=0)."""
    resp = await client.patch("/config", json={"max_concurrent_tasks": -1})
    assert resp.status_code == 422


async def test_patch_config_negative_min_peers_returns_422(client):
    """PATCH /config min_peers < 0 → 422 (Pydantic ge=0)."""
    resp = await client.patch("/config", json={"min_peers": -1})
    assert resp.status_code == 422


async def test_patch_config_updates_min_peers(client):
    """PATCH /config min_peers → reflected in _state and GET /config response."""
    from daemon.api.server import _state

    resp = await client.patch("/config", json={"min_peers": 3})
    assert resp.status_code == 200
    data = resp.json()
    assert data["min_peers"] == 3
    assert _state.min_peers == 3

    cfg_resp = await client.get("/config")
    assert cfg_resp.json()["min_peers"] == 3


# ── Sprint 192: GET /shard/stats/by-layer ───────────────────────────────────


async def test_shard_stats_by_layer_groups(client):
    """GET /shard/stats/by-layer groups shard history by (layer_start, layer_end)."""
    from daemon.api.server import _state

    _state.shard_history.append({"layer_start": 0, "layer_end": 11, "latency_ms": 40.0})
    _state.shard_history.append({"layer_start": 0, "layer_end": 11, "latency_ms": 60.0})
    _state.shard_history.append({"layer_start": 11, "layer_end": 22, "latency_ms": 80.0})

    resp = await client.get("/shard/stats/by-layer")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ranges"] == 2
    first = data["rows"][0]
    assert first["layer_start"] == 0
    assert first["layer_end"] == 11
    assert first["count"] == 2
    assert first["avg_latency_ms"] == 50.0


async def test_shard_stats_by_layer_empty(client):
    """GET /shard/stats/by-layer returns empty when ring buffer is empty."""
    resp = await client.get("/shard/stats/by-layer")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ranges"] == 0
    assert data["rows"] == []


# ── Sprint 44: GET /shard/stats ─────────────────────────────────────────────


async def test_shard_stats_initially_zero(client):
    """GET /shard/stats → zero counts before any shards served."""
    resp = await client.get("/shard/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_shards_served"] == 0
    assert data["avg_latency_ms"] is None
    assert data["recent_avg_latency_ms"] is None
    assert data["recent_p95_latency_ms"] is None
    assert data["recent_p99_latency_ms"] is None
    assert data["recent_window"] == 0


async def test_shard_stats_counts_after_manual_increment(client):
    """GET /shard/stats reflects shard_count set directly on _state."""
    from daemon.api.server import _state

    _state.shard_count = 3
    _state.shard_total_latency_ms = 300.0
    _state.shard_history.append({"latency_ms": 80.0})
    _state.shard_history.append({"latency_ms": 120.0})
    resp = await client.get("/shard/stats")
    data = resp.json()
    assert data["total_shards_served"] == 3
    assert data["avg_latency_ms"] == 100.0
    assert data["recent_avg_latency_ms"] == 100.0
    assert data["recent_window"] == 2
    assert data["recent_p95_latency_ms"] is not None
    assert data["recent_p99_latency_ms"] is not None


# ── Sprint 117: GET /shard/stats adds recent_p99_latency_ms ─────────────────


async def test_shard_stats_p99_with_ring_buffer(client):
    """GET /shard/stats recent_p99_latency_ms computed from ring buffer."""
    from daemon.api.server import _state

    for i in range(10):
        _state.shard_history.append({"shard_id": f"s{i}", "latency_ms": float((i + 1) * 10)})

    resp = await client.get("/shard/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["recent_p99_latency_ms"] is not None
    assert data["recent_p99_latency_ms"] >= 90.0


# ── Sprint 135: shard_stats caller_count ─────────────────────────────────────


async def test_shard_stats_caller_count(client):
    """GET /shard/stats caller_count = distinct callers in ring buffer."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "nodeA", "latency_ms": 10.0})
    _state.shard_history.append({"shard_id": "s2", "caller_node_id": "nodeA", "latency_ms": 20.0})
    _state.shard_history.append({"shard_id": "s3", "caller_node_id": "nodeB", "latency_ms": 30.0})

    resp = await client.get("/shard/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["caller_count"] == 2


# ── Sprint 139: shard_stats min/max latency ───────────────────────────────────


async def test_shard_stats_min_max_latency(client):
    """GET /shard/stats includes recent_min_latency_ms and recent_max_latency_ms."""
    from daemon.api.server import _state

    for lat in [10.0, 50.0, 200.0]:
        _state.shard_history.append({"shard_id": "s", "latency_ms": lat})

    resp = await client.get("/shard/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["recent_min_latency_ms"] == 10.0
    assert data["recent_max_latency_ms"] == 200.0


# ── Sprint 42: GET /rate-limit/status ───────────────────────────────────────


async def test_rate_limit_status_disabled_when_no_limiter(client):
    """GET /rate-limit/status → enabled=False when rate_limiter is None."""
    resp = await client.get("/rate-limit/status")
    assert resp.status_code == 200
    assert resp.json()["enabled"] is False


async def test_rate_limit_status_caller_shows_usage(client):
    """GET /rate-limit/status?caller=x shows used/remaining for that caller."""
    from daemon.api.rate_limiter import RateLimiter
    from daemon.api.server import _state

    _state.rate_limiter = RateLimiter(max_requests=5)
    _state.rate_limiter.is_allowed("test-caller")  # consume 1 slot

    resp = await client.get("/rate-limit/status", params={"caller": "test-caller"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["enabled"] is True
    assert data["used"] == 1
    assert data["remaining"] == 4
    assert data["limit"] == 5


async def test_rate_limit_status_all_callers(client):
    """GET /rate-limit/status without caller → lists all active callers."""
    from daemon.api.rate_limiter import RateLimiter
    from daemon.api.server import _state

    _state.rate_limiter = RateLimiter(max_requests=10)
    _state.rate_limiter.is_allowed("caller-a")
    _state.rate_limiter.is_allowed("caller-b")

    resp = await client.get("/rate-limit/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["enabled"] is True
    caller_ids = {c["caller"] for c in data["callers"]}
    assert "caller-a" in caller_ids
    assert "caller-b" in caller_ids


# ── Sprint 38: GET /inference/history ───────────────────────────────────────


async def test_inference_history_empty(client):
    """GET /inference/history → count=0 when no jobs have completed."""
    resp = await client.get("/inference/history")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 0
    assert data["jobs"] == []


async def test_inference_history_by_id_found(client):
    """GET /inference/history/{job_id} → 200 with job dict when present."""
    from daemon.api.server import _state

    _state.inference_history.append(
        {
            "job_id": "findme",
            "model_name": "TinyLlama",
            "latency_ms": 50.0,
            "node_path": ["local"],
            "output_hash": "abc",
            "spot_check_passed": None,
            "completed_at": 999.0,
        }
    )
    resp = await client.get("/inference/history/findme")
    assert resp.status_code == 200
    assert resp.json()["job_id"] == "findme"


async def test_inference_history_by_id_not_found(client):
    """GET /inference/history/{job_id} → 404 when not in ring buffer."""
    resp = await client.get("/inference/history/no-such-job")
    assert resp.status_code == 404


async def test_inference_history_returns_jobs(client):
    """GET /inference/history → returns appended jobs newest-first."""
    from daemon.api.server import _state

    _state.inference_history.append(
        {
            "job_id": "job-1",
            "model_name": "TinyLlama",
            "latency_ms": 120.0,
            "node_path": ["local"],
            "output_hash": "abc123",
            "spot_check_passed": True,
            "completed_at": 1000.0,
        }
    )
    _state.inference_history.append(
        {
            "job_id": "job-2",
            "model_name": "TinyLlama",
            "latency_ms": 80.0,
            "node_path": ["remote"],
            "output_hash": "def456",
            "spot_check_passed": None,
            "completed_at": 2000.0,
        }
    )

    resp = await client.get("/inference/history", params={"limit": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    # Newest first: job-2 should be index 0
    assert data["jobs"][0]["job_id"] == "job-2"
    assert data["jobs"][1]["job_id"] == "job-1"


async def test_inference_history_minimal_returns_slim_fields(client):
    """GET /inference/history/minimal returns only job_id/model/status/latency_ms/timestamp."""
    from daemon.api.server import _state

    _state.inference_history.append({
        "job_id": "m-1", "model_name": "TinyLlama", "spot_check_passed": True,
        "latency_ms": 42.0, "completed_at": 1000.0, "output": "should not appear",
    })
    _state.inference_history.append({
        "job_id": "m-2", "model_name": "TinyLlama",
        "latency_ms": 55.0, "completed_at": 2000.0,
    })

    resp = await client.get("/inference/history/minimal")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    j = data["jobs"][0]
    assert j["job_id"] == "m-2"
    assert j["model"] == "TinyLlama"
    assert j["status"] == "unchecked"  # no spot_check_passed => unchecked
    assert set(j.keys()) == {"job_id", "model", "status", "latency_ms", "timestamp"}
    assert "output" not in j


async def test_inference_history_minimal_limit(client):
    """GET /inference/history/minimal?limit=1 returns one job."""
    from daemon.api.server import _state

    for i in range(5):
        _state.inference_history.append({"job_id": f"lm-{i}", "latency_ms": float(i * 10)})

    resp = await client.get("/inference/history/minimal", params={"limit": 1})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1


async def test_inference_history_export_ndjson(client):
    """GET /inference/history/export → NDJSON, one line per job, oldest first."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "exp-1", "latency_ms": 50.0})
    _state.inference_history.append({"job_id": "exp-2", "latency_ms": 70.0})

    resp = await client.get("/inference/history/export")
    assert resp.status_code == 200
    assert "ndjson" in resp.headers["content-type"]
    lines = [line for line in resp.text.strip().splitlines() if line]
    assert len(lines) == 2
    import json as _json
    assert _json.loads(lines[0])["job_id"] == "exp-1"
    assert _json.loads(lines[1])["job_id"] == "exp-2"


async def test_inference_history_model_filter(client):
    """GET /inference/history?model=Tiny → returns only matching jobs."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "latency_ms": 100.0})
    _state.inference_history.append({"job_id": "j2", "model_name": "meta-llama/Llama-2-7b", "latency_ms": 200.0})
    _state.inference_history.append({"job_id": "j3", "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "latency_ms": 90.0})

    resp = await client.get("/inference/history", params={"model": "tinyllama"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    job_ids = {j["job_id"] for j in data["jobs"]}
    assert job_ids == {"j1", "j3"}


async def test_inference_history_model_filter_no_match(client):
    """GET /inference/history?model=nonexistent → empty result."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "model_name": "TinyLlama", "latency_ms": 100.0})

    resp = await client.get("/inference/history", params={"model": "nonexistent"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 0
    assert data["jobs"] == []


# ── Sprint 36: GET /tracker/scores ──────────────────────────────────────────


async def test_tracker_scores_returns_node_history(client):
    """GET /tracker/scores → returns known node entries from PeerTracker."""
    from daemon.api.server import _state
    from daemon.scheduler.peer_tracker import PeerTracker

    orig_disp = _state.dispatcher
    mock_disp = MagicMock()
    tracker = PeerTracker()
    tracker.record_success("node-x", 80.0)
    tracker.record_failure("node-y")
    mock_disp.tracker = tracker
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/tracker/scores")
    finally:
        _state.dispatcher = orig_disp

    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    node_ids = {n["node_id"] for n in data["nodes"]}
    assert node_ids == {"node-x", "node-y"}


# ── Sprint 109: GET /tracker/scores ?max_latency= / ?max_failures= ───────────


async def test_tracker_scores_max_latency_filter(client):
    """?max_latency= keeps only nodes with avg_latency_ms <= threshold."""
    from daemon.api.server import _state
    from daemon.scheduler.peer_tracker import PeerTracker

    orig_disp = _state.dispatcher
    mock_disp = MagicMock()
    tracker = PeerTracker()
    tracker.record_success("fast-node", 30.0)
    tracker.record_success("slow-node", 200.0)
    mock_disp.tracker = tracker
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/tracker/scores", params={"max_latency": 100.0})
    finally:
        _state.dispatcher = orig_disp

    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["nodes"][0]["node_id"] == "fast-node"


async def test_tracker_scores_max_failures_filter(client):
    """?max_failures= keeps only nodes with failures <= threshold."""
    from daemon.api.server import _state
    from daemon.scheduler.peer_tracker import PeerTracker

    orig_disp = _state.dispatcher
    mock_disp = MagicMock()
    tracker = PeerTracker()
    tracker.record_success("good-node", 50.0)
    tracker.record_failure("bad-node")
    tracker.record_failure("bad-node")
    tracker.record_failure("bad-node")
    mock_disp.tracker = tracker
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/tracker/scores", params={"max_failures": 1})
    finally:
        _state.dispatcher = orig_disp

    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["nodes"][0]["node_id"] == "good-node"


# ── Sprint 34: POST /peers/refresh ──────────────────────────────────────────


async def test_peers_refresh_no_dht_returns_zero(client):
    """POST /peers/refresh with no DHT returns count=0, peers_updated=False."""
    from daemon.api.server import _state

    orig_dht = _state.dht
    _state.dht = None
    try:
        resp = await client.post("/peers/refresh")
    finally:
        _state.dht = orig_dht

    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 0
    assert data["peers_updated"] is False


async def test_peers_refresh_updates_remote_peers(client):
    """POST /peers/refresh with mocked DHT → count=1, updates _state.remote_peers."""
    fake_peer = {"node_id": "remote-abc", "vram_free_gb": 5.0, "api_url": "http://remote:8001"}
    with patch("daemon.api.server.discover_peers", AsyncMock(return_value=[fake_peer])):
        resp = await client.post("/peers/refresh")

    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["peers_updated"] is True


# ── Sprint 33: DELETE /peers/{node_id} ──────────────────────────────────────


async def test_delete_peer_evicts_from_tracker(client):
    """DELETE /peers/{node_id} removes peer from tracker and returns evicted=True/False."""
    from daemon.api.server import _state
    from daemon.scheduler.peer_tracker import PeerTracker

    orig_disp = _state.dispatcher
    mock_disp = MagicMock()
    tracker = PeerTracker()
    tracker.record_success("peer-to-evict", 50.0)
    mock_disp.tracker = tracker
    _state.dispatcher = mock_disp
    try:
        resp = await client.delete("/peers/peer-to-evict")
    finally:
        _state.dispatcher = orig_disp

    assert resp.status_code == 200
    data = resp.json()
    assert data["node_id"] == "peer-to-evict"
    assert data["evicted"] is True


async def test_delete_peer_unknown_returns_evicted_false(client):
    """DELETE /peers/unknown → evicted=False (no history to clear)."""
    from daemon.api.server import _state
    from daemon.scheduler.peer_tracker import PeerTracker

    orig_disp = _state.dispatcher
    mock_disp = MagicMock()
    mock_disp.tracker = PeerTracker()
    _state.dispatcher = mock_disp
    try:
        resp = await client.delete("/peers/no-history-node")
    finally:
        _state.dispatcher = orig_disp

    assert resp.status_code == 200
    assert resp.json()["evicted"] is False


# ── Sprint 186: GET /peers/summary ──────────────────────────────────────────


async def test_peers_summary_empty(client):
    """GET /peers/summary returns zero counts with no remote peers."""
    from daemon.api.server import _state

    _state.remote_peers = []
    resp = await client.get("/peers/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["peer_count"] == 0
    assert data["avg_vram_free_gb"] is None
    assert data["best_peer"] is None
    assert data["degraded_count"] == 0


async def test_peers_summary_with_peers(client):
    """GET /peers/summary returns correct counts with remote peers."""
    from daemon.api.server import _state

    _state.remote_peers = [
        {"node_id": "n1", "vram_free_gb": 4.0},
        {"node_id": "n2", "vram_free_gb": 2.0},
    ]
    resp = await client.get("/peers/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["peer_count"] == 2
    assert data["avg_vram_free_gb"] == 3.0


# ── Sprint 30: GET /peers/{node_id} ─────────────────────────────────────────


async def test_peer_by_id_returns_404_for_unknown(client):
    """GET /peers/{node_id} → 404 when no peer matches node_id."""
    with patch("daemon.api.server.discover_peers", AsyncMock(return_value=[])):
        resp = await client.get("/peers/no-such-node")
    assert resp.status_code == 404
    assert "no-such-node" in resp.json()["detail"]


async def test_peer_by_id_returns_peer_with_routing_score(client):
    """GET /peers/{node_id} → 200 with peer dict and routing_score annotation."""
    from daemon.api.server import _state

    fake_peer = {"node_id": "peer-abc", "vram_free_gb": 4.0, "api_url": "http://peer:8001"}
    orig_disp = _state.dispatcher
    mock_disp = MagicMock()
    mock_disp.tracker.score = MagicMock(return_value=0.75)
    mock_disp.tracker.dump = MagicMock(return_value=[])
    _state.dispatcher = mock_disp
    try:
        with patch("daemon.api.server.discover_peers", AsyncMock(return_value=[fake_peer])):
            resp = await client.get("/peers/peer-abc")
    finally:
        _state.dispatcher = orig_disp

    assert resp.status_code == 200
    data = resp.json()
    assert data["node_id"] == "peer-abc"
    assert data["routing_score"] == 0.75


async def test_peer_by_id_includes_tracker_diagnostics(client):
    """GET /peers/{node_id} → failures/avg_latency_ms/reliability merged from tracker.dump()."""
    from daemon.api.server import _state

    fake_peer = {"node_id": "peer-abc", "vram_free_gb": 4.0, "api_url": "http://peer:8001"}
    orig_disp = _state.dispatcher
    mock_disp = MagicMock()
    mock_disp.tracker.score = MagicMock(return_value=0.8)
    mock_disp.tracker.dump = MagicMock(
        return_value=[
            {"node_id": "peer-abc", "failures": 1, "avg_latency_ms": 55.0, "reliability": 0.5, "sample_count": 3}
        ]
    )
    _state.dispatcher = mock_disp
    try:
        with patch("daemon.api.server.discover_peers", AsyncMock(return_value=[fake_peer])):
            resp = await client.get("/peers/peer-abc")
    finally:
        _state.dispatcher = orig_disp

    assert resp.status_code == 200
    data = resp.json()
    assert data["failures"] == 1
    assert data["avg_latency_ms"] == 55.0
    assert data["reliability"] == 0.5


# ── Sprint 123: GET /diagnostics/minimal ─────────────────────────────────────


async def test_diagnostics_minimal_returns_essentials(client):
    """GET /diagnostics/minimal returns lightweight snapshot (no DB calls)."""
    resp = await client.get("/diagnostics/minimal")
    assert resp.status_code == 200
    data = resp.json()
    for key in ("readiness", "active_tasks", "peer_count", "min_peers", "network_ready", "node_id",
                "shard_count", "inference_history_count"):
        assert key in data, f"missing key: {key}"
    assert data["readiness"] == "ready"
    assert data["active_tasks"] == 0
    assert data["peer_count"] == 0
    assert data["min_peers"] == 0
    assert data["network_ready"] is True  # min_peers=0
    assert data["shard_count"] == 0
    assert data["inference_history_count"] == 0


async def test_diagnostics_returns_snapshot(client):
    """GET /diagnostics → consolidated health dict with required keys."""
    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    for key in (
        "version", "node_id", "uptime_seconds", "readiness", "model_loaded",
        "active_tasks", "peer_count", "shard_count", "inference_history_count",
        "min_peers", "inference_avg_latency_ms", "shard_recent_avg_latency_ms",
        "rate_limit_enabled", "rate_limit_max",
    ):
        assert key in data, f"missing key: {key}"
    assert data["version"] == "0.1.0"
    assert data["readiness"] == "ready"
    assert data["min_peers"] == 0
    assert data["inference_avg_latency_ms"] is None
    assert data["shard_recent_avg_latency_ms"] is None
    assert data["rate_limit_enabled"] is False  # _state.rate_limiter = None in autouse


# ── Sprint 130: diagnostics inference_timeout_s ───────────────────────────────


async def test_diagnostics_includes_inference_timeout(client):
    """GET /diagnostics includes inference_timeout_s from live _state."""
    from daemon.api.server import _state

    _state.inference_timeout_s = 45.0
    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["inference_timeout_s"] == 45.0


async def test_diagnostics_active_callers_zero_without_rate_limiter(client):
    """GET /diagnostics returns active_callers=0 when rate_limiter is None."""
    from daemon.api.server import _state

    _state.rate_limiter = None
    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert "active_callers" in data
    assert data["active_callers"] == 0


async def test_diagnostics_active_callers_with_rate_limiter(client):
    """GET /diagnostics returns active_callers count from RateLimiter.all_callers()."""
    from daemon.api.rate_limiter import RateLimiter
    from daemon.api.server import _state

    rl = RateLimiter(100)
    rl.is_allowed("node-1")
    rl.is_allowed("node-2")
    orig = _state.rate_limiter
    _state.rate_limiter = rl
    try:
        resp = await client.get("/diagnostics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["active_callers"] == 2
    finally:
        _state.rate_limiter = orig


async def test_inference_stats_by_hour_groups(client):
    """GET /inference/stats/by-hour groups jobs into hour buckets with avg/p95."""
    from daemon.api.server import _state

    base_ts = 3600.0
    _state.inference_history.append({"completed_at": base_ts, "latency_ms": 40.0})
    _state.inference_history.append({"completed_at": base_ts + 60, "latency_ms": 60.0})
    _state.inference_history.append({"completed_at": base_ts + 7200, "latency_ms": 80.0})

    resp = await client.get("/inference/stats/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 2
    h = data["hours"][0]
    assert h["count"] == 2
    assert h["avg_latency_ms"] == 50.0
    assert data["model_filter"] is None


async def test_inference_stats_by_hour_model_filter(client):
    """GET /inference/stats/by-hour?model=Tiny scopes to matching model."""
    from daemon.api.server import _state

    base_ts = 3600.0
    _state.inference_history.append({"model_name": "TinyLlama", "completed_at": base_ts, "latency_ms": 30.0})
    _state.inference_history.append({"model_name": "Llama-2", "completed_at": base_ts + 60, "latency_ms": 90.0})

    resp = await client.get("/inference/stats/by-hour", params={"model": "tiny"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_filter"] == "tiny"
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 1


async def test_inference_stats_empty(client):
    """GET /inference/stats returns zero counts when ring buffer is empty."""
    resp = await client.get("/inference/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 0
    assert data["avg_latency_ms"] is None
    assert data["p50_latency_ms"] is None
    assert data["p95_latency_ms"] is None
    assert data["p99_latency_ms"] is None
    assert data["jobs_by_model"] == {}
    assert data["spot_check_count"] == 0
    assert data["spot_check_pass_rate"] is None


async def test_inference_stats_with_jobs(client):
    """GET /inference/stats returns correct aggregates for seeded ring buffer."""
    from daemon.api.server import _state

    for i, lat in enumerate([100.0, 200.0, 300.0, 400.0, 500.0]):
        _state.inference_history.append(
            {"job_id": f"j{i}", "model_name": "TinyLlama", "latency_ms": lat}
        )
    resp = await client.get("/inference/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 5
    assert data["avg_latency_ms"] == 300.0
    assert data["p50_latency_ms"] == 300.0
    assert data["p95_latency_ms"] == 500.0
    assert data["p99_latency_ms"] == 500.0
    assert data["jobs_by_model"]["TinyLlama"] == 5
    assert data["spot_check_count"] == 0
    assert data["spot_check_pass_rate"] is None


async def test_inference_stats_spot_check_pass_rate(client):
    """GET /inference/stats calculates correct spot_check_pass_rate."""
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 100.0, "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 200.0, "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 300.0, "spot_check_passed": False})
    _state.inference_history.append({"latency_ms": 400.0})  # no spot check
    resp = await client.get("/inference/stats")
    data = resp.json()
    assert data["spot_check_count"] == 3
    assert data["spot_check_pass_rate"] == round(2 / 3, 4)


# ── Sprint 137: inference stats total_latency_ms ─────────────────────────────


async def test_inference_stats_total_latency_ms(client):
    """GET /inference/stats includes total_latency_ms (sum of all job latencies)."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "latency_ms": 100.0})
    _state.inference_history.append({"job_id": "j2", "latency_ms": 200.0})
    _state.inference_history.append({"job_id": "j3", "latency_ms": 300.0})

    resp = await client.get("/inference/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_latency_ms"] == 600.0


async def test_shard_history_empty(client):
    """GET /shard/history returns empty list when no shards have run."""
    resp = await client.get("/shard/history")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 0
    assert data["shards"] == []


async def test_shard_history_records_execution(client):
    """GET /shard/history returns newest-first records seeded directly on _state."""
    from daemon.api.server import _state

    _state.shard_history.append(
        {"shard_id": "s1", "layer_start": 0, "layer_end": 11, "latency_ms": 50.0, "completed_at": 1.0}
    )
    _state.shard_history.append(
        {"shard_id": "s2", "layer_start": 11, "layer_end": 22, "latency_ms": 60.0, "completed_at": 2.0}
    )
    resp = await client.get("/shard/history?limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    # Newest first
    assert data["shards"][0]["shard_id"] == "s2"
    assert data["shards"][1]["shard_id"] == "s1"


async def test_shard_history_minimal_slim_fields(client):
    """GET /shard/history/minimal returns only shard_id/caller_node_id/latency_ms/timestamp."""
    from daemon.api.server import _state

    _state.shard_history.append({
        "shard_id": "s-1", "caller_node_id": "node-a", "latency_ms": 30.0,
        "completed_at": 5000.0, "output": "should not appear",
    })

    resp = await client.get("/shard/history/minimal")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    s = data["shards"][0]
    assert set(s.keys()) == {"shard_id", "caller_node_id", "latency_ms", "timestamp"}
    assert s["shard_id"] == "s-1"
    assert s["timestamp"] == 5000.0
    assert "output" not in s


async def test_shard_history_export_ndjson(client):
    """GET /shard/history/export returns NDJSON oldest-first."""
    import json as _json

    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "exp-s1", "latency_ms": 30.0})
    _state.shard_history.append({"shard_id": "exp-s2", "latency_ms": 40.0})
    resp = await client.get("/shard/history/export")
    assert resp.status_code == 200
    assert "ndjson" in resp.headers["content-type"]
    lines = [line for line in resp.text.strip().splitlines() if line]
    assert len(lines) == 2
    assert _json.loads(lines[0])["shard_id"] == "exp-s1"
    assert _json.loads(lines[1])["shard_id"] == "exp-s2"


# ── Sprint 194: GET /network/health ─────────────────────────────────────────


async def test_network_health_ok_when_ready_no_min_peers(client):
    """GET /network/health → ok when readiness=ready and min_peers=0."""
    from daemon.api.server import _state

    _state.readiness = "ready"
    _state.min_peers = 0
    _state.remote_peers = []
    resp = await client.get("/network/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["peers_met"] is True


async def test_network_health_offline_no_peers(client):
    """GET /network/health → offline when not ready and no peers."""
    from daemon.api.server import _state

    _state.readiness = "waiting"
    _state.remote_peers = []
    _state.min_peers = 1
    resp = await client.get("/network/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "offline"


async def test_network_health_degraded_has_peers_not_ready(client):
    """GET /network/health → degraded when has peers but not ready."""
    from daemon.api.server import _state

    _state.readiness = "waiting"
    _state.remote_peers = [{"node_id": "p1"}]
    _state.min_peers = 2
    resp = await client.get("/network/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["peer_count"] == 1


# ── Sprint 81: GET /network/summary ─────────────────────────────────────────


async def test_network_summary_no_peers(client):
    """GET /network/summary → returns swarm snapshot with zero peers."""
    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    for key in ("node_id", "network_id", "role", "peer_count", "min_peers", "network_ready", "best_peer",
                "swarm_avg_latency_ms", "swarm_avg_reliability", "peers"):
        assert key in data, f"missing key: {key}"
    assert data["peer_count"] == 0
    assert data["peers"] == []
    assert data["best_peer"] is None
    assert data["network_ready"] is True  # min_peers=0 → always ready
    assert data["swarm_avg_latency_ms"] is None
    assert data["swarm_avg_reliability"] is None


async def test_network_summary_with_peers(client):
    """GET /network/summary with seeded remote_peers returns enriched peer list."""
    from daemon.api.server import _state  # noqa: I001
    from unittest.mock import MagicMock  # noqa: I001

    _state.remote_peers = [
        {"node_id": "peer-alpha", "vram_free_gb": 4.0},
        {"node_id": "peer-beta", "vram_free_gb": 2.5},
    ]
    mock_disp = MagicMock()
    mock_disp.tracker.dump.return_value = [
        {"node_id": "peer-alpha", "avg_latency_ms": 50.0, "failures": 0, "reliability": 1.0, "sample_count": 3},
    ]
    mock_disp.tracker.score.return_value = 0.85
    orig_disp = _state.dispatcher
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/network/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["peer_count"] == 2
        assert len(data["peers"]) == 2
        assert data["best_peer"] is not None
    finally:
        _state.dispatcher = orig_disp
        _state.remote_peers = []


# ── Sprint 118: GET /network/summary swarm_avg_latency_ms + swarm_avg_reliability ─


async def test_network_summary_swarm_stats(client):
    """GET /network/summary computes swarm_avg_latency_ms and swarm_avg_reliability from tracker data."""
    from daemon.api.server import _state

    _state.remote_peers = [
        {"node_id": "p1", "vram_free_gb": 4.0},
        {"node_id": "p2", "vram_free_gb": 3.0},
    ]
    mock_disp = MagicMock()
    mock_disp.tracker.dump.return_value = [
        {"node_id": "p1", "avg_latency_ms": 40.0, "failures": 0, "reliability": 1.0, "sample_count": 5},
        {"node_id": "p2", "avg_latency_ms": 80.0, "failures": 1, "reliability": 0.8, "sample_count": 5},
    ]
    mock_disp.tracker.score.return_value = 0.9
    orig_disp = _state.dispatcher
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/network/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["swarm_avg_latency_ms"] == 60.0
        assert data["swarm_avg_reliability"] is not None
        assert abs(data["swarm_avg_reliability"] - 0.9) < 0.01
    finally:
        _state.dispatcher = orig_disp
        _state.remote_peers = []


# ── Sprint 128: network summary job/shard counters ────────────────────────────


async def test_network_summary_job_shard_counters(client):
    """GET /network/summary includes total_inference_jobs and total_shards_served."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "latency_ms": 50.0})
    _state.inference_history.append({"job_id": "j2", "latency_ms": 60.0})
    _state.shard_count = 5

    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_inference_jobs"] == 2
    assert data["total_shards_served"] == 5


# ── Sprint 143: network/summary min/max reliability peers ────────────────────


async def test_network_summary_min_max_reliability_peer(client):
    """GET /network/summary includes min_reliability_peer and max_reliability_peer."""
    from daemon.api.server import _state

    _state.remote_peers = [{"node_id": "p1"}, {"node_id": "p2"}]
    mock_disp = MagicMock()
    mock_disp.tracker.dump.return_value = [
        {"node_id": "p1", "reliability": 1.0, "avg_latency_ms": 40.0, "failures": 0, "sample_count": 5},
        {"node_id": "p2", "reliability": 0.5, "avg_latency_ms": 80.0, "failures": 2, "sample_count": 5},
    ]
    mock_disp.tracker.score.return_value = 0.8
    orig = _state.dispatcher
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/network/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["max_reliability_peer"] == "p1"
        assert data["min_reliability_peer"] == "p2"
    finally:
        _state.dispatcher = orig
        _state.remote_peers = []


# ── Sprint 82: ?since= filter on history endpoints ──────────────────────────


async def test_inference_history_since_filter(client):
    """GET /inference/history?since=<ts> returns only jobs at or after timestamp."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "old-1", "model_name": "TinyLlama", "latency_ms": 50.0, "completed_at": 1000.0})
    _state.inference_history.append({"job_id": "new-1", "model_name": "TinyLlama", "latency_ms": 60.0, "completed_at": 2000.0})
    _state.inference_history.append({"job_id": "new-2", "model_name": "TinyLlama", "latency_ms": 70.0, "completed_at": 3000.0})

    resp = await client.get("/inference/history", params={"since": 1500.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    job_ids = {j["job_id"] for j in data["jobs"]}
    assert job_ids == {"new-1", "new-2"}


async def test_shard_history_since_filter(client):
    """GET /shard/history?since=<ts> returns only shards at or after timestamp."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s-old", "latency_ms": 30.0, "completed_at": 500.0})
    _state.shard_history.append({"shard_id": "s-new", "latency_ms": 25.0, "completed_at": 1500.0})

    resp = await client.get("/shard/history", params={"since": 1000.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["shards"][0]["shard_id"] == "s-new"


# ── Sprint 83: GET /version ──────────────────────────────────────────────────


async def test_version_endpoint(client):
    """GET /version returns version, python, api_endpoints."""
    resp = await client.get("/version")
    assert resp.status_code == 200
    data = resp.json()
    assert data["version"] == "0.1.0"
    assert "." in data["python"]  # e.g. "3.11.5"
    assert data["api_endpoints"] > 0


# ── Sprint 113: GET /version adds git_commit ─────────────────────────────────


async def test_version_git_commit_field(client):
    """GET /version includes git_commit field (short SHA or 'unknown')."""
    resp = await client.get("/version")
    assert resp.status_code == 200
    data = resp.json()
    assert "git_commit" in data
    assert isinstance(data["git_commit"], str)
    assert len(data["git_commit"]) > 0


# ── Sprint 134: GET /version adds uptime_seconds ─────────────────────────────


async def test_version_uptime_seconds(client):
    """GET /version includes uptime_seconds (float, >= 0)."""
    resp = await client.get("/version")
    assert resp.status_code == 200
    data = resp.json()
    assert "uptime_seconds" in data
    assert isinstance(data["uptime_seconds"], float)
    assert data["uptime_seconds"] >= 0.0


# ── Sprint 146: GET /version adds node_id ─────────────────────────────────────


async def test_version_includes_node_id(client):
    """GET /version includes node_id field."""
    resp = await client.get("/version")
    assert resp.status_code == 200
    data = resp.json()
    assert "node_id" in data
    assert isinstance(data["node_id"], str)
    assert len(data["node_id"]) > 0


# ── Sprint 86: ?status= filter on GET /inference/history ────────────────────


async def test_inference_history_status_filter_passed(client):
    """GET /inference/history?status=passed returns only spot-check-passed jobs."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j-pass", "latency_ms": 100.0, "spot_check_passed": True})
    _state.inference_history.append({"job_id": "j-fail", "latency_ms": 90.0, "spot_check_passed": False})
    _state.inference_history.append({"job_id": "j-none", "latency_ms": 80.0, "spot_check_passed": None})

    resp = await client.get("/inference/history", params={"status": "passed"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["jobs"][0]["job_id"] == "j-pass"


async def test_inference_history_status_filter_failed(client):
    """GET /inference/history?status=failed returns only spot-check-failed jobs."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j-pass", "latency_ms": 100.0, "spot_check_passed": True})
    _state.inference_history.append({"job_id": "j-fail", "latency_ms": 90.0, "spot_check_passed": False})

    resp = await client.get("/inference/history", params={"status": "failed"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["jobs"][0]["job_id"] == "j-fail"


async def test_inference_history_status_filter_invalid(client):
    """GET /inference/history?status=bogus returns 422."""
    resp = await client.get("/inference/history", params={"status": "bogus"})
    assert resp.status_code == 422


# ── Sprint 87: ?caller= filter on GET /shard/history ────────────────────────


async def test_shard_history_caller_filter(client):
    """GET /shard/history?caller=alpha returns only shards from matching caller."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s-alpha", "caller_node_id": "node-alpha-1", "latency_ms": 30.0, "completed_at": 1000.0})
    _state.shard_history.append({"shard_id": "s-beta", "caller_node_id": "node-beta-2", "latency_ms": 25.0, "completed_at": 1100.0})
    _state.shard_history.append({"shard_id": "s-alpha2", "caller_node_id": "node-alpha-3", "latency_ms": 20.0, "completed_at": 1200.0})

    resp = await client.get("/shard/history", params={"caller": "alpha"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    shard_ids = {s["shard_id"] for s in data["shards"]}
    assert shard_ids == {"s-alpha", "s-alpha2"}


# ── Sprint 141: GET /shard/history ?min_latency= / ?max_latency= ─────────────


async def test_shard_history_min_latency_filter(client):
    """GET /shard/history?min_latency=100 returns only shards with latency >= 100ms."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "fast", "latency_ms": 40.0})
    _state.shard_history.append({"shard_id": "slow", "latency_ms": 200.0})

    resp = await client.get("/shard/history", params={"min_latency": 100, "limit": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["shards"][0]["shard_id"] == "slow"


async def test_shard_history_max_latency_filter(client):
    """GET /shard/history?max_latency=50 returns only shards with latency <= 50ms."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "fast", "latency_ms": 30.0})
    _state.shard_history.append({"shard_id": "slow", "latency_ms": 200.0})
    _state.shard_history.append({"shard_id": "nolat"})  # no latency_ms — excluded

    resp = await client.get("/shard/history", params={"max_latency": 50, "limit": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["shards"][0]["shard_id"] == "fast"


# ── Sprint 119: GET /inference/history ?caller= filter ───────────────────────


async def test_inference_history_caller_filter(client):
    """GET /inference/history?caller=node-alpha returns only jobs with matching caller_node_id."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "caller_node_id": "node-alpha", "latency_ms": 100.0})
    _state.inference_history.append({"job_id": "j2", "caller_node_id": "node-beta", "latency_ms": 90.0})
    _state.inference_history.append({"job_id": "j3", "caller_node_id": "node-alpha-2", "latency_ms": 80.0})

    resp = await client.get("/inference/history", params={"caller": "alpha"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    ids = {j["job_id"] for j in data["jobs"]}
    assert ids == {"j1", "j3"}


# ── Sprint 140: GET /inference/history ?min_latency= / ?max_latency= ─────────


async def test_inference_history_min_latency_filter(client):
    """GET /inference/history?min_latency=200 returns only jobs with latency >= 200ms."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "fast", "latency_ms": 50.0})
    _state.inference_history.append({"job_id": "med", "latency_ms": 200.0})
    _state.inference_history.append({"job_id": "slow", "latency_ms": 500.0})

    resp = await client.get("/inference/history", params={"min_latency": 200, "limit": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    ids = {j["job_id"] for j in data["jobs"]}
    assert ids == {"med", "slow"}


async def test_inference_history_max_latency_filter(client):
    """GET /inference/history?max_latency=100 returns only jobs with latency <= 100ms."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "fast", "latency_ms": 50.0})
    _state.inference_history.append({"job_id": "med", "latency_ms": 200.0})
    _state.inference_history.append({"job_id": "nolat"})  # no latency_ms — excluded

    resp = await client.get("/inference/history", params={"max_latency": 100, "limit": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["jobs"][0]["job_id"] == "fast"


# ── Sprint 88: GET /peers ?min_vram= filter ──────────────────────────────────


async def test_peers_min_vram_filter(client):
    """GET /peers?min_vram=N returns only peers with vram_free_gb >= N."""
    from daemon.api.server import _state

    _state.remote_peers = [
        {"node_id": "big-peer", "vram_free_gb": 5.0},
        {"node_id": "small-peer", "vram_free_gb": 1.5},
        {"node_id": "mid-peer", "vram_free_gb": 3.0},
    ]

    with patch("daemon.api.server.discover_peers", AsyncMock(return_value=list(_state.remote_peers))):
        resp = await client.get("/peers", params={"min_vram": 3.0})
    assert resp.status_code == 200
    data = resp.json()
    node_ids = {p["node_id"] for p in data["peers"]}
    assert "big-peer" in node_ids
    assert "mid-peer" in node_ids
    assert "small-peer" not in node_ids
    assert data["count"] == 2


# ── Sprint 89: GET /tracker/scores ?min_reliability= filter ─────────────────


async def test_tracker_scores_min_reliability_filter(client):
    """GET /tracker/scores?min_reliability=0.8 returns only high-reliability nodes."""
    from daemon.api.server import _state
    from daemon.scheduler.peer_tracker import PeerTracker

    orig_disp = _state.dispatcher
    mock_disp = MagicMock()
    tracker = PeerTracker()
    # 5 successes → reliability ~1.0
    for _ in range(5):
        tracker.record_success("reliable-node", 50.0)
    # 4 failures, 1 success → reliability 0.2
    tracker.record_success("flaky-node", 100.0)
    for _ in range(4):
        tracker.record_failure("flaky-node")
    mock_disp.tracker = tracker
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/tracker/scores", params={"min_reliability": 0.8})
        assert resp.status_code == 200
        data = resp.json()
        node_ids = {n["node_id"] for n in data["nodes"]}
        assert "reliable-node" in node_ids
        assert "flaky-node" not in node_ids
    finally:
        _state.dispatcher = orig_disp


# ── Sprint 91: GET /inference/stats ?model= scoping ──────────────────────────


async def test_inference_stats_model_filter(client):
    """GET /inference/stats?model=Tiny returns aggregates scoped to matching jobs."""
    from daemon.api.server import _state

    for i, lat in enumerate([100.0, 200.0]):
        _state.inference_history.append({"job_id": f"t{i}", "model_name": "TinyLlama", "latency_ms": lat})
    _state.inference_history.append({"job_id": "l0", "model_name": "Llama-2-7b", "latency_ms": 999.0})

    resp = await client.get("/inference/stats", params={"model": "tinyllama"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    assert data["model_filter"] == "tinyllama"
    assert data["avg_latency_ms"] == 150.0
    assert "TinyLlama" in data["jobs_by_model"]
    assert "Llama-2-7b" not in data["jobs_by_model"]


# ── Sprint 92: GET /tracker/scores ?sort= parameter ──────────────────────────


async def test_tracker_scores_sort_by_failures(client):
    """GET /tracker/scores?sort=failures returns nodes sorted by failures desc."""
    from daemon.api.server import _state
    from daemon.scheduler.peer_tracker import PeerTracker

    orig_disp = _state.dispatcher
    mock_disp = MagicMock()
    tracker = PeerTracker()
    tracker.record_success("low-fail", 50.0)
    for _ in range(3):
        tracker.record_failure("high-fail")
    tracker.record_success("high-fail", 200.0)
    mock_disp.tracker = tracker
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/tracker/scores", params={"sort": "failures"})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["nodes"]) >= 2
        node_ids = [n["node_id"] for n in data["nodes"]]
        assert node_ids.index("high-fail") < node_ids.index("low-fail")
    finally:
        _state.dispatcher = orig_disp


async def test_tracker_scores_sort_invalid(client):
    """GET /tracker/scores?sort=bogus returns 422."""
    resp = await client.get("/tracker/scores", params={"sort": "bogus"})
    assert resp.status_code == 422


# ── Sprint 97: GET /inference/history/by-hour ────────────────────────────────


async def test_inference_history_by_hour_groups_correctly(client):
    """GET /inference/history/by-hour groups jobs into hour buckets."""
    from daemon.api.server import _state

    # Two jobs in hour 0 (ts 100 and 200), one job in hour 1 (ts 3700)
    _state.inference_history.append({"job_id": "j1", "latency_ms": 100.0, "completed_at": 100.0})
    _state.inference_history.append({"job_id": "j2", "latency_ms": 200.0, "completed_at": 200.0})
    _state.inference_history.append({"job_id": "j3", "latency_ms": 50.0, "completed_at": 3700.0})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 2
    h0 = data["hours"][0]
    h1 = data["hours"][1]
    assert h0["count"] == 2
    assert h0["avg_latency_ms"] == 150.0
    assert h1["count"] == 1
    assert h1["avg_latency_ms"] == 50.0


async def test_inference_history_by_hour_empty(client):
    """GET /inference/history/by-hour returns empty list when ring buffer empty."""
    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 0
    assert data["hours"] == []


# ── Sprint 182: by-hour ?model= filter ───────────────────────────────────────


async def test_inference_history_by_hour_model_filter(client):
    """GET /inference/history/by-hour?model=Tiny scopes bucketing to matching jobs."""
    from daemon.api.server import _state

    base_ts = 3600.0
    _state.inference_history.append({"model": "TinyLlama", "completed_at": base_ts, "latency_ms": 50.0})
    _state.inference_history.append({"model": "TinyLlama", "completed_at": base_ts + 60, "latency_ms": 70.0})
    _state.inference_history.append({"model": "Llama-2", "completed_at": base_ts + 120, "latency_ms": 90.0})

    resp = await client.get("/inference/history/by-hour", params={"model": "tiny"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_filter"] == "tiny"
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 2


# ── Sprint 112: by-hour adds p95_latency_ms ──────────────────────────────────


async def test_inference_history_by_hour_p95(client):
    """GET /inference/history/by-hour includes p95_latency_ms per bucket."""
    from daemon.api.server import _state

    for i in range(10):
        _state.inference_history.append({"job_id": f"j{i}", "latency_ms": float((i + 1) * 10), "completed_at": float(i * 60)})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    h0 = resp.json()["hours"][0]
    assert "p95_latency_ms" in h0
    assert h0["p95_latency_ms"] is not None
    assert h0["p95_latency_ms"] >= 90.0


# ── Sprint 120: by-hour ?hours= window filter ─────────────────────────────────


async def test_inference_history_by_hour_hours_filter(client):
    """GET /inference/history/by-hour?hours=1 returns only buckets within last 1 hour."""
    from daemon.api.server import _state

    # Three jobs: 2 in "recent" hour, 1 in "old" hour (5h ago relative to most recent)
    _state.inference_history.append({"job_id": "old", "latency_ms": 50.0, "completed_at": 0.0})
    _state.inference_history.append({"job_id": "new1", "latency_ms": 60.0, "completed_at": 18000.0})
    _state.inference_history.append({"job_id": "new2", "latency_ms": 70.0, "completed_at": 18100.0})

    resp = await client.get("/inference/history/by-hour", params={"hours": 1})
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 2


# ── Sprint 132: by-hour total_latency_ms ─────────────────────────────────────


async def test_inference_history_by_hour_total_latency(client):
    """GET /inference/history/by-hour includes total_latency_ms per bucket."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "latency_ms": 100.0, "completed_at": 3600.0})
    _state.inference_history.append({"job_id": "j2", "latency_ms": 200.0, "completed_at": 3700.0})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["hours"][0]["total_latency_ms"] == 300.0


async def test_shard_history_by_hour_total_latency(client):
    """GET /shard/history/by-hour includes total_latency_ms per bucket."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "latency_ms": 50.0, "completed_at": 3600.0})
    _state.shard_history.append({"shard_id": "s2", "latency_ms": 70.0, "completed_at": 3700.0})

    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["hours"][0]["total_latency_ms"] == 120.0


# ── Sprint 183: GET /shard/history/by-hour ?caller= filter ──────────────────


async def test_shard_history_by_hour_caller_filter(client):
    """GET /shard/history/by-hour?caller=node-a scopes buckets to that caller."""
    from daemon.api.server import _state

    base_ts = 3600.0
    _state.shard_history.append({"caller_node_id": "node-a", "completed_at": base_ts, "latency_ms": 40.0})
    _state.shard_history.append({"caller_node_id": "node-a", "completed_at": base_ts + 60, "latency_ms": 60.0})
    _state.shard_history.append({"caller_node_id": "node-b", "completed_at": base_ts + 120, "latency_ms": 80.0})

    resp = await client.get("/shard/history/by-hour", params={"caller": "node-a"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["caller_filter"] == "node-a"
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 2


# ── Sprint 98: GET /peers ?sort= ─────────────────────────────────────────────


async def test_peers_sort_by_vram(client):
    """GET /peers?sort=vram returns peers sorted by vram_free_gb desc."""
    with patch("daemon.api.server.discover_peers", AsyncMock(return_value=[
        {"node_id": "low-vram", "vram_free_gb": 1.0},
        {"node_id": "high-vram", "vram_free_gb": 5.0},
        {"node_id": "mid-vram", "vram_free_gb": 3.0},
    ])):
        resp = await client.get("/peers", params={"sort": "vram"})
    assert resp.status_code == 200
    data = resp.json()
    node_ids = [p["node_id"] for p in data["peers"]]
    assert node_ids[0] == "high-vram"
    assert node_ids[-1] == "low-vram"


async def test_peers_sort_invalid(client):
    """GET /peers?sort=bogus returns 422."""
    resp = await client.get("/peers", params={"sort": "bogus"})
    assert resp.status_code == 422


# ── Sprint 99: GET /inference/history ?node_path= filter ─────────────────────


async def test_inference_history_node_path_filter(client):
    """GET /inference/history?node_path=remote returns only remote-dispatched jobs."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "local-1", "node_path": ["local"], "latency_ms": 100.0})
    _state.inference_history.append({"job_id": "remote-1", "node_path": ["local", "remote-node-x"], "latency_ms": 200.0})
    _state.inference_history.append({"job_id": "remote-2", "node_path": ["remote-node-y"], "latency_ms": 150.0})

    resp = await client.get("/inference/history", params={"node_path": "remote"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    job_ids = {j["job_id"] for j in data["jobs"]}
    assert job_ids == {"remote-1", "remote-2"}


# ── Sprint 102: PATCH /config rate_limit_enabled toggle ───────────────────────


async def test_patch_config_rate_limit_disable(client):
    """PATCH /config rate_limit_enabled=false disables rate limiting."""
    from daemon.api.server import RateLimiter, _state

    _state.rate_limiter = RateLimiter(max_requests=60, window_seconds=60)
    resp = await client.patch("/config", json={"rate_limit_enabled": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["rate_limit_enabled"] is False
    assert _state.rate_limiter is None


async def test_patch_config_rate_limit_enable(client):
    """PATCH /config rate_limit_enabled=true creates limiter when none exists."""
    from daemon.api.server import _state

    assert _state.rate_limiter is None
    resp = await client.patch("/config", json={"rate_limit_enabled": True})
    assert resp.status_code == 200
    data = resp.json()
    assert data["rate_limit_enabled"] is True
    assert _state.rate_limiter is not None
    _state.rate_limiter = None


async def test_patch_config_rate_limit_enabled_in_response(client):
    """PATCH /config always returns rate_limit_enabled in response."""
    resp = await client.patch("/config", json={"max_concurrent_tasks": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert "rate_limit_enabled" in data
    assert data["rate_limit_enabled"] is False  # rate_limiter=None in autouse


# ── Sprint 103: GET /inference/history/by-model ───────────────────────────────


async def test_inference_history_by_model_basic(client):
    """GET /inference/history/by-model groups jobs by model name, sorted by count desc."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "a1", "model_name": "TinyLlama", "latency_ms": 100.0})
    _state.inference_history.append({"job_id": "a2", "model_name": "TinyLlama", "latency_ms": 200.0})
    _state.inference_history.append({"job_id": "b1", "model_name": "Llama-2", "latency_ms": 300.0})

    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 2
    rows = data["rows"]
    assert rows[0]["model"] == "TinyLlama"
    assert rows[0]["count"] == 2
    assert rows[0]["avg_latency_ms"] == 150.0
    assert rows[1]["model"] == "Llama-2"
    assert rows[1]["count"] == 1


# ── Sprint 187: by-model ?since= filter ──────────────────────────────────────


async def test_inference_history_by_model_since_filter(client):
    """GET /inference/history/by-model?since=TS only includes jobs completed >= TS."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "ModelA", "timestamp": 1000.0, "latency_ms": 50.0})
    _state.inference_history.append({"model_name": "ModelB", "timestamp": 500.0, "latency_ms": 80.0})

    resp = await client.get("/inference/history/by-model", params={"since": 900.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["since"] == 900.0
    assert data["models"] == 1
    assert data["rows"][0]["model"] == "ModelA"


# ── Sprint 110: by-model adds p95_latency_ms ─────────────────────────────────


async def test_inference_history_by_model_p95(client):
    """GET /inference/history/by-model includes p95_latency_ms per model row."""
    from daemon.api.server import _state

    for lat in [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]:
        _state.inference_history.append({"job_id": f"j{lat}", "model_name": "ModelA", "latency_ms": lat})

    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert rows[0]["model"] == "ModelA"
    assert rows[0]["p95_latency_ms"] is not None
    assert rows[0]["p95_latency_ms"] >= 90.0


async def test_inference_history_by_model_empty(client):
    """GET /inference/history/by-model returns empty rows when ring buffer empty."""
    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 0
    assert data["rows"] == []


# ── Sprint 124: by-model ?min_count= filter ───────────────────────────────────


async def test_inference_history_by_model_min_count_filter(client):
    """GET /inference/history/by-model?min_count=2 suppresses models with < 2 jobs."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "a1", "model_name": "ModelA", "latency_ms": 100.0})
    _state.inference_history.append({"job_id": "a2", "model_name": "ModelA", "latency_ms": 200.0})
    _state.inference_history.append({"job_id": "b1", "model_name": "ModelB", "latency_ms": 50.0})

    resp = await client.get("/inference/history/by-model", params={"min_count": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 1
    assert data["rows"][0]["model"] == "ModelA"


# ── Sprint 142: by-model min/max latency ─────────────────────────────────────


async def test_inference_history_by_model_min_max_latency(client):
    """GET /inference/history/by-model includes min_latency_ms and max_latency_ms per row."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "model_name": "M1", "latency_ms": 50.0})
    _state.inference_history.append({"job_id": "j2", "model_name": "M1", "latency_ms": 300.0})
    _state.inference_history.append({"job_id": "j3", "model_name": "M1", "latency_ms": 150.0})

    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = data["rows"][0]
    assert row["min_latency_ms"] == 50.0
    assert row["max_latency_ms"] == 300.0


# ── Sprint 104: GET /shard/history ?layer_start= / ?layer_end= ───────────────


async def test_shard_history_layer_start_filter(client):
    """GET /shard/history?layer_start=11 returns only shards starting at layer >= 11."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "layer_start": 0, "layer_end": 11})
    _state.shard_history.append({"shard_id": "s2", "layer_start": 11, "layer_end": 22})
    _state.shard_history.append({"shard_id": "s3", "layer_start": 15, "layer_end": 22})

    resp = await client.get("/shard/history", params={"layer_start": 11})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    ids = {s["shard_id"] for s in data["shards"]}
    assert ids == {"s2", "s3"}


async def test_shard_history_layer_end_filter(client):
    """GET /shard/history?layer_end=11 returns only shards ending at layer <= 11."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "layer_start": 0, "layer_end": 11})
    _state.shard_history.append({"shard_id": "s2", "layer_start": 0, "layer_end": 5})
    _state.shard_history.append({"shard_id": "s3", "layer_start": 11, "layer_end": 22})

    resp = await client.get("/shard/history", params={"layer_end": 11})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    ids = {s["shard_id"] for s in data["shards"]}
    assert ids == {"s1", "s2"}


# ── Sprint 114: GET /shard/history/by-caller ─────────────────────────────────


async def test_shard_history_by_caller_groups(client):
    """GET /shard/history/by-caller groups shards by caller_node_id with avg/p95 latency."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "node-A", "latency_ms": 100.0})
    _state.shard_history.append({"shard_id": "s2", "caller_node_id": "node-A", "latency_ms": 200.0})
    _state.shard_history.append({"shard_id": "s3", "caller_node_id": "node-B", "latency_ms": 50.0})

    resp = await client.get("/shard/history/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 2
    rows = data["rows"]
    assert rows[0]["caller_node_id"] == "node-A"
    assert rows[0]["count"] == 2
    assert rows[0]["avg_latency_ms"] == 150.0
    assert rows[0]["p95_latency_ms"] is not None
    assert rows[1]["caller_node_id"] == "node-B"
    assert rows[1]["count"] == 1


async def test_shard_history_by_caller_empty(client):
    """GET /shard/history/by-caller returns empty when ring buffer empty."""
    resp = await client.get("/shard/history/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 0
    assert data["rows"] == []


# ── Sprint 125: by-caller ?min_count= filter ─────────────────────────────────


async def test_shard_history_by_caller_min_count_filter(client):
    """GET /shard/history/by-caller?min_count=2 suppresses callers with < 2 shards."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "heavy", "latency_ms": 40.0})
    _state.shard_history.append({"shard_id": "s2", "caller_node_id": "heavy", "latency_ms": 60.0})
    _state.shard_history.append({"shard_id": "s3", "caller_node_id": "light", "latency_ms": 30.0})

    resp = await client.get("/shard/history/by-caller", params={"min_count": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 1
    assert data["rows"][0]["caller_node_id"] == "heavy"


# ── Sprint 190: by-caller ?since= filter ─────────────────────────────────────


async def test_shard_history_by_caller_since_filter(client):
    """GET /shard/history/by-caller?since=TS filters shards by completed_at."""
    from daemon.api.server import _state

    _state.shard_history.append({"caller_node_id": "a", "completed_at": 3000.0})
    _state.shard_history.append({"caller_node_id": "b", "completed_at": 500.0})

    resp = await client.get("/shard/history/by-caller", params={"since": 1000.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["since"] == 1000.0
    assert data["callers"] == 1
    assert data["rows"][0]["caller_node_id"] == "a"


# ── Sprint 145: by-caller min/max latency ─────────────────────────────────────


async def test_shard_history_by_caller_min_max_latency(client):
    """GET /shard/history/by-caller includes min_latency_ms and max_latency_ms per caller."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "nodeA", "latency_ms": 20.0})
    _state.shard_history.append({"shard_id": "s2", "caller_node_id": "nodeA", "latency_ms": 100.0})
    _state.shard_history.append({"shard_id": "s3", "caller_node_id": "nodeA", "latency_ms": 60.0})

    resp = await client.get("/shard/history/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    row = data["rows"][0]
    assert row["min_latency_ms"] == 20.0
    assert row["max_latency_ms"] == 100.0


# ── Sprint 122: GET /shard/history/by-hour ────────────────────────────────────


async def test_shard_history_by_hour_groups(client):
    """GET /shard/history/by-hour groups shards by hour bucket."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "latency_ms": 30.0, "completed_at": 100.0})
    _state.shard_history.append({"shard_id": "s2", "latency_ms": 50.0, "completed_at": 200.0})
    _state.shard_history.append({"shard_id": "s3", "latency_ms": 70.0, "completed_at": 3700.0})

    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 2
    assert data["hours"][0]["count"] == 2
    assert data["hours"][0]["avg_latency_ms"] == 40.0
    assert data["hours"][1]["count"] == 1


async def test_shard_history_by_hour_hours_filter(client):
    """GET /shard/history/by-hour?hours=1 limits to last 1 hour."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "old", "latency_ms": 20.0, "completed_at": 0.0})
    _state.shard_history.append({"shard_id": "new1", "latency_ms": 30.0, "completed_at": 18000.0})
    _state.shard_history.append({"shard_id": "new2", "latency_ms": 40.0, "completed_at": 18100.0})

    resp = await client.get("/shard/history/by-hour", params={"hours": 1})
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 2


# ── Sprint 106: GET /inference/history/by-status ─────────────────────────────


async def test_inference_history_by_caller(client):
    """GET /inference/history/by-caller groups jobs by caller_node_id."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "node-x", "latency_ms": 40.0})
    _state.inference_history.append({"caller_node_id": "node-x", "latency_ms": 60.0})
    _state.inference_history.append({"caller_node_id": "node-y", "latency_ms": 80.0})

    resp = await client.get("/inference/history/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 2
    rows = {r["caller_node_id"]: r for r in data["rows"]}
    assert rows["node-x"]["count"] == 2
    assert rows["node-x"]["avg_latency_ms"] == 50.0
    assert rows["node-y"]["count"] == 1


async def test_inference_history_by_caller_min_count(client):
    """GET /inference/history/by-caller?min_count=2 suppresses low-count callers."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "a"})
    _state.inference_history.append({"caller_node_id": "a"})
    _state.inference_history.append({"caller_node_id": "b"})

    resp = await client.get("/inference/history/by-caller", params={"min_count": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 1
    assert data["rows"][0]["caller_node_id"] == "a"


async def test_inference_history_by_caller_since_filter(client):
    """GET /inference/history/by-caller?since=TS filters by timestamp before grouping."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "c1", "timestamp": 2000.0})
    _state.inference_history.append({"caller_node_id": "c2", "timestamp": 500.0})

    resp = await client.get("/inference/history/by-caller", params={"since": 1000.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["since"] == 1000.0
    assert data["callers"] == 1
    assert data["rows"][0]["caller_node_id"] == "c1"


async def test_inference_history_by_status(client):
    """GET /inference/history/by-status counts jobs by spot_check_passed status."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "p1", "spot_check_passed": True})
    _state.inference_history.append({"job_id": "p2", "spot_check_passed": True})
    _state.inference_history.append({"job_id": "f1", "spot_check_passed": False})
    _state.inference_history.append({"job_id": "u1", "spot_check_passed": None})

    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 4
    assert data["passed"] == 2
    assert data["failed"] == 1
    assert data["unchecked"] == 1


async def test_inference_history_by_status_empty(client):
    """GET /inference/history/by-status returns zeros when ring buffer empty."""
    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 0
    assert data["passed"] == 0
    assert data["failed"] == 0
    assert data["unchecked"] == 0


# ── Sprint 116: GET /inference/history/by-node ────────────────────────────────


async def test_inference_history_by_node_groups(client):
    """GET /inference/history/by-node groups jobs by pipeline node_id."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "node_path": ["node-A", "node-B"], "latency_ms": 100.0})
    _state.inference_history.append({"job_id": "j2", "node_path": ["node-A"], "latency_ms": 200.0})
    _state.inference_history.append({"job_id": "j3", "node_path": ["node-B"], "latency_ms": 50.0})

    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    data = resp.json()
    assert data["nodes"] == 2
    rows = {r["node_id"]: r for r in data["rows"]}
    assert rows["node-A"]["count"] == 2
    assert rows["node-B"]["count"] == 2


async def test_inference_history_by_node_empty(client):
    """GET /inference/history/by-node returns empty when ring buffer empty."""
    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    data = resp.json()
    assert data["nodes"] == 0
    assert data["rows"] == []


# ── Sprint 126: by-node ?min_count= filter ────────────────────────────────────


async def test_inference_history_by_node_min_count_filter(client):
    """GET /inference/history/by-node?min_count=2 suppresses nodes with fewer than 2 jobs."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "node_path": ["heavy-node", "heavy-node"], "latency_ms": 100.0})
    _state.inference_history.append({"job_id": "j2", "node_path": ["heavy-node"], "latency_ms": 80.0})
    _state.inference_history.append({"job_id": "j3", "node_path": ["light-node"], "latency_ms": 50.0})

    resp = await client.get("/inference/history/by-node", params={"min_count": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["nodes"] == 1
    assert data["rows"][0]["node_id"] == "heavy-node"


# ── Sprint 189: by-node ?since= filter ───────────────────────────────────────


async def test_inference_history_by_node_since_filter(client):
    """GET /inference/history/by-node?since=TS only includes jobs completed >= TS."""
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["n1"], "timestamp": 2000.0})
    _state.inference_history.append({"node_path": ["n2"], "timestamp": 500.0})

    resp = await client.get("/inference/history/by-node", params={"since": 1000.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["since"] == 1000.0
    assert data["nodes"] == 1
    assert data["rows"][0]["node_id"] == "n1"


# ── Sprint 107: GET /peers ?max_latency= filter ───────────────────────────────


async def test_peers_max_latency_filter(client):
    """GET /peers?max_latency=100 returns only peers with avg_latency_ms <= 100."""
    with patch("daemon.api.server.discover_peers", AsyncMock(return_value=[
        {"node_id": "fast", "vram_free_gb": 4.0, "avg_latency_ms": 50.0},
        {"node_id": "medium", "vram_free_gb": 4.0, "avg_latency_ms": 100.0},
        {"node_id": "slow", "vram_free_gb": 4.0, "avg_latency_ms": 200.0},
        {"node_id": "unknown-lat", "vram_free_gb": 4.0},  # no avg_latency_ms — excluded
    ])):
        resp = await client.get("/peers", params={"max_latency": 100})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    ids = {p["node_id"] for p in data["peers"]}
    assert ids == {"fast", "medium"}


# ── Sprint 133: GET /peers ?max_failures= filter ──────────────────────────────


async def test_peers_max_failures_filter(client):
    """GET /peers?max_failures=0 excludes peers with any failures tracked."""
    from daemon.api.server import _state

    with patch("daemon.api.server.discover_peers", AsyncMock(return_value=[
        {"node_id": "clean", "vram_free_gb": 4.0},
        {"node_id": "faulty", "vram_free_gb": 4.0},
    ])):
        mock_disp = MagicMock()
        mock_disp.tracker.dump.return_value = [
            {"node_id": "clean", "failures": 0, "avg_latency_ms": 40.0, "reliability": 1.0, "sample_count": 3},
            {"node_id": "faulty", "failures": 3, "avg_latency_ms": 80.0, "reliability": 0.5, "sample_count": 6},
        ]
        mock_disp.tracker.score.return_value = 0.8
        orig = _state.dispatcher
        _state.dispatcher = mock_disp
        try:
            resp = await client.get("/peers", params={"max_failures": 0})
        finally:
            _state.dispatcher = orig
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["peers"][0]["node_id"] == "clean"


# ── Sprint 147: GET /tracker/scores best_node + worst_node ────────────────────


async def test_tracker_scores_best_worst_node(client):
    """GET /tracker/scores includes best_node and worst_node by reliability."""
    from daemon.api.server import _state

    mock_disp = MagicMock()
    mock_disp.tracker.dump.return_value = [
        {"node_id": "excellent", "reliability": 1.0, "avg_latency_ms": 30.0, "failures": 0, "sample_count": 5},
        {"node_id": "poor", "reliability": 0.25, "avg_latency_ms": 120.0, "failures": 4, "sample_count": 5},
    ]
    orig = _state.dispatcher
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/tracker/scores")
        assert resp.status_code == 200
        data = resp.json()
        assert data["best_node"] == "excellent"
        assert data["worst_node"] == "poor"
        assert data["count"] == 2
    finally:
        _state.dispatcher = orig


async def test_tracker_scores_best_worst_node_no_reliability(client):
    """GET /tracker/scores returns best_node=None when no reliability data."""
    from daemon.api.server import _state

    mock_disp = MagicMock()
    mock_disp.tracker.dump.return_value = [
        {"node_id": "unknown", "avg_latency_ms": 50.0, "failures": 0, "sample_count": 0},
    ]
    orig = _state.dispatcher
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/tracker/scores")
        assert resp.status_code == 200
        data = resp.json()
        assert data["best_node"] is None
        assert data["worst_node"] is None
    finally:
        _state.dispatcher = orig


# ── Sprint 148: GET /inference/history/by-model spot_check_pass_rate ──────────


async def test_inference_history_by_model_spot_check_rate(client):
    """GET /inference/history/by-model includes spot_check_count + spot_check_pass_rate per row."""
    from daemon.api.server import _state

    _state.inference_history.extend([
        {"model_name": "llama", "latency_ms": 100.0, "spot_check_passed": True},
        {"model_name": "llama", "latency_ms": 120.0, "spot_check_passed": False},
        {"model_name": "llama", "latency_ms": 110.0},
        {"model_name": "tiny", "latency_ms": 50.0, "spot_check_passed": True},
    ])
    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    data = resp.json()
    rows = {r["model"]: r for r in data["rows"]}
    assert rows["llama"]["spot_check_count"] == 2
    assert rows["llama"]["spot_check_pass_rate"] == 0.5
    assert rows["tiny"]["spot_check_count"] == 1
    assert rows["tiny"]["spot_check_pass_rate"] == 1.0


async def test_inference_history_by_model_spot_check_none_when_empty(client):
    """spot_check_pass_rate is None when no spot checks exist for that model."""
    from daemon.api.server import _state

    _state.inference_history.extend([
        {"model_name": "unchecked", "latency_ms": 80.0},
    ])
    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = data["rows"][0]
    assert row["spot_check_count"] == 0
    assert row["spot_check_pass_rate"] is None


# ── Sprint 149: GET /shard/history/by-caller p99_latency_ms ──────────────────


async def test_shard_history_by_caller_p99(client):
    """GET /shard/history/by-caller includes p99_latency_ms per row."""
    from daemon.api.server import _state

    for i in range(10):
        _state.shard_history.append({"caller_node_id": "node-a", "latency_ms": float(10 + i * 10)})
    resp = await client.get("/shard/history/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    row = data["rows"][0]
    assert row["caller_node_id"] == "node-a"
    assert row["p99_latency_ms"] is not None
    assert row["p95_latency_ms"] is not None


# ── Sprint 150: GET /network/summary inference_p95_latency_ms ─────────────────


async def test_network_summary_inference_p95(client):
    """GET /network/summary includes inference_p95_latency_ms from ring buffer."""
    from daemon.api.server import _state

    for ms in [50.0, 60.0, 70.0, 80.0, 200.0]:
        _state.inference_history.append({"model_name": "m", "latency_ms": ms})
    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["inference_p95_latency_ms"] is not None
    assert data["inference_p95_latency_ms"] >= 80.0


async def test_network_summary_inference_p95_none_when_empty(client):
    """GET /network/summary returns inference_p95_latency_ms=None when no history."""
    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["inference_p95_latency_ms"] is None


# ── Sprint 160: GET /network/summary shard_p95_latency_ms ────────────────────


async def test_network_summary_shard_p95(client):
    """GET /network/summary includes shard_p95_latency_ms from shard ring buffer."""
    from daemon.api.server import _state

    for ms in [10.0, 20.0, 30.0, 40.0, 500.0]:
        _state.shard_history.append({"caller_node_id": "c", "latency_ms": ms})
    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["shard_p95_latency_ms"] is not None
    assert data["shard_p95_latency_ms"] >= 40.0


async def test_network_summary_shard_p95_none_when_empty(client):
    """GET /network/summary returns shard_p95_latency_ms=None when no shard history."""
    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["shard_p95_latency_ms"] is None


# ── Sprint 161: GET /inference/history/by-node p95/min/max latency ───────────


# ── Sprint 162: GET /rate-limit/status window_seconds on disabled path ────────


# ── Sprint 163: GET /diagnostics shard_p95_latency_ms ────────────────────────


async def test_diagnostics_shard_p95(client):
    """GET /diagnostics includes shard_p95_latency_ms from ring buffer."""
    from daemon.api.server import _state

    for ms in [10.0, 20.0, 30.0, 40.0, 300.0]:
        _state.shard_history.append({"caller_node_id": "c", "latency_ms": ms})
    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert "shard_p95_latency_ms" in data
    assert data["shard_p95_latency_ms"] is not None
    assert data["shard_p95_latency_ms"] >= 40.0


async def test_diagnostics_shard_p95_none_when_empty(client):
    """GET /diagnostics returns shard_p95_latency_ms=None when no shard history."""
    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["shard_p95_latency_ms"] is None


# ── Sprint 164: POST /peers/refresh returns previous_count ───────────────────


# ── Sprint 165: GET /health adds min_peers field ─────────────────────────────


# ── Sprint 166: GET /metrics adds min_peers + inference_timeout_s ─────────────


# ── Sprint 167: GET /tracker/scores swarm_avg_latency_ms + swarm_avg_reliability


# ── Sprint 169: GET /inference/history ?sort= ─────────────────────────────────


async def test_inference_history_sort_latency_asc(client):
    """GET /inference/history?sort=latency_asc returns jobs sorted by latency ascending."""
    from daemon.api.server import _state

    _state.inference_history.extend([
        {"model_name": "m", "latency_ms": 300.0},
        {"model_name": "m", "latency_ms": 50.0},
        {"model_name": "m", "latency_ms": 150.0},
    ])
    resp = await client.get("/inference/history", params={"sort": "latency_asc", "limit": 10})
    assert resp.status_code == 200
    lats = [j["latency_ms"] for j in resp.json()["jobs"]]
    assert lats == sorted(lats)


async def test_inference_history_sort_invalid(client):
    """GET /inference/history?sort=invalid returns 422."""
    resp = await client.get("/inference/history", params={"sort": "bad"})
    assert resp.status_code == 422


# ── Sprint 170: GET /shard/history ?sort= ────────────────────────────────────


async def test_shard_history_sort_latency_desc(client):
    """GET /shard/history?sort=latency_desc returns shards sorted by latency descending."""
    from daemon.api.server import _state

    for ms in [10.0, 50.0, 200.0, 30.0]:
        _state.shard_history.append({"caller_node_id": "c", "latency_ms": ms})
    resp = await client.get("/shard/history", params={"sort": "latency_desc", "limit": 10})
    assert resp.status_code == 200
    lats = [s["latency_ms"] for s in resp.json()["shards"]]
    assert lats == sorted(lats, reverse=True)


async def test_shard_history_sort_invalid(client):
    """GET /shard/history?sort=invalid returns 422."""
    resp = await client.get("/shard/history", params={"sort": "wrong"})
    assert resp.status_code == 422


# ── Sprint 171: GET /network/summary active_tasks field ───────────────────────


async def test_network_summary_active_tasks(client):
    """GET /network/summary includes active_tasks from live _state."""
    from daemon.api.server import _state

    _state.active_tasks = 3
    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert "active_tasks" in data
    assert data["active_tasks"] == 3


# ── Sprint 172: Prometheus dscp_price_per_gpu_second gauge ───────────────────


async def test_prometheus_price_per_gpu_second_gauge(client):
    """GET /metrics/prometheus includes dscp_price_per_gpu_second gauge."""
    from daemon.api.server import _state

    _state.price_per_gpu_second = 0.0025
    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    text = resp.text
    assert "dscp_price_per_gpu_second" in text
    assert "0.0025" in text


async def test_prometheus_inference_timeout_s_gauge(client):
    """GET /metrics/prometheus includes dscp_inference_timeout_s gauge."""
    from daemon.api.server import _state

    _state.inference_timeout_s = 45.0
    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    text = resp.text
    assert "dscp_inference_timeout_s" in text
    assert "45.0" in text


async def test_tracker_scores_swarm_avg_fields(client):
    """GET /tracker/scores includes swarm_avg_latency_ms and swarm_avg_reliability."""
    from daemon.api.server import _state

    mock_disp = MagicMock()
    mock_disp.tracker.dump.return_value = [
        {"node_id": "a", "reliability": 1.0, "avg_latency_ms": 40.0, "failures": 0, "sample_count": 5},
        {"node_id": "b", "reliability": 0.6, "avg_latency_ms": 80.0, "failures": 2, "sample_count": 5},
    ]
    orig = _state.dispatcher
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/tracker/scores")
        assert resp.status_code == 200
        data = resp.json()
        assert data["swarm_avg_latency_ms"] == 60.0
        assert data["swarm_avg_reliability"] == 0.8
    finally:
        _state.dispatcher = orig


async def test_metrics_includes_min_peers_and_timeout(client):
    """GET /metrics includes min_peers and inference_timeout_s from live _state."""
    from daemon.api.server import _state

    _state.min_peers = 2
    _state.inference_timeout_s = 45.0
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["min_peers"] == 2
    assert data["inference_timeout_s"] == 45.0


async def test_health_min_peers_field(client):
    """GET /health includes min_peers from live _state."""
    from daemon.api.server import _state

    _state.min_peers = 3
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "min_peers" in data
    assert data["min_peers"] == 3


async def test_peers_refresh_no_dht_returns_previous_count(client):
    """POST /peers/refresh returns previous_count=0 when no DHT."""
    from daemon.api.server import _state

    orig_dht = _state.dht
    _state.dht = None
    try:
        resp = await client.post("/peers/refresh")
        assert resp.status_code == 200
        data = resp.json()
        assert "previous_count" in data
        assert data["previous_count"] == 0
        assert data["peers_updated"] is False
    finally:
        _state.dht = orig_dht


async def test_peers_refresh_tracks_previous_count(client):
    """POST /peers/refresh returns the count before the refresh as previous_count."""
    from daemon.api.server import _state

    _state.remote_peers = [{"node_id": "old", "api_url": "http://x:8000"}]
    orig_dht = _state.dht
    _state.dht = MagicMock()
    try:
        with patch("daemon.api.server.discover_peers", AsyncMock(return_value=[
            {"node_id": "new1", "api_url": "http://a:8000"},
            {"node_id": "new2", "api_url": "http://b:8000"},
        ])):
            resp = await client.post("/peers/refresh")
    finally:
        _state.dht = orig_dht
    assert resp.status_code == 200
    data = resp.json()
    assert data["previous_count"] == 1
    assert data["count"] == 2


async def test_rate_limit_status_disabled_includes_window(client):
    """GET /rate-limit/status returns window_seconds=60 even when rate limiting disabled."""
    from daemon.api.server import _state

    assert _state.rate_limiter is None
    resp = await client.get("/rate-limit/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["enabled"] is False
    assert "window_seconds" in data
    assert data["window_seconds"] == 60


async def test_inference_history_by_node_latency_fields(client):
    """GET /inference/history/by-node includes p95/min/max latency per node row."""
    from daemon.api.server import _state

    _state.inference_history.extend([
        {"node_path": ["node-x"], "latency_ms": 50.0},
        {"node_path": ["node-x"], "latency_ms": 100.0},
        {"node_path": ["node-x"], "latency_ms": 200.0},
    ])
    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    data = resp.json()
    row = data["rows"][0]
    assert row["node_id"] == "node-x"
    assert row["min_latency_ms"] == 50.0
    assert row["max_latency_ms"] == 200.0
    assert row["p95_latency_ms"] is not None


# ── Sprint 151: GET /peers ?min_reliability= filter ───────────────────────────


async def test_peers_min_reliability_filter(client):
    """GET /peers?min_reliability=0.8 excludes peers below threshold."""
    from daemon.api.server import _state

    with patch("daemon.api.server.discover_peers", AsyncMock(return_value=[
        {"node_id": "good", "vram_free_gb": 4.0},
        {"node_id": "bad", "vram_free_gb": 4.0},
    ])):
        mock_disp = MagicMock()
        mock_disp.tracker.dump.return_value = [
            {"node_id": "good", "failures": 0, "avg_latency_ms": 30.0, "reliability": 0.95, "sample_count": 5},
            {"node_id": "bad", "failures": 3, "avg_latency_ms": 200.0, "reliability": 0.3, "sample_count": 5},
        ]
        mock_disp.tracker.score.return_value = 0.8
        orig = _state.dispatcher
        _state.dispatcher = mock_disp
        try:
            resp = await client.get("/peers", params={"min_reliability": 0.8})
        finally:
            _state.dispatcher = orig
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["peers"][0]["node_id"] == "good"


# ── Sprint 152: by-hour endpoints p99_latency_ms ─────────────────────────────


async def test_inference_history_by_hour_p99(client):
    """GET /inference/history/by-hour includes p99_latency_ms per bucket."""
    from daemon.api.server import _state

    base_ts = 1700000000.0
    for i in range(10):
        _state.inference_history.append({
            "model_name": "m", "latency_ms": float(10 + i * 10), "completed_at": base_ts + i
        })
    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 1
    bucket = data["hours"][0]
    assert bucket["p99_latency_ms"] is not None
    assert bucket["p95_latency_ms"] is not None


async def test_shard_history_by_hour_p99(client):
    """GET /shard/history/by-hour includes p95_latency_ms + p99_latency_ms per bucket."""
    from daemon.api.server import _state

    base_ts = 1700000000.0
    for i in range(5):
        _state.shard_history.append({
            "caller_node_id": "c", "latency_ms": float(20 + i * 5), "completed_at": base_ts + i
        })
    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    bucket = data["hours"][0]
    assert bucket["p95_latency_ms"] is not None
    assert bucket["p99_latency_ms"] is not None


# ── Sprint 153: GET /diagnostics inference_p95_latency_ms ─────────────────────


async def test_diagnostics_inference_p95(client):
    """GET /diagnostics includes inference_p95_latency_ms from ring buffer."""
    from daemon.api.server import _state

    for ms in [10.0, 20.0, 30.0, 40.0, 500.0]:
        _state.inference_history.append({"model_name": "m", "latency_ms": ms})
    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert "inference_p95_latency_ms" in data
    assert data["inference_p95_latency_ms"] is not None
    assert data["inference_p95_latency_ms"] >= 40.0


async def test_diagnostics_inference_p95_none_when_empty(client):
    """GET /diagnostics returns inference_p95_latency_ms=None when no history."""
    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["inference_p95_latency_ms"] is None


# ── Sprint 154: GET /inference/stats min/max latency ─────────────────────────


async def test_inference_stats_min_max_latency(client):
    """GET /inference/stats includes min_latency_ms and max_latency_ms."""
    from daemon.api.server import _state

    for ms in [50.0, 100.0, 200.0]:
        _state.inference_history.append({"model_name": "m", "latency_ms": ms})
    resp = await client.get("/inference/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["min_latency_ms"] == 50.0
    assert data["max_latency_ms"] == 200.0


async def test_inference_stats_min_max_none_when_empty(client):
    """GET /inference/stats returns min/max=None when ring buffer is empty."""
    resp = await client.get("/inference/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["min_latency_ms"] is None
    assert data["max_latency_ms"] is None


# ── Sprint 155: PATCH /config price_per_gpu_second live update ────────────────


async def test_patch_config_price_per_gpu_second(client):
    """PATCH /config with price_per_gpu_second updates _state live."""
    from daemon.api.server import _state

    resp = await client.patch("/config", json={"price_per_gpu_second": 0.005})
    assert resp.status_code == 200
    data = resp.json()
    assert data["price_per_gpu_second"] == 0.005
    assert _state.price_per_gpu_second == 0.005


async def test_patch_config_price_per_gpu_second_zero_rejected(client):
    """PATCH /config with price_per_gpu_second <= 0 returns 422."""
    resp = await client.patch("/config", json={"price_per_gpu_second": 0.0})
    assert resp.status_code == 422


async def test_config_get_shows_live_price(client):
    """GET /config shows live price_per_gpu_second from _state."""
    from daemon.api.server import _state

    _state.price_per_gpu_second = 0.002
    resp = await client.get("/config")
    assert resp.status_code == 200
    assert resp.json()["price_per_gpu_second"] == 0.002


# ── Sprint 157: GET /version platform + arch fields ───────────────────────────


async def test_version_platform_arch(client):
    """GET /version includes platform and arch fields."""
    resp = await client.get("/version")
    assert resp.status_code == 200
    data = resp.json()
    assert "platform" in data
    assert "arch" in data
    assert isinstance(data["platform"], str) and len(data["platform"]) > 0
    assert isinstance(data["arch"], str) and len(data["arch"]) > 0


# ── Sprint 158: GET /health tracker_node_count ────────────────────────────────


async def test_health_tracker_node_count_zero_without_dispatcher(client):
    """GET /health includes tracker_node_count=0 when no dispatcher."""
    from daemon.api.server import _state

    orig = _state.dispatcher
    _state.dispatcher = None
    try:
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "tracker_node_count" in data
        assert data["tracker_node_count"] == 0
    finally:
        _state.dispatcher = orig


# ── Sprint 159: GET /inference/history/by-status avg_latency_ms per bucket ───


async def test_inference_history_by_status_avg_latency(client):
    """GET /inference/history/by-status includes avg_latency_ms per status bucket."""
    from daemon.api.server import _state

    _state.inference_history.extend([
        {"model_name": "m", "latency_ms": 100.0, "spot_check_passed": True},
        {"model_name": "m", "latency_ms": 200.0, "spot_check_passed": True},
        {"model_name": "m", "latency_ms": 50.0, "spot_check_passed": False},
        {"model_name": "m", "latency_ms": 80.0},
    ])
    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["passed"] == 2
    assert data["failed"] == 1
    assert data["unchecked"] == 1
    assert data["avg_latency_ms_passed"] == 150.0
    assert data["avg_latency_ms_failed"] == 50.0
    assert data["avg_latency_ms_unchecked"] == 80.0


async def test_inference_history_by_status_avg_none_when_empty_bucket(client):
    """avg_latency_ms_* is None when that bucket has no jobs."""
    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["avg_latency_ms_passed"] is None
    assert data["avg_latency_ms_failed"] is None
    assert data["avg_latency_ms_unchecked"] is None


async def test_health_tracker_node_count_with_dispatcher(client):
    """GET /health reports tracker_node_count from dispatcher.tracker.dump()."""
    from daemon.api.server import _state

    mock_disp = MagicMock()
    mock_disp.tracker.dump.return_value = [
        {"node_id": "a", "failures": 0, "reliability": 1.0, "avg_latency_ms": 30.0, "sample_count": 3},
        {"node_id": "b", "failures": 1, "reliability": 0.8, "avg_latency_ms": 60.0, "sample_count": 5},
    ]
    orig = _state.dispatcher
    _state.dispatcher = mock_disp
    try:
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["tracker_node_count"] == 2
    finally:
        _state.dispatcher = orig


async def test_inference_stats_by_caller_groups(client):
    """GET /inference/stats/by-caller groups by caller_node_id with count + latency."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "caller_node_id": "nodeA", "latency_ms": 100.0, "timestamp": 1.0})
    _state.inference_history.append({"job_id": "j2", "caller_node_id": "nodeA", "latency_ms": 200.0, "timestamp": 2.0})
    _state.inference_history.append({"job_id": "j3", "caller_node_id": "nodeB", "latency_ms": 50.0, "timestamp": 3.0})
    resp = await client.get("/inference/stats/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 2
    rows = {r["caller_node_id"]: r for r in data["rows"]}
    assert rows["nodeA"]["count"] == 2
    assert rows["nodeA"]["avg_latency_ms"] == 150.0
    assert rows["nodeB"]["count"] == 1
    assert rows["nodeB"]["min_latency_ms"] == 50.0
    assert rows["nodeB"]["max_latency_ms"] == 50.0


async def test_inference_stats_by_caller_min_count_filter(client):
    """?min_count=2 suppresses callers with fewer jobs."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "caller_node_id": "nodeA", "latency_ms": 100.0, "timestamp": 1.0})
    _state.inference_history.append({"job_id": "j2", "caller_node_id": "nodeA", "latency_ms": 120.0, "timestamp": 2.0})
    _state.inference_history.append({"job_id": "j3", "caller_node_id": "nodeB", "latency_ms": 50.0, "timestamp": 3.0})
    resp = await client.get("/inference/stats/by-caller", params={"min_count": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 1
    assert data["rows"][0]["caller_node_id"] == "nodeA"


async def test_inference_stats_by_caller_empty(client):
    """GET /inference/stats/by-caller returns empty rows when ring buffer empty."""
    resp = await client.get("/inference/stats/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 0
    assert data["rows"] == []


async def test_peers_summary_zero_peers(client):
    """GET /peers/summary returns zeros when no peers (Sprint 197 variant)."""
    resp = await client.get("/peers/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["peer_count"] == 0
    assert data["avg_vram_free_gb"] is None
    assert data["best_peer"] is None
    assert data["worst_peer"] is None
    assert data["degraded_count"] == 0


async def test_inference_stats_by_node_groups(client):
    """GET /inference/stats/by-node groups by node_path entries with count + latency."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "node_path": ["nodeA", "nodeB"], "latency_ms": 100.0, "timestamp": 1.0})
    _state.inference_history.append({"job_id": "j2", "node_path": ["nodeA"], "latency_ms": 200.0, "timestamp": 2.0})
    resp = await client.get("/inference/stats/by-node")
    assert resp.status_code == 200
    data = resp.json()
    assert data["nodes"] == 2
    rows = {r["node_id"]: r for r in data["rows"]}
    assert rows["nodeA"]["count"] == 2
    assert rows["nodeA"]["avg_latency_ms"] == 150.0
    assert rows["nodeB"]["count"] == 1
    assert rows["nodeB"]["min_latency_ms"] == 100.0


async def test_inference_stats_by_node_empty(client):
    """GET /inference/stats/by-node returns empty rows when ring buffer has no node_path jobs."""
    resp = await client.get("/inference/stats/by-node")
    assert resp.status_code == 200
    data = resp.json()
    assert data["nodes"] == 0
    assert data["rows"] == []


async def test_shard_stats_by_caller_groups(client):
    """GET /shard/stats/by-caller groups by caller_node_id with count + latency."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "nodeA", "latency_ms": 30.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "s2", "caller_node_id": "nodeA", "latency_ms": 50.0, "completed_at": 2.0})
    _state.shard_history.append({"shard_id": "s3", "caller_node_id": "nodeB", "latency_ms": 80.0, "completed_at": 3.0})
    resp = await client.get("/shard/stats/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 2
    rows = {r["caller_node_id"]: r for r in data["rows"]}
    assert rows["nodeA"]["count"] == 2
    assert rows["nodeA"]["avg_latency_ms"] == 40.0
    assert rows["nodeB"]["min_latency_ms"] == 80.0
    assert rows["nodeB"]["max_latency_ms"] == 80.0


async def test_shard_stats_by_caller_empty(client):
    """GET /shard/stats/by-caller returns empty rows when ring buffer empty."""
    resp = await client.get("/shard/stats/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert data["callers"] == 0
    assert data["rows"] == []


async def test_inference_stats_by_status_groups(client):
    """GET /inference/stats/by-status returns count + latency per spot-check status."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "spot_check_passed": True, "latency_ms": 100.0, "timestamp": 1.0})
    _state.inference_history.append({"job_id": "j2", "spot_check_passed": False, "latency_ms": 200.0, "timestamp": 2.0})
    _state.inference_history.append({"job_id": "j3", "timestamp": 3.0})
    resp = await client.get("/inference/stats/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 3
    rows = {r["status"]: r for r in data["rows"]}
    assert rows["passed"]["count"] == 1
    assert rows["passed"]["avg_latency_ms"] == 100.0
    assert rows["failed"]["count"] == 1
    assert rows["unchecked"]["count"] == 1
    assert rows["unchecked"]["avg_latency_ms"] is None


async def test_inference_stats_by_status_empty(client):
    """GET /inference/stats/by-status returns all zeros when ring buffer empty."""
    resp = await client.get("/inference/stats/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 0
    rows = {r["status"]: r for r in data["rows"]}
    assert rows["passed"]["count"] == 0
    assert rows["failed"]["count"] == 0
    assert rows["unchecked"]["count"] == 0


async def test_shard_stats_by_hour_groups(client):
    """GET /shard/stats/by-hour buckets shards by hour with count + latency."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "latency_ms": 30.0, "completed_at": 7200.0})
    _state.shard_history.append({"shard_id": "s2", "latency_ms": 50.0, "completed_at": 7210.0})
    _state.shard_history.append({"shard_id": "s3", "latency_ms": 80.0, "completed_at": 10800.0})
    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 2
    assert data["hours"][0]["count"] == 2
    assert data["hours"][0]["avg_latency_ms"] == 40.0
    assert data["hours"][1]["count"] == 1


async def test_shard_stats_by_hour_empty(client):
    """GET /shard/stats/by-hour returns 0 buckets when ring buffer empty."""
    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 0
    assert data["hours"] == []


async def test_network_peers_empty(client):
    """GET /network/peers returns count=0 when no remote peers."""
    resp = await client.get("/network/peers")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 0
    assert data["peers"] == []


async def test_network_peers_sort_invalid(client):
    """GET /network/peers ?sort=invalid returns 422."""
    resp = await client.get("/network/peers", params={"sort": "invalid"})
    assert resp.status_code == 422


async def test_network_peers_with_peers_and_limit(client):
    """GET /network/peers ?limit=1 caps results."""
    from daemon.api.server import _state

    _state.remote_peers = [
        {"node_id": "n1", "vram_free_gb": 4.0, "model_loaded": "tinyllama"},
        {"node_id": "n2", "vram_free_gb": 2.0, "model_loaded": None},
    ]
    resp = await client.get("/network/peers", params={"limit": 1})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert len(data["peers"]) == 1


async def test_inference_stats_summary_empty(client):
    """GET /inference/stats/summary returns zeros when ring buffer empty."""
    resp = await client.get("/inference/stats/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 0
    assert data["avg_latency_ms"] is None
    assert data["p99_latency_ms"] is None
    assert data["top_model"] is None
    assert data["active_callers"] == 0


async def test_inference_stats_summary_with_jobs(client):
    """GET /inference/stats/summary aggregates ring buffer correctly."""
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "model": "tinyllama", "latency_ms": 100.0, "spot_check_passed": True, "timestamp": 1.0})
    _state.inference_history.append({"job_id": "j2", "model": "tinyllama", "latency_ms": 200.0, "spot_check_passed": True, "timestamp": 2.0})
    _state.inference_history.append({"job_id": "j3", "model": "llama2", "latency_ms": 300.0, "spot_check_passed": False, "timestamp": 3.0})
    resp = await client.get("/inference/stats/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 3
    assert data["avg_latency_ms"] == 200.0
    assert data["top_model"] == "tinyllama"
    assert data["spot_check_pass_rate"] == pytest.approx(2 / 3, abs=0.01)
    assert data["spot_check_count"] == 3


async def test_shard_stats_summary_empty(client):
    """GET /shard/stats/summary returns zeros when ring buffer empty."""
    resp = await client.get("/shard/stats/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 0
    assert data["avg_latency_ms"] is None
    assert data["p99_latency_ms"] is None
    assert data["top_caller"] is None


async def test_shard_stats_summary_with_shards(client):
    """GET /shard/stats/summary aggregates ring buffer correctly."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "nodeA", "latency_ms": 30.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "s2", "caller_node_id": "nodeA", "latency_ms": 50.0, "completed_at": 2.0})
    _state.shard_history.append({"shard_id": "s3", "caller_node_id": "nodeB", "latency_ms": 80.0, "completed_at": 3.0})
    resp = await client.get("/shard/stats/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 3
    assert data["avg_latency_ms"] == pytest.approx((30 + 50 + 80) / 3, abs=0.5)
    assert data["top_caller"] == "nodeA"
    assert data["min_latency_ms"] == 30.0
    assert data["max_latency_ms"] == 80.0


# ── Sprint 207: GET /inference/stats/by-model ─────────────────────────────────


async def test_inference_stats_by_model_basic(client):
    """GET /inference/stats/by-model groups jobs by model name with latency stats."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "tinyllama", "latency_ms": 100.0, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "tinyllama", "latency_ms": 200.0, "completed_at": 2.0})
    _state.inference_history.append({"model_name": "llama2", "latency_ms": 50.0, "completed_at": 3.0})
    resp = await client.get("/inference/stats/by-model")
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 2
    rows = {r["model"]: r for r in data["rows"]}
    assert rows["tinyllama"]["count"] == 2
    assert rows["tinyllama"]["avg_latency_ms"] == 150.0
    assert rows["tinyllama"]["min_latency_ms"] == 100.0
    assert rows["tinyllama"]["max_latency_ms"] == 200.0
    assert rows["llama2"]["count"] == 1
    # sorted by count desc
    assert data["rows"][0]["model"] == "tinyllama"


async def test_inference_stats_by_model_min_count(client):
    """GET /inference/stats/by-model ?min_count=2 suppresses low-count models."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "tinyllama", "latency_ms": 100.0, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "tinyllama", "latency_ms": 200.0, "completed_at": 2.0})
    _state.inference_history.append({"model_name": "llama2", "latency_ms": 50.0, "completed_at": 3.0})
    resp = await client.get("/inference/stats/by-model", params={"min_count": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 1
    assert data["rows"][0]["model"] == "tinyllama"


# ── Sprint 208: /inference/stats/by-model adds spot_check fields ──────────────


async def test_inference_stats_by_model_spot_check(client):
    """GET /inference/stats/by-model includes spot_check_count + spot_check_pass_rate per row."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "tinyllama", "latency_ms": 100.0, "completed_at": 1.0, "spot_check_passed": True})
    _state.inference_history.append({"model_name": "tinyllama", "latency_ms": 200.0, "completed_at": 2.0, "spot_check_passed": False})
    _state.inference_history.append({"model_name": "tinyllama", "latency_ms": 150.0, "completed_at": 3.0})
    resp = await client.get("/inference/stats/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = data["rows"][0]
    assert row["model"] == "tinyllama"
    assert row["spot_check_count"] == 2
    assert row["spot_check_pass_rate"] == pytest.approx(0.5, abs=0.01)


async def test_inference_stats_by_model_spot_check_none_when_unchecked(client):
    """GET /inference/stats/by-model spot_check_pass_rate is None when no spot checks run."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "llama2", "latency_ms": 80.0, "completed_at": 1.0})
    resp = await client.get("/inference/stats/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = data["rows"][0]
    assert row["spot_check_count"] == 0
    assert row["spot_check_pass_rate"] is None


# ── Sprint 209: /inference/history/by-status adds p95_latency_ms ─────────────


async def test_inference_history_by_status_p95(client):
    """GET /inference/history/by-status includes p95_latency_ms per bucket."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "m", "latency_ms": 100.0, "spot_check_passed": True, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "m", "latency_ms": 200.0, "spot_check_passed": True, "completed_at": 2.0})
    _state.inference_history.append({"model_name": "m", "latency_ms": 50.0, "spot_check_passed": False, "completed_at": 3.0})
    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert "p95_latency_ms_passed" in data
    assert "p95_latency_ms_failed" in data
    assert "p95_latency_ms_unchecked" in data
    assert data["p95_latency_ms_passed"] is not None
    assert data["p95_latency_ms_failed"] == 50.0
    assert data["p95_latency_ms_unchecked"] is None


# ── Sprint 210: /inference/stats/by-hour adds p99_latency_ms ─────────────────


async def test_inference_stats_by_hour_p99(client):
    """GET /inference/stats/by-hour includes p99_latency_ms per bucket."""
    from daemon.api.server import _state

    base = 1_700_000_000
    _state.inference_history.append({"model_name": "m", "latency_ms": 100.0, "completed_at": float(base)})
    _state.inference_history.append({"model_name": "m", "latency_ms": 200.0, "completed_at": float(base + 60)})
    resp = await client.get("/inference/stats/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 1
    bucket = data["hours"][0]
    assert "p99_latency_ms" in bucket
    assert bucket["p99_latency_ms"] is not None


# ── Sprint 211: /shard/stats/by-hour adds min/max_latency_ms ─────────────────


async def test_shard_stats_by_hour_min_max(client):
    """GET /shard/stats/by-hour includes min_latency_ms + max_latency_ms per bucket."""
    from daemon.api.server import _state

    base = 1_700_000_000
    _state.shard_history.append({"shard_id": "s1", "latency_ms": 30.0, "completed_at": float(base)})
    _state.shard_history.append({"shard_id": "s2", "latency_ms": 80.0, "completed_at": float(base + 60)})
    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    assert data["buckets"] == 1
    bucket = data["hours"][0]
    assert bucket["min_latency_ms"] == 30.0
    assert bucket["max_latency_ms"] == 80.0


# ── Sprint 212: /inference/stats/by-hour adds min/max/total_latency_ms ───────


async def test_inference_stats_by_hour_min_max_total(client):
    """GET /inference/stats/by-hour includes min, max, total_latency_ms per bucket."""
    from daemon.api.server import _state

    base = 1_700_000_000
    _state.inference_history.append({"model_name": "m", "latency_ms": 100.0, "completed_at": float(base)})
    _state.inference_history.append({"model_name": "m", "latency_ms": 300.0, "completed_at": float(base + 60)})
    resp = await client.get("/inference/stats/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    bucket = data["hours"][0]
    assert bucket["min_latency_ms"] == 100.0
    assert bucket["max_latency_ms"] == 300.0
    assert bucket["total_latency_ms"] == pytest.approx(400.0, abs=0.5)


# ── Sprint 213: p99_latency_ms on stats/by-caller, stats/by-node, shard/stats/by-caller ─


async def test_inference_stats_by_caller_p99(client):
    """GET /inference/stats/by-caller includes p99_latency_ms per caller."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "cA", "latency_ms": 100.0, "completed_at": 1.0})
    _state.inference_history.append({"caller_node_id": "cA", "latency_ms": 200.0, "completed_at": 2.0})
    resp = await client.get("/inference/stats/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert "p99_latency_ms" in data["rows"][0]
    assert data["rows"][0]["p99_latency_ms"] is not None


async def test_inference_stats_by_node_p99(client):
    """GET /inference/stats/by-node includes p99_latency_ms per node."""
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["n1"], "latency_ms": 50.0, "completed_at": 1.0})
    resp = await client.get("/inference/stats/by-node")
    assert resp.status_code == 200
    data = resp.json()
    assert "p99_latency_ms" in data["rows"][0]


async def test_shard_stats_by_caller_p99(client):
    """GET /shard/stats/by-caller includes p99_latency_ms per caller."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "cX", "latency_ms": 40.0, "completed_at": 1.0})
    resp = await client.get("/shard/stats/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert "p99_latency_ms" in data["rows"][0]
    assert data["rows"][0]["p99_latency_ms"] == 40.0


# ── Sprint 215: /inference/stats/by-model adds p99_latency_ms ────────────────


async def test_inference_stats_by_model_p99(client):
    """GET /inference/stats/by-model includes p99_latency_ms per model row."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "tl", "latency_ms": 100.0, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "tl", "latency_ms": 200.0, "completed_at": 2.0})
    resp = await client.get("/inference/stats/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = data["rows"][0]
    assert "p99_latency_ms" in row
    assert row["p99_latency_ms"] is not None


# ── Sprint 216: /shard/stats/by-hour adds p99_latency_ms ─────────────────────


async def test_shard_stats_by_hour_p99(client):
    """GET /shard/stats/by-hour includes p99_latency_ms per bucket."""
    from daemon.api.server import _state

    base = 1_700_000_000
    _state.shard_history.append({"shard_id": "s1", "latency_ms": 50.0, "completed_at": float(base)})
    _state.shard_history.append({"shard_id": "s2", "latency_ms": 90.0, "completed_at": float(base + 60)})
    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    bucket = data["hours"][0]
    assert "p99_latency_ms" in bucket
    assert bucket["p99_latency_ms"] is not None


# ── Sprint 217: /inference/history/by-node + /by-caller add p99_latency_ms ───


async def test_inference_history_by_node_p99(client):
    """GET /inference/history/by-node includes p99_latency_ms per node row."""
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["n1"], "latency_ms": 60.0, "completed_at": 1.0})
    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    data = resp.json()
    assert "p99_latency_ms" in data["rows"][0]
    assert data["rows"][0]["p99_latency_ms"] == 60.0


async def test_inference_history_by_caller_p99(client):
    """GET /inference/history/by-caller includes p99_latency_ms per caller row."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "cZ", "latency_ms": 120.0, "completed_at": 1.0})
    resp = await client.get("/inference/history/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    assert "p99_latency_ms" in data["rows"][0]
    assert data["rows"][0]["p99_latency_ms"] == 120.0


# ── Sprint 218: /inference/history/by-model adds p99_latency_ms ──────────────


async def test_inference_history_by_model_p99(client):
    """GET /inference/history/by-model includes p99_latency_ms per model row."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "tl", "latency_ms": 80.0, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "tl", "latency_ms": 160.0, "completed_at": 2.0})
    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = data["rows"][0]
    assert "p99_latency_ms" in row
    assert row["p99_latency_ms"] is not None


# ── Sprint 219: /inference/history/by-hour adds min/max_latency_ms ───────────


async def test_inference_history_by_hour_min_max(client):
    """GET /inference/history/by-hour includes min_latency_ms + max_latency_ms per bucket."""
    from daemon.api.server import _state

    base = 1_700_000_000
    _state.inference_history.append({"model_name": "m", "latency_ms": 40.0, "completed_at": float(base)})
    _state.inference_history.append({"model_name": "m", "latency_ms": 120.0, "completed_at": float(base + 60)})
    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    bucket = data["hours"][0]
    assert bucket["min_latency_ms"] == 40.0
    assert bucket["max_latency_ms"] == 120.0


# ── Sprint 220: /shard/history/by-hour adds min/max_latency_ms ───────────────


async def test_shard_history_by_hour_min_max(client):
    """GET /shard/history/by-hour includes min_latency_ms + max_latency_ms per bucket."""
    from daemon.api.server import _state

    base = 1_700_000_000
    _state.shard_history.append({"shard_id": "s1", "latency_ms": 20.0, "completed_at": float(base)})
    _state.shard_history.append({"shard_id": "s2", "latency_ms": 70.0, "completed_at": float(base + 60)})
    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    data = resp.json()
    bucket = data["hours"][0]
    assert bucket["min_latency_ms"] == 20.0
    assert bucket["max_latency_ms"] == 70.0


# ── Sprint 221: /inference/stats/by-model adds ?model= filter ────────────────


async def test_inference_stats_by_model_model_filter(client):
    """GET /inference/stats/by-model ?model=SUBSTR scopes to matching model names."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "tinyllama", "latency_ms": 100.0, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "llama2-7b", "latency_ms": 200.0, "completed_at": 2.0})
    resp = await client.get("/inference/stats/by-model", params={"model": "llama2"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 1
    assert data["rows"][0]["model"] == "llama2-7b"
    assert data["model_filter"] == "llama2"


# ── Sprint 222: /inference/stats/by-caller adds ?sort= ───────────────────────


async def test_inference_stats_by_caller_sort_latency(client):
    """GET /inference/stats/by-caller ?sort=latency orders by avg_latency_ms desc."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "cA", "latency_ms": 10.0, "completed_at": 1.0})
    _state.inference_history.append({"caller_node_id": "cA", "latency_ms": 10.0, "completed_at": 2.0})
    _state.inference_history.append({"caller_node_id": "cB", "latency_ms": 500.0, "completed_at": 3.0})
    resp = await client.get("/inference/stats/by-caller", params={"sort": "latency"})
    assert resp.status_code == 200
    data = resp.json()
    # cA has more jobs (count=2) but lower latency; cB has higher avg latency
    assert data["rows"][0]["caller_node_id"] == "cB"


async def test_inference_stats_by_caller_sort_invalid(client):
    """GET /inference/stats/by-caller ?sort=bad returns 422."""
    resp = await client.get("/inference/stats/by-caller", params={"sort": "bad"})
    assert resp.status_code == 422


# ── Sprint 223: /inference/stats/by-node adds ?sort= ─────────────────────────


async def test_inference_stats_by_node_sort_latency(client):
    """GET /inference/stats/by-node ?sort=latency orders by avg_latency_ms desc."""
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["nA"], "latency_ms": 10.0, "completed_at": 1.0})
    _state.inference_history.append({"node_path": ["nA"], "latency_ms": 10.0, "completed_at": 2.0})
    _state.inference_history.append({"node_path": ["nB"], "latency_ms": 900.0, "completed_at": 3.0})
    resp = await client.get("/inference/stats/by-node", params={"sort": "latency"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["rows"][0]["node_id"] == "nB"


async def test_inference_stats_by_node_sort_invalid(client):
    """GET /inference/stats/by-node ?sort=bad returns 422."""
    resp = await client.get("/inference/stats/by-node", params={"sort": "bad"})
    assert resp.status_code == 422


# ── Sprint 224: /shard/stats/by-caller adds ?sort= ───────────────────────────


async def test_shard_stats_by_caller_sort_latency(client):
    """GET /shard/stats/by-caller ?sort=latency orders by avg_latency_ms desc."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "cA", "latency_ms": 5.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "s2", "caller_node_id": "cA", "latency_ms": 5.0, "completed_at": 2.0})
    _state.shard_history.append({"shard_id": "s3", "caller_node_id": "cB", "latency_ms": 800.0, "completed_at": 3.0})
    resp = await client.get("/shard/stats/by-caller", params={"sort": "latency"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["rows"][0]["caller_node_id"] == "cB"


async def test_shard_stats_by_caller_sort_invalid(client):
    """GET /shard/stats/by-caller ?sort=bad returns 422."""
    resp = await client.get("/shard/stats/by-caller", params={"sort": "bad"})
    assert resp.status_code == 422


# ── Sprint 225: /inference/stats/by-model adds ?sort= ────────────────────────


async def test_inference_stats_by_model_sort_latency(client):
    """GET /inference/stats/by-model ?sort=latency orders by avg_latency_ms desc."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "fast-model", "latency_ms": 10.0, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "fast-model", "latency_ms": 10.0, "completed_at": 2.0})
    _state.inference_history.append({"model_name": "slow-model", "latency_ms": 999.0, "completed_at": 3.0})
    resp = await client.get("/inference/stats/by-model", params={"sort": "latency"})
    assert resp.status_code == 200
    data = resp.json()
    # fast-model has count=2 but slow-model wins on latency sort
    assert data["rows"][0]["model"] == "slow-model"


async def test_inference_stats_by_model_sort_invalid(client):
    """GET /inference/stats/by-model ?sort=bad returns 422."""
    resp = await client.get("/inference/stats/by-model", params={"sort": "bad"})
    assert resp.status_code == 422


# ── Sprint 227: /inference/history/by-node + /by-caller add ?sort= ───────────


async def test_inference_history_by_node_sort_latency(client):
    """GET /inference/history/by-node ?sort=latency orders by avg_latency_ms desc."""
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["nA"], "latency_ms": 5.0, "completed_at": 1.0})
    _state.inference_history.append({"node_path": ["nA"], "latency_ms": 5.0, "completed_at": 2.0})
    _state.inference_history.append({"node_path": ["nB"], "latency_ms": 700.0, "completed_at": 3.0})
    resp = await client.get("/inference/history/by-node", params={"sort": "latency"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["rows"][0]["node_id"] == "nB"


async def test_inference_history_by_caller_sort_latency(client):
    """GET /inference/history/by-caller ?sort=latency orders by avg_latency_ms desc."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "cA", "latency_ms": 5.0, "completed_at": 1.0})
    _state.inference_history.append({"caller_node_id": "cA", "latency_ms": 5.0, "completed_at": 2.0})
    _state.inference_history.append({"caller_node_id": "cB", "latency_ms": 700.0, "completed_at": 3.0})
    resp = await client.get("/inference/history/by-caller", params={"sort": "latency"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["rows"][0]["caller_node_id"] == "cB"


async def test_inference_history_by_caller_sort_invalid(client):
    """GET /inference/history/by-caller ?sort=bad returns 422."""
    resp = await client.get("/inference/history/by-caller", params={"sort": "bad"})
    assert resp.status_code == 422


# ── Sprint 228: /shard/history/by-caller adds ?sort= ─────────────────────────


async def test_shard_history_by_caller_sort_latency(client):
    """GET /shard/history/by-caller ?sort=latency orders by avg_latency_ms desc."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "cA", "latency_ms": 5.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "s2", "caller_node_id": "cA", "latency_ms": 5.0, "completed_at": 2.0})
    _state.shard_history.append({"shard_id": "s3", "caller_node_id": "cB", "latency_ms": 600.0, "completed_at": 3.0})
    resp = await client.get("/shard/history/by-caller", params={"sort": "latency"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["rows"][0]["caller_node_id"] == "cB"


async def test_shard_history_by_caller_sort_invalid(client):
    """GET /shard/history/by-caller ?sort=bad returns 422."""
    resp = await client.get("/shard/history/by-caller", params={"sort": "bad"})
    assert resp.status_code == 422


# ── Sprint 229: /inference/history/by-model adds ?sort= ──────────────────────


async def test_inference_history_by_model_sort_latency(client):
    """GET /inference/history/by-model ?sort=latency orders by avg_latency_ms desc."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "fast", "latency_ms": 5.0, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "fast", "latency_ms": 5.0, "completed_at": 2.0})
    _state.inference_history.append({"model_name": "slow", "latency_ms": 800.0, "completed_at": 3.0})
    resp = await client.get("/inference/history/by-model", params={"sort": "latency"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["rows"][0]["model"] == "slow"


async def test_inference_history_by_model_sort_invalid(client):
    """GET /inference/history/by-model ?sort=bad returns 422."""
    resp = await client.get("/inference/history/by-model", params={"sort": "bad"})
    assert resp.status_code == 422


# ── Sprint 230: GET /diagnostics adds inference_p99 + shard_p99_latency_ms ───


async def test_diagnostics_p99_fields(client):
    """GET /diagnostics includes inference_p99_latency_ms + shard_p99_latency_ms."""
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 100.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "s1", "latency_ms": 50.0, "completed_at": 1.0})
    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert "inference_p99_latency_ms" in data
    assert "shard_p99_latency_ms" in data
    assert data["inference_p99_latency_ms"] == 100.0
    assert data["shard_p99_latency_ms"] == 50.0


# ── Sprint 231: GET /network/summary adds inference_p99 + shard_p99 ──────────


async def test_network_summary_p99_fields(client):
    """GET /network/summary includes inference_p99_latency_ms + shard_p99_latency_ms."""
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 80.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "s1", "latency_ms": 40.0, "completed_at": 1.0})
    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert "inference_p99_latency_ms" in data
    assert "shard_p99_latency_ms" in data
    assert data["inference_p99_latency_ms"] == 80.0
    assert data["shard_p99_latency_ms"] == 40.0


# ── Sprint 232: GET /health adds inference_p99_latency_ms ────────────────────
async def test_health_inference_p99(client):
    """GET /health includes inference_p99_latency_ms (None when empty, value when populated)."""
    from daemon.api.server import _state

    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "inference_p99_latency_ms" in data
    assert data["inference_p99_latency_ms"] is None

    _state.inference_history.append({"latency_ms": 95.0, "completed_at": 1.0})
    resp2 = await client.get("/health")
    assert resp2.json()["inference_p99_latency_ms"] == 95.0


# ── Sprint 233: GET /metrics adds inference_p99_latency_ms ───────────────────
async def test_metrics_inference_p99(client):
    """GET /metrics includes inference_p99_latency_ms (None empty, value populated)."""
    from daemon.api.server import _state

    resp = await client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "inference_p99_latency_ms" in data
    assert data["inference_p99_latency_ms"] is None

    _state.inference_history.append({"latency_ms": 110.0, "completed_at": 1.0})
    resp2 = await client.get("/metrics")
    assert resp2.json()["inference_p99_latency_ms"] == 110.0


# ── Sprint 234: GET /shard/stats adds recent_p50_latency_ms ──────────────────
async def test_shard_stats_p50(client):
    """GET /shard/stats includes recent_p50_latency_ms."""
    from daemon.api.server import _state

    resp = await client.get("/shard/stats")
    assert resp.status_code == 200
    assert resp.json()["recent_p50_latency_ms"] is None

    _state.shard_history.append({"shard_id": "s1", "latency_ms": 60.0, "completed_at": 1.0})
    resp2 = await client.get("/shard/stats")
    assert resp2.json()["recent_p50_latency_ms"] == 60.0


# ── Sprint 235: GET /shard/stats/by-layer adds p99 + min + max ───────────────
async def test_shard_stats_by_layer_p99_min_max(client):
    """GET /shard/stats/by-layer includes p99_latency_ms, min_latency_ms, max_latency_ms per row."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "layer_start": 0, "layer_end": 11, "latency_ms": 50.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "s2", "layer_start": 0, "layer_end": 11, "latency_ms": 80.0, "completed_at": 2.0})
    resp = await client.get("/shard/stats/by-layer")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    row = rows[0]
    assert "p99_latency_ms" in row
    assert "min_latency_ms" in row
    assert "max_latency_ms" in row
    assert row["min_latency_ms"] == 50.0
    assert row["max_latency_ms"] == 80.0


# ── Sprint 236: GET /shard/stats/by-hour adds total_latency_ms ───────────────
async def test_shard_stats_by_hour_total_latency(client):
    """GET /shard/stats/by-hour includes total_latency_ms per bucket."""
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "latency_ms": 40.0, "completed_at": 3600.0})
    _state.shard_history.append({"shard_id": "s2", "latency_ms": 60.0, "completed_at": 3601.0})
    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert hours[0]["total_latency_ms"] == 100.0


# ── Sprint 237: GET /inference/stats/by-caller adds p50_latency_ms ───────────
async def test_inference_stats_by_caller_p50(client):
    """GET /inference/stats/by-caller includes p50_latency_ms per caller row."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "a", "latency_ms": 50.0, "completed_at": 1.0})
    _state.inference_history.append({"caller_node_id": "a", "latency_ms": 70.0, "completed_at": 2.0})
    _state.inference_history.append({"caller_node_id": "a", "latency_ms": 90.0, "completed_at": 3.0})
    resp = await client.get("/inference/stats/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert "p50_latency_ms" in rows[0]
    assert rows[0]["p50_latency_ms"] == 70.0


# ── Sprint 238: GET /inference/stats/by-node adds p50_latency_ms ─────────────
async def test_inference_stats_by_node_p50(client):
    """GET /inference/stats/by-node includes p50_latency_ms per node row."""
    from daemon.api.server import _state

    for lat in [40.0, 60.0, 80.0]:
        _state.inference_history.append({"node_path": ["n1"], "latency_ms": lat, "completed_at": 1.0})
    resp = await client.get("/inference/stats/by-node")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert "p50_latency_ms" in rows[0]
    assert rows[0]["p50_latency_ms"] == 60.0


# ── Sprint 239: GET /shard/stats/by-caller adds p50_latency_ms ───────────────
async def test_shard_stats_by_caller_p50(client):
    """GET /shard/stats/by-caller includes p50_latency_ms per caller row."""
    from daemon.api.server import _state

    for lat in [30.0, 50.0, 70.0]:
        _state.shard_history.append({"caller_node_id": "c1", "latency_ms": lat, "completed_at": 1.0})
    resp = await client.get("/shard/stats/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert "p50_latency_ms" in rows[0]
    assert rows[0]["p50_latency_ms"] == 50.0


# ── Sprint 240: GET /shard/stats/by-hour adds p50_latency_ms ─────────────────
async def test_shard_stats_by_hour_p50(client):
    """GET /shard/stats/by-hour includes p50_latency_ms per bucket."""
    from daemon.api.server import _state

    for lat in [20.0, 50.0, 80.0]:
        _state.shard_history.append({"shard_id": "s1", "latency_ms": lat, "completed_at": 3600.0})
    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert "p50_latency_ms" in hours[0]
    assert hours[0]["p50_latency_ms"] == 50.0


# ── Sprint 241: by-hour endpoints add p50_latency_ms ─────────────────────────
async def test_inference_history_by_hour_p50(client):
    """GET /inference/history/by-hour includes p50_latency_ms per bucket."""
    from daemon.api.server import _state

    for lat in [30.0, 60.0, 90.0]:
        _state.inference_history.append({"latency_ms": lat, "completed_at": 3600.0})
    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert "p50_latency_ms" in hours[0]
    assert hours[0]["p50_latency_ms"] == 60.0


async def test_shard_history_by_hour_p50(client):
    """GET /shard/history/by-hour includes p50_latency_ms per bucket."""
    from daemon.api.server import _state

    for lat in [25.0, 55.0, 85.0]:
        _state.shard_history.append({"shard_id": "s1", "latency_ms": lat, "completed_at": 3600.0})
    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert "p50_latency_ms" in hours[0]
    assert hours[0]["p50_latency_ms"] == 55.0


# ── Sprint 242: GET /inference/stats/by-hour adds p50_latency_ms ─────────────
async def test_inference_stats_by_hour_p50(client):
    """GET /inference/stats/by-hour includes p50_latency_ms per bucket."""
    from daemon.api.server import _state

    for lat in [10.0, 40.0, 70.0]:
        _state.inference_history.append({"latency_ms": lat, "completed_at": 3600.0})
    resp = await client.get("/inference/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert "p50_latency_ms" in hours[0]
    assert hours[0]["p50_latency_ms"] == 40.0


# ── Sprint 244: GET /inference/history/by-caller adds p50_latency_ms ─────────
async def test_inference_history_by_caller_p50(client):
    """GET /inference/history/by-caller includes p50_latency_ms per caller row."""
    from daemon.api.server import _state

    for lat in [20.0, 50.0, 80.0]:
        _state.inference_history.append({"caller_node_id": "caller1", "latency_ms": lat, "completed_at": 1.0})
    resp = await client.get("/inference/history/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert "p50_latency_ms" in rows[0]
    assert rows[0]["p50_latency_ms"] == 50.0


# ── Sprint 245: GET /inference/history/by-node adds p50_latency_ms ───────────
async def test_inference_history_by_node_p50(client):
    """GET /inference/history/by-node includes p50_latency_ms per node row."""
    from daemon.api.server import _state

    for lat in [10.0, 30.0, 50.0]:
        _state.inference_history.append({"node_path": ["node-a"], "latency_ms": lat, "completed_at": 1.0})
    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert "p50_latency_ms" in rows[0]
    assert rows[0]["p50_latency_ms"] == 30.0


# ── Sprint 246: GET /shard/history/by-caller adds p50_latency_ms ─────────────
async def test_shard_history_by_caller_p50(client):
    """GET /shard/history/by-caller includes p50_latency_ms per caller row."""
    from daemon.api.server import _state

    for lat in [15.0, 35.0, 55.0]:
        _state.shard_history.append({"caller_node_id": "c2", "latency_ms": lat, "completed_at": 1.0})
    resp = await client.get("/shard/history/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert "p50_latency_ms" in rows[0]
    assert rows[0]["p50_latency_ms"] == 35.0


# ── Sprint 247: GET /inference/history/by-model adds p50_latency_ms ──────────
async def test_inference_history_by_model_p50(client):
    """GET /inference/history/by-model includes p50_latency_ms per model row."""
    from daemon.api.server import _state

    for lat in [25.0, 45.0, 65.0]:
        _state.inference_history.append({"model_name": "tiny", "latency_ms": lat, "completed_at": 1.0})
    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert "p50_latency_ms" in rows[0]
    assert rows[0]["p50_latency_ms"] == 45.0


# ── Sprint 248: GET /inference/stats/by-model adds p50_latency_ms ────────────
async def test_inference_stats_by_model_p50(client):
    """GET /inference/stats/by-model includes p50_latency_ms per model row."""
    from daemon.api.server import _state

    for lat in [100.0, 200.0, 300.0]:
        _state.inference_history.append({"model_name": "llama", "latency_ms": lat, "completed_at": 1.0})
    resp = await client.get("/inference/stats/by-model")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert "p50_latency_ms" in rows[0]
    assert rows[0]["p50_latency_ms"] == 200.0


# ── Sprint 249: GET /shard/history/by-caller adds total_latency_ms ───────────
async def test_shard_history_by_caller_total_latency(client):
    """GET /shard/history/by-caller includes total_latency_ms per caller row."""
    from daemon.api.server import _state

    _state.shard_history.append({"caller_node_id": "cx", "latency_ms": 30.0, "completed_at": 1.0})
    _state.shard_history.append({"caller_node_id": "cx", "latency_ms": 70.0, "completed_at": 2.0})
    resp = await client.get("/shard/history/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["total_latency_ms"] == 100.0


# ── Sprint 250: by-caller/by-node/by-model history adds total_latency_ms ─────
async def test_inference_history_by_caller_total_latency(client):
    """GET /inference/history/by-caller includes total_latency_ms per caller row."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "q1", "latency_ms": 40.0, "completed_at": 1.0})
    _state.inference_history.append({"caller_node_id": "q1", "latency_ms": 60.0, "completed_at": 2.0})
    resp = await client.get("/inference/history/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert rows[0]["total_latency_ms"] == 100.0


async def test_inference_history_by_node_total_latency(client):
    """GET /inference/history/by-node includes total_latency_ms per node row."""
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["nX"], "latency_ms": 45.0, "completed_at": 1.0})
    _state.inference_history.append({"node_path": ["nX"], "latency_ms": 55.0, "completed_at": 2.0})
    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert rows[0]["total_latency_ms"] == 100.0


async def test_inference_history_by_model_total_latency(client):
    """GET /inference/history/by-model includes total_latency_ms per model row."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "mx", "latency_ms": 35.0, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "mx", "latency_ms": 65.0, "completed_at": 2.0})
    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert rows[0]["total_latency_ms"] == 100.0


# ── Sprint 251: inference/stats/by-caller + by-node add total_latency_ms ─────
async def test_inference_stats_by_caller_total_latency(client):
    """GET /inference/stats/by-caller includes total_latency_ms per caller row."""
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "z1", "latency_ms": 50.0, "completed_at": 1.0})
    _state.inference_history.append({"caller_node_id": "z1", "latency_ms": 50.0, "completed_at": 2.0})
    resp = await client.get("/inference/stats/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert rows[0]["total_latency_ms"] == 100.0


async def test_inference_stats_by_node_total_latency(client):
    """GET /inference/stats/by-node includes total_latency_ms per node row."""
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["nZ"], "latency_ms": 60.0, "completed_at": 1.0})
    _state.inference_history.append({"node_path": ["nZ"], "latency_ms": 40.0, "completed_at": 2.0})
    resp = await client.get("/inference/stats/by-node")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert rows[0]["total_latency_ms"] == 100.0


# ── Sprint 252: GET /inference/stats/by-model adds total_latency_ms ──────────
async def test_inference_stats_by_model_total_latency(client):
    """GET /inference/stats/by-model includes total_latency_ms per model row."""
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "t1", "latency_ms": 70.0, "completed_at": 1.0})
    _state.inference_history.append({"model_name": "t1", "latency_ms": 30.0, "completed_at": 2.0})
    resp = await client.get("/inference/stats/by-model")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert rows[0]["total_latency_ms"] == 100.0


# ── Sprint 253: GET /shard/stats/by-caller adds total_latency_ms ─────────────
async def test_shard_stats_by_caller_total_latency(client):
    """GET /shard/stats/by-caller includes total_latency_ms per caller row."""
    from daemon.api.server import _state

    _state.shard_history.append({"caller_node_id": "w1", "latency_ms": 45.0, "completed_at": 1.0})
    _state.shard_history.append({"caller_node_id": "w1", "latency_ms": 55.0, "completed_at": 2.0})
    resp = await client.get("/shard/stats/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert rows[0]["total_latency_ms"] == 100.0


# ── Sprint 254: GET /shard/stats/by-layer adds total_latency_ms ──────────────
async def test_shard_stats_by_layer_total_latency(client):
    """GET /shard/stats/by-layer includes total_latency_ms per layer range row."""
    from daemon.api.server import _state

    _state.shard_history.append({"layer_start": 0, "layer_end": 5, "latency_ms": 30.0, "completed_at": 1.0})
    _state.shard_history.append({"layer_start": 0, "layer_end": 5, "latency_ms": 70.0, "completed_at": 2.0})
    resp = await client.get("/shard/stats/by-layer")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["total_latency_ms"] == 100.0


# ── Sprint 256: GET /inference/history/by-status adds p99 per status bucket ──
async def test_inference_history_by_status_p99(client):
    """GET /inference/history/by-status includes p99_latency_ms_* per status bucket."""
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 100.0, "completed_at": 1.0})
    _state.inference_history.append({"spot_check_passed": False, "latency_ms": 200.0, "completed_at": 2.0})
    _state.inference_history.append({"latency_ms": 300.0, "completed_at": 3.0})
    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert "p99_latency_ms_passed" in data
    assert "p99_latency_ms_failed" in data
    assert "p99_latency_ms_unchecked" in data
    assert data["p99_latency_ms_passed"] == 100.0
    assert data["p99_latency_ms_failed"] == 200.0
    assert data["p99_latency_ms_unchecked"] == 300.0


# ── Sprint 257: GET /inference/history/by-status adds p50/min/max/total ──────
async def test_inference_history_by_status_full_stats(client):
    """GET /inference/history/by-status includes p50/min/max/total latency per bucket."""
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 50.0, "completed_at": 1.0})
    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 150.0, "completed_at": 2.0})
    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert "p50_latency_ms_passed" in data
    assert "min_latency_ms_passed" in data
    assert "max_latency_ms_passed" in data
    assert "total_latency_ms_passed" in data
    assert data["min_latency_ms_passed"] == 50.0
    assert data["max_latency_ms_passed"] == 150.0
    assert data["total_latency_ms_passed"] == 200.0
    assert data["p50_latency_ms_passed"] is not None
    assert data["p50_latency_ms_failed"] is None
    assert data["total_latency_ms_failed"] is None


# ── Sprint 258: GET /diagnostics adds inference_p50 + shard_p50 ──────────────
async def test_diagnostics_p50_fields(client):
    """GET /diagnostics includes inference_p50_latency_ms + shard_p50_latency_ms."""
    from daemon.api.server import _state

    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert "inference_p50_latency_ms" in data
    assert "shard_p50_latency_ms" in data
    assert data["inference_p50_latency_ms"] is None
    assert data["shard_p50_latency_ms"] is None

    _state.inference_history.append({"latency_ms": 55.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "s1", "latency_ms": 33.0, "completed_at": 1.0})
    resp2 = await client.get("/diagnostics")
    assert resp2.json()["inference_p50_latency_ms"] == 55.0
    assert resp2.json()["shard_p50_latency_ms"] == 33.0


# ── Sprint 259: GET /network/summary adds inference_p50 + shard_p50 ──────────
async def test_network_summary_p50_fields(client):
    """GET /network/summary includes inference_p50_latency_ms + shard_p50_latency_ms."""
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 72.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "sx", "latency_ms": 36.0, "completed_at": 1.0})
    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert "inference_p50_latency_ms" in data
    assert "shard_p50_latency_ms" in data
    assert data["inference_p50_latency_ms"] == 72.0
    assert data["shard_p50_latency_ms"] == 36.0


# ── Sprint 260: GET /health adds inference_p50_latency_ms ────────────────────
async def test_health_inference_p50(client):
    """GET /health includes inference_p50_latency_ms (None empty, value populated)."""
    from daemon.api.server import _state

    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["inference_p50_latency_ms"] is None

    _state.inference_history.append({"latency_ms": 88.0, "completed_at": 1.0})
    resp2 = await client.get("/health")
    assert resp2.json()["inference_p50_latency_ms"] == 88.0


# ── Sprint 261: GET /metrics adds inference_p50_latency_ms ───────────────────
async def test_metrics_inference_p50(client):
    """GET /metrics includes inference_p50_latency_ms (None empty, value populated)."""
    from daemon.api.server import _state

    resp = await client.get("/metrics")
    assert resp.status_code == 200
    assert resp.json()["inference_p50_latency_ms"] is None

    _state.inference_history.append({"latency_ms": 77.0, "completed_at": 1.0})
    resp2 = await client.get("/metrics")
    assert resp2.json()["inference_p50_latency_ms"] == 77.0


async def test_health_shard_p50_p99(client) -> None:
    from daemon.api.server import _state

    resp = await client.get("/health")
    assert resp.json()["shard_p50_latency_ms"] is None
    assert resp.json()["shard_p99_latency_ms"] is None

    for ms in [10.0, 20.0, 30.0, 40.0, 50.0]:
        _state.shard_history.append({"latency_ms": ms, "completed_at": 1.0})
    resp2 = await client.get("/health")
    data = resp2.json()
    assert data["shard_p50_latency_ms"] == 30.0
    assert data["shard_p99_latency_ms"] == 50.0
    assert data["shard_avg_latency_ms"] == 30.0


async def test_metrics_shard_p50_p99(client) -> None:
    from daemon.api.server import _state

    resp = await client.get("/metrics")
    assert resp.json()["shard_p50_latency_ms"] is None
    assert resp.json()["shard_p99_latency_ms"] is None

    for ms in [10.0, 20.0, 30.0, 40.0, 50.0]:
        _state.shard_history.append({"latency_ms": ms, "completed_at": 1.0})
    resp2 = await client.get("/metrics")
    data = resp2.json()
    assert data["shard_p50_latency_ms"] == 30.0
    assert data["shard_p99_latency_ms"] == 50.0


async def test_prometheus_inference_p50_gauge(client) -> None:
    from daemon.api.server import _state

    resp = await client.get("/metrics/prometheus")
    assert "dscp_inference_p50_latency_ms" not in resp.text

    for ms in [10.0, 20.0, 30.0]:
        _state.inference_history.append({"latency_ms": ms, "completed_at": 1.0})
    resp2 = await client.get("/metrics/prometheus")
    assert "dscp_inference_p50_latency_ms 20.0" in resp2.text


async def test_prometheus_shard_p50_gauge(client) -> None:
    from daemon.api.server import _state

    resp = await client.get("/metrics/prometheus")
    assert "dscp_shard_p50_latency_ms" not in resp.text

    for ms in [10.0, 20.0, 30.0]:
        _state.shard_history.append({"latency_ms": ms, "completed_at": 1.0})
    resp2 = await client.get("/metrics/prometheus")
    assert "dscp_shard_p50_latency_ms 20.0" in resp2.text


async def test_inference_stats_by_status_full_latency(client) -> None:
    from daemon.api.server import _state

    for ms, passed in [(10.0, True), (20.0, True), (30.0, True), (50.0, False)]:
        _state.inference_history.append({"latency_ms": ms, "spot_check_passed": passed, "completed_at": 1.0})

    resp = await client.get("/inference/stats/by-status")
    data = resp.json()
    passed_row = next(r for r in data["rows"] if r["status"] == "passed")
    assert passed_row["p50_latency_ms"] == 20.0
    assert passed_row["p99_latency_ms"] == 30.0
    assert passed_row["min_latency_ms"] == 10.0
    assert passed_row["max_latency_ms"] == 30.0
    failed_row = next(r for r in data["rows"] if r["status"] == "failed")
    assert failed_row["avg_latency_ms"] == 50.0
    assert failed_row["p50_latency_ms"] == 50.0


async def test_shard_stats_by_layer_p50(client) -> None:
    from daemon.api.server import _state

    for ms in [10.0, 20.0, 30.0]:
        _state.shard_history.append({"latency_ms": ms, "layer_start": 0, "layer_end": 11, "completed_at": 1.0})

    resp = await client.get("/shard/stats/by-layer")
    row = resp.json()["rows"][0]
    assert row["p50_latency_ms"] == 20.0
    assert row["min_latency_ms"] == 10.0
    assert row["max_latency_ms"] == 30.0


async def test_inference_stats_jobs_by_status(client) -> None:
    from daemon.api.server import _state

    resp = await client.get("/inference/stats")
    assert resp.json()["jobs_by_status"] == {"passed": 0, "failed": 0, "unchecked": 0}

    _state.inference_history.append({"latency_ms": 10.0, "spot_check_passed": True, "completed_at": 1.0})
    _state.inference_history.append({"latency_ms": 20.0, "spot_check_passed": False, "completed_at": 2.0})
    _state.inference_history.append({"latency_ms": 30.0, "completed_at": 3.0})

    resp2 = await client.get("/inference/stats")
    by_status = resp2.json()["jobs_by_status"]
    assert by_status["passed"] == 1
    assert by_status["failed"] == 1
    assert by_status["unchecked"] == 1


async def test_tracker_scores_p50_p99(client) -> None:
    from daemon.api.server import _state
    from daemon.scheduler.dispatcher import Dispatcher
    from daemon.scheduler.peer_tracker import PeerTracker

    tracker = PeerTracker()
    for ms in [10.0, 20.0, 30.0, 40.0, 50.0]:
        tracker.record_success("node-A", ms)
    _state.dispatcher = Dispatcher.__new__(Dispatcher)
    _state.dispatcher.tracker = tracker

    try:
        resp = await client.get("/tracker/scores")
        node = resp.json()["nodes"][0]
        assert node["p50_latency_ms"] == 30.0
        assert node["p99_latency_ms"] == 50.0
        assert node["avg_latency_ms"] == 30.0
    finally:
        _state.dispatcher = None


async def test_tracker_scores_min_max(client) -> None:
    from daemon.api.server import _state
    from daemon.scheduler.dispatcher import Dispatcher
    from daemon.scheduler.peer_tracker import PeerTracker

    tracker = PeerTracker()
    for ms in [10.0, 50.0, 100.0]:
        tracker.record_success("node-B", ms)
    _state.dispatcher = Dispatcher.__new__(Dispatcher)
    _state.dispatcher.tracker = tracker

    try:
        resp = await client.get("/tracker/scores")
        node = resp.json()["nodes"][0]
        assert node["min_latency_ms"] == 10.0
        assert node["max_latency_ms"] == 100.0
    finally:
        _state.dispatcher = None


async def test_shard_stats_summary_p50(client) -> None:
    from daemon.api.server import _state

    for ms in [10.0, 20.0, 30.0]:
        _state.shard_history.append({"latency_ms": ms, "completed_at": 1.0})

    resp = await client.get("/shard/stats/summary")
    data = resp.json()
    assert data["p50_latency_ms"] == 20.0
    assert data["avg_latency_ms"] == 20.0
    assert data["min_latency_ms"] == 10.0


async def test_inference_stats_summary_min_max_total(client) -> None:
    from daemon.api.server import _state

    for ms in [10.0, 20.0, 30.0]:
        _state.inference_history.append({"latency_ms": ms, "completed_at": 1.0})

    resp = await client.get("/inference/stats/summary")
    data = resp.json()
    assert data["min_latency_ms"] == 10.0
    assert data["max_latency_ms"] == 30.0
    assert data["total_latency_ms"] == 60.0


async def test_tracker_scores_total_latency(client) -> None:
    from daemon.api.server import _state
    from daemon.scheduler.dispatcher import Dispatcher
    from daemon.scheduler.peer_tracker import PeerTracker

    tracker = PeerTracker()
    for ms in [10.0, 20.0, 30.0]:
        tracker.record_success("node-C", ms)
    _state.dispatcher = Dispatcher.__new__(Dispatcher)
    _state.dispatcher.tracker = tracker

    try:
        resp = await client.get("/tracker/scores")
        node = resp.json()["nodes"][0]
        assert node["total_latency_ms"] == 60.0
    finally:
        _state.dispatcher = None


async def test_network_summary_inference_min_max(client) -> None:
    from daemon.api.server import _state

    resp = await client.get("/network/summary")
    assert resp.json()["inference_min_latency_ms"] is None
    assert resp.json()["inference_max_latency_ms"] is None

    for ms in [10.0, 50.0, 100.0]:
        _state.inference_history.append({"latency_ms": ms, "completed_at": 1.0})
    resp2 = await client.get("/network/summary")
    data = resp2.json()
    assert data["inference_min_latency_ms"] == 10.0
    assert data["inference_max_latency_ms"] == 100.0


async def test_network_summary_shard_min_max(client) -> None:
    from daemon.api.server import _state

    for ms in [5.0, 25.0, 75.0]:
        _state.shard_history.append({"latency_ms": ms, "completed_at": 1.0})
    resp = await client.get("/network/summary")
    data = resp.json()
    assert data["shard_min_latency_ms"] == 5.0
    assert data["shard_max_latency_ms"] == 75.0


async def test_diagnostics_inference_min_max(client) -> None:
    from daemon.api.server import _state

    resp = await client.get("/diagnostics")
    assert resp.json()["inference_min_latency_ms"] is None
    assert resp.json()["inference_max_latency_ms"] is None

    for ms in [10.0, 50.0, 90.0]:
        _state.inference_history.append({"latency_ms": ms, "completed_at": 1.0})
    resp2 = await client.get("/diagnostics")
    data = resp2.json()
    assert data["inference_min_latency_ms"] == 10.0
    assert data["inference_max_latency_ms"] == 90.0


async def test_diagnostics_shard_min_max(client) -> None:
    from daemon.api.server import _state

    for ms in [5.0, 30.0, 80.0]:
        _state.shard_history.append({"latency_ms": ms, "completed_at": 1.0})
    resp = await client.get("/diagnostics")
    data = resp.json()
    assert data["shard_min_latency_ms"] == 5.0
    assert data["shard_max_latency_ms"] == 80.0


async def test_shard_stats_summary_total_latency(client) -> None:
    from daemon.api.server import _state

    for ms in [10.0, 20.0, 30.0]:
        _state.shard_history.append({"latency_ms": ms, "completed_at": 1.0})
    resp = await client.get("/shard/stats/summary")
    assert resp.json()["total_latency_ms"] == 60.0


async def test_inference_history_by_status_since_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "spot_check_passed": True, "completed_at": 1000.0})
    _state.inference_history.append({"latency_ms": 20.0, "spot_check_passed": True, "completed_at": 2000.0})

    resp = await client.get("/inference/history/by-status", params={"since": 1500.0})
    data = resp.json()
    assert data["passed"] == 1
    assert data["since"] == 1500.0
    assert data["unchecked"] == 0


async def test_inference_stats_by_status_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "spot_check_passed": True, "model_name": "tinyllama", "completed_at": 1.0})
    _state.inference_history.append({"latency_ms": 20.0, "spot_check_passed": False, "model_name": "llama-2", "completed_at": 2.0})

    resp = await client.get("/inference/stats/by-status", params={"model": "tinyllama"})
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    passed_row = next(r for r in data["rows"] if r["status"] == "passed")
    assert passed_row["count"] == 1
    failed_row = next(r for r in data["rows"] if r["status"] == "failed")
    assert failed_row["count"] == 0


async def test_inference_history_by_status_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "spot_check_passed": True, "model_name": "tinyllama", "completed_at": 1.0})
    _state.inference_history.append({"latency_ms": 20.0, "spot_check_passed": False, "model_name": "llama-2", "completed_at": 2.0})

    resp = await client.get("/inference/history/by-status", params={"model": "tinyllama"})
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["passed"] == 1
    assert data["failed"] == 0


async def test_shard_history_by_model_basic(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 20.0, "completed_at": 2.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 50.0, "completed_at": 3.0})

    resp = await client.get("/shard/history/by-model")
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 2
    rows = {r["model"]: r for r in data["rows"]}
    assert rows["tinyllama"]["count"] == 2
    assert rows["tinyllama"]["avg_latency_ms"] == 15.0
    assert rows["llama-2"]["count"] == 1


async def test_shard_history_by_model_min_count(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 20.0, "completed_at": 2.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 50.0, "completed_at": 3.0})

    resp = await client.get("/shard/history/by-model", params={"min_count": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 1
    assert data["rows"][0]["model"] == "tinyllama"


async def test_shard_stats_by_model_basic(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 20.0, "completed_at": 2.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 50.0, "completed_at": 3.0})

    resp = await client.get("/shard/stats/by-model")
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 2
    rows = {r["model"]: r for r in data["rows"]}
    assert rows["tinyllama"]["count"] == 2
    assert rows["tinyllama"]["avg_latency_ms"] == 15.0


async def test_shard_stats_by_model_min_count(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 20.0, "completed_at": 2.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 50.0, "completed_at": 3.0})

    resp = await client.get("/shard/stats/by-model", params={"min_count": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["models"] == 1
    assert data["rows"][0]["model"] == "tinyllama"


async def test_shard_stats_by_model_p50(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 20.0, "completed_at": 2.0})

    resp = await client.get("/shard/stats/by-model")
    data = resp.json()
    assert data["rows"][0]["p50_latency_ms"] is not None


async def test_shard_history_by_model_p50(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 20.0, "completed_at": 2.0})

    resp = await client.get("/shard/history/by-model")
    data = resp.json()
    assert data["rows"][0]["p50_latency_ms"] is not None


async def test_shard_stats_by_model_total_latency(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 20.0, "completed_at": 2.0})

    resp = await client.get("/shard/stats/by-model")
    data = resp.json()
    assert data["rows"][0]["total_latency_ms"] == 30.0


async def test_shard_history_by_model_total_latency(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 20.0, "completed_at": 2.0})

    resp = await client.get("/shard/history/by-model")
    data = resp.json()
    assert data["rows"][0]["total_latency_ms"] == 30.0


async def test_shard_stats_by_model_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 20.0, "completed_at": 2.0})

    resp = await client.get("/shard/stats/by-model?model=tiny")
    data = resp.json()
    assert data["models"] == 1
    assert data["rows"][0]["model"] == "tinyllama"
    assert data["model_filter"] == "tiny"


async def test_shard_history_by_model_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 20.0, "completed_at": 2.0})

    resp = await client.get("/shard/history/by-model?model=llama-2")
    data = resp.json()
    assert data["models"] == 1
    assert data["rows"][0]["model"] == "llama-2"
    assert data["model_filter"] == "llama-2"


async def test_shard_stats_by_hour_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 3600.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 20.0, "completed_at": 3601.0})

    resp = await client.get("/shard/stats/by-hour?model=tiny")
    data = resp.json()
    assert data["model_filter"] == "tiny"
    # only tinyllama shard included, 1 bucket with count 1
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 1


async def test_shard_history_by_hour_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 3600.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 20.0, "completed_at": 3601.0})

    resp = await client.get("/shard/history/by-hour?model=llama-2")
    data = resp.json()
    assert data["model_filter"] == "llama-2"
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 1


async def test_inference_stats_by_hour_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "completed_at": 3600.0, "status": "unchecked",
    })
    _state.inference_history.append({
        "caller_node_id": "caller-b", "model_name": "tinyllama",
        "latency_ms": 20.0, "completed_at": 3601.0, "status": "unchecked",
    })

    resp = await client.get("/inference/stats/by-hour?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 1


async def test_inference_history_by_hour_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "completed_at": 3600.0, "status": "unchecked",
    })
    _state.inference_history.append({
        "caller_node_id": "caller-b", "model_name": "tinyllama",
        "latency_ms": 20.0, "completed_at": 3601.0, "status": "unchecked",
    })

    resp = await client.get("/inference/history/by-hour?caller=caller-b")
    data = resp.json()
    assert data["caller_filter"] == "caller-b"
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 1


async def test_inference_history_by_status_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "completed_at": 1.0, "spot_check_passed": True,
    })
    _state.inference_history.append({
        "caller_node_id": "caller-b", "model_name": "tinyllama",
        "latency_ms": 20.0, "completed_at": 2.0, "spot_check_passed": False,
    })

    resp = await client.get("/inference/history/by-status?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["total"] == 1
    assert data["passed"] == 1
    assert data["failed"] == 0


async def test_inference_stats_by_status_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "completed_at": 1.0, "spot_check_passed": True,
    })
    _state.inference_history.append({
        "caller_node_id": "caller-b", "model_name": "tinyllama",
        "latency_ms": 20.0, "completed_at": 2.0, "spot_check_passed": False,
    })

    resp = await client.get("/inference/stats/by-status?caller=caller-b")
    data = resp.json()
    assert data["caller_filter"] == "caller-b"
    assert data["total"] == 1
    rows = {r["status"]: r for r in data["rows"]}
    assert rows["failed"]["count"] == 1
    assert rows["passed"]["count"] == 0


async def test_inference_stats_by_caller_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.inference_history.append({
        "caller_node_id": "caller-a", "model_name": "llama-2",
        "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/inference/stats/by-caller?model=tinyllama")
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["callers"] == 1
    assert data["rows"][0]["count"] == 1


async def test_inference_stats_by_node_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "caller_node_id": "c1", "model_name": "tinyllama",
        "node_path": ["node-1"], "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.inference_history.append({
        "caller_node_id": "c1", "model_name": "llama-2",
        "node_path": ["node-1"], "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/inference/stats/by-node?model=llama-2")
    data = resp.json()
    assert data["model_filter"] == "llama-2"
    assert data["nodes"] == 1
    assert data["rows"][0]["count"] == 1


async def test_shard_stats_by_caller_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({
        "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.shard_history.append({
        "caller_node_id": "caller-a", "model_name": "llama-2",
        "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/shard/stats/by-caller?model=tinyllama")
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["callers"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_shard_history_by_caller_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({
        "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.shard_history.append({
        "caller_node_id": "caller-a", "model_name": "llama-2",
        "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/shard/history/by-caller?model=tinyllama")
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["callers"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_inference_history_by_caller_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "timestamp": 1.0, "status": "passed",
    })
    _state.inference_history.append({
        "caller_node_id": "caller-a", "model_name": "llama-2",
        "latency_ms": 20.0, "timestamp": 2.0, "status": "passed",
    })

    resp = await client.get("/inference/history/by-caller?model=tinyllama")
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["callers"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_inference_history_by_node_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "node_path": ["node-1"], "model_name": "tinyllama",
        "latency_ms": 10.0, "timestamp": 1.0, "status": "passed",
    })
    _state.inference_history.append({
        "node_path": ["node-1"], "model_name": "llama-2",
        "latency_ms": 20.0, "timestamp": 2.0, "status": "passed",
    })

    resp = await client.get("/inference/history/by-node?model=tinyllama")
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["nodes"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_inference_stats_by_node_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "node_path": ["node-1"], "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "timestamp": 1.0, "status": "passed",
    })
    _state.inference_history.append({
        "node_path": ["node-1"], "caller_node_id": "caller-b", "model_name": "tinyllama",
        "latency_ms": 20.0, "timestamp": 2.0, "status": "passed",
    })

    resp = await client.get("/inference/stats/by-node?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["nodes"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_inference_history_by_node_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "node_path": ["node-1"], "caller_node_id": "caller-a", "model_name": "tinyllama",
        "latency_ms": 10.0, "timestamp": 1.0, "status": "passed",
    })
    _state.inference_history.append({
        "node_path": ["node-1"], "caller_node_id": "caller-b", "model_name": "tinyllama",
        "latency_ms": 20.0, "timestamp": 2.0, "status": "passed",
    })

    resp = await client.get("/inference/history/by-node?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["nodes"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_inference_history_by_model_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-a",
        "latency_ms": 10.0, "timestamp": 1.0, "status": "passed",
    })
    _state.inference_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-b",
        "latency_ms": 20.0, "timestamp": 2.0, "status": "passed",
    })

    resp = await client.get("/inference/history/by-model?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["models"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_inference_stats_by_model_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-a",
        "latency_ms": 10.0, "timestamp": 1.0,
    })
    _state.inference_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-b",
        "latency_ms": 20.0, "timestamp": 2.0,
    })

    resp = await client.get("/inference/stats/by-model?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["models"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_shard_stats_by_model_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-a",
        "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.shard_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-b",
        "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/shard/stats/by-model?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["models"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_shard_history_by_model_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-a",
        "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.shard_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-b",
        "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/shard/history/by-model?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["models"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_shard_stats_by_layer_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({
        "layer_start": 0, "layer_end": 10, "model_name": "tinyllama",
        "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.shard_history.append({
        "layer_start": 0, "layer_end": 10, "model_name": "llama-2",
        "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/shard/stats/by-layer?model=tinyllama")
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["ranges"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_shard_stats_by_layer_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({
        "layer_start": 0, "layer_end": 10, "caller_node_id": "caller-a",
        "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.shard_history.append({
        "layer_start": 0, "layer_end": 10, "caller_node_id": "caller-b",
        "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/shard/stats/by-layer?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["ranges"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_shard_stats_by_layer_since_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({
        "layer_start": 0, "layer_end": 10,
        "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.shard_history.append({
        "layer_start": 0, "layer_end": 10,
        "latency_ms": 20.0, "completed_at": 5.0,
    })

    resp = await client.get("/shard/stats/by-layer?since=3.0")
    data = resp.json()
    assert data["since"] == 3.0
    assert data["ranges"] == 1
    assert data["rows"][0]["count"] == 1


@pytest.mark.asyncio
async def test_inference_stats_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-a",
        "latency_ms": 10.0, "timestamp": 1.0,
    })
    _state.inference_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-b",
        "latency_ms": 20.0, "timestamp": 2.0,
    })

    resp = await client.get("/inference/stats?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["count"] == 1


@pytest.mark.asyncio
async def test_inference_stats_since_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "model_name": "tinyllama", "latency_ms": 10.0, "timestamp": 1.0,
    })
    _state.inference_history.append({
        "model_name": "tinyllama", "latency_ms": 20.0, "timestamp": 5.0,
    })

    resp = await client.get("/inference/stats?since=3.0")
    data = resp.json()
    assert data["since"] == 3.0
    assert data["count"] == 1


@pytest.mark.asyncio
async def test_shard_history_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({
        "model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.shard_history.append({
        "model_name": "llama-2", "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/shard/history?model=tinyllama")
    data = resp.json()
    assert data["count"] == 1
    assert data["shards"][0]["model_name"] == "tinyllama"


@pytest.mark.asyncio
async def test_inference_stats_summary_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-a",
        "latency_ms": 10.0, "timestamp": 1.0,
    })
    _state.inference_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-b",
        "latency_ms": 20.0, "timestamp": 2.0,
    })

    resp = await client.get("/inference/stats/summary?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["count"] == 1


@pytest.mark.asyncio
async def test_shard_stats_summary_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-a",
        "latency_ms": 10.0, "completed_at": 1.0,
    })
    _state.shard_history.append({
        "model_name": "tinyllama", "caller_node_id": "caller-b",
        "latency_ms": 20.0, "completed_at": 2.0,
    })

    resp = await client.get("/shard/stats/summary?caller=caller-a")
    data = resp.json()
    assert data["caller_filter"] == "caller-a"
    assert data["count"] == 1


@pytest.mark.asyncio
async def test_shard_history_export_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 20.0, "completed_at": 2.0})

    resp = await client.get("/shard/history/export?model=tinyllama")
    assert resp.status_code == 200
    lines = [ln for ln in resp.text.strip().splitlines() if ln]
    assert len(lines) == 1
    import json as _json
    assert _json.loads(lines[0])["model_name"] == "tinyllama"


@pytest.mark.asyncio
async def test_inference_history_export_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "caller-a", "latency_ms": 10.0, "timestamp": 1.0})
    _state.inference_history.append({"caller_node_id": "caller-b", "latency_ms": 20.0, "timestamp": 2.0})

    resp = await client.get("/inference/history/export?caller=caller-a")
    assert resp.status_code == 200
    lines = [ln for ln in resp.text.strip().splitlines() if ln]
    assert len(lines) == 1
    import json as _json
    assert _json.loads(lines[0])["caller_node_id"] == "caller-a"


@pytest.mark.asyncio
async def test_shard_history_minimal_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"shard_id": "s1", "caller_node_id": "c-a", "model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"shard_id": "s2", "caller_node_id": "c-b", "model_name": "llama-2", "latency_ms": 20.0, "completed_at": 2.0})

    resp = await client.get("/shard/history/minimal?model=tinyllama")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["count"] == 1
    assert data["shards"][0]["shard_id"] == "s1"


@pytest.mark.asyncio
async def test_inference_history_minimal_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"job_id": "j1", "caller_node_id": "node-x", "model": "tinyllama", "latency_ms": 5.0, "timestamp": 1.0})
    _state.inference_history.append({"job_id": "j2", "caller_node_id": "node-y", "model": "llama-2", "latency_ms": 8.0, "timestamp": 2.0})

    resp = await client.get("/inference/history/minimal?caller=node-x")
    assert resp.status_code == 200
    data = resp.json()
    assert data["caller_filter"] == "node-x"
    assert data["count"] == 1
    assert data["jobs"][0]["job_id"] == "j1"


@pytest.mark.asyncio
async def test_shard_stats_by_hour_since_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"completed_at": 1000.0, "latency_ms": 10.0, "model_name": "tinyllama"})
    _state.shard_history.append({"completed_at": 5000.0, "latency_ms": 20.0, "model_name": "tinyllama"})

    resp = await client.get("/shard/stats/by-hour?since=3000.0")
    assert resp.status_code == 200
    data = resp.json()
    assert data["since"] == 3000.0
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 1


@pytest.mark.asyncio
async def test_inference_history_by_hour_since_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 1000.0, "latency_ms": 5.0})
    _state.inference_history.append({"completed_at": 8000.0, "latency_ms": 8.0})

    resp = await client.get("/inference/history/by-hour?since=5000.0")
    assert resp.status_code == 200
    data = resp.json()
    assert data["since"] == 5000.0
    assert data["buckets"] == 1
    assert data["hours"][0]["count"] == 1


@pytest.mark.asyncio
async def test_shard_stats_by_caller_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"caller_node_id": "node-alpha", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"caller_node_id": "node-beta", "latency_ms": 20.0, "completed_at": 2.0})

    resp = await client.get("/shard/stats/by-caller?caller=alpha")
    assert resp.status_code == 200
    data = resp.json()
    assert data["caller_filter"] == "alpha"
    assert data["callers"] == 1
    assert data["rows"][0]["caller_node_id"] == "node-alpha"


@pytest.mark.asyncio
async def test_inference_history_by_caller_caller_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "peer-x", "latency_ms": 5.0, "timestamp": 1.0})
    _state.inference_history.append({"caller_node_id": "peer-y", "latency_ms": 8.0, "timestamp": 2.0})

    resp = await client.get("/inference/history/by-caller?caller=peer-x")
    assert resp.status_code == 200
    data = resp.json()
    assert data["caller_filter"] == "peer-x"
    assert data["callers"] == 1
    assert data["rows"][0]["caller_node_id"] == "peer-x"


@pytest.mark.asyncio
async def test_inference_history_by_model_model_filter(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "timestamp": 1.0})
    _state.inference_history.append({"model_name": "llama-2-7b", "latency_ms": 20.0, "timestamp": 2.0})

    resp = await client.get("/inference/history/by-model?model=tinyllama")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["models"] == 1
    assert data["rows"][0]["model"] == "tinyllama"


@pytest.mark.asyncio
async def test_shard_stats_model_filter_scopes_recent(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "tinyllama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "llama-2", "latency_ms": 50.0, "completed_at": 2.0})

    resp = await client.get("/shard/stats?model=tinyllama")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_filter"] == "tinyllama"
    assert data["recent_window"] == 1
    assert data["recent_avg_latency_ms"] == 10.0


@pytest.mark.asyncio
async def test_prometheus_shard_avg_latency_gauge(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"latency_ms": 20.0, "completed_at": 1.0})
    _state.shard_history.append({"latency_ms": 40.0, "completed_at": 2.0})

    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    assert "dscp_shard_avg_latency_ms 30.0" in resp.text


@pytest.mark.asyncio
async def test_prometheus_readiness_gauge(client) -> None:
    from daemon.api.server import _state

    _state.readiness = "ready"
    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    assert "dscp_readiness 1" in resp.text

    _state.readiness = "not_ready"
    resp2 = await client.get("/metrics/prometheus")
    assert "dscp_readiness 0" in resp2.text


@pytest.mark.asyncio
async def test_prometheus_active_callers_gauge(client) -> None:
    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    assert "dscp_active_callers" in resp.text


@pytest.mark.asyncio
async def test_prometheus_inference_min_max_latency_gauges(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "status": "ok", "completed_at": 1.0})
    _state.inference_history.append({"latency_ms": 90.0, "model_name": "m", "status": "ok", "completed_at": 2.0})

    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    text = resp.text
    assert "dscp_inference_min_latency_ms 10.0" in text
    assert "dscp_inference_max_latency_ms 90.0" in text


@pytest.mark.asyncio
async def test_prometheus_shard_min_max_latency_gauges(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"latency_ms": 5.0, "completed_at": 1.0})
    _state.shard_history.append({"latency_ms": 55.0, "completed_at": 2.0})

    resp = await client.get("/metrics/prometheus")
    assert resp.status_code == 200
    text = resp.text
    assert "dscp_shard_min_latency_ms 5.0" in text
    assert "dscp_shard_max_latency_ms 55.0" in text


@pytest.mark.asyncio
async def test_diagnostics_spot_check_pass_rate(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "status": "ok", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "m", "status": "ok", "spot_check_passed": False})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "m", "status": "ok", "spot_check_passed": True})

    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["spot_check_pass_rate"] == pytest.approx(0.6667, abs=1e-3)


@pytest.mark.asyncio
async def test_diagnostics_active_tasks_pct(client) -> None:
    from daemon.api.server import _state

    _state.active_tasks = 2
    _state.max_concurrent_tasks = 4

    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["active_tasks_pct"] == 50.0

    _state.max_concurrent_tasks = 0
    resp2 = await client.get("/diagnostics")
    assert resp2.json()["active_tasks_pct"] is None


@pytest.mark.asyncio
async def test_shard_stats_summary_top_model(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"latency_ms": 10.0, "completed_at": 1.0, "model_name": "llama"})
    _state.shard_history.append({"latency_ms": 20.0, "completed_at": 2.0, "model_name": "llama"})
    _state.shard_history.append({"latency_ms": 30.0, "completed_at": 3.0, "model_name": "tinyllama"})

    resp = await client.get("/shard/stats/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_model"] == "llama"


@pytest.mark.asyncio
async def test_health_spot_check_pass_rate(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "status": "ok", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "m", "status": "ok", "spot_check_passed": False})

    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["spot_check_pass_rate"] == pytest.approx(0.5, abs=1e-4)


@pytest.mark.asyncio
async def test_metrics_spot_check_pass_rate(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "status": "ok", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "m", "status": "ok", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "m", "status": "ok", "spot_check_passed": False})

    resp = await client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["spot_check_pass_rate"] == pytest.approx(0.6667, abs=1e-3)


@pytest.mark.asyncio
async def test_network_summary_spot_check_pass_rate(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "status": "ok", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "m", "status": "ok", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "m", "status": "ok"})

    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["spot_check_pass_rate"] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.asyncio
async def test_inference_stats_by_status_count_pct(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "m", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "m", "spot_check_passed": False})
    _state.inference_history.append({"latency_ms": 40.0, "model_name": "m"})

    resp = await client.get("/inference/stats/by-status")
    assert resp.status_code == 200
    data = resp.json()
    rows_by_status = {r["status"]: r for r in data["rows"]}
    assert rows_by_status["passed"]["count_pct"] == pytest.approx(50.0, abs=0.1)
    assert rows_by_status["failed"]["count_pct"] == pytest.approx(25.0, abs=0.1)
    assert rows_by_status["unchecked"]["count_pct"] == pytest.approx(25.0, abs=0.1)


@pytest.mark.asyncio
async def test_inference_history_by_status_count_pct(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "m", "spot_check_passed": True})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "m"})

    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count_pct_passed"] == pytest.approx(66.7, abs=0.1)
    assert data["count_pct_unchecked"] == pytest.approx(33.3, abs=0.1)


@pytest.mark.asyncio
async def test_shard_stats_by_model_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"latency_ms": 10.0, "completed_at": 1.0, "model_name": "llama", "caller_node_id": "a"})
    _state.shard_history.append({"latency_ms": 20.0, "completed_at": 2.0, "model_name": "llama", "caller_node_id": "a"})
    _state.shard_history.append({"latency_ms": 30.0, "completed_at": 3.0, "model_name": "llama", "caller_node_id": "b"})

    resp = await client.get("/shard/stats/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["model"] == "llama")
    assert row["top_caller"] == "a"


@pytest.mark.asyncio
async def test_shard_history_by_model_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"latency_ms": 10.0, "completed_at": 1.0, "model_name": "tinyllama", "caller_node_id": "x"})
    _state.shard_history.append({"latency_ms": 20.0, "completed_at": 2.0, "model_name": "tinyllama", "caller_node_id": "y"})
    _state.shard_history.append({"latency_ms": 30.0, "completed_at": 3.0, "model_name": "tinyllama", "caller_node_id": "y"})

    resp = await client.get("/shard/history/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["model"] == "tinyllama")
    assert row["top_caller"] == "y"


@pytest.mark.asyncio
async def test_inference_history_by_model_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "llama", "caller_node_id": "alice"})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "llama", "caller_node_id": "bob"})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "llama", "caller_node_id": "alice"})

    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["model"] == "llama")
    assert row["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_inference_stats_by_model_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "tiny", "caller_node_id": "x"})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "tiny", "caller_node_id": "x"})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "tiny", "caller_node_id": "y"})

    resp = await client.get("/inference/stats/by-model")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["model"] == "tiny")
    assert row["top_caller"] == "x"


@pytest.mark.asyncio
async def test_inference_history_by_node_top_model(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "llama", "node_path": ["node-a"]})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "llama", "node_path": ["node-a"]})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "tiny", "node_path": ["node-a"]})

    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["node_id"] == "node-a")
    assert row["top_model"] == "llama"


@pytest.mark.asyncio
async def test_inference_stats_by_node_top_model(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "tiny", "node_path": ["node-b"]})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "tiny", "node_path": ["node-b"]})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "llama", "node_path": ["node-b"]})

    resp = await client.get("/inference/stats/by-node")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["node_id"] == "node-b")
    assert row["top_model"] == "tiny"


@pytest.mark.asyncio
async def test_inference_history_by_caller_top_model(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "llama", "caller_node_id": "c1"})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "llama", "caller_node_id": "c1"})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "tiny", "caller_node_id": "c1"})

    resp = await client.get("/inference/history/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["caller_node_id"] == "c1")
    assert row["top_model"] == "llama"


@pytest.mark.asyncio
async def test_inference_stats_by_caller_top_model(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "tiny", "caller_node_id": "c2"})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "tiny", "caller_node_id": "c2"})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "llama", "caller_node_id": "c2"})

    resp = await client.get("/inference/stats/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["caller_node_id"] == "c2")
    assert row["top_model"] == "tiny"


@pytest.mark.asyncio
async def test_shard_stats_by_caller_top_model(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"latency_ms": 10.0, "completed_at": 1.0, "caller_node_id": "d1", "model_name": "llama"})
    _state.shard_history.append({"latency_ms": 20.0, "completed_at": 2.0, "caller_node_id": "d1", "model_name": "llama"})
    _state.shard_history.append({"latency_ms": 30.0, "completed_at": 3.0, "caller_node_id": "d1", "model_name": "tiny"})

    resp = await client.get("/shard/stats/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["caller_node_id"] == "d1")
    assert row["top_model"] == "llama"


@pytest.mark.asyncio
async def test_shard_history_by_caller_top_model(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"latency_ms": 10.0, "completed_at": 1.0, "caller_node_id": "d2", "model_name": "tiny"})
    _state.shard_history.append({"latency_ms": 20.0, "completed_at": 2.0, "caller_node_id": "d2", "model_name": "tiny"})
    _state.shard_history.append({"latency_ms": 30.0, "completed_at": 3.0, "caller_node_id": "d2", "model_name": "llama"})

    resp = await client.get("/shard/history/by-caller")
    assert resp.status_code == 200
    data = resp.json()
    row = next(r for r in data["rows"] if r["caller_node_id"] == "d2")
    assert row["top_model"] == "tiny"


@pytest.mark.asyncio
async def test_inference_stats_summary_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "caller_node_id": "alice"})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "m", "caller_node_id": "alice"})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "m", "caller_node_id": "bob"})

    resp = await client.get("/inference/stats/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_diagnostics_top_model(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "llama", "caller_node_id": "x"})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "llama", "caller_node_id": "x"})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "tiny", "caller_node_id": "x"})

    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_model"] == "llama"


@pytest.mark.asyncio
async def test_network_summary_top_model_and_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "llama", "caller_node_id": "alice"})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "llama", "caller_node_id": "alice"})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "tiny", "caller_node_id": "bob"})

    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_model"] == "llama"
    assert data["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_shard_history_by_hour_count_pct(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 10.0})
    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 20.0})
    _state.shard_history.append({"completed_at": 7200.0, "latency_ms": 30.0})

    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 2
    assert hours[0]["count_pct"] == pytest.approx(66.7, abs=0.1)
    assert hours[1]["count_pct"] == pytest.approx(33.3, abs=0.1)


@pytest.mark.asyncio
async def test_inference_history_by_hour_count_pct(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 3600.0, "latency_ms": 10.0})
    _state.inference_history.append({"completed_at": 3600.0, "latency_ms": 20.0})
    _state.inference_history.append({"completed_at": 7200.0, "latency_ms": 30.0})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 2
    assert hours[0]["count_pct"] == pytest.approx(66.7, abs=0.1)
    assert hours[1]["count_pct"] == pytest.approx(33.3, abs=0.1)


@pytest.mark.asyncio
async def test_inference_stats_by_hour_count_pct(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 3600.0, "latency_ms": 10.0})
    _state.inference_history.append({"completed_at": 7200.0, "latency_ms": 20.0})

    resp = await client.get("/inference/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 2
    assert hours[0]["count_pct"] == pytest.approx(50.0, abs=0.1)
    assert hours[1]["count_pct"] == pytest.approx(50.0, abs=0.1)


@pytest.mark.asyncio
async def test_shard_stats_by_hour_count_pct(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 10.0})
    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 20.0})
    _state.shard_history.append({"completed_at": 7200.0, "latency_ms": 30.0})

    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 2
    assert hours[0]["count_pct"] == pytest.approx(66.7, abs=0.1)
    assert hours[1]["count_pct"] == pytest.approx(33.3, abs=0.1)


@pytest.mark.asyncio
async def test_inference_history_by_model_count_pct(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "llama", "latency_ms": 10.0, "completed_at": 1000.0})
    _state.inference_history.append({"model_name": "llama", "latency_ms": 20.0, "completed_at": 1001.0})
    _state.inference_history.append({"model_name": "tiny", "latency_ms": 30.0, "completed_at": 1002.0})

    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    llama_row = next(r for r in rows if r["model"] == "llama")
    tiny_row = next(r for r in rows if r["model"] == "tiny")
    assert llama_row["count_pct"] == pytest.approx(66.7, abs=0.1)
    assert tiny_row["count_pct"] == pytest.approx(33.3, abs=0.1)


@pytest.mark.asyncio
async def test_shard_stats_by_caller_count_pct(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"caller_node_id": "alice", "latency_ms": 10.0, "completed_at": 1000.0})
    _state.shard_history.append({"caller_node_id": "alice", "latency_ms": 20.0, "completed_at": 1001.0})
    _state.shard_history.append({"caller_node_id": "bob", "latency_ms": 30.0, "completed_at": 1002.0})

    resp = await client.get("/shard/stats/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    alice = next(r for r in rows if r["caller_node_id"] == "alice")
    bob = next(r for r in rows if r["caller_node_id"] == "bob")
    assert alice["count_pct"] == pytest.approx(66.7, abs=0.1)
    assert bob["count_pct"] == pytest.approx(33.3, abs=0.1)


@pytest.mark.asyncio
async def test_shard_stats_by_layer_count_pct(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"layer_start": 0, "layer_end": 10, "latency_ms": 10.0, "completed_at": 1000.0})
    _state.shard_history.append({"layer_start": 0, "layer_end": 10, "latency_ms": 20.0, "completed_at": 1001.0})
    _state.shard_history.append({"layer_start": 11, "layer_end": 21, "latency_ms": 30.0, "completed_at": 1002.0})

    resp = await client.get("/shard/stats/by-layer")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    row0 = next(r for r in rows if r["layer_start"] == 0)
    row1 = next(r for r in rows if r["layer_start"] == 11)
    assert row0["count_pct"] == pytest.approx(66.7, abs=0.1)
    assert row1["count_pct"] == pytest.approx(33.3, abs=0.1)


@pytest.mark.asyncio
async def test_inference_stats_jobs_by_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "caller_node_id": "alice"})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "m", "caller_node_id": "alice"})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "m", "caller_node_id": "bob"})

    resp = await client.get("/inference/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert "jobs_by_caller" in data
    assert data["jobs_by_caller"]["alice"] == 2
    assert data["jobs_by_caller"]["bob"] == 1


@pytest.mark.asyncio
async def test_inference_stats_jobs_by_caller_empty(client) -> None:
    resp = await client.get("/inference/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["jobs_by_caller"] == {}


@pytest.mark.asyncio
async def test_shard_stats_by_hour_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 10.0, "caller_node_id": "alice"})
    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 20.0, "caller_node_id": "alice"})
    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 30.0, "caller_node_id": "bob"})

    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert hours[0]["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_shard_history_by_hour_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 10.0, "caller_node_id": "alice"})
    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 20.0, "caller_node_id": "bob"})
    _state.shard_history.append({"completed_at": 3600.0, "latency_ms": 30.0, "caller_node_id": "bob"})

    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert hours[0]["top_caller"] == "bob"


@pytest.mark.asyncio
async def test_inference_history_by_hour_top_model(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 3600.0, "latency_ms": 10.0, "model_name": "llama"})
    _state.inference_history.append({"completed_at": 3600.0, "latency_ms": 20.0, "model_name": "llama"})
    _state.inference_history.append({"completed_at": 3600.0, "latency_ms": 30.0, "model_name": "tiny"})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert hours[0]["top_model"] == "llama"


@pytest.mark.asyncio
async def test_inference_stats_by_hour_top_model(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 3600.0, "latency_ms": 10.0, "model_name": "llama"})
    _state.inference_history.append({"completed_at": 7200.0, "latency_ms": 20.0, "model_name": "tiny"})
    _state.inference_history.append({"completed_at": 7200.0, "latency_ms": 30.0, "model_name": "tiny"})

    resp = await client.get("/inference/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    hour2 = next(h for h in hours if h["hour_ts"] == 7200)
    assert hour2["top_model"] == "tiny"


@pytest.mark.asyncio
async def test_inference_history_total_in_buffer(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"latency_ms": 10.0, "model_name": "m", "completed_at": 1000.0})
    _state.inference_history.append({"latency_ms": 20.0, "model_name": "m", "completed_at": 1001.0})
    _state.inference_history.append({"latency_ms": 30.0, "model_name": "other", "completed_at": 1002.0})

    resp = await client.get("/inference/history?model=m&limit=1")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["total_in_buffer"] == 3


@pytest.mark.asyncio
async def test_shard_history_total_in_buffer(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"latency_ms": 10.0, "completed_at": 1000.0, "caller_node_id": "x"})
    _state.shard_history.append({"latency_ms": 20.0, "completed_at": 1001.0, "caller_node_id": "x"})
    _state.shard_history.append({"latency_ms": 30.0, "completed_at": 1002.0, "caller_node_id": "y"})

    resp = await client.get("/shard/history?caller=y")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["total_in_buffer"] == 3


@pytest.mark.asyncio
async def test_peers_summary_vram_fields(client) -> None:
    from daemon.api.server import _state

    _state.remote_peers = [
        {"node_id": "p1", "vram_free_gb": 3.0, "vram_total_gb": 6.0},
        {"node_id": "p2", "vram_free_gb": 5.0, "vram_total_gb": 8.0},
    ]

    resp = await client.get("/peers/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_vram_free_gb"] == pytest.approx(8.0, abs=0.01)
    assert data["avg_vram_total_gb"] == pytest.approx(7.0, abs=0.01)


@pytest.mark.asyncio
async def test_network_summary_total_vram_free(client) -> None:
    from daemon.api.server import _state

    _state.remote_peers = [
        {"node_id": "p1", "vram_free_gb": 3.0},
        {"node_id": "p2", "vram_free_gb": 2.5},
    ]

    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_vram_free_gb"] == pytest.approx(5.5, abs=0.01)


@pytest.mark.asyncio
async def test_shard_stats_by_layer_top_caller_top_model(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"layer_start": 0, "layer_end": 10, "latency_ms": 10.0, "completed_at": 1000.0, "caller_node_id": "alice", "model_name": "llama"})
    _state.shard_history.append({"layer_start": 0, "layer_end": 10, "latency_ms": 20.0, "completed_at": 1001.0, "caller_node_id": "alice", "model_name": "tiny"})
    _state.shard_history.append({"layer_start": 0, "layer_end": 10, "latency_ms": 30.0, "completed_at": 1002.0, "caller_node_id": "bob", "model_name": "tiny"})

    resp = await client.get("/shard/stats/by-layer")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    row = rows[0]
    assert row["top_caller"] == "alice"
    assert row["top_model"] == "tiny"


@pytest.mark.asyncio
async def test_inference_history_by_status_top_model(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 10.0, "model_name": "llama"})
    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 20.0, "model_name": "llama"})
    _state.inference_history.append({"spot_check_passed": False, "latency_ms": 30.0, "model_name": "tiny"})

    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_model_passed"] == "llama"
    assert data["top_model_failed"] == "tiny"
    assert data["top_model_unchecked"] is None


@pytest.mark.asyncio
async def test_inference_stats_by_status_top_model(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 10.0, "model_name": "llama"})
    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 20.0, "model_name": "tiny"})
    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 30.0, "model_name": "tiny"})
    _state.inference_history.append({"spot_check_passed": None, "latency_ms": 40.0, "model_name": "llama"})

    resp = await client.get("/inference/stats/by-status")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    passed_row = next(r for r in rows if r["status"] == "passed")
    unchecked_row = next(r for r in rows if r["status"] == "unchecked")
    assert passed_row["top_model"] == "tiny"
    assert unchecked_row["top_model"] == "llama"


@pytest.mark.asyncio
async def test_diagnostics_jobs_by_status(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 10.0})
    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 20.0})
    _state.inference_history.append({"spot_check_passed": False, "latency_ms": 30.0})
    _state.inference_history.append({"latency_ms": 40.0})

    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    jbs = data["jobs_by_status"]
    assert jbs["passed"] == 2
    assert jbs["failed"] == 1
    assert jbs["unchecked"] == 1


@pytest.mark.asyncio
async def test_network_summary_jobs_by_status(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 10.0})
    _state.inference_history.append({"spot_check_passed": False, "latency_ms": 20.0})
    _state.inference_history.append({"latency_ms": 30.0})

    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    jbs = resp.json()["jobs_by_status"]
    assert jbs["passed"] == 1
    assert jbs["failed"] == 1
    assert jbs["unchecked"] == 1


@pytest.mark.asyncio
async def test_inference_stats_summary_jobs_by_status(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 10.0})
    _state.inference_history.append({"spot_check_passed": False, "latency_ms": 20.0})
    _state.inference_history.append({"latency_ms": 30.0})

    resp = await client.get("/inference/stats/summary")
    assert resp.status_code == 200
    jbs = resp.json()["jobs_by_status"]
    assert jbs["passed"] == 1
    assert jbs["failed"] == 1
    assert jbs["unchecked"] == 1


@pytest.mark.asyncio
async def test_diagnostics_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "alice", "latency_ms": 10.0})
    _state.inference_history.append({"caller_node_id": "alice", "latency_ms": 20.0})
    _state.inference_history.append({"caller_node_id": "bob", "latency_ms": 30.0})

    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_shard_stats_top_model_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"caller_node_id": "alice", "model_name": "llama", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"caller_node_id": "alice", "model_name": "tiny", "latency_ms": 20.0, "completed_at": 2.0})
    _state.shard_history.append({"caller_node_id": "bob", "model_name": "llama", "latency_ms": 30.0, "completed_at": 3.0})

    resp = await client.get("/shard/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_caller"] == "alice"
    assert data["top_model"] == "llama"


@pytest.mark.asyncio
async def test_inference_stats_top_model_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "llama", "caller_node_id": "alice", "latency_ms": 10.0})
    _state.inference_history.append({"model_name": "llama", "caller_node_id": "bob", "latency_ms": 20.0})
    _state.inference_history.append({"model_name": "tiny", "caller_node_id": "alice", "latency_ms": 30.0})

    resp = await client.get("/inference/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_model"] == "llama"
    assert data["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_inference_history_top_model_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "llama", "caller_node_id": "alice", "latency_ms": 10.0})
    _state.inference_history.append({"model_name": "llama", "caller_node_id": "bob", "latency_ms": 20.0})
    _state.inference_history.append({"model_name": "tiny", "caller_node_id": "alice", "latency_ms": 30.0})

    resp = await client.get("/inference/history?limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_model"] == "llama"
    assert data["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_shard_history_top_model_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "llama", "caller_node_id": "alice", "latency_ms": 10.0, "completed_at": 1.0})
    _state.shard_history.append({"model_name": "llama", "caller_node_id": "bob", "latency_ms": 20.0, "completed_at": 2.0})
    _state.shard_history.append({"model_name": "tiny", "caller_node_id": "alice", "latency_ms": 30.0, "completed_at": 3.0})

    resp = await client.get("/shard/history")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_model"] == "llama"
    assert data["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_inference_history_by_status_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "caller_node_id": "alice", "latency_ms": 10.0})
    _state.inference_history.append({"spot_check_passed": True, "caller_node_id": "alice", "latency_ms": 20.0})
    _state.inference_history.append({"spot_check_passed": False, "caller_node_id": "bob", "latency_ms": 30.0})

    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_caller_passed"] == "alice"
    assert data["top_caller_failed"] == "bob"
    assert data["top_caller_unchecked"] is None


@pytest.mark.asyncio
async def test_inference_stats_by_status_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "caller_node_id": "alice", "latency_ms": 10.0})
    _state.inference_history.append({"spot_check_passed": True, "caller_node_id": "bob", "latency_ms": 20.0})
    _state.inference_history.append({"spot_check_passed": True, "caller_node_id": "alice", "latency_ms": 30.0})
    _state.inference_history.append({"spot_check_passed": False, "caller_node_id": "carol", "latency_ms": 40.0})

    resp = await client.get("/inference/stats/by-status")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    passed_row = next(r for r in rows if r["status"] == "passed")
    failed_row = next(r for r in rows if r["status"] == "failed")
    unchecked_row = next(r for r in rows if r["status"] == "unchecked")
    assert passed_row["top_caller"] == "alice"
    assert failed_row["top_caller"] == "carol"
    assert unchecked_row["top_caller"] is None


@pytest.mark.asyncio
async def test_inference_history_by_hour_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "llama", "caller_node_id": "alice", "latency_ms": 10.0, "completed_at": 3600.0})
    _state.inference_history.append({"model_name": "tiny", "caller_node_id": "alice", "latency_ms": 20.0, "completed_at": 3700.0})
    _state.inference_history.append({"model_name": "llama", "caller_node_id": "bob", "latency_ms": 30.0, "completed_at": 3800.0})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert hours[0]["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_inference_stats_by_hour_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "llama", "caller_node_id": "alice", "latency_ms": 10.0, "completed_at": 3600.0})
    _state.inference_history.append({"model_name": "tiny", "caller_node_id": "alice", "latency_ms": 20.0, "completed_at": 3700.0})
    _state.inference_history.append({"model_name": "llama", "caller_node_id": "bob", "latency_ms": 30.0, "completed_at": 3800.0})

    resp = await client.get("/inference/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert hours[0]["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_shard_stats_by_hour_top_model(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "llama", "caller_node_id": "alice", "latency_ms": 10.0, "completed_at": 3600.0})
    _state.shard_history.append({"model_name": "llama", "caller_node_id": "bob", "latency_ms": 20.0, "completed_at": 3700.0})
    _state.shard_history.append({"model_name": "tiny", "caller_node_id": "alice", "latency_ms": 30.0, "completed_at": 3800.0})

    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert hours[0]["top_model"] == "llama"


@pytest.mark.asyncio
async def test_shard_history_by_hour_top_model(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "llama", "caller_node_id": "alice", "latency_ms": 10.0, "completed_at": 3600.0})
    _state.shard_history.append({"model_name": "llama", "caller_node_id": "bob", "latency_ms": 20.0, "completed_at": 3700.0})
    _state.shard_history.append({"model_name": "tiny", "caller_node_id": "alice", "latency_ms": 30.0, "completed_at": 3800.0})

    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert hours[0]["top_model"] == "llama"


@pytest.mark.asyncio
async def test_inference_stats_by_node_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["n1"], "caller_node_id": "alice", "model_name": "llama", "latency_ms": 10.0})
    _state.inference_history.append({"node_path": ["n1"], "caller_node_id": "alice", "model_name": "tiny", "latency_ms": 20.0})
    _state.inference_history.append({"node_path": ["n1"], "caller_node_id": "bob", "model_name": "llama", "latency_ms": 30.0})

    resp = await client.get("/inference/stats/by-node")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["top_caller"] == "alice"


@pytest.mark.asyncio
async def test_inference_history_by_node_top_caller(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["n1"], "caller_node_id": "bob", "model_name": "llama", "latency_ms": 10.0})
    _state.inference_history.append({"node_path": ["n1"], "caller_node_id": "bob", "model_name": "tiny", "latency_ms": 20.0})
    _state.inference_history.append({"node_path": ["n1"], "caller_node_id": "alice", "model_name": "llama", "latency_ms": 30.0})

    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["top_caller"] == "bob"


@pytest.mark.asyncio
async def test_inference_stats_by_caller_spot_check(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "alice", "spot_check_passed": True, "latency_ms": 10.0})
    _state.inference_history.append({"caller_node_id": "alice", "spot_check_passed": True, "latency_ms": 20.0})
    _state.inference_history.append({"caller_node_id": "alice", "spot_check_passed": False, "latency_ms": 30.0})

    resp = await client.get("/inference/stats/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["spot_check_count"] == 3
    assert abs(rows[0]["spot_check_pass_rate"] - round(2 / 3, 4)) < 0.001


@pytest.mark.asyncio
async def test_inference_history_by_caller_spot_check(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"caller_node_id": "bob", "spot_check_passed": True, "latency_ms": 10.0})
    _state.inference_history.append({"caller_node_id": "bob", "spot_check_passed": False, "latency_ms": 20.0})
    _state.inference_history.append({"caller_node_id": "bob", "latency_ms": 30.0})

    resp = await client.get("/inference/history/by-caller")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["spot_check_count"] == 2
    assert rows[0]["spot_check_pass_rate"] == 0.5


@pytest.mark.asyncio
async def test_inference_stats_by_node_spot_check(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["n1"], "spot_check_passed": True, "latency_ms": 10.0})
    _state.inference_history.append({"node_path": ["n1"], "spot_check_passed": False, "latency_ms": 20.0})
    _state.inference_history.append({"node_path": ["n1"], "latency_ms": 30.0})

    resp = await client.get("/inference/stats/by-node")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["spot_check_count"] == 2
    assert rows[0]["spot_check_pass_rate"] == 0.5


@pytest.mark.asyncio
async def test_inference_history_by_node_spot_check(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"node_path": ["n2"], "spot_check_passed": True, "latency_ms": 10.0})
    _state.inference_history.append({"node_path": ["n2"], "spot_check_passed": True, "latency_ms": 20.0})
    _state.inference_history.append({"node_path": ["n2"], "latency_ms": 30.0})

    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["spot_check_count"] == 2
    assert rows[0]["spot_check_pass_rate"] == 1.0


@pytest.mark.asyncio
async def test_inference_stats_by_hour_spot_check(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 3600.0, "spot_check_passed": True, "latency_ms": 10.0})
    _state.inference_history.append({"completed_at": 3600.0, "spot_check_passed": False, "latency_ms": 20.0})
    _state.inference_history.append({"completed_at": 3600.0, "latency_ms": 30.0})

    resp = await client.get("/inference/stats/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert hours[0]["spot_check_count"] == 2
    assert hours[0]["spot_check_pass_rate"] == 0.5


@pytest.mark.asyncio
async def test_inference_history_by_hour_spot_check(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 7200.0, "spot_check_passed": True, "latency_ms": 15.0})
    _state.inference_history.append({"completed_at": 7200.0, "latency_ms": 25.0})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert len(hours) == 1
    assert hours[0]["spot_check_count"] == 1
    assert hours[0]["spot_check_pass_rate"] == 1.0


@pytest.mark.asyncio
async def test_by_hour_caller_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 3600.0, "caller_node_id": "a", "latency_ms": 10.0})
    _state.inference_history.append({"completed_at": 3600.0, "caller_node_id": "b", "latency_ms": 20.0})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    hours = resp.json()["hours"]
    assert hours[0]["caller_count"] == 2

    resp2 = await client.get("/inference/stats/by-hour")
    assert resp2.status_code == 200
    assert resp2.json()["hours"][0]["caller_count"] == 2


@pytest.mark.asyncio
async def test_shard_by_hour_caller_count(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"completed_at": 7200.0, "caller_node_id": "x", "latency_ms": 5.0})
    _state.shard_history.append({"completed_at": 7200.0, "caller_node_id": "y", "latency_ms": 8.0})

    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    assert resp.json()["hours"][0]["caller_count"] == 2

    resp2 = await client.get("/shard/stats/by-hour")
    assert resp2.status_code == 200
    assert resp2.json()["hours"][0]["caller_count"] == 2


@pytest.mark.asyncio
async def test_by_hour_model_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 3600.0, "model_name": "m1", "caller_node_id": "a", "latency_ms": 10.0})
    _state.inference_history.append({"completed_at": 3600.0, "model_name": "m2", "caller_node_id": "b", "latency_ms": 20.0})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    assert resp.json()["hours"][0]["model_count"] == 2

    resp2 = await client.get("/inference/stats/by-hour")
    assert resp2.status_code == 200
    assert resp2.json()["hours"][0]["model_count"] == 2


@pytest.mark.asyncio
async def test_shard_by_hour_model_count(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"completed_at": 7200.0, "model_name": "ma", "caller_node_id": "x", "latency_ms": 5.0})
    _state.shard_history.append({"completed_at": 7200.0, "model_name": "mb", "caller_node_id": "y", "latency_ms": 8.0})

    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    assert resp.json()["hours"][0]["model_count"] == 2

    resp2 = await client.get("/shard/stats/by-hour")
    assert resp2.status_code == 200
    assert resp2.json()["hours"][0]["model_count"] == 2


@pytest.mark.asyncio
async def test_inference_stats_by_status_caller_model_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "caller_node_id": "a", "model_name": "m1", "latency_ms": 10.0})
    _state.inference_history.append({"spot_check_passed": True, "caller_node_id": "b", "model_name": "m2", "latency_ms": 20.0})
    _state.inference_history.append({"spot_check_passed": False, "caller_node_id": "a", "model_name": "m1", "latency_ms": 30.0})

    resp = await client.get("/inference/stats/by-status")
    assert resp.status_code == 200
    rows = {r["status"]: r for r in resp.json()["rows"]}
    assert rows["passed"]["caller_count"] == 2
    assert rows["passed"]["model_count"] == 2
    assert rows["failed"]["caller_count"] == 1
    assert rows["failed"]["model_count"] == 1


@pytest.mark.asyncio
async def test_inference_history_by_status_caller_model_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": None, "caller_node_id": "x", "model_name": "mx", "latency_ms": 5.0})
    _state.inference_history.append({"spot_check_passed": None, "caller_node_id": "y", "model_name": "my", "latency_ms": 7.0})

    resp = await client.get("/inference/history/by-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["caller_count_unchecked"] == 2
    assert data["model_count_unchecked"] == 2
    assert data["caller_count_passed"] == 0


@pytest.mark.asyncio
async def test_grouped_endpoints_total_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "m1", "caller_node_id": "c1", "latency_ms": 10.0, "node_path": ["n1"]})
    _state.inference_history.append({"model_name": "m1", "caller_node_id": "c2", "latency_ms": 20.0, "node_path": ["n1"]})
    _state.inference_history.append({"model_name": "m2", "caller_node_id": "c1", "latency_ms": 30.0, "node_path": ["n2"]})
    _state.shard_history.append({"model_name": "s1", "caller_node_id": "c1", "latency_ms": 5.0, "layer_start": 0, "layer_end": 10})
    _state.shard_history.append({"model_name": "s1", "caller_node_id": "c2", "latency_ms": 8.0, "layer_start": 0, "layer_end": 10})

    resp = await client.get("/inference/history/by-model")
    assert resp.status_code == 200
    assert resp.json()["total_count"] == 3

    resp = await client.get("/inference/history/by-node")
    assert resp.status_code == 200
    assert resp.json()["total_count"] == 3

    resp = await client.get("/inference/history/by-caller")
    assert resp.status_code == 200
    assert resp.json()["total_count"] == 3

    resp = await client.get("/shard/stats/by-model")
    assert resp.status_code == 200
    assert resp.json()["total_count"] == 2

    resp = await client.get("/inference/stats/by-model")
    assert resp.status_code == 200
    assert resp.json()["total_count"] == 3


@pytest.mark.asyncio
async def test_by_hour_total_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"completed_at": 1000.0, "latency_ms": 10.0, "model_name": "m1", "caller_node_id": "c1", "spot_check_passed": None})
    _state.inference_history.append({"completed_at": 1001.0, "latency_ms": 20.0, "model_name": "m2", "caller_node_id": "c2", "spot_check_passed": True})

    resp = await client.get("/inference/history/by-hour")
    assert resp.status_code == 200
    assert resp.json()["total_count"] == 2

    resp = await client.get("/inference/stats/by-hour")
    assert resp.status_code == 200
    assert resp.json()["total_count"] == 2


@pytest.mark.asyncio
async def test_shard_by_hour_total_count(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"completed_at": 1000.0, "latency_ms": 5.0, "model_name": "s1", "caller_node_id": "c1"})
    _state.shard_history.append({"completed_at": 1001.0, "latency_ms": 8.0, "model_name": "s1", "caller_node_id": "c2"})

    resp = await client.get("/shard/stats/by-hour")
    assert resp.status_code == 200
    assert resp.json()["total_count"] == 2

    resp = await client.get("/shard/history/by-hour")
    assert resp.status_code == 200
    assert resp.json()["total_count"] == 2


@pytest.mark.asyncio
async def test_inference_stats_by_status_total_latency(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 10.0, "caller_node_id": "c1", "model_name": "m1", "completed_at": 1000.0})
    _state.inference_history.append({"spot_check_passed": True, "latency_ms": 20.0, "caller_node_id": "c2", "model_name": "m1", "completed_at": 1001.0})

    resp = await client.get("/inference/stats/by-status")
    assert resp.status_code == 200
    rows = {r["status"]: r for r in resp.json()["rows"]}
    assert rows["passed"]["total_latency_ms"] == 30.0


@pytest.mark.asyncio
async def test_inference_stats_model_caller_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "m1", "caller_node_id": "c1", "latency_ms": 10.0, "spot_check_passed": None})
    _state.inference_history.append({"model_name": "m2", "caller_node_id": "c1", "latency_ms": 20.0, "spot_check_passed": None})
    _state.inference_history.append({"model_name": "m1", "caller_node_id": "c2", "latency_ms": 30.0, "spot_check_passed": None})

    resp = await client.get("/inference/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_count"] == 2
    assert data["caller_count"] == 2


@pytest.mark.asyncio
async def test_shard_stats_model_count_and_recent_total(client) -> None:
    from daemon.api.server import _state

    _state.shard_history.append({"model_name": "s1", "caller_node_id": "c1", "latency_ms": 5.0, "completed_at": 1000.0})
    _state.shard_history.append({"model_name": "s2", "caller_node_id": "c1", "latency_ms": 10.0, "completed_at": 1001.0})
    _state.shard_count = 2
    _state.shard_total_latency_ms = 15.0

    resp = await client.get("/shard/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_count"] == 2
    assert data["recent_total_latency_ms"] == 15.0


@pytest.mark.asyncio
async def test_summary_endpoints_model_caller_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "m1", "caller_node_id": "c1", "latency_ms": 10.0, "spot_check_passed": None, "completed_at": 1000.0})
    _state.inference_history.append({"model_name": "m2", "caller_node_id": "c2", "latency_ms": 20.0, "spot_check_passed": None, "completed_at": 1001.0})
    _state.shard_history.append({"model_name": "s1", "caller_node_id": "sc1", "latency_ms": 5.0, "completed_at": 1000.0})
    _state.shard_history.append({"model_name": "s2", "caller_node_id": "sc2", "latency_ms": 8.0, "completed_at": 1001.0})

    resp = await client.get("/inference/stats/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_count"] == 2
    assert data["caller_count"] == 2

    resp = await client.get("/shard/stats/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_count"] == 2
    assert data["caller_count"] == 2


@pytest.mark.asyncio
async def test_diagnostics_model_caller_spot_check_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "m1", "caller_node_id": "c1", "latency_ms": 10.0, "spot_check_passed": True})
    _state.inference_history.append({"model_name": "m2", "caller_node_id": "c2", "latency_ms": 20.0, "spot_check_passed": False})

    resp = await client.get("/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_count"] == 2
    assert data["caller_count"] == 2
    assert data["spot_check_count"] == 2


# ── Sprint 428: GET /network/summary model_count + caller_count ──────────────


@pytest.mark.asyncio
async def test_network_summary_model_caller_count(client) -> None:
    from daemon.api.server import _state

    _state.inference_history.append({"model_name": "m1", "caller_node_id": "c1", "latency_ms": 10.0, "spot_check_passed": None})
    _state.inference_history.append({"model_name": "m2", "caller_node_id": "c1", "latency_ms": 20.0, "spot_check_passed": None})
    _state.inference_history.append({"model_name": "m1", "caller_node_id": "c2", "latency_ms": 30.0, "spot_check_passed": None})

    resp = await client.get("/network/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_count"] == 2
    assert data["caller_count"] == 2


# ── Step 5/7/8 regression guards ────────────────────────────────────────────


async def test_inference_records_caller_node_id_end_to_end(client):
    """POST /inference must persist caller_node_id into the ring buffer.

    Regression: the writer omitted caller_node_id entirely, so every
    ?caller= filter and by-caller grouping saw only "anonymous" in production
    while tests passed by injecting synthetic records directly.
    """
    from unittest.mock import AsyncMock, MagicMock

    from daemon.api.server import _state
    from daemon.scheduler.dispatcher import InferenceResult

    mock_result = InferenceResult(
        job_id="e2e-1", text="hi", latency_ms=12.0, node_path=[], output_hash="abc"
    )
    orig = (_state.model, _state.tokenizer, _state.dispatcher)
    _state.model = MagicMock()
    _state.tokenizer = MagicMock()
    mock_disp = MagicMock()
    mock_disp.dispatch = AsyncMock(return_value=mock_result)
    mock_disp.tracker = MagicMock()
    mock_disp.tracker.best_remote = MagicMock(return_value=None)
    _state.dispatcher = mock_disp
    try:
        resp = await client.post(
            "/inference",
            json={"prompt": "Hi", "max_tokens": 5, "caller_node_id": "node-alpha"},
        )
    finally:
        _state.model, _state.tokenizer, _state.dispatcher = orig

    assert resp.status_code == 200
    rec = list(_state.inference_history)[-1]
    assert rec["caller_node_id"] == "node-alpha"

    # and it must be reachable through the caller-scoped analytics
    filtered = await client.get("/inference/history?caller=node-alpha")
    assert filtered.status_code == 200
    assert filtered.json()["count"] == 1

    grouped = await client.get("/inference/history/by-caller")
    rows = grouped.json()["rows"]
    assert any(r["caller_node_id"] == "node-alpha" for r in rows)


async def test_node_stop_rejects_non_loopback():
    """/node/stop must refuse remote callers: it os.kill()s the process."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_dht = MagicMock()
    mock_dht.get_visible_maddrs.return_value = []
    with (
        patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
        patch("daemon.api.server.start_heartbeat"),
    ):
        from daemon.api.server import create_app

        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("10.1.2.3", 5555)),
            base_url="http://test",
        ) as remote:
            with patch("os.kill") as killer:
                resp = await remote.post("/node/stop")
    assert resp.status_code == 403
    killer.assert_not_called()


async def test_node_stop_allows_loopback(client):
    """Loopback callers may still stop the node (ASGITransport defaults to 127.0.0.1)."""
    from unittest.mock import patch

    with patch("os.kill"):
        resp = await client.post("/node/stop")
    assert resp.status_code == 200
    assert resp.json() == {"status": "stopping"}


async def test_node_stop_from_another_machine_needs_the_operator_token():
    """A name in X-DSCP-Node-Id is whatever the caller writes, and node ids are
    public, so it stops nothing (D9); the operator token does, in a pool that
    has one."""
    from daemon.api import auth
    from daemon.config import Settings, get_settings

    restricted = Settings(trusted_peers=["admin-node"])  # type: ignore[arg-type]

    mock_dht = MagicMock()
    mock_dht.get_visible_maddrs.return_value = []
    mock_dht.shutdown = MagicMock()

    auth.configure("enrol-me", "operator-only")
    try:
        with (
            patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
            patch("daemon.api.server.start_heartbeat"),
        ):
            from daemon.api.server import create_app

            app = create_app()
            app.dependency_overrides[get_settings] = lambda: restricted

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("10.1.2.3", 5555)),
                base_url="http://test",
            ) as remote:
                with patch("os.kill"):
                    named = await remote.post("/node/stop", headers={"X-DSCP-Node-Id": "admin-node"})
                    ok = await remote.post(
                        "/node/stop", headers={"authorization": "Bearer operator-only"},
                    )
    finally:
        auth.configure("", "")

    assert named.status_code == 401
    assert ok.status_code == 200


def test_dht_info_exposes_peer_id_and_bootstrap_multiaddr():
    """GET /dht/info gives the /p2p/<PeerID> multiaddr a peer node needs.

    Through the lifespan, which is what sets the advertised URL and its "never
    0.0.0.0" rule: this used to borrow the state another test's lifespan had
    left behind, and failed whenever that test did not run first.
    """
    mock_dht = MagicMock()
    mock_dht.peer_id = "QmTestPeerId"
    mock_dht.get_visible_maddrs.return_value = ["/ip4/10.0.0.2/tcp/31337"]
    mock_dht.shutdown = MagicMock()

    with (
        patch("daemon.api.server.create_dht_node", AsyncMock(return_value=mock_dht)),
        patch("daemon.api.server.start_heartbeat"),
    ):
        from daemon.api.server import create_app

        with TestClient(create_app()) as tc:
            resp = tc.get("/dht/info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["peer_id"] == "QmTestPeerId"
    assert "/p2p/QmTestPeerId" in data["bootstrap_multiaddr"]
    assert data["advertise_url"] and "0.0.0.0" not in data["advertise_url"]
