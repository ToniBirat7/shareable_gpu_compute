"""Unit tests for daemon/cli.py — mock httpx, check stdout/exit."""

from __future__ import annotations

import contextlib
import sys
from io import StringIO
from unittest.mock import MagicMock, patch

import daemon.cli as cli


def _run(*argv: str, capture_stderr: bool = False) -> tuple[str, str]:
    """Run CLI with the given argv, return (stdout, stderr)."""
    stdout = StringIO()
    stderr = StringIO()
    with (
        patch.object(sys, "argv", ["dscp"] + list(argv)),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
        contextlib.suppress(SystemExit),
    ):
        cli.main()
    return stdout.getvalue(), stderr.getvalue()


def _mock_response(data: object, status: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = data
    resp.raise_for_status.return_value = resp
    return resp


# ── status ───────────────────────────────────────────────────────────────────


def test_status_prints_node_info():
    data = {
        "node_id": "abc123",
        "version": "0.1.0",
        "role": "bootstrap",
        "network_id": "dscp-testnet",
        "uptime_seconds": 42.0,
        "model_loaded": True,
        "readiness": "ready",
        "peer_count": 2,
        "active_tasks": 0,
        "hardware": {"gpu_name": "RTX 3060", "vram_free_gb": 5.2},
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("status")

    assert "abc123" in out
    assert "bootstrap" in out
    assert "42.0s" in out
    assert "ready" in out
    assert "RTX 3060" in out


def test_status_exits_on_error():
    with patch("httpx.get", side_effect=httpx_import_error()):
        _, err = _run("status")
    assert "error" in err.lower()


# ── peers ─────────────────────────────────────────────────────────────────────


def test_peers_lists_nodes():
    data = {
        "count": 2,
        "peers": [
            {"node_id": "peer-1", "api_url": "http://peer1:8001", "vram_free_gb": 4.5},
            {"node_id": "peer-2", "multiaddr": "/ip4/1.2.3.4/tcp/31337"},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("peers")

    assert "peer-1" in out
    assert "http://peer1:8001" in out
    assert "4.5 GB" in out
    assert "peer-2" in out


# ── metrics ───────────────────────────────────────────────────────────────────


def test_metrics_shows_gpu_stats():
    data = {
        "gpu_utilization_pct": 72.5,
        "vram_used_gb": 3.1,
        "vram_free_gb": 2.9,
        "active_tasks": 1,
        "total_credits": 0.004200,
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("metrics")

    assert "72.5%" in out
    assert "3.10 GB" in out
    assert "0.004200" in out


# ── infer ────────────────────────────────────────────────────────────────────


def test_wait_ready_succeeds_when_ready():
    def fake_get(url, timeout=None):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"status": "ready"}
        return resp

    with patch("httpx.get", side_effect=fake_get):
        out, _ = _run("wait-ready", "--timeout", "5")

    assert "ready" in out


def test_wait_ready_times_out():
    def fake_get(url, timeout=None):
        resp = MagicMock()
        resp.status_code = 503
        resp.json.return_value = {"status": "loading"}
        return resp

    with patch("httpx.get", side_effect=fake_get):
        _, err = _run("wait-ready", "--timeout", "1", "--interval", "0.1")

    assert "error" in err.lower() or "timed out" in err.lower()


def test_models_lists_entries():
    data = {
        "configured": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "loaded": False,
        "quantization": "4bit",
        "models": [
            {
                "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "min_vram_gb": 1.2,
                "total_layers": 22,
                "loaded": False,
            },
            {
                "name": "meta-llama/Llama-2-7b-hf",
                "min_vram_gb": 4.5,
                "total_layers": 32,
                "loaded": False,
            },
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("models")

    assert "TinyLlama" in out
    assert "Llama-2-7b" in out
    assert "4bit" in out


def test_infer_prints_text():
    data = {
        "text": "Hello! How can I help?",
        "latency_ms": 123.4,
        "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    }
    with patch("httpx.post", return_value=_mock_response(data)):
        out, err = _run("infer", "Hi there")

    assert "Hello! How can I help?" in out
    assert "123 ms" in err


def test_infer_stream_prints_tokens():
    events = [
        'data: {"token": "Hello", "done": false}\n',
        'data: {"token": " world", "done": false}\n',
        'data: {"token": "", "done": true, "latency_ms": 55.0}\n',
    ]

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = mock_resp
    mock_resp.iter_lines.return_value = iter([line.rstrip("\n") for line in events])
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_resp)
    mock_ctx.__exit__ = MagicMock(return_value=False)

    with patch("httpx.stream", return_value=mock_ctx):
        out, err = _run("infer", "--stream", "Hello")

    assert "Hello" in out
    assert " world" in out
    assert "55 ms" in err


# ── credits ──────────────────────────────────────────────────────────────────


def test_credits_shows_totals():
    data = {
        "node_id": "node-abc",
        "total_credits": 0.012300,
        "price_per_gpu_second": 0.001,
        "by_caller": [
            {"caller_node_id": "peer-xyz", "total_credits": 0.012300},
        ],
        "statement": [
            {
                "task_id": "aabbccdd-1234",
                "task_type": "inference",
                "gpu_seconds": 12.3,
                "credits_earned": 0.0123,
            },
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("credits")

    assert "node-abc" in out
    assert "0.012300" in out
    assert "peer-xyz" in out
    assert "inference" in out


def test_config_prints_settings():
    data = {
        "node_id": "node-xyz",
        "network_id": "dscp-testnet",
        "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "quantization": "4bit",
        "max_requests_per_minute": 60,
        "max_concurrent_tasks": 4,
        "trusted_peers_count": 0,
        "bootstrap_peers_count": 1,
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("config")

    assert "node-xyz" in out
    assert "dscp-testnet" in out
    assert "TinyLlama" in out
    assert "4bit" in out


def test_version_flag():
    out, _ = _run("--version")
    assert "dscp" in out
    assert "0.1.0" in out


def test_node_stop_prints_status():
    with patch("httpx.post", return_value=_mock_response({"status": "stopping"})):
        out, _ = _run("node-stop")
    assert "stopping" in out


def test_credits_empty_ledger():
    data = {
        "node_id": "node-empty",
        "total_credits": 0.0,
        "price_per_gpu_second": 0.001,
        "by_caller": [],
        "statement": [],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("credits")

    assert "node-empty" in out
    assert "0.000000" in out


# ── Sprint 32: dscp peer + dscp config-set ───────────────────────────────────


def test_peer_prints_peer_info():
    data = {"node_id": "peer-xyz", "vram_free_gb": 4.0, "api_url": "http://peer:8001", "routing_score": 0.85}
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("peer", "peer-xyz")
    assert "peer-xyz" in out
    assert "0.85" in out


def test_peer_exits_on_404():
    import httpx as _httpx

    err_resp = MagicMock()
    err_resp.status_code = 404
    exc = _httpx.HTTPStatusError("not found", request=MagicMock(), response=err_resp)
    with patch("httpx.get", side_effect=exc):
        _, err = _run("peer", "no-such-node", capture_stderr=True)
    assert "not found" in err or "error" in err


def test_config_set_updates_and_prints():
    patch_resp = {"max_requests_per_minute": 200, "max_concurrent_tasks": 8, "log_level": "INFO"}
    with patch("httpx.patch", return_value=_mock_response(patch_resp)):
        out, _ = _run("config-set", "max_requests_per_minute=200", "max_concurrent_tasks=8")
    assert "200" in out
    assert "8" in out


def test_rate_limit_prints_callers():
    data = {
        "enabled": True,
        "limit": 60,
        "window_seconds": 60.0,
        "callers": [{"caller": "peer-abc", "used": 3, "remaining": 57}],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("rate-limit")
    assert "peer-abc" in out
    assert "used=3" in out


def test_rate_limit_single_caller():
    data = {
        "enabled": True,
        "caller": "peer-abc",
        "limit": 60,
        "used": 5,
        "remaining": 55,
        "window_seconds": 60.0,
        "unlimited": False,
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("rate-limit", "--caller", "peer-abc")
    assert "peer-abc" in out
    assert "55" in out


def test_history_by_job_id():
    job = {
        "job_id": "abc-1234",
        "model_name": "TinyLlama",
        "latency_ms": 100.0,
        "node_path": ["local"],
    }
    with patch("httpx.get", return_value=_mock_response(job)):
        out, _ = _run("history", "--job-id", "abc-1234")
    assert "abc-1234" in out


def test_history_prints_jobs():
    data = {
        "count": 1,
        "jobs": [
            {
                "job_id": "abc12345",
                "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "latency_ms": 350.0,
                "node_path": ["local"],
                "spot_check_passed": True,
            }
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("history")
    assert "abc123" in out
    assert "350" in out
    assert "local" in out


def test_tracker_prints_node_history():
    data = {
        "count": 1,
        "nodes": [
            {
                "node_id": "peer-abc",
                "failures": 2,
                "avg_latency_ms": 120.5,
                "p50_latency_ms": 110.0,
                "p99_latency_ms": 130.0,
                "min_latency_ms": 90.0,
                "max_latency_ms": 140.0,
                "sample_count": 5,
                "reliability": 0.25,
            }
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("tracker")
    assert "peer-abc" in out
    assert "fail=2" in out
    assert "avg=120.5" in out
    assert "p50=110.0" in out
    assert "p99=130.0" in out


def test_tracker_max_latency_flag_passed():
    node = {"node_id": "n1", "failures": 0, "avg_latency_ms": 50.0, "p50_latency_ms": None,
            "p99_latency_ms": None, "min_latency_ms": None, "max_latency_ms": None, "sample_count": 1, "reliability": 1.0}
    data = {"count": 1, "nodes": [node]}
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("tracker", "--max-latency", "100")
    assert "n1" in out


def test_tracker_max_failures_flag_passed():
    node2 = {"node_id": "n2", "failures": 0, "avg_latency_ms": 30.0, "p50_latency_ms": None,
             "p99_latency_ms": None, "min_latency_ms": None, "max_latency_ms": None, "sample_count": 2, "reliability": 1.0}
    data = {"count": 1, "nodes": [node2]}
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("tracker", "--max-failures", "2")
    assert "n2" in out


def test_peers_refresh_prints_count():
    data = {"count": 3, "peers_updated": True}
    with patch("httpx.post", return_value=_mock_response(data)):
        out, _ = _run("peers-refresh")
    assert "3" in out
    assert "refresh" in out


def test_peer_evict_prints_result():
    data = {"node_id": "peer-abc", "evicted": True}
    with patch("httpx.delete", return_value=_mock_response(data)):
        out, _ = _run("peer-evict", "peer-abc")
    assert "evicted" in out
    assert "peer-abc" in out


def test_config_set_invalid_assignment_exits():
    _, err = _run("config-set", "badvalue", capture_stderr=True)
    assert "error" in err or "invalid" in err


def test_config_set_float_coercion():
    """dscp config-set inference_timeout_s=60.5 sends a float, not a string."""
    captured: list[dict] = []

    def _fake_patch(url, json=None, headers=None, timeout=None):
        captured.append(json or {})
        return _mock_response({"inference_timeout_s": 60.5})

    with patch("httpx.patch", side_effect=_fake_patch):
        out, _ = _run("config-set", "inference_timeout_s=60.5")
    assert captured[0]["inference_timeout_s"] == 60.5
    assert "60.5" in out


def test_config_set_bool_coercion():
    """dscp config-set rate_limit_enabled=true sends a bool."""
    captured: list[dict] = []

    def _fake_patch(url, json=None, headers=None, timeout=None):
        captured.append(json or {})
        return _mock_response({"rate_limit_enabled": True})

    with patch("httpx.patch", side_effect=_fake_patch):
        _run("config-set", "rate_limit_enabled=true")
    assert captured[0]["rate_limit_enabled"] is True


def test_shard_stats_prints_result():
    data = {"total_shards_served": 5, "avg_latency_ms": 120.5, "total_latency_ms": 602.5}
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("shard-stats")
    assert "5" in out
    assert "120.5" in out


def test_network_health_prints_status():
    data = {"status": "ok", "readiness": "ready", "peer_count": 2, "min_peers": 1, "peers_met": True}
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("network-health")
    assert "ok" in out
    assert "ready" in out
    url = mock_get.call_args[0][0]
    assert "/network/health" in url


def test_shard_stats_by_layer_flag():
    data = {
        "ranges": 1,
        "rows": [{"layer_start": 0, "layer_end": 11, "count": 3, "avg_latency_ms": 50.0, "p95_latency_ms": 70.0}],
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("shard-stats", "--by-layer")
    assert "range" in out
    assert "0-11" in out
    assert "3" in out
    url = mock_get.call_args[0][0]
    assert "/shard/stats/by-layer" in url


def test_history_export_prints_ndjson():
    import json as _json

    ndjson = '{"job_id": "abc", "latency_ms": 50.0}\n{"job_id": "def", "latency_ms": 70.0}\n'
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = mock_resp
    mock_resp.text = ndjson
    with patch("httpx.get", return_value=mock_resp):
        out, _ = _run("history", "--export")
    lines = [line for line in out.strip().splitlines() if line]
    assert len(lines) == 2
    assert _json.loads(lines[0])["job_id"] == "abc"


def test_history_minimal_flag():
    data = {
        "count": 2,
        "jobs": [
            {"job_id": "aaaa1111", "model": "TinyLlama", "status": "pass", "latency_ms": 42.0, "timestamp": 1000.0},
            {"job_id": "bbbb2222", "model": "TinyLlama", "status": "unchecked", "latency_ms": 55.0, "timestamp": 2000.0},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("history", "--minimal")
    assert "minimal" in out
    assert "aaaa1111" in out
    assert "42 ms" in out
    url = mock_get.call_args[0][0]
    assert "/inference/history/minimal" in url


def test_history_by_caller_flag():
    data = {
        "callers": 1,
        "rows": [
            {"caller_node_id": "node-abc", "count": 3, "avg_latency_ms": 45.0, "p95_latency_ms": 60.0,
             "min_latency_ms": 30.0, "max_latency_ms": 70.0},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("history", "--by-caller")
    assert "caller" in out
    assert "node-abc" in out
    assert "45.0 ms" in out
    url = mock_get.call_args[0][0]
    assert "/inference/history/by-caller" in url


def test_history_model_filter_passes_param():
    data = {
        "count": 1,
        "jobs": [
            {
                "job_id": "xyz99999",
                "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "latency_ms": 110.0,
                "node_path": ["local"],
                "spot_check_passed": None,
            }
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("history", "--model", "tinyllama")
    call_params = mock_get.call_args[1].get("params", {}) or mock_get.call_args[0][1] if len(mock_get.call_args[0]) > 1 else {}
    # params may be in kwargs
    call_kwargs = mock_get.call_args.kwargs if hasattr(mock_get.call_args, "kwargs") else {}
    call_params = call_kwargs.get("params", {})
    assert call_params.get("model") == "tinyllama"
    assert "xyz9999" in out


def test_config_schema_prints_fields():
    data = {
        "fields": [
            {"name": "max_requests_per_minute", "type": "integer", "minimum": 1, "current": 60, "description": "Rate limit"},
            {"name": "log_level", "type": "string", "enum": ["DEBUG", "INFO", "WARNING", "ERROR"], "current": "INFO", "description": "Log verbosity"},
        ]
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("config-schema")
    assert "max_requests_per_minute" in out
    assert "≥1" in out
    assert "log_level" in out
    assert "DEBUG|INFO" in out


def test_infer_stats_prints_aggregates():
    data = {
        "count": 10,
        "avg_latency_ms": 250.0,
        "p50_latency_ms": 230.0,
        "p95_latency_ms": 490.0,
        "p99_latency_ms": 498.0,
        "jobs_by_model": {"TinyLlama/TinyLlama-1.1B-Chat-v1.0": 10},
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("infer-stats")
    assert "10" in out
    assert "250.0" in out
    assert "490.0" in out
    assert "498.0" in out
    assert "TinyLlama" in out


def test_shard_stats_summary_flag():
    data = {
        "count": 3,
        "avg_latency_ms": 53.3,
        "p95_latency_ms": 80.0,
        "p99_latency_ms": 80.0,
        "min_latency_ms": 30.0,
        "max_latency_ms": 80.0,
        "top_caller": "nodeA",
        "total_shards_served": 10,
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("shard-stats", "--summary")
    assert "count" in out
    assert "nodeA" in out
    assert "53.3 ms" in out
    url = mock_get.call_args[0][0]
    assert "/shard/stats/summary" in url


def test_infer_stats_summary_flag():
    data = {
        "count": 3,
        "avg_latency_ms": 200.0,
        "p50_latency_ms": 200.0,
        "p95_latency_ms": 300.0,
        "p99_latency_ms": 300.0,
        "spot_check_pass_rate": 0.6667,
        "spot_check_count": 3,
        "top_model": "tinyllama",
        "active_callers": 1,
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("infer-stats", "--summary")
    assert "count" in out
    assert "tinyllama" in out
    assert "200.0 ms" in out
    url = mock_get.call_args[0][0]
    assert "/inference/stats/summary" in url


def test_shard_history_minimal_flag():
    data = {
        "count": 2,
        "shards": [
            {"shard_id": "s1abc", "caller_node_id": "nodeX", "latency_ms": 35.0, "timestamp": 1.0},
            {"shard_id": "s2xyz", "caller_node_id": "nodeY", "latency_ms": None, "timestamp": 2.0},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("shard-history", "--minimal")
    assert "2 shard" in out
    assert "nodeX" in out
    assert "35 ms" in out
    url = mock_get.call_args[0][0]
    assert "/shard/history/minimal" in url


def test_network_peers_prints_list():
    data = {
        "count": 2,
        "peers": [
            {"node_id": "n1", "vram_free_gb": 4.0, "model_loaded": "tinyllama"},
            {"node_id": "n2", "vram_free_gb": 2.0, "model_loaded": None},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("network-peers")
    assert "2 peer" in out
    assert "n1" in out
    assert "4.0 GB" in out
    url = mock_get.call_args[0][0]
    assert "/network/peers" in url


def test_shard_stats_by_hour_flag():
    data = {
        "buckets": 1,
        "caller_filter": None,
        "hours": [
            {"hour_ts": 3600, "count": 3, "avg_latency_ms": 40.0, "p95_latency_ms": 50.0},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("shard-stats", "--by-hour")
    assert "1 bucket" in out
    assert "3" in out
    assert "40.0 ms" in out
    url = mock_get.call_args[0][0]
    assert "/shard/stats/by-hour" in url


def test_infer_stats_by_status_flag():
    data = {
        "total": 3,
        "rows": [
            {"status": "passed", "count": 1, "avg_latency_ms": 100.0, "p50_latency_ms": 100.0,
             "p95_latency_ms": 100.0, "p99_latency_ms": 100.0, "min_latency_ms": 100.0, "max_latency_ms": 100.0},
            {"status": "failed", "count": 1, "avg_latency_ms": 200.0, "p50_latency_ms": 200.0,
             "p95_latency_ms": 200.0, "p99_latency_ms": 200.0, "min_latency_ms": 200.0, "max_latency_ms": 200.0},
            {"status": "unchecked", "count": 1, "avg_latency_ms": None, "p50_latency_ms": None,
             "p95_latency_ms": None, "p99_latency_ms": None, "min_latency_ms": None, "max_latency_ms": None},
        ],
        "since": None,
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("infer-stats", "--by-status")
    assert "3 total" in out
    assert "passed" in out
    assert "avg=100.0" in out
    url = mock_get.call_args[0][0]
    assert "/inference/stats/by-status" in url


def test_shard_stats_by_caller_flag():
    data = {
        "callers": 1,
        "rows": [
            {"caller_node_id": "nodeA", "count": 2, "avg_latency_ms": 40.0, "p95_latency_ms": 50.0, "min_latency_ms": 30.0, "max_latency_ms": 50.0},
        ],
        "since": None,
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("shard-stats", "--by-caller")
    assert "1 caller" in out
    assert "nodeA" in out
    assert "40.0 ms" in out
    url = mock_get.call_args[0][0]
    assert "/shard/stats/by-caller" in url


def test_infer_stats_by_node_flag():
    data = {
        "nodes": 2,
        "rows": [
            {"node_id": "nodeA", "count": 2, "avg_latency_ms": 150.0, "p95_latency_ms": 200.0, "min_latency_ms": 100.0, "max_latency_ms": 200.0},
            {"node_id": "nodeB", "count": 1, "avg_latency_ms": 50.0, "p95_latency_ms": 50.0, "min_latency_ms": 50.0, "max_latency_ms": 50.0},
        ],
        "since": None,
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("infer-stats", "--by-node")
    assert "2 node" in out
    assert "nodeA" in out
    assert "150.0 ms" in out
    url = mock_get.call_args[0][0]
    assert "/inference/stats/by-node" in url


def test_peers_summary_prints_overview():
    data = {
        "peer_count": 3,
        "avg_vram_free_gb": 4.5,
        "best_peer": "node-abc",
        "worst_peer": "node-xyz",
        "degraded_count": 1,
        "degraded_threshold": 0.8,
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("peers-summary")
    assert "3" in out
    assert "node-abc" in out
    assert "4.50 GB" in out
    url = mock_get.call_args[0][0]
    assert "/peers/summary" in url


def test_infer_stats_by_hour_flag():
    data = {
        "buckets": 1,
        "model_filter": None,
        "hours": [
            {"hour_ts": 3600, "count": 5, "avg_latency_ms": 120.0, "p95_latency_ms": 200.0},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("infer-stats", "--by-hour")
    assert "bucket" in out
    assert "5" in out
    assert "120.0 ms" in out
    url = mock_get.call_args[0][0]
    assert "/inference/stats/by-hour" in url


def test_infer_stats_by_caller_flag():
    data = {
        "callers": 2,
        "rows": [
            {"caller_node_id": "nodeA", "count": 3, "avg_latency_ms": 150.0, "p95_latency_ms": 200.0, "min_latency_ms": 100.0, "max_latency_ms": 220.0},
            {"caller_node_id": "nodeB", "count": 1, "avg_latency_ms": 50.0, "p95_latency_ms": 50.0, "min_latency_ms": 50.0, "max_latency_ms": 50.0},
        ],
        "since": None,
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("infer-stats", "--by-caller")
    assert "2 caller" in out
    assert "nodeA" in out
    assert "150.0 ms" in out
    url = mock_get.call_args[0][0]
    assert "/inference/stats/by-caller" in url


# ── Sprint 207: dscp infer-stats --by-model ──────────────────────────────────


def test_infer_stats_by_model_flag():
    data = {
        "models": 2,
        "rows": [
            {"model": "tinyllama", "count": 3, "avg_latency_ms": 150.0, "p95_latency_ms": 200.0, "min_latency_ms": 100.0, "max_latency_ms": 220.0},
            {"model": "llama2", "count": 1, "avg_latency_ms": 50.0, "p95_latency_ms": 50.0, "min_latency_ms": 50.0, "max_latency_ms": 50.0},
        ],
        "since": None,
    }
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        out, _ = _run("infer-stats", "--by-model")
    assert "2 model(s)" in out
    assert "tinyllama" in out
    assert "150.0 ms" in out
    url = mock_get.call_args[0][0]
    assert "/inference/stats/by-model" in url


def test_shard_history_export_prints_ndjson():
    import json as _json

    ndjson = '{"shard_id": "s1", "latency_ms": 30.0}\n{"shard_id": "s2", "latency_ms": 40.0}\n'
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = mock_resp
    mock_resp.text = ndjson
    with patch("httpx.get", return_value=mock_resp):
        out, _ = _run("shard-history", "--export")
    lines = [line for line in out.strip().splitlines() if line]
    assert len(lines) == 2
    assert _json.loads(lines[0])["shard_id"] == "s1"


def test_shard_history_prints_records():
    data = {
        "count": 2,
        "shards": [
            {"shard_id": "aabb1122", "layer_start": 11, "layer_end": 22, "latency_ms": 60.0, "caller_node_id": "peer-xyz"},
            {"shard_id": "ccdd3344", "layer_start": 0, "layer_end": 11, "latency_ms": 50.0, "caller_node_id": None},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("shard-history")
    assert "aabb1122" in out
    assert "layers 11-22" in out
    assert "60.0" in out
    assert "peer-xyz" in out


def test_shard_history_by_caller_prints_rows():
    data = {
        "callers": 2,
        "rows": [
            {"caller_node_id": "node-A", "count": 5, "avg_latency_ms": 80.0, "p95_latency_ms": 150.0},
            {"caller_node_id": "node-B", "count": 2, "avg_latency_ms": 40.0, "p95_latency_ms": None},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("shard-history", "--by-caller")
    assert "2 caller(s)" in out
    assert "node-A" in out
    assert "80.0 ms" in out
    assert "150.0 ms" in out
    assert "node-B" in out


def test_diagnostics_watch_stops_on_keyboard_interrupt():
    """dscp diagnostics --watch N — KeyboardInterrupt stops loop gracefully."""
    data = {
        "version": "0.1.0",
        "node_id": "node-watch",
        "readiness": "ready",
        "uptime_seconds": 10.0,
    }
    call_count = 0

    def fake_get(url, timeout=None):
        nonlocal call_count
        call_count += 1
        if call_count >= 2:
            raise KeyboardInterrupt
        return _mock_response(data)

    with patch("httpx.get", side_effect=fake_get), patch("time.sleep"):
        out, _ = _run("diagnostics", "--watch", "1")
    assert "node-watch" in out or call_count >= 1


def test_diagnostics_prints_snapshot():
    data = {
        "version": "0.1.0",
        "node_id": "node-diag",
        "network_id": "dscp-testnet",
        "role": "bootstrap",
        "uptime_seconds": 99.0,
        "readiness": "ready",
        "model_loaded": False,
        "active_tasks": 0,
        "max_concurrent_tasks": 4,
        "peer_count": 2,
        "tracker_node_count": 1,
        "shard_count": 3,
        "inference_history_count": 5,
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("diagnostics")
    assert "node-diag" in out
    assert "0.1.0" in out
    assert "ready" in out


def test_version_prints_build_info():
    data = {"version": "0.1.0", "python": "3.11.5", "api_endpoints": 28}
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("version")
    assert "0.1.0" in out
    assert "3.11.5" in out
    assert "28" in out


def test_network_prints_swarm_summary():
    data = {
        "node_id": "node-abc",
        "network_id": "dscp-mainnet",
        "role": "peer",
        "peer_count": 2,
        "min_peers": 1,
        "network_ready": True,
        "best_peer": "peer-alpha",
        "peers": [
            {"node_id": "peer-alpha", "routing_score": 0.9, "reliability": 0.95, "avg_latency_ms": 50.0, "failures": 0, "vram_free_gb": 4.0},
            {"node_id": "peer-beta", "routing_score": 0.6, "reliability": None, "avg_latency_ms": None, "failures": None, "vram_free_gb": 2.5},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("network")
    assert "dscp-mainnet" in out
    assert "peer" in out
    assert "peer-alpha" in out
    assert "2 / min 1" in out
    assert "ready" in out
    assert "0.900" in out


# ── Sprint 103: dscp history --by-model ──────────────────────────────────────


def test_history_by_model_prints_rows():
    data = {
        "models": 2,
        "rows": [
            {"model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "count": 5, "avg_latency_ms": 150.0, "p95_latency_ms": 290.0},
            {"model": "Llama-2", "count": 2, "avg_latency_ms": 300.0, "p95_latency_ms": None},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("history", "--by-model")
    assert "2 model(s)" in out
    assert "TinyLlama" in out
    assert "150.0 ms" in out
    assert "290.0 ms" in out
    assert "Llama-2" in out


def test_history_by_model_empty():
    data = {"models": 0, "rows": []}
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("history", "--by-model")
    assert "0 model(s)" in out


# ── Sprint 116: dscp history --by-node ───────────────────────────────────────


def test_history_by_node_prints_rows():
    data = {
        "nodes": 2,
        "rows": [
            {"node_id": "node-A", "count": 3, "avg_latency_ms": 120.0},
            {"node_id": "node-B", "count": 1, "avg_latency_ms": 50.0},
        ],
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("history", "--by-node")
    assert "2 node(s)" in out
    assert "node-A" in out
    assert "120.0 ms" in out
    assert "node-B" in out


# ── helpers ───────────────────────────────────────────────────────────────────


def httpx_import_error():
    """Return an exception that simulates a network error."""
    import httpx as _httpx

    return _httpx.ConnectError("connection refused")


def test_infer_stats_by_status_shows_full_latency(capsys):
    rows = [
        {"status": "passed", "count": 3, "avg_latency_ms": 20.0, "p50_latency_ms": 20.0,
         "p95_latency_ms": 30.0, "p99_latency_ms": 30.0, "min_latency_ms": 10.0, "max_latency_ms": 30.0},
        {"status": "failed", "count": 0, "avg_latency_ms": None, "p50_latency_ms": None,
         "p95_latency_ms": None, "p99_latency_ms": None, "min_latency_ms": None, "max_latency_ms": None},
        {"status": "unchecked", "count": 0, "avg_latency_ms": None, "p50_latency_ms": None,
         "p95_latency_ms": None, "p99_latency_ms": None, "min_latency_ms": None, "max_latency_ms": None},
    ]
    with patch("httpx.get", return_value=_mock_response({"total": 3, "rows": rows})):
        out, _ = _run("infer-stats", "--by-status")
    assert "p50=20.0" in out
    assert "p99=30.0" in out
    assert "min=10.0" in out
    assert "max=30.0" in out


def test_shard_stats_summary_shows_p50_total():
    data = {
        "count": 5, "avg_latency_ms": 30.0, "p50_latency_ms": 28.0,
        "p95_latency_ms": 50.0, "p99_latency_ms": 55.0,
        "min_latency_ms": 10.0, "max_latency_ms": 60.0,
        "total_latency_ms": 150.0, "top_caller": "node-A", "total_shards_served": 5,
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("shard-stats", "--summary")
    assert "p50 latency" in out
    assert "28.0" in out
    assert "total latency" in out
    assert "150.0" in out


def test_infer_stats_summary_shows_min_max_total():
    data = {
        "count": 5, "avg_latency_ms": 30.0, "p50_latency_ms": 28.0,
        "p95_latency_ms": 50.0, "p99_latency_ms": 55.0,
        "min_latency_ms": 10.0, "max_latency_ms": 60.0, "total_latency_ms": 150.0,
        "spot_check_pass_rate": None, "spot_check_count": 0, "top_model": "tinyllama", "active_callers": 1,
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("infer-stats", "--summary")
    assert "min latency" in out
    assert "10.0" in out
    assert "max latency" in out
    assert "60.0" in out
    assert "total latency" in out
    assert "150.0" in out


def test_history_by_status_shows_latency():
    data = {
        "total": 5, "passed": 3, "failed": 1, "unchecked": 1,
        "avg_latency_ms_passed": 20.0, "p50_latency_ms_passed": 18.0,
        "p95_latency_ms_passed": 30.0, "p99_latency_ms_passed": 32.0,
        "min_latency_ms_passed": 10.0, "max_latency_ms_passed": 35.0,
        "avg_latency_ms_failed": None, "p50_latency_ms_failed": None, "p95_latency_ms_failed": None,
        "p99_latency_ms_failed": None, "min_latency_ms_failed": None, "max_latency_ms_failed": None,
        "avg_latency_ms_unchecked": None, "p50_latency_ms_unchecked": None, "p95_latency_ms_unchecked": None,
        "p99_latency_ms_unchecked": None, "min_latency_ms_unchecked": None, "max_latency_ms_unchecked": None,
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("history", "--by-status")
    assert "passed" in out
    assert "avg=20.0" in out
    assert "p50=18.0" in out
    assert "p95=30.0" in out
    assert "p99=32.0" in out
    assert "min=10.0" in out
    assert "max=35.0" in out


def test_infer_stats_by_status_model_since_flags():
    rows = [
        {"status": "passed", "count": 1, "avg_latency_ms": 10.0, "p50_latency_ms": 10.0,
         "p95_latency_ms": 10.0, "p99_latency_ms": 10.0, "min_latency_ms": 10.0, "max_latency_ms": 10.0},
        {"status": "failed", "count": 0, "avg_latency_ms": None, "p50_latency_ms": None,
         "p95_latency_ms": None, "p99_latency_ms": None, "min_latency_ms": None, "max_latency_ms": None},
        {"status": "unchecked", "count": 0, "avg_latency_ms": None, "p50_latency_ms": None,
         "p95_latency_ms": None, "p99_latency_ms": None, "min_latency_ms": None, "max_latency_ms": None},
    ]
    with patch("httpx.get", return_value=_mock_response({"total": 1, "rows": rows})) as mock_get:
        _run("infer-stats", "--by-status", "--model", "tinyllama", "--since", "1000.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"
    assert passed_params.get("since") == 1000.0


def test_infer_stats_by_caller_shows_p50_p99():
    rows = [{"caller_node_id": "node-A", "count": 5, "avg_latency_ms": 30.0,
             "p50_latency_ms": 28.0, "p95_latency_ms": 50.0, "p99_latency_ms": 55.0,
             "min_latency_ms": 10.0, "max_latency_ms": 60.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})):
        out, _ = _run("infer-stats", "--by-caller")
    assert "p50=28.0" in out
    assert "p99=55.0" in out


def test_infer_stats_by_node_shows_p50_p99():
    rows = [{"node_id": "node-B", "count": 3, "avg_latency_ms": 20.0,
             "p50_latency_ms": 18.0, "p95_latency_ms": 35.0, "p99_latency_ms": 40.0,
             "min_latency_ms": 5.0, "max_latency_ms": 45.0}]
    with patch("httpx.get", return_value=_mock_response({"nodes": 1, "rows": rows})):
        out, _ = _run("infer-stats", "--by-node")
    assert "p50=18.0" in out
    assert "p99=40.0" in out


def test_infer_stats_by_model_shows_p50_p99():
    rows = [{"model": "tinyllama", "count": 4, "avg_latency_ms": 25.0,
             "p50_latency_ms": 22.0, "p95_latency_ms": 45.0, "p99_latency_ms": 50.0,
             "min_latency_ms": 8.0, "max_latency_ms": 55.0, "spot_check_count": 0, "spot_check_pass_rate": None}]
    with patch("httpx.get", return_value=_mock_response({"models": 1, "rows": rows})):
        out, _ = _run("infer-stats", "--by-model")
    assert "p50=22.0" in out
    assert "p99=50.0" in out


def test_shard_stats_by_caller_shows_p50_p99():
    rows = [{"caller_node_id": "node-X", "count": 6, "avg_latency_ms": 40.0,
             "p50_latency_ms": 38.0, "p95_latency_ms": 70.0, "p99_latency_ms": 80.0,
             "min_latency_ms": 15.0, "max_latency_ms": 90.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})):
        out, _ = _run("shard-stats", "--by-caller")
    assert "p50=38.0" in out
    assert "p99=80.0" in out


def test_shard_stats_by_hour_shows_p50_p99():
    hours = [{"hour_ts": 3600, "count": 3, "avg_latency_ms": 30.0,
              "p50_latency_ms": 28.0, "p95_latency_ms": 50.0, "p99_latency_ms": 55.0,
              "min_latency_ms": 10.0, "max_latency_ms": 60.0, "total_latency_ms": 90.0}]
    with patch("httpx.get", return_value=_mock_response({"buckets": 1, "hours": hours})):
        out, _ = _run("shard-stats", "--by-hour")
    assert "p50=28.0" in out
    assert "p99=55.0" in out


def test_shard_history_by_caller_shows_p50_p99():
    rows = [{"caller_node_id": "node-Y", "count": 4, "avg_latency_ms": 22.0,
             "p50_latency_ms": 20.0, "p95_latency_ms": 40.0, "p99_latency_ms": 45.0,
             "min_latency_ms": 8.0, "max_latency_ms": 50.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})):
        out, _ = _run("shard-history", "--by-caller")
    assert "p50=20.0" in out
    assert "p99=45.0" in out


def test_shard_history_by_hour_shows_p50_p99():
    hours = [{"hour_ts": 7200, "count": 2, "avg_latency_ms": 15.0,
              "p50_latency_ms": 14.0, "p95_latency_ms": 25.0, "p99_latency_ms": 28.0,
              "min_latency_ms": 5.0, "max_latency_ms": 30.0, "total_latency_ms": 30.0}]
    with patch("httpx.get", return_value=_mock_response({"buckets": 1, "hours": hours})):
        out, _ = _run("shard-history", "--by-hour")
    assert "p50=14.0" in out
    assert "p99=28.0" in out


def test_history_by_model_shows_full_suite():
    rows = [{"model": "tinyllama", "count": 5, "avg_latency_ms": 20.0,
             "p50_latency_ms": 18.0, "p95_latency_ms": 35.0, "p99_latency_ms": 40.0,
             "min_latency_ms": 5.0, "max_latency_ms": 45.0, "total_latency_ms": 100.0,
             "spot_check_count": 0, "spot_check_pass_rate": None}]
    with patch("httpx.get", return_value=_mock_response({"models": 1, "rows": rows})):
        out, _ = _run("history", "--by-model")
    assert "p50=18.0" in out
    assert "p99=40.0" in out
    assert "min=5.0" in out


def test_history_by_caller_shows_full_suite():
    rows = [{"caller_node_id": "caller-Z", "count": 3, "avg_latency_ms": 15.0,
             "p50_latency_ms": 14.0, "p95_latency_ms": 25.0, "p99_latency_ms": 28.0,
             "min_latency_ms": 7.0, "max_latency_ms": 30.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})):
        out, _ = _run("history", "--by-caller")
    assert "p50=14.0" in out
    assert "p99=28.0" in out


def test_history_by_node_shows_full_suite():
    rows = [{"node_id": "node-N", "count": 4, "avg_latency_ms": 22.0,
             "p50_latency_ms": 20.0, "p95_latency_ms": 40.0, "p99_latency_ms": 45.0,
             "min_latency_ms": 8.0, "max_latency_ms": 50.0}]
    with patch("httpx.get", return_value=_mock_response({"nodes": 1, "rows": rows})):
        out, _ = _run("history", "--by-node")
    assert "p50=20.0" in out
    assert "p99=45.0" in out


def test_history_by_hour_shows_full_suite():
    hours = [{"hour_ts": 3600, "count": 2, "avg_latency_ms": 12.0,
              "p50_latency_ms": 11.0, "p95_latency_ms": 20.0, "p99_latency_ms": 22.0,
              "min_latency_ms": 5.0, "max_latency_ms": 25.0, "total_latency_ms": 24.0}]
    with patch("httpx.get", return_value=_mock_response({"buckets": 1, "hours": hours})):
        out, _ = _run("history", "--by-hour")
    assert "p50=11.0" in out
    assert "p99=22.0" in out


def test_infer_stats_by_hour_shows_full_suite():
    hours = [{"hour_ts": 3600, "count": 4, "avg_latency_ms": 25.0,
              "p50_latency_ms": 23.0, "p95_latency_ms": 45.0, "p99_latency_ms": 50.0,
              "min_latency_ms": 10.0, "max_latency_ms": 55.0, "total_latency_ms": 100.0}]
    with patch("httpx.get", return_value=_mock_response({"buckets": 1, "hours": hours})):
        out, _ = _run("infer-stats", "--by-hour")
    assert "p50=23.0" in out
    assert "p99=50.0" in out
    assert "min=10.0" in out


def test_infer_stats_by_caller_passes_sort():
    rows = [{"caller_node_id": "node-A", "count": 3, "avg_latency_ms": 20.0,
             "p50_latency_ms": 18.0, "p95_latency_ms": 35.0, "p99_latency_ms": 38.0,
             "min_latency_ms": 5.0, "max_latency_ms": 42.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})) as mock_get:
        _run("infer-stats", "--by-caller", "--sort", "latency")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("sort") == "latency"


def test_shard_history_by_caller_passes_min_count_since():
    rows = [{"caller_node_id": "node-A", "count": 5, "avg_latency_ms": 20.0,
             "p50_latency_ms": 18.0, "p95_latency_ms": 35.0, "p99_latency_ms": 40.0,
             "min_latency_ms": 5.0, "max_latency_ms": 45.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})) as mock_get:
        _run("shard-history", "--by-caller", "--min-count", "3", "--since", "500.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("min_count") == 3
    assert passed_params.get("since") == 500.0


def test_shard_stats_by_caller_passes_sort():
    rows = [{"caller_node_id": "node-A", "count": 5, "avg_latency_ms": 30.0,
             "p50_latency_ms": 28.0, "p95_latency_ms": 50.0, "p99_latency_ms": 55.0,
             "min_latency_ms": 10.0, "max_latency_ms": 60.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})) as mock_get:
        _run("shard-stats", "--by-caller", "--sort", "latency")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("sort") == "latency"


def test_shard_history_by_caller_passes_sort():
    rows = [{"caller_node_id": "node-B", "count": 3, "avg_latency_ms": 20.0,
             "p50_latency_ms": 18.0, "p95_latency_ms": 35.0, "p99_latency_ms": 40.0,
             "min_latency_ms": 5.0, "max_latency_ms": 45.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})) as mock_get:
        _run("shard-history", "--by-caller", "--sort", "latency")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("sort") == "latency"


def test_history_by_model_passes_sort():
    rows = [{"model": "llama", "count": 3, "avg_latency_ms": 20.0,
             "p50_latency_ms": 18.0, "p95_latency_ms": 35.0, "p99_latency_ms": 38.0,
             "min_latency_ms": 5.0, "max_latency_ms": 42.0, "total_latency_ms": 60.0,
             "spot_check_count": 0, "spot_check_pass_rate": None}]
    with patch("httpx.get", return_value=_mock_response({"models": 1, "rows": rows})) as mock_get:
        _run("history", "--by-model", "--sort", "latency")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("sort") == "latency"


def test_shard_history_by_hour_passes_caller():
    hours = [{"hour_ts": 3600, "count": 2, "avg_latency_ms": 10.0,
              "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
              "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 20.0}]
    with patch("httpx.get", return_value=_mock_response({"buckets": 1, "hours": hours})) as mock_get:
        _run("shard-history", "--by-hour", "--caller", "node-X")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "node-X"


def test_infer_stats_by_caller_passes_since():
    rows = [{"caller_node_id": "c1", "count": 2, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})) as mock_get:
        _run("infer-stats", "--by-caller", "--since", "1700000000.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("since") == 1700000000.0


def test_infer_stats_by_node_passes_since():
    rows = [{"node_id": "n1", "count": 2, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0}]
    with patch("httpx.get", return_value=_mock_response({"nodes": 1, "rows": rows})) as mock_get:
        _run("infer-stats", "--by-node", "--since", "1700000000.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("since") == 1700000000.0


def test_infer_stats_by_model_passes_since():
    rows = [{"model": "llama", "count": 2, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0,
             "spot_check_count": 0, "spot_check_pass_rate": None}]
    with patch("httpx.get", return_value=_mock_response({"models": 1, "rows": rows})) as mock_get:
        _run("infer-stats", "--by-model", "--since", "1700000000.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("since") == 1700000000.0


def test_history_by_model_passes_since():
    rows = [{"model": "llama", "count": 2, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 20.0,
             "spot_check_count": 0, "spot_check_pass_rate": None}]
    with patch("httpx.get", return_value=_mock_response({"models": 1, "rows": rows})) as mock_get:
        _run("history", "--by-model", "--since", "1700000000.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("since") == 1700000000.0


def test_history_by_caller_passes_since():
    rows = [{"caller_node_id": "c1", "count": 2, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 20.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})) as mock_get:
        _run("history", "--by-caller", "--since", "1700000000.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("since") == 1700000000.0


def test_history_by_node_passes_since():
    rows = [{"node_id": "n1", "count": 2, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 20.0}]
    with patch("httpx.get", return_value=_mock_response({"nodes": 1, "rows": rows})) as mock_get:
        _run("history", "--by-node", "--since", "1700000000.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("since") == 1700000000.0


def test_shard_stats_by_caller_passes_since():
    rows = [{"caller_node_id": "c1", "count": 3, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0}]
    with patch("httpx.get", return_value=_mock_response({"callers": 1, "rows": rows})) as mock_get:
        _run("shard-stats", "--by-caller", "--since", "1700000000.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("since") == 1700000000.0


def test_history_list_passes_sort():
    jobs = [{"job_id": "j1", "model_name": "llama", "status": "unchecked",
             "latency_ms": 100.0, "completed_at": 1700000000.0}]
    with patch("httpx.get", return_value=_mock_response({"count": 1, "jobs": jobs})) as mock_get:
        _run("history", "--sort", "latency_desc")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("sort") == "latency_desc"


def test_shard_history_list_passes_sort():
    shards = [{"shard_id": "s1", "caller_node_id": "c1",
               "latency_ms": 5.0, "completed_at": 1700000000.0}]
    with patch("httpx.get", return_value=_mock_response({"count": 1, "shards": shards})) as mock_get:
        _run("shard-history", "--sort", "latency_asc")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("sort") == "latency_asc"


def test_peers_passes_filters():
    with patch("httpx.get", return_value=_mock_response({"count": 0, "peers": []})) as mock_get:
        _run("peers", "--min-vram", "4.0", "--max-latency", "200", "--sort", "vram")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("min_vram") == 4.0
    assert passed_params.get("max_latency") == 200.0
    assert passed_params.get("sort") == "vram"


def test_peers_no_filters_no_params():
    with patch("httpx.get", return_value=_mock_response({"count": 0, "peers": []})) as mock_get:
        _run("peers")
    passed_params = mock_get.call_args[1].get("params")
    assert not passed_params


def test_infer_stats_main_passes_model():
    data = {"count": 2, "avg_latency_ms": 10.0, "p50_latency_ms": 9.0,
            "p95_latency_ms": 18.0, "p99_latency_ms": 20.0, "min_latency_ms": 5.0,
            "max_latency_ms": 22.0, "total_latency_ms": 20.0, "model_filter": "llama",
            "spot_check_count": 0, "spot_check_pass_rate": None, "jobs_by_model": {}}
    with patch("httpx.get", return_value=_mock_response(data)) as mock_get:
        _run("infer-stats", "--model", "llama")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "llama"


def test_shard_history_by_model_cli():
    rows = [{"model": "tinyllama", "count": 3, "avg_latency_ms": 10.0,
             "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0}]
    with patch("httpx.get", return_value=_mock_response({"models": 1, "rows": rows})) as mock_get:
        _run("shard-history", "--by-model", "--min-count", "2")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("min_count") == 2


def test_shard_stats_by_model_cli():
    rows = [{"model": "tinyllama", "count": 5, "avg_latency_ms": 12.0,
             "p95_latency_ms": 20.0, "p99_latency_ms": 22.0,
             "min_latency_ms": 5.0, "max_latency_ms": 30.0}]
    with patch("httpx.get", return_value=_mock_response({"models": 1, "rows": rows})) as mock_get:
        _run("shard-stats", "--by-model", "--sort", "latency")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("sort") == "latency"


def test_shard_stats_by_model_passes_model_filter():
    rows = [{"model": "tinyllama", "count": 3, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 30.0}]
    with patch("httpx.get", return_value=_mock_response({"models": 1, "rows": rows, "model_filter": "tiny"})) as mock_get:
        _run("shard-stats", "--by-model", "--model", "tiny")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tiny"


def test_shard_history_by_model_passes_model_filter():
    rows = [{"model": "llama-2", "count": 2, "avg_latency_ms": 15.0,
             "p50_latency_ms": 14.0, "p95_latency_ms": 22.0, "p99_latency_ms": 24.0,
             "min_latency_ms": 8.0, "max_latency_ms": 28.0, "total_latency_ms": 30.0}]
    with patch("httpx.get", return_value=_mock_response({"models": 1, "rows": rows, "model_filter": "llama"})) as mock_get:
        _run("shard-history", "--by-model", "--model", "llama")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "llama"


def test_shard_stats_by_layer_shows_p50():
    rows = [{"layer_start": 0, "layer_end": 11, "count": 5,
             "avg_latency_ms": 10.0, "p50_latency_ms": 9.5, "p95_latency_ms": 18.0,
             "p99_latency_ms": 20.0, "min_latency_ms": 5.0, "max_latency_ms": 22.0,
             "total_latency_ms": 50.0}]
    with patch("httpx.get", return_value=_mock_response({"ranges": 1, "rows": rows})):
        out, _ = _run("shard-stats", "--by-layer")
    assert "p50=9.5 ms" in out


def test_tracker_shows_total_latency():
    nodes = [{"node_id": "peer-a", "failures": 0, "reliability": 1.0,
              "avg_latency_ms": 10.0, "p50_latency_ms": 9.0, "p99_latency_ms": 19.0,
              "min_latency_ms": 5.0, "max_latency_ms": 20.0, "total_latency_ms": 50.0,
              "sample_count": 5}]
    with patch("httpx.get", return_value=_mock_response(
        {"count": 1, "nodes": nodes, "best_node": "peer-a", "worst_node": "peer-a",
         "swarm_avg_latency_ms": 10.0, "swarm_avg_reliability": 1.0}
    )):
        out, _ = _run("tracker")
    assert "total=50.0" in out


def test_shard_stats_by_hour_passes_model():
    with patch("httpx.get", return_value=_mock_response(
        {"buckets": 0, "hours": [], "caller_filter": None, "model_filter": "tiny"}
    )) as mock_get:
        _run("shard-stats", "--by-hour", "--model", "tiny")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tiny"


def test_shard_history_by_hour_passes_model():
    with patch("httpx.get", return_value=_mock_response(
        {"buckets": 0, "hours": [], "caller_filter": None, "model_filter": "llama"}
    )) as mock_get:
        _run("shard-history", "--by-hour", "--model", "llama")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "llama"


def test_infer_stats_by_hour_passes_caller():
    with patch("httpx.get", return_value=_mock_response(
        {"buckets": 0, "hours": [], "model_filter": None, "caller_filter": "caller-a"}
    )) as mock_get:
        _run("infer-stats", "--by-hour", "--caller", "caller-a")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-a"


def test_history_by_hour_passes_caller():
    with patch("httpx.get", return_value=_mock_response(
        {"buckets": 0, "hours": [], "model_filter": None, "caller_filter": "caller-b"}
    )) as mock_get:
        _run("history", "--by-hour", "--caller", "caller-b")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-b"


def test_history_by_status_passes_caller():
    with patch("httpx.get", return_value=_mock_response(
        {"total": 1, "passed": 1, "failed": 0, "unchecked": 0,
         "model_filter": None, "caller_filter": "caller-a",
         "avg_latency_ms_passed": None, "p50_latency_ms_passed": None,
         "p95_latency_ms_passed": None, "p99_latency_ms_passed": None,
         "min_latency_ms_passed": None, "max_latency_ms_passed": None,
         "avg_latency_ms_failed": None, "p50_latency_ms_failed": None,
         "p95_latency_ms_failed": None, "p99_latency_ms_failed": None,
         "min_latency_ms_failed": None, "max_latency_ms_failed": None,
         "avg_latency_ms_unchecked": None, "p50_latency_ms_unchecked": None,
         "p95_latency_ms_unchecked": None, "p99_latency_ms_unchecked": None,
         "min_latency_ms_unchecked": None, "max_latency_ms_unchecked": None}
    )) as mock_get:
        _run("history", "--by-status", "--caller", "caller-a")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-a"


def test_infer_stats_by_status_passes_caller():
    with patch("httpx.get", return_value=_mock_response(
        {"total": 1, "rows": [], "since": None, "model_filter": None, "caller_filter": "caller-b"}
    )) as mock_get:
        _run("infer-stats", "--by-status", "--caller", "caller-b")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-b"


def test_infer_stats_by_caller_passes_model():
    rows = [{"caller_node_id": "c1", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"callers": 1, "rows": rows, "since": None, "model_filter": "tinyllama"}
    )) as mock_get:
        _run("infer-stats", "--by-caller", "--model", "tinyllama")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"


def test_infer_stats_by_node_passes_model():
    rows = [{"node_id": "n1", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"nodes": 1, "rows": rows, "since": None, "model_filter": "llama-2"}
    )) as mock_get:
        _run("infer-stats", "--by-node", "--model", "llama-2")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "llama-2"


def test_shard_stats_by_caller_passes_model():
    rows = [{"caller_node_id": "c1", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"callers": 1, "rows": rows, "since": None, "model_filter": "tinyllama"}
    )) as mock_get:
        _run("shard-stats", "--by-caller", "--model", "tinyllama")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"


def test_shard_history_by_caller_passes_model():
    rows = [{"caller_node_id": "c1", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"callers": 1, "rows": rows, "since": None, "model_filter": "tinyllama"}
    )) as mock_get:
        _run("shard-history", "--by-caller", "--model", "tinyllama")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"


def test_history_by_caller_passes_model():
    rows = [{"caller_node_id": "c1", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"callers": 1, "rows": rows, "since": None, "model_filter": "tinyllama"}
    )) as mock_get:
        _run("history", "--by-caller", "--model", "tinyllama")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"


def test_history_by_node_passes_model():
    rows = [{"node_id": "n1", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"nodes": 1, "rows": rows, "since": None, "model_filter": "tinyllama"}
    )) as mock_get:
        _run("history", "--by-node", "--model", "tinyllama")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"


def test_infer_stats_by_node_passes_caller():
    rows = [{"node_id": "n1", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"nodes": 1, "rows": rows, "since": None, "model_filter": None, "caller_filter": "caller-a"}
    )) as mock_get:
        _run("infer-stats", "--by-node", "--caller", "caller-a")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-a"


def test_history_by_node_passes_caller():
    rows = [{"node_id": "n1", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"nodes": 1, "rows": rows, "since": None, "model_filter": None, "caller_filter": "caller-a"}
    )) as mock_get:
        _run("history", "--by-node", "--caller", "caller-a")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-a"


def test_history_by_model_passes_caller():
    rows = [{"model": "tinyllama", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0,
             "spot_check_count": 0, "spot_check_pass_rate": None}]
    with patch("httpx.get", return_value=_mock_response(
        {"models": 1, "rows": rows, "since": None, "caller_filter": "caller-a"}
    )) as mock_get:
        _run("history", "--by-model", "--caller", "caller-a")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-a"


def test_infer_stats_by_model_passes_caller():
    rows = [{"model": "tinyllama", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0,
             "spot_check_count": 0, "spot_check_pass_rate": None}]
    with patch("httpx.get", return_value=_mock_response(
        {"models": 1, "rows": rows, "since": None, "model_filter": None, "caller_filter": "caller-a"}
    )) as mock_get:
        _run("infer-stats", "--by-model", "--caller", "caller-a")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-a"


def test_shard_stats_by_model_passes_caller():
    rows = [{"model": "tinyllama", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"models": 1, "rows": rows, "since": None, "model_filter": None, "caller_filter": "caller-a"}
    )) as mock_get:
        _run("shard-stats", "--by-model", "--caller", "caller-a")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-a"


def test_shard_history_by_model_passes_caller():
    rows = [{"model": "tinyllama", "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"models": 1, "rows": rows, "since": None, "model_filter": None, "caller_filter": "caller-a"}
    )) as mock_get:
        _run("shard-history", "--by-model", "--caller", "caller-a")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("caller") == "caller-a"


def test_shard_stats_by_layer_passes_model_and_caller():
    rows = [{"layer_start": 0, "layer_end": 10, "count": 1, "avg_latency_ms": 10.0,
             "p50_latency_ms": 9.0, "p95_latency_ms": 18.0, "p99_latency_ms": 20.0,
             "min_latency_ms": 5.0, "max_latency_ms": 22.0, "total_latency_ms": 10.0}]
    with patch("httpx.get", return_value=_mock_response(
        {"ranges": 1, "rows": rows, "model_filter": "tinyllama", "caller_filter": "caller-a"}
    )) as mock_get:
        _run("shard-stats", "--by-layer", "--model", "tinyllama", "--caller", "caller-a")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"
    assert passed_params.get("caller") == "caller-a"


def test_shard_history_minimal_passes_model_caller_since():
    with patch("httpx.get", return_value=_mock_response(
        {"count": 1, "shards": [], "model_filter": "tinyllama", "caller_filter": "c-a", "since": 100.0}
    )) as mock_get:
        _run("shard-history", "--minimal", "--model", "tinyllama", "--caller", "c-a", "--since", "100.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"
    assert passed_params.get("caller") == "c-a"
    assert passed_params.get("since") == 100.0


def test_history_minimal_passes_model_caller_since():
    with patch("httpx.get", return_value=_mock_response(
        {"count": 1, "jobs": [], "model_filter": "tinyllama", "caller_filter": "node-x", "since": 200.0}
    )) as mock_get:
        _run("history", "--minimal", "--model", "tinyllama", "--caller", "node-x", "--since", "200.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"
    assert passed_params.get("caller") == "node-x"
    assert passed_params.get("since") == 200.0


def test_history_export_passes_model_caller_since():
    with patch("httpx.get", return_value=_mock_response("")) as mock_get:
        _run("history", "--export", "--model", "tinyllama", "--caller", "c-a", "--since", "100.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"
    assert passed_params.get("caller") == "c-a"
    assert passed_params.get("since") == 100.0


def test_shard_history_export_passes_model_caller_since():
    with patch("httpx.get", return_value=_mock_response("")) as mock_get:
        _run("shard-history", "--export", "--model", "tinyllama", "--caller", "c-b", "--since", "200.0")
    passed_params = mock_get.call_args[1].get("params") or {}
    assert passed_params.get("model") == "tinyllama"
    assert passed_params.get("caller") == "c-b"
    assert passed_params.get("since") == 200.0


def test_diagnostics_shows_spot_check_pass_rate():
    data = {
        "version": "0.1.0",
        "node_id": "node-diag2",
        "active_tasks": 2,
        "max_concurrent_tasks": 4,
        "spot_check_pass_rate": 0.75,
        "active_tasks_pct": 50.0,
    }
    with patch("httpx.get", return_value=_mock_response(data)):
        out, _ = _run("diagnostics")
    assert "spot_check_pass_rate" in out
    assert "0.75" in out
    assert "active_tasks_pct" in out
    assert "50.0" in out


def test_what_changes_a_node_carries_the_operator_token_when_one_is_set(monkeypatch):
    """A node with an operator token keeps `PATCH /config` to its owner (D9)."""
    sent: list[dict] = []

    def _fake_patch(url, json=None, headers=None, timeout=None):
        sent.append(headers or {})
        return _mock_response({"min_peers": 2})

    monkeypatch.setenv("DSCP_OPERATOR_TOKEN", "operator-only")
    with patch("httpx.patch", side_effect=_fake_patch):
        _run("config-set", "min_peers=2")
    monkeypatch.delenv("DSCP_OPERATOR_TOKEN")
    with patch("httpx.patch", side_effect=_fake_patch):
        _run("config-set", "min_peers=2")
    assert sent == [{"authorization": "Bearer operator-only"}, {}]


ESCAPES = "\x1b]8;;https://evil.example/\x1b\\RTX\x1b]8;;\x1b\\\x1b[2J\x1b[H\x07"


def test_a_laptops_strings_reach_the_terminal_without_their_escapes():
    """A Tier 2 laptop chooses its gpu_name and its stage's error text, and
    `dscp workers` and `dscp jobs` printed them raw: forged hyperlinks, a
    cleared screen, a clipboard write on terminals that allow it (UI review,
    2026-11-08)."""
    workers = {"workers": [{"node_id": "laptop", "tier": 2, "health": "ok",
                            "vram_free_gb": 5.0, "gpu_name": ESCAPES}]}
    jobs = {"jobs": [{"job_id": "j1", "state": "failed", "model_name": "m" + ESCAPES,
                      "reason": "stage laptop: " + ESCAPES, "progress": {"stages": []}}]}
    for argv, data in ((("workers",), workers), (("jobs",), jobs)):
        with patch("httpx.get", return_value=_mock_response(data)):
            out, _ = _run(*argv)
        assert "\x1b" not in out and "\x07" not in out, repr(out)
        assert "RTX" in out or "stage laptop" in out
