"""FastAPI server: metrics, control, inference, and WebSocket live feed."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import time
from collections import deque
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from typing import Any
from uuid import uuid4

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from daemon.accounting.ledger import (
    get_credit_statement,
    get_credits_by_caller,
    get_task_count,
    get_total_credits,
    init_ledger,
    record_task,
)
from daemon.api import auth
from daemon.api.rate_limiter import RateLimiter
from daemon.config import Settings, get_settings
from daemon.execution.runner import TaskRequest, TaskResult, run_shard
from daemon.node.hardware import HardwareProfile, get_hardware_profile, refresh_gpu_stats
from daemon.node.heartbeat import start_heartbeat
from daemon.node.registry import create_dht_node, discover_peers
from daemon.scheduler.dispatcher import Dispatcher, InferenceJob

_PEER_REFRESH_INTERVAL = 30  # seconds — matches heartbeat cadence

# Hosts permitted to shut this node down without a trusted-peer identity.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _spot_check_status(passed: object) -> str:
    """Map spot_check_passed (True/False/None) to the ?status= vocabulary."""
    if passed is True:
        return "passed"
    if passed is False:
        return "failed"
    return "unchecked"
_VERSION = "0.1.0"

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Request / response models (module-level so get_type_hints() resolves them)
# ---------------------------------------------------------------------------


class InferenceRequest(BaseModel):
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    # Caller's node_id — checked against trusted_peers allowlist when non-empty
    caller_node_id: str = ""


class InferenceResponse(BaseModel):
    job_id: str
    text: str
    latency_ms: float
    model_name: str


class ConfigPatch(BaseModel):
    max_requests_per_minute: int | None = Field(default=None, ge=1)
    max_concurrent_tasks: int | None = Field(default=None, ge=0)
    log_level: str | None = None
    min_peers: int | None = Field(default=None, ge=0)
    rate_limit_enabled: bool | None = None
    inference_timeout_s: float | None = Field(default=None, gt=0)
    price_per_gpu_second: float | None = Field(default=None, gt=0)


# ---------------------------------------------------------------------------
# Shared application state
# ---------------------------------------------------------------------------


class AppState:
    dht: Any = None
    hardware: HardwareProfile | None = None
    model: Any = None
    tokenizer: Any = None
    dispatcher: Dispatcher | None = None
    rate_limiter: RateLimiter | None = None
    active_tasks: int = 0
    max_concurrent_tasks: int = 0  # 0 = unlimited; updated from cfg at startup
    start_time: float = 0.0
    api_url: str = ""
    remote_peers: list[dict[str, Any]] = []
    shutdown_event: asyncio.Event | None = None
    # Readiness: set to "loading" → "ready" → "error:<msg>"
    readiness: str = "starting"
    # Live-patchable min_peers (mirrors cfg.min_peers at startup)
    min_peers: int = 0
    # Live-patchable inference timeout in seconds (mirrors cfg.inference_timeout_s at startup)
    inference_timeout_s: float = 30.0
    # Live-patchable price per GPU-second for credits (mirrors cfg.price_per_gpu_second at startup)
    price_per_gpu_second: float = 0.001
    # Ring buffer: last 100 completed inference jobs (newest last)
    inference_history: Any = None
    # Shard execution counters (updated by POST /shard)
    shard_count: int = 0
    shard_total_latency_ms: float = 0.0
    # Ring buffer: last 50 completed shard executions (newest last)
    shard_history: Any = None


_state = AppState()
_state.inference_history = deque(maxlen=100)
_state.shard_history = deque(maxlen=50)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    cfg = get_settings()
    cfg.ensure_dirs()
    init_ledger(cfg.db_path)

    _state.start_time = time.time()
    _state.hardware = get_hardware_profile()

    logger.info("Starting DSCP daemon | node_id=%s", cfg.node_id)
    logger.info("Hardware: %s", _state.hardware)

    _state.rate_limiter = RateLimiter(cfg.max_requests_per_minute)
    _state.max_concurrent_tasks = cfg.max_concurrent_tasks
    _state.min_peers = cfg.min_peers
    _state.inference_timeout_s = cfg.inference_timeout_s
    _state.price_per_gpu_second = cfg.price_per_gpu_second
    # Never advertise 0.0.0.0 — it resolves to the *caller's* own loopback,
    # so remote peers would proxy inference back into themselves.
    _state.api_url = cfg.advertise_url or f"http://{socket.gethostname()}:{cfg.api_port}"
    _state.shutdown_event = asyncio.Event()

    role = "peer" if cfg.bootstrap_peers else "bootstrap"
    # A multiaddr without /p2p/<PeerID> cannot join a Hivemind DHT; it fails
    # silently and the node looks healthy while being alone in the swarm.
    bad_maddrs = [m for m in cfg.bootstrap_peers if "/p2p/" not in m]
    if bad_maddrs:
        logger.error(
            "DSCP_BOOTSTRAP_PEERS entries missing /p2p/<PeerID> — DHT join will fail: %s. "
            "Get the correct value from the bootstrap node: "
            "curl -s <bootstrap>:8000/dht/info  (or run scripts/bootstrap-maddr.sh)",
            bad_maddrs,
        )
    _state.dht = await create_dht_node(
        cfg.bootstrap_peers,
        cfg.port,
        role,
        identity_path=str(cfg.dht_identity_path) if cfg.dht_identity_path else None,
    )
    start_heartbeat(_state.dht, cfg.node_id, api_url=_state.api_url, network_id=cfg.network_id)

    _state.dispatcher = Dispatcher()
    if os.getenv("DSCP_LOAD_MODEL", "1") != "0":
        _state.readiness = "loading"
        try:
            from daemon.models.loader import load_quantized_model

            _state.model, _state.tokenizer = load_quantized_model(
                model_name=cfg.model_name,
                quantization=cfg.quantization,
                cache_dir=cfg.model_cache_dir,
            )
            if cfg.min_peers > 0:
                _state.readiness = "waiting-for-peers"
                logger.info(
                    "Model loaded; waiting for %d peer(s) before accepting requests", cfg.min_peers
                )
            else:
                _state.readiness = "ready"
        except Exception as exc:
            _state.readiness = f"error:{exc}"
            logger.error("Model load failed: %s", exc)
    else:
        _state.readiness = "ready"

    peer_refresh_task = asyncio.create_task(
        _peer_refresh_loop(cfg.node_id, cfg.network_id, cfg.trusted_peers or None, cfg.min_peers)
    )

    yield

    peer_refresh_task.cancel()
    with suppress(asyncio.CancelledError):
        await peer_refresh_task

    logger.info("Shutting down DSCP daemon...")
    if _state.dispatcher is not None:
        await _state.dispatcher.aclose()
    if _state.dht:
        _state.dht.shutdown()


# ---------------------------------------------------------------------------
# Background peer discovery refresh
# ---------------------------------------------------------------------------


async def _peer_refresh_loop(
    local_node_id: str,
    network_id: str,
    trusted_peers: list[str] | None,
    min_peers: int = 0,
) -> None:
    """Refresh _state.remote_peers from DHT directory every 30 seconds."""
    while True:
        await asyncio.sleep(_PEER_REFRESH_INTERVAL)
        if _state.dht is None:
            continue
        try:
            discovered = await discover_peers(
                _state.dht, trusted_peers=trusted_peers, network_id=network_id
            )
            _state.remote_peers = [
                p for p in discovered if p.get("node_id") != local_node_id and p.get("api_url")
            ]
            if _state.remote_peers:
                logger.info("Peer discovery: %d remote peer(s) available", len(_state.remote_peers))
            # Unblock inference when min_peers threshold is met (reads _state for live-patch support)
            effective_min = _state.min_peers
            if (
                effective_min > 0
                and _state.readiness == "waiting-for-peers"
                and len(_state.remote_peers) >= effective_min
            ):
                _state.readiness = "ready"
                logger.info(
                    "Min peers reached (%d/%d) — node is now ready",
                    len(_state.remote_peers),
                    effective_min,
                )
        except Exception as exc:
            logger.warning("Peer refresh error: %s", exc)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    cfg = get_settings()
    app = FastAPI(title="DSCP Daemon", version="0.1.0", lifespan=lifespan)

    # Orchestrator surface (worker registration, heartbeats, job queue) lives in
    # its own module. This file is already 3200 lines of the inference-era API.
    from daemon.api.artefact import router as artefact_router
    from daemon.api.corpus import router as corpus_router
    from daemon.api.datasets import router as datasets_router
    from daemon.api.devices import router as devices_router
    from daemon.api.handover import router as handover_router
    from daemon.api.orchestrator import router as orchestrator_router
    from daemon.api.release import router as release_router
    from daemon.api.replica import router as replica_router
    from daemon.api.sync import router as sync_router

    # Versioned prefix: this surface is new, nothing depends on it yet, and it
    # is the one external programs (the Rust worker, a CLI) will build against.
    app.include_router(orchestrator_router, prefix="/api/v1", tags=["orchestrator"])
    app.include_router(corpus_router, prefix="/api/v1", tags=["corpus"])
    app.include_router(replica_router, prefix="/api/v1", tags=["replica"])
    app.include_router(handover_router, prefix="/api/v1", tags=["handover"])
    app.include_router(devices_router, prefix="/api/v1", tags=["devices"])
    app.include_router(sync_router, prefix="/api/v1", tags=["sync"])
    app.include_router(artefact_router, prefix="/api/v1", tags=["artefact"])
    app.include_router(datasets_router, prefix="/api/v1", tags=["datasets"])
    app.include_router(release_router, prefix="/api/v1", tags=["release"])
    # OpenAI's paths, at the root where every client expects them (Q2).
    from daemon.api.openai import router as openai_router

    app.include_router(openai_router, tags=["openai"])

    # The campus model mirror (#34), at its own prefix rather than the root.
    # Its file route ends in a greedy `{filename:path}`; at the root that would
    # sit in front of every route registered after it. Registered last as well,
    # so that even within its own prefix it cannot shadow anything.
    from daemon.api.mirror import mirror_router

    app.include_router(mirror_router, prefix="/mirror", tags=["mirror"])

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next: Any) -> Any:
        req_id = request.headers.get("X-Request-ID") or str(uuid4())[:8]
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.exception_handler(Exception)
    async def _global_handler(request: Any, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    # ── Routes ──────────────────────────────────────────────────────────────

    @app.get("/version")
    async def version(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """Machine-readable build info: version, Python version, git commit, API endpoint count."""
        import platform as _platform
        import subprocess
        import sys as _sys
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        except Exception:
            git_commit = "unknown"
        uptime = round(time.time() - _state.start_time, 2) if _state.start_time else 0.0
        return {
            "version": _VERSION,
            "python": _sys.version.split()[0],
            "git_commit": git_commit,
            "api_endpoints": len([r for r in app.routes if hasattr(r, "methods")]),
            "uptime_seconds": uptime,
            "node_id": cfg.node_id,
            "platform": _platform.system(),
            "arch": _platform.machine(),
        }

    @app.get("/ready")
    async def ready() -> JSONResponse:
        """Kubernetes-style readiness probe. Returns 200 only when model is loaded."""
        state = _state.readiness
        if state == "ready":
            return JSONResponse({"status": "ready"})
        if state.startswith("error:"):
            return JSONResponse({"status": state}, status_code=503)
        # "starting" or "loading"
        return JSONResponse({"status": state}, status_code=503)

    class HealthResponse(BaseModel):
        node_id: str
        version: str
        uptime_seconds: float
        role: str
        network_id: str
        model_loaded: bool
        readiness: str
        peer_count: int
        active_tasks: int
        shard_count: int
        inference_history_count: int
        avg_inference_latency_ms: float | None
        inference_p50_latency_ms: float | None
        inference_p99_latency_ms: float | None
        shard_avg_latency_ms: float | None
        shard_p50_latency_ms: float | None
        shard_p99_latency_ms: float | None
        inference_timeout_s: float
        tracker_node_count: int
        min_peers: int
        spot_check_pass_rate: float | None
        hardware: HardwareProfile

    @app.get("/health", response_model=HealthResponse)
    async def health(cfg: Settings = Depends(get_settings)) -> HealthResponse:
        peer_count = len(_state.dht.get_visible_maddrs()) if _state.dht else 0
        tracker_count = len(_state.dispatcher.tracker.dump()) if _state.dispatcher else 0
        infer_lats = sorted(j["latency_ms"] for j in _state.inference_history if "latency_ms" in j)
        _il = len(infer_lats)
        avg_infer = round(sum(infer_lats) / _il, 1) if _il else None
        infer_p50 = round(infer_lats[min(int(_il * 0.50), _il - 1)], 1) if _il else None
        infer_p99 = round(infer_lats[min(int(_il * 0.99), _il - 1)], 1) if _il else None
        shard_lats = sorted(s["latency_ms"] for s in _state.shard_history if "latency_ms" in s)
        _sl = len(shard_lats)
        shard_avg = round(sum(shard_lats) / _sl, 1) if _sl else None
        shard_p50 = round(shard_lats[min(int(_sl * 0.50), _sl - 1)], 1) if _sl else None
        shard_p99 = round(shard_lats[min(int(_sl * 0.99), _sl - 1)], 1) if _sl else None
        sc_pass = sum(1 for j in _state.inference_history if j.get("spot_check_passed") is True)
        sc_fail = sum(1 for j in _state.inference_history if j.get("spot_check_passed") is False)
        sc_total = sc_pass + sc_fail
        spot_rate = round(sc_pass / sc_total, 4) if sc_total else None
        return HealthResponse(
            node_id=cfg.node_id,
            version=_VERSION,
            uptime_seconds=round(time.time() - _state.start_time, 1),
            role="bootstrap" if not cfg.bootstrap_peers else "peer",
            network_id=cfg.network_id,
            model_loaded=_state.model is not None,
            readiness=_state.readiness,
            peer_count=peer_count,
            active_tasks=_state.active_tasks,
            shard_count=_state.shard_count,
            inference_history_count=len(_state.inference_history),
            avg_inference_latency_ms=avg_infer,
            inference_p50_latency_ms=infer_p50,
            inference_p99_latency_ms=infer_p99,
            shard_avg_latency_ms=shard_avg,
            shard_p50_latency_ms=shard_p50,
            shard_p99_latency_ms=shard_p99,
            inference_timeout_s=_state.inference_timeout_s,
            tracker_node_count=tracker_count,
            min_peers=_state.min_peers,
            spot_check_pass_rate=spot_rate,
            hardware=_state.hardware or get_hardware_profile(),
        )

    class MetricsResponse(BaseModel):
        gpu_utilization_pct: float
        vram_used_gb: float
        vram_free_gb: float
        vram_total_gb: float
        cpu_utilization_pct: float
        cpu_cores: int
        ram_used_gb: float
        ram_total_gb: float
        active_tasks: int
        total_tasks: int
        total_credits: float
        readiness: str
        shard_count: int
        inference_history_count: int
        min_peers: int
        inference_timeout_s: float
        inference_p50_latency_ms: float | None
        inference_p99_latency_ms: float | None
        shard_p50_latency_ms: float | None
        shard_p99_latency_ms: float | None
        spot_check_pass_rate: float | None

    @app.get("/metrics", response_model=MetricsResponse)
    async def metrics(cfg: Settings = Depends(get_settings)) -> MetricsResponse:
        hw = refresh_gpu_stats(_state.hardware or get_hardware_profile())
        _state.hardware = hw
        m_lats = sorted(j["latency_ms"] for j in _state.inference_history if "latency_ms" in j)
        _ml = len(m_lats)
        m_p50 = round(m_lats[min(int(_ml * 0.50), _ml - 1)], 1) if _ml else None
        m_p99 = round(m_lats[min(int(_ml * 0.99), _ml - 1)], 1) if _ml else None
        s_lats = sorted(s["latency_ms"] for s in _state.shard_history if "latency_ms" in s)
        _ms = len(s_lats)
        s_p50 = round(s_lats[min(int(_ms * 0.50), _ms - 1)], 1) if _ms else None
        s_p99 = round(s_lats[min(int(_ms * 0.99), _ms - 1)], 1) if _ms else None
        m_sc_pass = sum(1 for j in _state.inference_history if j.get("spot_check_passed") is True)
        m_sc_fail = sum(1 for j in _state.inference_history if j.get("spot_check_passed") is False)
        m_sc_total = m_sc_pass + m_sc_fail
        m_spot_rate = round(m_sc_pass / m_sc_total, 4) if m_sc_total else None
        return MetricsResponse(
            gpu_utilization_pct=hw.gpu_utilization_pct,
            vram_used_gb=round(hw.vram_total_gb - hw.vram_free_gb, 2),
            vram_free_gb=hw.vram_free_gb,
            vram_total_gb=hw.vram_total_gb,
            cpu_utilization_pct=hw.cpu_utilization_pct,
            cpu_cores=hw.cpu_cores,
            ram_used_gb=round(hw.ram_total_gb - hw.ram_free_gb, 2),
            ram_total_gb=hw.ram_total_gb,
            active_tasks=_state.active_tasks,
            total_tasks=get_task_count(cfg.db_path),
            total_credits=get_total_credits(cfg.db_path),
            readiness=_state.readiness,
            shard_count=_state.shard_count,
            inference_history_count=len(_state.inference_history),
            min_peers=_state.min_peers,
            inference_timeout_s=_state.inference_timeout_s,
            inference_p50_latency_ms=m_p50,
            inference_p99_latency_ms=m_p99,
            shard_p50_latency_ms=s_p50,
            shard_p99_latency_ms=s_p99,
            spot_check_pass_rate=m_spot_rate,
        )

    @app.get("/metrics/prometheus")
    async def metrics_prometheus(cfg: Settings = Depends(get_settings)) -> Any:
        """Prometheus text exposition format for scraping by Prometheus/Grafana."""
        from fastapi.responses import PlainTextResponse

        hw = refresh_gpu_stats(_state.hardware or get_hardware_profile())
        _state.hardware = hw
        vram_used = round(hw.vram_total_gb - hw.vram_free_gb, 3)
        ram_used = round(hw.ram_total_gb - hw.ram_free_gb, 3)
        total_credits = get_total_credits(cfg.db_path)
        total_tasks = get_task_count(cfg.db_path)
        uptime = round(time.time() - _state.start_time, 1)

        lines = [
            "# HELP dscp_gpu_utilization_pct GPU utilization percentage",
            "# TYPE dscp_gpu_utilization_pct gauge",
            f"dscp_gpu_utilization_pct {hw.gpu_utilization_pct}",
            "# HELP dscp_vram_used_gb VRAM used in GB",
            "# TYPE dscp_vram_used_gb gauge",
            f"dscp_vram_used_gb {vram_used}",
            "# HELP dscp_vram_free_gb VRAM free in GB",
            "# TYPE dscp_vram_free_gb gauge",
            f"dscp_vram_free_gb {hw.vram_free_gb}",
            "# HELP dscp_vram_total_gb VRAM total in GB",
            "# TYPE dscp_vram_total_gb gauge",
            f"dscp_vram_total_gb {hw.vram_total_gb}",
            "# HELP dscp_cpu_utilization_pct CPU utilization percentage",
            "# TYPE dscp_cpu_utilization_pct gauge",
            f"dscp_cpu_utilization_pct {hw.cpu_utilization_pct}",
            "# HELP dscp_ram_used_gb RAM used in GB",
            "# TYPE dscp_ram_used_gb gauge",
            f"dscp_ram_used_gb {ram_used}",
            "# HELP dscp_active_tasks Current in-flight inference tasks",
            "# TYPE dscp_active_tasks gauge",
            f"dscp_active_tasks {_state.active_tasks}",
            "# HELP dscp_total_tasks Total inference tasks completed",
            "# TYPE dscp_total_tasks counter",
            f"dscp_total_tasks {total_tasks}",
            "# HELP dscp_total_credits DSCP credits earned",
            "# TYPE dscp_total_credits counter",
            f"dscp_total_credits {total_credits}",
            "# HELP dscp_uptime_seconds Node uptime in seconds",
            "# TYPE dscp_uptime_seconds counter",
            f"dscp_uptime_seconds {uptime}",
            "# HELP dscp_shards_served_total Total shard requests served as pipeline worker",
            "# TYPE dscp_shards_served_total counter",
            f"dscp_shards_served_total {_state.shard_count}",
            "# HELP dscp_inference_history_count Jobs in the inference ring buffer",
            "# TYPE dscp_inference_history_count gauge",
            f"dscp_inference_history_count {len(_state.inference_history)}",
            "# HELP dscp_peer_count Current DHT peer count",
            "# TYPE dscp_peer_count gauge",
            f"dscp_peer_count {len(_state.remote_peers)}",
            "# HELP dscp_tracker_node_count Nodes with routing history in PeerTracker",
            "# TYPE dscp_tracker_node_count gauge",
            f"dscp_tracker_node_count {len(_state.dispatcher.tracker.dump()) if _state.dispatcher else 0}",
        ]
        # Latency analytics from ring buffer (always-on: 0 when empty)
        hist_latencies = sorted(
            j["latency_ms"] for j in _state.inference_history if "latency_ms" in j
        )
        _n = len(hist_latencies)
        avg_latency = round(sum(hist_latencies) / _n, 1) if _n else 0.0
        rl_enabled_int = 1 if _state.rate_limiter is not None else 0
        readiness_int = 1 if _state.readiness == "ready" else 0
        active_callers_count = len(_state.rate_limiter.all_callers()) if _state.rate_limiter is not None else 0
        shard_lats_sorted = sorted(s["latency_ms"] for s in _state.shard_history if "latency_ms" in s)
        _sn = len(shard_lats_sorted)
        shard_avg_latency = round(sum(shard_lats_sorted) / _sn, 1) if _sn else 0.0
        lines += [
            "# HELP dscp_min_peers Live min_peers config value",
            "# TYPE dscp_min_peers gauge",
            f"dscp_min_peers {_state.min_peers}",
            "# HELP dscp_max_concurrent_tasks Live max_concurrent_tasks config value (0=unlimited)",
            "# TYPE dscp_max_concurrent_tasks gauge",
            f"dscp_max_concurrent_tasks {_state.max_concurrent_tasks}",
            "# HELP dscp_price_per_gpu_second Live price per GPU-second for credits",
            "# TYPE dscp_price_per_gpu_second gauge",
            f"dscp_price_per_gpu_second {_state.price_per_gpu_second}",
            "# HELP dscp_inference_timeout_s Live inference timeout in seconds",
            "# TYPE dscp_inference_timeout_s gauge",
            f"dscp_inference_timeout_s {_state.inference_timeout_s}",
            "# HELP dscp_rate_limit_enabled 1 if rate limiting is active, 0 if disabled",
            "# TYPE dscp_rate_limit_enabled gauge",
            f"dscp_rate_limit_enabled {rl_enabled_int}",
            "# HELP dscp_readiness 1 if node is ready (model loaded + peers met), 0 otherwise",
            "# TYPE dscp_readiness gauge",
            f"dscp_readiness {readiness_int}",
            "# HELP dscp_active_callers Active callers tracked by rate limiter (0 when rate limiting disabled)",
            "# TYPE dscp_active_callers gauge",
            f"dscp_active_callers {active_callers_count}",
            "# HELP dscp_inference_avg_latency_ms Mean inference latency over ring buffer (0 when empty)",
            "# TYPE dscp_inference_avg_latency_ms gauge",
            f"dscp_inference_avg_latency_ms {avg_latency}",
            "# HELP dscp_shard_avg_latency_ms Mean shard execution latency over ring buffer (0 when empty)",
            "# TYPE dscp_shard_avg_latency_ms gauge",
            f"dscp_shard_avg_latency_ms {shard_avg_latency}",
            "# HELP dscp_shard_history_count Shards in the shard ring buffer",
            "# TYPE dscp_shard_history_count gauge",
            f"dscp_shard_history_count {len(_state.shard_history)}",
        ]
        if hist_latencies:
            p50_val = hist_latencies[min(int(_n * 0.50), _n - 1)]
            p95_val = hist_latencies[min(int(_n * 0.95), _n - 1)]
            p99_val = hist_latencies[min(int(_n * 0.99), _n - 1)]
            lines += [
                "# HELP dscp_inference_p50_latency_ms 50th-percentile inference latency (ring buffer)",
                "# TYPE dscp_inference_p50_latency_ms gauge",
                f"dscp_inference_p50_latency_ms {round(p50_val, 1)}",
                "# HELP dscp_inference_p95_latency_ms 95th-percentile inference latency (ring buffer)",
                "# TYPE dscp_inference_p95_latency_ms gauge",
                f"dscp_inference_p95_latency_ms {round(p95_val, 1)}",
                "# HELP dscp_inference_p99_latency_ms 99th-percentile inference latency (ring buffer)",
                "# TYPE dscp_inference_p99_latency_ms gauge",
                f"dscp_inference_p99_latency_ms {round(p99_val, 1)}",
                "# HELP dscp_inference_min_latency_ms Minimum inference latency in ring buffer",
                "# TYPE dscp_inference_min_latency_ms gauge",
                f"dscp_inference_min_latency_ms {round(hist_latencies[0], 1)}",
                "# HELP dscp_inference_max_latency_ms Maximum inference latency in ring buffer",
                "# TYPE dscp_inference_max_latency_ms gauge",
                f"dscp_inference_max_latency_ms {round(hist_latencies[-1], 1)}",
            ]
        if shard_lats_sorted:
            shard_p50 = shard_lats_sorted[min(int(_sn * 0.50), _sn - 1)]
            shard_p95 = shard_lats_sorted[min(int(_sn * 0.95), _sn - 1)]
            shard_p99 = shard_lats_sorted[min(int(_sn * 0.99), _sn - 1)]
            lines += [
                "# HELP dscp_shard_p50_latency_ms 50th-percentile shard execution latency (ring buffer)",
                "# TYPE dscp_shard_p50_latency_ms gauge",
                f"dscp_shard_p50_latency_ms {round(shard_p50, 1)}",
                "# HELP dscp_shard_p95_latency_ms 95th-percentile shard execution latency (ring buffer)",
                "# TYPE dscp_shard_p95_latency_ms gauge",
                f"dscp_shard_p95_latency_ms {round(shard_p95, 1)}",
                "# HELP dscp_shard_p99_latency_ms 99th-percentile shard execution latency (ring buffer)",
                "# TYPE dscp_shard_p99_latency_ms gauge",
                f"dscp_shard_p99_latency_ms {round(shard_p99, 1)}",
                "# HELP dscp_shard_min_latency_ms Minimum shard execution latency in ring buffer",
                "# TYPE dscp_shard_min_latency_ms gauge",
                f"dscp_shard_min_latency_ms {round(shard_lats_sorted[0], 1)}",
                "# HELP dscp_shard_max_latency_ms Maximum shard execution latency in ring buffer",
                "# TYPE dscp_shard_max_latency_ms gauge",
                f"dscp_shard_max_latency_ms {round(shard_lats_sorted[-1], 1)}",
            ]
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.get("/peers")
    async def peers(cfg: Settings = Depends(get_settings), min_vram: float | None = None, max_latency: float | None = None, max_failures: int | None = None, min_reliability: float | None = None, sort: str = "routing_score") -> dict[str, Any]:
        peer_list = (
            await discover_peers(
                _state.dht,
                trusted_peers=cfg.trusted_peers or None,
                network_id=cfg.network_id,
            )
            if _state.dht
            else []
        )
        # Annotate each peer with routing score + tracker diagnostics
        if _state.dispatcher is not None:
            tracker = _state.dispatcher.tracker
            tracker_by_id = {d["node_id"]: d for d in tracker.dump()}
            for p in peer_list:
                nid = p.get("node_id", "")
                p["routing_score"] = round(tracker.score(p), 3)
                if nid in tracker_by_id:
                    td = tracker_by_id[nid]
                    p["failures"] = td["failures"]
                    p["avg_latency_ms"] = td["avg_latency_ms"]
                    p["reliability"] = td["reliability"]
        if min_vram is not None:
            peer_list = [p for p in peer_list if (p.get("vram_free_gb") or 0.0) >= min_vram]
        if max_latency is not None:
            peer_list = [p for p in peer_list if p.get("avg_latency_ms") is not None and p["avg_latency_ms"] <= max_latency]
        if max_failures is not None:
            peer_list = [p for p in peer_list if (p.get("failures") or 0) <= max_failures]
        if min_reliability is not None:
            peer_list = [p for p in peer_list if (p.get("reliability") or 0.0) >= min_reliability]
        if sort not in ("routing_score", "vram", "latency"):
            raise HTTPException(status_code=422, detail="sort must be one of: routing_score, vram, latency")
        if sort == "routing_score":
            peer_list = sorted(peer_list, key=lambda p: p.get("routing_score") or 0.0, reverse=True)
        elif sort == "vram":
            peer_list = sorted(peer_list, key=lambda p: p.get("vram_free_gb") or 0.0, reverse=True)
        elif sort == "latency":
            peer_list = sorted(peer_list, key=lambda p: p.get("avg_latency_ms") or float("inf"))
        return {"count": len(peer_list), "peers": peer_list}

    @app.get("/peers/summary")
    async def peers_summary(degraded_threshold: float = 0.8) -> dict[str, Any]:
        """Compact swarm health summary: count, avg vram, best/worst routing-score peer, degraded count.
        ?degraded_threshold=R marks peers with reliability < R as degraded (default 0.8)."""
        peers = list(_state.remote_peers)
        peer_count = len(peers)
        vram_vals: list[float] = [p["vram_free_gb"] for p in peers if p.get("vram_free_gb") is not None]
        avg_vram = round(sum(vram_vals) / len(vram_vals), 2) if vram_vals else None
        total_vram_free = round(sum(vram_vals), 2) if vram_vals else None
        vram_total_vals: list[float] = [p["vram_total_gb"] for p in peers if p.get("vram_total_gb") is not None]
        avg_vram_total = round(sum(vram_total_vals) / len(vram_total_vals), 2) if vram_total_vals else None
        best_peer: str | None = None
        worst_peer: str | None = None
        degraded_count = 0
        if _state.dispatcher is not None:
            tracker = _state.dispatcher.tracker
            tracker_data = {d["node_id"]: d for d in tracker.dump()}
            scored = []
            for p in peers:
                nid = p.get("node_id", "")
                score = round(tracker.score(p), 3)
                rel = (tracker_data.get(nid) or {}).get("reliability")
                scored.append({"node_id": nid, "score": score, "reliability": rel})
                if rel is not None and rel < degraded_threshold:
                    degraded_count += 1
            if scored:
                best_peer = max(scored, key=lambda x: x["score"])["node_id"]
                worst_peer = min(scored, key=lambda x: x["score"])["node_id"]
        return {
            "peer_count": peer_count,
            "avg_vram_free_gb": avg_vram,
            "total_vram_free_gb": total_vram_free,
            "avg_vram_total_gb": avg_vram_total,
            "best_peer": best_peer,
            "worst_peer": worst_peer,
            "degraded_count": degraded_count,
            "degraded_threshold": degraded_threshold,
        }

    @app.get("/peers/{node_id}")
    async def peer_by_id(node_id: str, cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """Return a single peer's info and routing score, or 404 if not found."""
        peer_list = (
            await discover_peers(
                _state.dht,
                trusted_peers=cfg.trusted_peers or None,
                network_id=cfg.network_id,
            )
            if _state.dht
            else []
        )
        peer = next((p for p in peer_list if p.get("node_id") == node_id), None)
        if peer is None:
            raise HTTPException(status_code=404, detail=f"Peer {node_id!r} not found")
        if _state.dispatcher is not None:
            tracker = _state.dispatcher.tracker
            peer["routing_score"] = round(tracker.score(peer), 3)
            tracker_by_id = {d["node_id"]: d for d in tracker.dump()}
            if node_id in tracker_by_id:
                td = tracker_by_id[node_id]
                peer["failures"] = td["failures"]
                peer["avg_latency_ms"] = td["avg_latency_ms"]
                peer["reliability"] = td["reliability"]
        return peer

    @app.delete("/peers/{node_id}")
    async def evict_peer(node_id: str, request: Request) -> dict[str, Any]:
        """Evict a peer from the routing tracker (removes latency/failure history).

        The peer may be re-discovered and re-scored on the next DHT refresh.
        """
        auth.require_operator(request)
        if _state.dispatcher is None:
            raise HTTPException(status_code=503, detail="Dispatcher not initialised")
        evicted = _state.dispatcher.tracker.evict(node_id)
        return {"node_id": node_id, "evicted": evicted}

    @app.get("/tracker/scores")
    async def tracker_scores(
        min_reliability: float | None = None,
        max_latency: float | None = None,
        max_failures: int | None = None,
        sort: str = "reliability",
    ) -> dict[str, Any]:
        """Return PeerTracker state. ?sort=reliability|latency|failures (default: reliability desc).
        Filters: ?min_reliability=R, ?max_latency=MS, ?max_failures=N."""
        if sort not in ("reliability", "latency", "failures"):
            raise HTTPException(status_code=422, detail="sort must be one of: reliability, latency, failures")
        if _state.dispatcher is None:
            return {"count": 0, "nodes": [], "best_node": None, "worst_node": None, "swarm_avg_latency_ms": None, "swarm_avg_reliability": None}
        rows = _state.dispatcher.tracker.dump()
        if min_reliability is not None:
            rows = [r for r in rows if (r.get("reliability") or 0.0) >= min_reliability]
        if max_latency is not None:
            rows = [r for r in rows if r.get("avg_latency_ms") is not None and r["avg_latency_ms"] <= max_latency]
        if max_failures is not None:
            rows = [r for r in rows if (r.get("failures") or 0) <= max_failures]
        if sort == "reliability":
            rows = sorted(rows, key=lambda r: r.get("reliability") or 0.0, reverse=True)
        elif sort == "latency":
            rows = sorted(rows, key=lambda r: r.get("avg_latency_ms") or float("inf"))
        elif sort == "failures":
            rows = sorted(rows, key=lambda r: r.get("failures") or 0, reverse=True)
        rel_rows = [r for r in rows if r.get("reliability") is not None]
        best_node = max(rel_rows, key=lambda r: r["reliability"])["node_id"] if rel_rows else None
        worst_node = min(rel_rows, key=lambda r: r["reliability"])["node_id"] if rel_rows else None
        lat_vals = [r["avg_latency_ms"] for r in rows if r.get("avg_latency_ms") is not None]
        swarm_avg_latency = round(sum(lat_vals) / len(lat_vals), 1) if lat_vals else None
        avg_rel_vals = [r["reliability"] for r in rel_rows]
        swarm_avg_reliability = round(sum(avg_rel_vals) / len(avg_rel_vals), 4) if avg_rel_vals else None
        return {
            "count": len(rows),
            "nodes": rows,
            "best_node": best_node,
            "worst_node": worst_node,
            "swarm_avg_latency_ms": swarm_avg_latency,
            "swarm_avg_reliability": swarm_avg_reliability,
        }

    from daemon.api.shard_stats import router as shard_stats_router

    app.include_router(shard_stats_router)

    @app.get("/diagnostics/minimal")
    async def diagnostics_minimal(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """Minimal diagnostics for low-overhead health polling (no DB calls, no ring buffer scans)."""
        effective_min = _state.min_peers
        net_ready = len(_state.remote_peers) >= effective_min if effective_min > 0 else True
        return {
            "readiness": _state.readiness,
            "active_tasks": _state.active_tasks,
            "peer_count": len(_state.remote_peers),
            "min_peers": effective_min,
            "network_ready": net_ready,
            "node_id": cfg.node_id,
            "shard_count": _state.shard_count,
            "inference_history_count": len(_state.inference_history),
        }

    @app.get("/diagnostics")
    async def diagnostics(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """Consolidated node diagnostics — single-call snapshot for monitoring."""
        uptime = round(time.time() - _state.start_time, 2) if _state.start_time else 0.0
        hist_count = len(_state.inference_history) if _state.inference_history else 0
        tracker_count = len(_state.dispatcher.tracker.dump()) if _state.dispatcher else 0
        infer_lats = sorted(j["latency_ms"] for j in _state.inference_history if "latency_ms" in j)
        _il = len(infer_lats)
        infer_avg = round(sum(infer_lats) / _il, 1) if _il else None
        infer_p50 = round(infer_lats[min(int(_il * 0.50), _il - 1)], 1) if _il else None
        infer_p95 = round(infer_lats[min(int(_il * 0.95), _il - 1)], 1) if _il else None
        infer_p99 = round(infer_lats[min(int(_il * 0.99), _il - 1)], 1) if _il else None
        infer_min = round(infer_lats[0], 1) if _il else None
        infer_max = round(infer_lats[-1], 1) if _il else None
        shard_lats = sorted(s["latency_ms"] for s in _state.shard_history if "latency_ms" in s)
        _sl = len(shard_lats)
        shard_avg = round(sum(shard_lats) / _sl, 1) if _sl else None
        shard_p50 = round(shard_lats[min(int(_sl * 0.50), _sl - 1)], 1) if _sl else None
        shard_p95 = round(shard_lats[min(int(_sl * 0.95), _sl - 1)], 1) if _sl else None
        shard_p99 = round(shard_lats[min(int(_sl * 0.99), _sl - 1)], 1) if _sl else None
        shard_min = round(shard_lats[0], 1) if _sl else None
        shard_max = round(shard_lats[-1], 1) if _sl else None
        rl_enabled = _state.rate_limiter is not None
        rl_max = _state.rate_limiter.max_requests if _state.rate_limiter else cfg.max_requests_per_minute
        active_callers = len(_state.rate_limiter.all_callers()) if _state.rate_limiter else 0
        sc_pass = sum(1 for j in _state.inference_history if j.get("spot_check_passed") is True)
        sc_fail = sum(1 for j in _state.inference_history if j.get("spot_check_passed") is False)
        sc_total = sc_pass + sc_fail
        spot_check_pass_rate = round(sc_pass / sc_total, 4) if sc_total else None
        max_ct = _state.max_concurrent_tasks
        active_tasks_pct = round(_state.active_tasks / max_ct * 100, 1) if max_ct > 0 else None
        diag_model_counts: dict[str, int] = {}
        for j in _state.inference_history:
            mn = j.get("model_name") or j.get("model") or "unknown"
            diag_model_counts[mn] = diag_model_counts.get(mn, 0) + 1
        diag_top_model = max(diag_model_counts, key=lambda m: diag_model_counts[m]) if diag_model_counts else None
        diag_caller_counts: dict[str, int] = {}
        for j in _state.inference_history:
            cid = j.get("caller_node_id") or "anonymous"
            diag_caller_counts[cid] = diag_caller_counts.get(cid, 0) + 1
        diag_top_caller = max(diag_caller_counts, key=lambda c: diag_caller_counts[c]) if diag_caller_counts else None
        diag_jobs_by_status: dict[str, int] = {"passed": 0, "failed": 0, "unchecked": 0}
        for j in _state.inference_history:
            v = j.get("spot_check_passed")
            sk = "passed" if v is True else "failed" if v is False else "unchecked"
            diag_jobs_by_status[sk] += 1
        return {
            "version": _VERSION,
            "node_id": cfg.node_id,
            "network_id": cfg.network_id,
            "role": "bootstrap" if not cfg.bootstrap_peers else "peer",
            "uptime_seconds": uptime,
            "readiness": _state.readiness,
            "model_loaded": _state.model is not None,
            "active_tasks": _state.active_tasks,
            "max_concurrent_tasks": _state.max_concurrent_tasks,
            "min_peers": _state.min_peers,
            "rate_limit_enabled": rl_enabled,
            "rate_limit_max": rl_max,
            "active_callers": active_callers,
            "peer_count": len(_state.remote_peers),
            "tracker_node_count": tracker_count,
            "shard_count": _state.shard_count,
            "inference_history_count": hist_count,
            "inference_avg_latency_ms": infer_avg,
            "inference_p50_latency_ms": infer_p50,
            "inference_p95_latency_ms": infer_p95,
            "inference_p99_latency_ms": infer_p99,
            "inference_min_latency_ms": infer_min,
            "inference_max_latency_ms": infer_max,
            "shard_recent_avg_latency_ms": shard_avg,
            "shard_p50_latency_ms": shard_p50,
            "shard_p95_latency_ms": shard_p95,
            "shard_p99_latency_ms": shard_p99,
            "shard_min_latency_ms": shard_min,
            "shard_max_latency_ms": shard_max,
            "inference_timeout_s": _state.inference_timeout_s,
            "spot_check_pass_rate": spot_check_pass_rate,
            "spot_check_count": sc_total,
            "model_count": len(diag_model_counts),
            "caller_count": len(diag_caller_counts),
            "active_tasks_pct": active_tasks_pct,
            "top_model": diag_top_model,
            "top_caller": diag_top_caller,
            "jobs_by_status": diag_jobs_by_status,
        }

    @app.get("/network/peers")
    async def network_peers(
        min_vram: float | None = None,
        sort: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Lightweight peer list from swarm view. No tracker enrichment.
        ?min_vram=N filters vram_free_gb >= N. ?sort=vram (desc). ?limit=N caps results."""
        if sort is not None and sort not in ("vram",):
            raise HTTPException(status_code=422, detail="sort must be 'vram'")
        peers = list(_state.remote_peers)
        if min_vram is not None:
            peers = [p for p in peers if (p.get("vram_free_gb") or 0.0) >= min_vram]
        if sort == "vram":
            peers = sorted(peers, key=lambda p: (p.get("vram_free_gb") or 0.0), reverse=True)
        if limit is not None:
            peers = peers[:max(1, limit)]
        return {"count": len(peers), "peers": peers}

    @app.get("/network/health")
    async def network_health() -> dict[str, Any]:
        """Single-call swarm health verdict: ok/degraded/offline.
        ok = ready + min_peers met. degraded = not ready but has peers. offline = no peers."""
        peer_count = len(_state.remote_peers)
        ready = _state.readiness == "ready"
        effective_min = _state.min_peers
        peers_met = peer_count >= effective_min if effective_min > 0 else True
        if ready and peers_met:
            status = "ok"
        elif peer_count > 0:
            status = "degraded"
        else:
            status = "offline"
        return {
            "status": status,
            "readiness": _state.readiness,
            "peer_count": peer_count,
            "min_peers": effective_min,
            "peers_met": peers_met,
        }

    @app.get("/network/summary")
    async def network_summary(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """Swarm-centric snapshot: peers, tracker scores, network readiness."""
        peers = list(_state.remote_peers)
        enriched: list[dict[str, Any]] = []
        if _state.dispatcher is not None:
            tracker = _state.dispatcher.tracker
            tracker_by_id = {d["node_id"]: d for d in tracker.dump()}
            for p in peers:
                nid = p.get("node_id", "")
                score = round(tracker.score(p), 3)
                td = tracker_by_id.get(nid, {})
                enriched.append({
                    "node_id": nid,
                    "routing_score": score,
                    "reliability": td.get("reliability"),
                    "avg_latency_ms": td.get("avg_latency_ms"),
                    "failures": td.get("failures"),
                    "vram_free_gb": p.get("vram_free_gb"),
                })
            enriched.sort(key=lambda x: x["routing_score"], reverse=True)
        else:
            enriched = [{"node_id": p.get("node_id", ""), "routing_score": 0.0} for p in peers]

        best = enriched[0]["node_id"] if enriched else None
        effective_min = _state.min_peers
        net_ready = len(peers) >= effective_min if effective_min > 0 else True
        lats = [e["avg_latency_ms"] for e in enriched if e.get("avg_latency_ms") is not None]
        rels = [e["reliability"] for e in enriched if e.get("reliability") is not None]
        swarm_avg_latency = round(sum(lats) / len(lats), 1) if lats else None
        swarm_avg_reliability = round(sum(rels) / len(rels), 4) if rels else None
        rel_peers = [(e["reliability"], e["node_id"]) for e in enriched if e.get("reliability") is not None]
        min_rel_peer = min(rel_peers, key=lambda x: x[0])[1] if rel_peers else None
        max_rel_peer = max(rel_peers, key=lambda x: x[0])[1] if rel_peers else None
        hist_lats = sorted(j["latency_ms"] for j in _state.inference_history if "latency_ms" in j)
        _hn = len(hist_lats)
        infer_p50 = round(hist_lats[min(int(_hn * 0.50), _hn - 1)], 1) if _hn else None
        infer_p95 = round(hist_lats[min(int(_hn * 0.95), _hn - 1)], 1) if _hn else None
        infer_p99 = round(hist_lats[min(int(_hn * 0.99), _hn - 1)], 1) if _hn else None
        infer_min = round(hist_lats[0], 1) if _hn else None
        infer_max = round(hist_lats[-1], 1) if _hn else None
        shard_lats = sorted(s["latency_ms"] for s in _state.shard_history if "latency_ms" in s)
        _sn = len(shard_lats)
        shard_p50 = round(shard_lats[min(int(_sn * 0.50), _sn - 1)], 1) if _sn else None
        shard_p95 = round(shard_lats[min(int(_sn * 0.95), _sn - 1)], 1) if _sn else None
        shard_p99 = round(shard_lats[min(int(_sn * 0.99), _sn - 1)], 1) if _sn else None
        shard_min = round(shard_lats[0], 1) if _sn else None
        shard_max = round(shard_lats[-1], 1) if _sn else None
        ns_vram_vals: list[float] = [p["vram_free_gb"] for p in peers if p.get("vram_free_gb") is not None]
        ns_total_vram_free = round(sum(ns_vram_vals), 2) if ns_vram_vals else None
        ns_sc_pass = sum(1 for j in _state.inference_history if j.get("spot_check_passed") is True)
        ns_sc_fail = sum(1 for j in _state.inference_history if j.get("spot_check_passed") is False)
        ns_sc_total = ns_sc_pass + ns_sc_fail
        ns_spot_rate = round(ns_sc_pass / ns_sc_total, 4) if ns_sc_total else None
        ns_model_counts: dict[str, int] = {}
        ns_caller_counts: dict[str, int] = {}
        for j in _state.inference_history:
            mn = j.get("model_name") or j.get("model") or "unknown"
            ns_model_counts[mn] = ns_model_counts.get(mn, 0) + 1
            cid = j.get("caller_node_id") or "anonymous"
            ns_caller_counts[cid] = ns_caller_counts.get(cid, 0) + 1
        ns_top_model = max(ns_model_counts, key=lambda m: ns_model_counts[m]) if ns_model_counts else None
        ns_top_caller = max(ns_caller_counts, key=lambda c: ns_caller_counts[c]) if ns_caller_counts else None
        ns_jobs_by_status: dict[str, int] = {"passed": 0, "failed": 0, "unchecked": 0}
        for j in _state.inference_history:
            v = j.get("spot_check_passed")
            sk = "passed" if v is True else "failed" if v is False else "unchecked"
            ns_jobs_by_status[sk] += 1
        return {
            "node_id": cfg.node_id,
            "network_id": cfg.network_id,
            "role": "bootstrap" if not cfg.bootstrap_peers else "peer",
            "peer_count": len(peers),
            "total_vram_free_gb": ns_total_vram_free,
            "min_peers": effective_min,
            "network_ready": net_ready,
            "best_peer": best,
            "swarm_avg_latency_ms": swarm_avg_latency,
            "swarm_avg_reliability": swarm_avg_reliability,
            "min_reliability_peer": min_rel_peer,
            "max_reliability_peer": max_rel_peer,
            "total_inference_jobs": len(_state.inference_history),
            "total_shards_served": _state.shard_count,
            "active_tasks": _state.active_tasks,
            "inference_p50_latency_ms": infer_p50,
            "inference_p95_latency_ms": infer_p95,
            "inference_p99_latency_ms": infer_p99,
            "inference_min_latency_ms": infer_min,
            "inference_max_latency_ms": infer_max,
            "shard_p50_latency_ms": shard_p50,
            "shard_p95_latency_ms": shard_p95,
            "shard_p99_latency_ms": shard_p99,
            "shard_min_latency_ms": shard_min,
            "shard_max_latency_ms": shard_max,
            "spot_check_pass_rate": ns_spot_rate,
            "top_model": ns_top_model,
            "top_caller": ns_top_caller,
            "model_count": len(ns_model_counts),
            "caller_count": len(ns_caller_counts),
            "jobs_by_status": ns_jobs_by_status,
            "peers": enriched,
        }

    from daemon.api.inference_stats import router as inference_stats_router

    app.include_router(inference_stats_router)

    @app.get("/dht/info")
    async def dht_info(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """DHT identity and reachable multiaddrs.

        Use this to build the ``/p2p/<PeerID>`` bootstrap multiaddr that peer
        nodes need in DSCP_BOOTSTRAP_PEERS.
        """
        if _state.dht is None:
            raise HTTPException(status_code=503, detail="DHT not started")
        try:
            peer_id = str(_state.dht.peer_id)
        except Exception:
            peer_id = ""
        try:
            maddrs = [str(a) for a in _state.dht.get_visible_maddrs()]
        except Exception:
            maddrs = []
        return {
            "peer_id": peer_id,
            "visible_maddrs": maddrs,
            "dht_port": cfg.port,
            "advertise_url": _state.api_url,
            "identity_persisted": cfg.dht_identity_path is not None,
            # Ready-to-paste value for a peer's DSCP_BOOTSTRAP_PEERS
            "bootstrap_multiaddr": (
                f"/dns4/{socket.gethostname()}/tcp/{cfg.port}/p2p/{peer_id}" if peer_id else ""
            ),
        }

    @app.post("/peers/refresh")
    async def peers_refresh(request: Request, cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """Force an immediate DHT peer discovery — does not wait for the 30s background loop."""
        auth.require_operator(request)
        if _state.dht is None:
            return {"count": 0, "previous_count": 0, "peers_updated": False}
        previous_count = len(_state.remote_peers)
        discovered = await discover_peers(
            _state.dht,
            trusted_peers=cfg.trusted_peers or None,
            network_id=cfg.network_id,
        )
        _state.remote_peers = [
            p for p in discovered if p.get("node_id") != cfg.node_id and p.get("api_url")
        ]
        return {"count": len(_state.remote_peers), "previous_count": previous_count, "peers_updated": True}

    @app.get("/models")
    async def models(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        from daemon.models.loader import SUPPORTED_MODELS

        model_list = []
        for name, info in SUPPORTED_MODELS.items():
            model_list.append(
                {
                    "name": name,
                    "total_layers": info["total_layers"],
                    "min_vram_gb": info["min_vram_gb"],
                    "bytes_per_layer_gb": info["bytes_per_layer_gb"],
                    "loaded": _state.model is not None and cfg.model_name == name,
                }
            )
        return {
            "configured": cfg.model_name,
            "loaded": _state.model is not None,
            "quantization": cfg.quantization,
            "models": model_list,
        }

    @app.get("/config")
    async def config(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """Return sanitized node configuration (no secrets, no private keys)."""
        rl_max = _state.rate_limiter.max_requests if _state.rate_limiter else cfg.max_requests_per_minute
        return {
            "node_id": cfg.node_id,
            "network_id": cfg.network_id,
            "api_port": cfg.api_port,
            "port": cfg.port,
            "model_name": cfg.model_name,
            "quantization": cfg.quantization,
            "max_vram_gb": cfg.max_vram_gb,
            "max_requests_per_minute": rl_max,
            "max_concurrent_tasks": _state.max_concurrent_tasks,
            "inference_timeout_s": _state.inference_timeout_s,
            "min_peers": _state.min_peers,
            "price_per_gpu_second": _state.price_per_gpu_second,
            "log_level": cfg.log_level,
            "trusted_peers_count": len(cfg.trusted_peers),
            "bootstrap_peers_count": len(cfg.bootstrap_peers),
        }

    @app.patch("/config")
    async def patch_config(
        patch: ConfigPatch, request: Request, cfg: Settings = Depends(get_settings),
    ) -> dict[str, Any]:
        """Live-update tunable node settings without restart."""
        auth.require_operator(request)
        if patch.max_requests_per_minute is not None:
            _state.rate_limiter = RateLimiter(patch.max_requests_per_minute)
            logger.info("rate_limiter updated to %d req/min", patch.max_requests_per_minute)
        if patch.rate_limit_enabled is not None:
            if patch.rate_limit_enabled and _state.rate_limiter is None:
                _state.rate_limiter = RateLimiter(cfg.max_requests_per_minute)
                logger.info("rate_limit_enabled: created limiter at %d req/min", cfg.max_requests_per_minute)
            elif not patch.rate_limit_enabled:
                _state.rate_limiter = None
                logger.info("rate_limit_enabled: rate limiting disabled")
        if patch.max_concurrent_tasks is not None:
            _state.max_concurrent_tasks = patch.max_concurrent_tasks
            logger.info("max_concurrent_tasks updated to %d", patch.max_concurrent_tasks)
        if patch.log_level is not None:
            level = logging.getLevelName(patch.log_level.upper())
            if not isinstance(level, int):
                raise HTTPException(status_code=422, detail=f"Invalid log_level: {patch.log_level!r}")
            logging.getLogger().setLevel(level)
            logger.info("log_level updated to %s", patch.log_level.upper())
        if patch.min_peers is not None:
            _state.min_peers = patch.min_peers
            logger.info("min_peers updated to %d", _state.min_peers)
        if patch.inference_timeout_s is not None:
            _state.inference_timeout_s = patch.inference_timeout_s
            logger.info("inference_timeout_s updated to %.1f", _state.inference_timeout_s)
        if patch.price_per_gpu_second is not None:
            _state.price_per_gpu_second = patch.price_per_gpu_second
            logger.info("price_per_gpu_second updated to %.6f", _state.price_per_gpu_second)

        rl_max = _state.rate_limiter.max_requests if _state.rate_limiter else cfg.max_requests_per_minute
        return {
            "rate_limit_enabled": _state.rate_limiter is not None,
            "max_requests_per_minute": rl_max,
            "max_concurrent_tasks": _state.max_concurrent_tasks,
            "min_peers": _state.min_peers,
            "log_level": logging.getLevelName(logging.getLogger().level),
            "inference_timeout_s": _state.inference_timeout_s,
            "price_per_gpu_second": _state.price_per_gpu_second,
        }

    @app.get("/config/schema")
    async def config_schema(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """JSON Schema of patchable config fields with bounds and live effective values."""
        rl_max = _state.rate_limiter.max_requests if _state.rate_limiter else cfg.max_requests_per_minute
        return {
            "fields": [
                {
                    "name": "max_requests_per_minute",
                    "type": "integer",
                    "minimum": 1,
                    "description": "Rate-limit window: max requests per 60s per caller",
                    "current": rl_max,
                },
                {
                    "name": "max_concurrent_tasks",
                    "type": "integer",
                    "minimum": 0,
                    "description": "Max in-flight inference tasks (0 = unlimited)",
                    "current": _state.max_concurrent_tasks,
                },
                {
                    "name": "min_peers",
                    "type": "integer",
                    "minimum": 0,
                    "description": "Min remote peers required before accepting inference requests (0 = no gate)",
                    "current": _state.min_peers,
                },
                {
                    "name": "log_level",
                    "type": "string",
                    "enum": ["DEBUG", "INFO", "WARNING", "ERROR"],
                    "description": "Daemon log verbosity",
                    "current": logging.getLevelName(logging.getLogger().level),
                },
                {
                    "name": "rate_limit_enabled",
                    "type": "boolean",
                    "description": "Enable or disable per-caller rate limiting (true = enforce, false = disable)",
                    "current": _state.rate_limiter is not None,
                },
                {
                    "name": "inference_timeout_s",
                    "type": "number",
                    "minimum": 0,
                    "description": "Per-request inference timeout in seconds (applies to /inference and /shard)",
                    "current": _state.inference_timeout_s,
                },
                {
                    "name": "price_per_gpu_second",
                    "type": "number",
                    "minimum": 0,
                    "description": "Credit price per GPU-second charged to callers (DSCP tokens)",
                    "current": _state.price_per_gpu_second,
                },
            ]
        }

    @app.get("/credits")
    async def credits(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        """Inference credit, in **GPU-seconds**. Not the training ledger.

        There are two credit systems in this process and they are in different
        units, which is a thing to state rather than leave to be discovered.
        This one meters `gpu_seconds * price_per_gpu_second` for the inference
        surface, and **D14 explicitly rejects that** as a basis for training:
        a node that joins a pipeline group and leaves mid-step has negative
        value, and per-second accrual pays exactly that behaviour.

        `GET /api/v1/credits` is the training ledger, metered in FLOPs of
        finished work, and it is the authority for anything a pool owes.
        """
        return {
            "node_id": cfg.node_id,
            "total_credits": get_total_credits(cfg.db_path),
            "price_per_gpu_second": _state.price_per_gpu_second,
            "statement": get_credit_statement(cfg.db_path),
            "by_caller": get_credits_by_caller(cfg.db_path),
            # Said in the payload, not only in the docs. A client that reads
            # this number and a client that reads /api/v1/credits are holding
            # quantities in different units, and nothing in either response
            # used to say so.
            "unit": "gpu_seconds",
            "surface": "inference",
            "superseded_by": "/api/v1/credits",
            "note": (
                "Inference-era accrual, in GPU-seconds. D14 meters training in "
                "FLOPs of finished work; see /api/v1/credits."
            ),
        }

    @app.post("/inference", response_model=InferenceResponse)
    async def inference(
        req: InferenceRequest,
        request: Request,
        response: Response,
        cfg: Settings = Depends(get_settings),
    ) -> InferenceResponse:
        # `caller_node_id` is whatever the body says, so it limits who is
        # served and proves nobody (D9).
        auth.require_operator(request)
        if cfg.trusted_peers and req.caller_node_id not in cfg.trusted_peers:
            raise HTTPException(status_code=403, detail="Caller not in trusted_peers allowlist")

        # Use caller_node_id for peers, IP for anonymous web callers
        client_ip = request.client.host if request.client else "unknown"
        rate_key = req.caller_node_id or f"ip:{client_ip}"
        rl_max = _state.rate_limiter.max_requests if _state.rate_limiter else cfg.max_requests_per_minute
        if _state.rate_limiter and not _state.rate_limiter.is_allowed(rate_key):
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: {rl_max} req/min per caller",
                headers={
                    "Retry-After": "60",
                    "X-RateLimit-Limit": str(rl_max),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": "60",
                },
            )

        rl_remaining = _state.rate_limiter.remaining(rate_key) if _state.rate_limiter else rl_max
        response.headers["X-RateLimit-Limit"] = str(rl_max)
        response.headers["X-RateLimit-Remaining"] = str(rl_remaining)
        response.headers["X-RateLimit-Reset"] = "60"

        if _state.readiness != "ready":
            raise HTTPException(
                status_code=503,
                detail=f"Node not ready: {_state.readiness}",
                headers={"Retry-After": "5"},
            )
        if _state.max_concurrent_tasks > 0 and _state.active_tasks >= _state.max_concurrent_tasks:
            raise HTTPException(
                status_code=503,
                detail=f"Server busy: {_state.active_tasks}/{_state.max_concurrent_tasks} tasks in flight",
                headers={"Retry-After": "10"},
            )
        if _state.dispatcher is None or _state.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        job = InferenceJob(
            job_id=str(uuid4()),
            prompt=req.prompt,
            model_name=req.model_name,
            max_tokens=req.max_tokens,
        )
        hw = _state.hardware or get_hardware_profile()
        local_peer: dict[str, object] = {
            "node_id": cfg.node_id,
            "vram_free_gb": hw.vram_free_gb,
            "api_url": _state.api_url,
        }
        peers: list[dict[str, object]] = [local_peer] + list(_state.remote_peers)

        _state.active_tasks += 1
        try:
            result = await asyncio.wait_for(
                _state.dispatcher.dispatch(
                    job,
                    _state.model,
                    _state.tokenizer,
                    peers,
                    local_node_id=cfg.node_id,
                ),
                timeout=_state.inference_timeout_s,
            )
        except TimeoutError:
            raise HTTPException(  # noqa: B904
                status_code=504,
                detail=f"Inference timeout after {_state.inference_timeout_s}s",
            )
        finally:
            _state.active_tasks -= 1

        record_task(
            task_type="inference",
            model_name=req.model_name,
            gpu_seconds=result.latency_ms / 1000.0,
            db_path=cfg.db_path,
            output_hash=result.output_hash or None,
            spot_check_passed=result.spot_check_passed,
            caller_node_id=req.caller_node_id or None,
            price_per_gpu_second=_state.price_per_gpu_second,
        )
        _state.inference_history.append(
            {
                "job_id": result.job_id,
                "model_name": req.model_name,
                "caller_node_id": req.caller_node_id or None,
                "latency_ms": result.latency_ms,
                "node_path": result.node_path,
                "output_hash": result.output_hash,
                "spot_check_passed": result.spot_check_passed,
                "completed_at": time.time(),
            }
        )
        return InferenceResponse(
            job_id=result.job_id,
            text=result.text,
            latency_ms=result.latency_ms,
            model_name=req.model_name,
        )

    @app.post("/inference/stream")
    async def inference_stream(
        req: InferenceRequest, request: Request, cfg: Settings = Depends(get_settings)
    ) -> StreamingResponse:
        """Stream inference tokens via Server-Sent Events.

        Each event: ``data: {"token": "...", "done": false}``
        Final event: ``data: {"token": "", "done": true, "latency_ms": ...}``
        """
        auth.require_operator(request)
        if cfg.trusted_peers and req.caller_node_id not in cfg.trusted_peers:
            raise HTTPException(status_code=403, detail="Caller not in trusted_peers allowlist")

        client_ip = request.client.host if request.client else "unknown"
        rate_key = req.caller_node_id or f"ip:{client_ip}"
        rl_max = _state.rate_limiter.max_requests if _state.rate_limiter else cfg.max_requests_per_minute
        if _state.rate_limiter and not _state.rate_limiter.is_allowed(rate_key):
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: {rl_max} req/min per caller",
                headers={
                    "Retry-After": "60",
                    "X-RateLimit-Limit": str(rl_max),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": "60",
                },
            )

        rl_remaining = _state.rate_limiter.remaining(rate_key) if _state.rate_limiter else rl_max

        if _state.readiness != "ready":
            raise HTTPException(
                status_code=503,
                detail=f"Node not ready: {_state.readiness}",
                headers={"Retry-After": "5"},
            )
        if _state.max_concurrent_tasks > 0 and _state.active_tasks >= _state.max_concurrent_tasks:
            raise HTTPException(
                status_code=503,
                detail=f"Server busy: {_state.active_tasks}/{_state.max_concurrent_tasks} tasks in flight",
                headers={"Retry-After": "10"},
            )
        if _state.dispatcher is None or _state.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        job = InferenceJob(
            job_id=str(uuid4()),
            prompt=req.prompt,
            model_name=req.model_name,
            max_tokens=req.max_tokens,
        )
        hw = _state.hardware or get_hardware_profile()
        local_peer: dict[str, object] = {
            "node_id": cfg.node_id,
            "vram_free_gb": hw.vram_free_gb,
            "api_url": _state.api_url,
        }
        peers: list[dict[str, object]] = [local_peer] + list(_state.remote_peers)
        t0 = time.time()

        async def _sse() -> AsyncGenerator[str, None]:
            _state.active_tasks += 1
            try:
                async for token in _state.dispatcher.dispatch_stream(  # type: ignore[union-attr]
                    job, _state.model, _state.tokenizer, peers, local_node_id=cfg.node_id
                ):
                    yield f"data: {json.dumps({'token': token, 'done': False})}\n\n"
            except Exception as exc:
                logger.error("SSE stream error job=%s: %s", job.job_id, exc)
                yield f"data: {json.dumps({'error': str(exc), 'done': True})}\n\n"
                return
            finally:
                _state.active_tasks -= 1

            latency_ms = round((time.time() - t0) * 1000, 1)
            _state.inference_history.append(
                {
                    "job_id": job.job_id,
                    "model_name": req.model_name,
                    "caller_node_id": req.caller_node_id or None,
                    "latency_ms": latency_ms,
                    "node_path": [],
                    "output_hash": None,
                    "spot_check_passed": None,
                    "completed_at": time.time(),
                    "streaming": True,
                }
            )
            yield f"data: {json.dumps({'token': '', 'done': True, 'latency_ms': latency_ms})}\n\n"

        return StreamingResponse(
            _sse(),
            media_type="text/event-stream",
            headers={
                "X-RateLimit-Limit": str(rl_max),
                "X-RateLimit-Remaining": str(rl_remaining),
                "X-RateLimit-Reset": "60",
            },
        )

    @app.post("/shard", response_model=TaskResult)
    async def shard(
        req: TaskRequest, request: Request, cfg: Settings = Depends(get_settings)
    ) -> TaskResult:
        """Execute a layer-range forward pass and return encoded activations.

        Called by peer nodes during pipeline-parallel inference. Runs layers
        [layer_start, layer_end) of the loaded model on the given input tensor.
        """
        auth.require_operator(request)
        if cfg.trusted_peers and req.caller_node_id not in cfg.trusted_peers:
            raise HTTPException(status_code=403, detail="Caller not in trusted_peers allowlist")

        client_ip = request.client.host if request.client else "unknown"
        rate_key = req.caller_node_id or f"ip:{client_ip}"
        rl_max = _state.rate_limiter.max_requests if _state.rate_limiter else cfg.max_requests_per_minute
        if _state.rate_limiter and not _state.rate_limiter.is_allowed(rate_key):
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: {rl_max} req/min per caller",
                headers={
                    "Retry-After": "60",
                    "X-RateLimit-Limit": str(rl_max),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": "60",
                },
            )

        if _state.max_concurrent_tasks > 0 and _state.active_tasks >= _state.max_concurrent_tasks:
            raise HTTPException(
                status_code=503,
                detail=f"Server busy: {_state.active_tasks}/{_state.max_concurrent_tasks} tasks in flight",
                headers={"Retry-After": "10"},
            )

        if _state.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        _state.active_tasks += 1
        t_shard = time.time()
        try:
            result = await asyncio.wait_for(
                run_shard(req, _state.model, cfg.node_id),
                timeout=_state.inference_timeout_s,
            )
        except TimeoutError:
            raise HTTPException(  # noqa: B904
                status_code=504,
                detail=f"Shard timeout after {_state.inference_timeout_s}s",
            )
        finally:
            _state.active_tasks -= 1

        elapsed_ms = (time.time() - t_shard) * 1000
        _state.shard_count += 1
        _state.shard_total_latency_ms += elapsed_ms
        _state.shard_history.append(
            {
                "shard_id": str(uuid4()),
                "caller_node_id": req.caller_node_id or None,
                "model_name": req.model_name,
                "layer_start": req.layer_start,
                "layer_end": req.layer_end,
                "latency_ms": round(elapsed_ms, 1),
                "completed_at": time.time(),
            }
        )
        return result

    @app.get("/live")
    async def live() -> JSONResponse:
        """Kubernetes-style liveness probe. Always 200 while the process is up."""
        return JSONResponse({"status": "alive"})

    @app.post("/node/stop")
    async def stop_node(request: Request) -> dict[str, str]:
        """Gracefully stop this node.

        Shutdown is privileged: from this machine, or with the operator token
        in a pool that has one. Not from a node id in ``X-DSCP-Node-Id``, which
        is whatever the caller writes, and node ids are public (D9).
        """
        import os
        import signal

        client_host = request.client.host if request.client else ""
        if client_host not in _LOOPBACK_HOSTS:
            if not auth.enabled():
                logger.warning("Rejected /node/stop from %s", client_host)
                raise HTTPException(
                    status_code=403,
                    detail="Shutdown restricted to this machine in a pool with no operator token",
                )
            auth.require_operator(request)

        logger.info("Node stop requested via API by %s", client_host)
        if _state.shutdown_event is not None:
            _state.shutdown_event.set()
        os.kill(os.getpid(), signal.SIGTERM)
        return {"status": "stopping"}

    # ── WebSocket metrics stream ─────────────────────────────────────────────

    @app.websocket("/ws/metrics")
    async def ws_metrics(websocket: WebSocket, cfg: Settings = Depends(get_settings)) -> None:
        await websocket.accept()
        try:
            while True:
                hw = refresh_gpu_stats(_state.hardware or get_hardware_profile())
                _state.hardware = hw
                payload = {
                    "gpu_utilization_pct": hw.gpu_utilization_pct,
                    "vram_used_gb": round(hw.vram_total_gb - hw.vram_free_gb, 2),
                    "vram_free_gb": hw.vram_free_gb,
                    "total_credits": get_total_credits(cfg.db_path),
                    "uptime_seconds": round(time.time() - _state.start_time, 1),
                }
                await websocket.send_json(payload)
                await asyncio.sleep(2)
        except WebSocketDisconnect:
            pass

    return app
