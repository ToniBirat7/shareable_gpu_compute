"""FastAPI server: metrics, control, inference, and WebSocket live feed."""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from fastapi import Depends, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from daemon.accounting.ledger import get_task_history, get_total_credits, init_ledger
from daemon.config import Settings, get_settings
from daemon.node.hardware import HardwareProfile, get_hardware_profile, refresh_gpu_stats
from daemon.node.heartbeat import start_heartbeat
from daemon.node.registry import create_dht_node, discover_peers

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared application state
# ---------------------------------------------------------------------------

class AppState:
    dht: Any = None
    hardware: HardwareProfile | None = None
    start_time: float = 0.0


_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    cfg = get_settings()
    cfg.ensure_dirs()
    init_ledger(cfg.db_path)

    _state.start_time = time.time()
    _state.hardware = get_hardware_profile()

    logger.info("Starting DSCP daemon | node_id=%s", cfg.node_id)
    logger.info("Hardware: %s", _state.hardware)

    role = "peer" if cfg.bootstrap_peers else "bootstrap"
    _state.dht = await create_dht_node(cfg.bootstrap_peers, cfg.port, role)
    start_heartbeat(_state.dht, cfg.node_id)

    yield

    logger.info("Shutting down DSCP daemon...")
    if _state.dht:
        _state.dht.shutdown()


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(title="DSCP Daemon", version="0.1.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def _global_handler(request: Any, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    # ── Routes ──────────────────────────────────────────────────────────────

    class HealthResponse(BaseModel):
        node_id: str
        uptime_seconds: float
        role: str
        hardware: HardwareProfile

    @app.get("/health", response_model=HealthResponse)
    async def health(cfg: Settings = Depends(get_settings)) -> HealthResponse:
        return HealthResponse(
            node_id=cfg.node_id,
            uptime_seconds=round(time.time() - _state.start_time, 1),
            role="bootstrap" if not cfg.bootstrap_peers else "peer",
            hardware=_state.hardware or get_hardware_profile(),
        )

    class MetricsResponse(BaseModel):
        gpu_utilization_pct: float
        vram_used_gb: float
        vram_free_gb: float
        active_tasks: int
        total_credits: float

    @app.get("/metrics", response_model=MetricsResponse)
    async def metrics(cfg: Settings = Depends(get_settings)) -> MetricsResponse:
        hw = refresh_gpu_stats(_state.hardware or get_hardware_profile())
        _state.hardware = hw
        return MetricsResponse(
            gpu_utilization_pct=hw.gpu_utilization_pct,
            vram_used_gb=round(hw.vram_total_gb - hw.vram_free_gb, 2),
            vram_free_gb=hw.vram_free_gb,
            active_tasks=0,  # TODO: wire real task counter
            total_credits=get_total_credits(cfg.db_path),
        )

    @app.get("/peers")
    async def peers() -> dict[str, Any]:
        peer_list = await discover_peers(_state.dht) if _state.dht else []
        return {"count": len(peer_list), "peers": peer_list}

    class InferenceRequest(BaseModel):
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        prompt: str
        max_tokens: int = 256

    class InferenceResponse(BaseModel):
        text: str
        latency_ms: float
        model_name: str

    @app.post("/inference", response_model=InferenceResponse)
    async def inference(req: InferenceRequest) -> InferenceResponse:
        # Phase 1 stub — full pipeline dispatch in issue #7/#8
        t0 = time.time()
        await asyncio.sleep(0.1)  # placeholder
        return InferenceResponse(
            text=f"[stub] prompt='{req.prompt[:40]}...'",
            latency_ms=round((time.time() - t0) * 1000, 1),
            model_name=req.model_name,
        )

    @app.post("/node/stop")
    async def stop_node() -> dict[str, str]:
        logger.info("Node stop requested via API")
        return {"status": "stopping"}

    # ── WebSocket metrics stream ─────────────────────────────────────────────

    @app.websocket("/ws/metrics")
    async def ws_metrics(
        websocket: WebSocket, cfg: Settings = Depends(get_settings)
    ) -> None:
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
