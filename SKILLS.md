# SKILLS.md — Reusable Patterns for DSCP

## SKILL: Load a Quantized Model Shard
```python
# daemon/models/loader.py pattern
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

def load_quantized_model(
    model_name: str,
    quantization: str = "4bit",  # "4bit" | "8bit" | "none"
    cache_dir=None,
    device: str = "cuda",
):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=(quantization == "4bit"),
        load_in_8bit=(quantization == "8bit"),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config if quantization != "none" else None,
        device_map={"": device},
        torch_dtype=torch.bfloat16,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer
```

## SKILL: Hivemind DHT Node Setup
```python
# daemon/node/registry.py pattern
import hivemind

async def create_dht_node(initial_peers: list[str], port: int = 31337) -> hivemind.DHT:
    dht = hivemind.DHT(
        initial_peers=initial_peers or [],
        host_maddrs=[
            f"/ip4/0.0.0.0/tcp/{port}",
            f"/ip4/0.0.0.0/udp/{port}/quic",
        ],
        start=True,
    )
    return dht

async def advertise_capabilities(dht, node_id: str, profile):
    key = f"dscp:node:{node_id}:caps"
    expiry = hivemind.get_dht_time() + 60
    dht.store(key=key, value=json.dumps(profile.model_dump()), expiration_time=expiry)
```

## SKILL: FastAPI Structured Error Handling
```python
# In daemon/api/server.py
from fastapi.responses import JSONResponse

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )
```

## SKILL: Hardware Profiling
```python
# daemon/node/hardware.py pattern
import GPUtil, psutil
from pydantic import BaseModel

class HardwareProfile(BaseModel):
    gpu_name: str
    vram_total_gb: float
    vram_free_gb: float
    gpu_utilization_pct: float
    cpu_cores: int
    ram_total_gb: float
    ram_free_gb: float
    cuda_version: str | None

def get_hardware_profile() -> HardwareProfile:
    gpus = GPUtil.getGPUs()
    gpu = gpus[0] if gpus else None
    return HardwareProfile(
        gpu_name=gpu.name if gpu else "CPU-only",
        vram_total_gb=round(gpu.memoryTotal / 1024, 2) if gpu else 0.0,
        vram_free_gb=round(gpu.memoryFree / 1024, 2) if gpu else 0.0,
        gpu_utilization_pct=round(gpu.load * 100, 1) if gpu else 0.0,
        cpu_cores=psutil.cpu_count(logical=False) or 1,
        ram_total_gb=round(psutil.virtual_memory().total / 1e9, 2),
        ram_free_gb=round(psutil.virtual_memory().available / 1e9, 2),
        cuda_version=torch.version.cuda if torch.cuda.is_available() else None,
    )
```

## SKILL: Pipeline Parallelism Layer Allocation
```python
# daemon/scheduler/pipeline.py pattern
from dataclasses import dataclass

@dataclass
class LayerAllocation:
    node_id: str
    layer_start: int
    layer_end: int
    vram_required_gb: float

def allocate_layers(
    total_layers: int,
    nodes: list[dict],  # [{"node_id": str, "vram_free_gb": float}]
    bytes_per_layer_gb: float,
) -> list[LayerAllocation]:
    nodes_sorted = sorted(nodes, key=lambda n: n["vram_free_gb"], reverse=True)
    allocations = []
    cursor = 0
    for node in nodes_sorted:
        if cursor >= total_layers:
            break
        max_layers = int(node["vram_free_gb"] / bytes_per_layer_gb)
        end = min(cursor + max_layers, total_layers)
        allocations.append(LayerAllocation(node["node_id"], cursor, end,
                                           (end - cursor) * bytes_per_layer_gb))
        cursor = end
    if cursor < total_layers:
        raise ValueError(f"Not enough VRAM. Stuck at layer {cursor}/{total_layers}")
    return allocations
```

## SKILL: Fault-Tolerant Task Execution
```python
# daemon/scheduler/fault.py pattern
import asyncio
from typing import Callable, Any

async def run_with_redundancy(
    task_fn: Callable,
    nodes: list[str],
    replicas: int = 2,
    timeout_seconds: float = 30.0,
) -> Any:
    tasks = [asyncio.create_task(task_fn(node)) for node in nodes[:replicas]]
    done, pending = await asyncio.wait(
        tasks,
        return_when=asyncio.FIRST_COMPLETED,
        timeout=timeout_seconds,
    )
    for t in pending:
        t.cancel()
    if not done:
        raise TimeoutError(f"All {replicas} replicas timed out")
    return done.pop().result()
```

## SKILL: Credit Ledger (SQLite via SQLModel)
```python
# daemon/accounting/ledger.py pattern
from sqlmodel import SQLModel, Field, Session, create_engine, select
from datetime import datetime
from uuid import uuid4

class TaskRecord(SQLModel, table=True):
    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    task_type: str
    model_name: str
    gpu_seconds: float
    credits_earned: float
    completed_at: datetime = Field(default_factory=datetime.utcnow)
    validated: bool = False

def record_task(task_type, model_name, gpu_seconds, db_path) -> TaskRecord:
    record = TaskRecord(
        task_type=task_type, model_name=model_name,
        gpu_seconds=gpu_seconds, credits_earned=gpu_seconds * 0.001,
    )
    with Session(engine) as session:
        session.add(record); session.commit(); session.refresh(record)
    return record
```

## SKILL: Tensor Serialization (safetensors + base64)
```python
# daemon/execution/runner.py pattern
import base64, io
import safetensors.torch as st

def encode_tensor(t) -> str:
    buf = io.BytesIO()
    st.save({"t": t.cpu()}, buf)
    return base64.b64encode(buf.getvalue()).decode()

def decode_tensor(b64: str):
    buf = io.BytesIO(base64.b64decode(b64))
    return st.load(buf.read())["t"]
```

## SKILL: SSE Streaming (asyncio.Queue + TextIteratorStreamer bridge)
```python
# daemon/scheduler/dispatcher.py pattern
from threading import Thread
from transformers import TextIteratorStreamer
import asyncio

async def stream_tokens(model, tokenizer, input_ids, max_new_tokens):
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=60.0)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    def _enqueue():
        try:
            for token in streamer:
                loop.call_soon_threadsafe(queue.put_nowait, token)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    Thread(target=lambda: model.generate(input_ids, max_new_tokens=max_new_tokens, streamer=streamer), daemon=True).start()
    Thread(target=_enqueue, daemon=True).start()

    while True:
        token = await queue.get()
        if token is None:
            break
        yield token
```

## SKILL: PeerTracker — latency+reliability routing
```python
# daemon/scheduler/peer_tracker.py pattern
from collections import deque

class PeerTracker:
    def score(self, peer: dict) -> float:
        node_id = str(peer.get("node_id", ""))
        vram = float(peer.get("vram_free_gb", 0))
        failures = self._failures.get(node_id, 0)
        reliability = 0.5 ** min(failures, 5)
        lats = self._latencies.get(node_id)
        avg = (sum(lats) / len(lats)) if lats else None
        latency_factor = max(0.0, 1.0 - avg / 500.0) if avg is not None else 0.8
        return vram * reliability * latency_factor

    def best_remote(self, peers, local_node_id) -> dict | None:
        local = next((p for p in peers if str(p.get("node_id","")) == local_node_id), None)
        local_score = self.score(local) if local is not None else 0.0
        remote = [p for p in peers if str(p.get("node_id","")) != local_node_id and p.get("api_url")]
        if not remote: return None
        best = max(remote, key=self.score)
        return best if self.score(best) > local_score else None
```

## SKILL: FastAPI Readiness + Liveness Probes
```python
# daemon/api/server.py pattern — Kubernetes-compatible probes
@app.get("/live")
async def live() -> JSONResponse:
    return JSONResponse({"status": "alive"})  # always 200 while process is up

@app.get("/ready")
async def ready() -> JSONResponse:
    state = _state.readiness
    if state == "ready":
        return JSONResponse({"status": "ready"})
    return JSONResponse({"status": state}, status_code=503)

# State machine: "starting" → "loading" → "ready" | "waiting-for-peers" | "error:<msg>"
```

## SKILL: Prometheus Text Exposition
```python
# daemon/api/server.py — GET /metrics/prometheus
from fastapi.responses import PlainTextResponse

lines = [
    "# HELP dscp_gpu_utilization_pct GPU utilization percentage",
    "# TYPE dscp_gpu_utilization_pct gauge",
    f"dscp_gpu_utilization_pct {hw.gpu_utilization_pct}",
    # ... more metrics
]
return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
```

## SKILL: Security Response Headers Middleware
```python
# daemon/api/server.py — add X-Content-Type-Options + X-Frame-Options to every response
@app.middleware("http")
async def _security_middleware(request: Request, call_next: Any) -> Any:
    req_id = request.headers.get("X-Request-ID") or str(uuid4())[:8]
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response
```

## SKILL: Live-Mutable Config via AppState
```python
# Pattern for settings that need live updates without clearing lru_cache
# In AppState: add mutable field
class AppState:
    max_concurrent_tasks: int = 0   # 0 = unlimited
    rate_limiter: RateLimiter | None = None

# In lifespan: initialise from cfg
_state.max_concurrent_tasks = cfg.max_concurrent_tasks

# In PATCH /config endpoint (ConfigPatch must be module-level — inner-function models
# get misclassified as query params by FastAPI's get_type_hints() resolution):
class ConfigPatch(BaseModel):
    max_requests_per_minute: int | None = None
    max_concurrent_tasks: int | None = None
    log_level: str | None = None

@app.patch("/config")
async def patch_config(patch: ConfigPatch) -> dict:
    if patch.max_requests_per_minute is not None:
        _state.rate_limiter = RateLimiter(patch.max_requests_per_minute)
    if patch.max_concurrent_tasks is not None:
        _state.max_concurrent_tasks = patch.max_concurrent_tasks
    if patch.log_level is not None:
        logging.getLogger().setLevel(logging.getLevelName(patch.log_level.upper()))
    ...
```

## SKILL: Per-Token Idle Timeout (SSE proxy guard)
```python
# daemon/scheduler/dispatcher.py — prevent stalled remote SSE from hanging forever
from collections.abc import AsyncIterator, AsyncGenerator

async def _timeout_aiter(it: AsyncIterator[str], timeout_s: float) -> AsyncGenerator[str, None]:
    """Yield from async iterator; raise asyncio.TimeoutError if idle > timeout_s."""
    while True:
        async with asyncio.timeout(timeout_s):  # Python 3.11+
            try:
                item = await it.__anext__()
            except StopAsyncIteration:
                return
        yield item

# Usage in _proxy_to_peer_stream:
async for line in _timeout_aiter(resp.aiter_lines(), _TOKEN_IDLE_TIMEOUT):
    ...
```

## SKILL: PeerTracker.evict() + Diagnostics
```python
# daemon/scheduler/peer_tracker.py

def evict(self, node_id: str) -> bool:
    """Remove all history for node_id. Returns True if it existed."""
    had = node_id in self._latencies or node_id in self._failures
    self._latencies.pop(node_id, None)
    self._failures.pop(node_id, None)
    return had

def dump(self) -> list[dict]:
    """All known nodes with avg_latency_ms, failures, reliability, sample_count."""
    node_ids = set(self._latencies) | set(self._failures)
    rows = []
    for nid in sorted(node_ids):
        lats = self._latencies.get(nid)
        failures = self._failures.get(nid, 0)
        rows.append({
            "node_id": nid,
            "failures": failures,
            "avg_latency_ms": round(sum(lats)/len(lats), 1) if lats else None,
            "sample_count": len(lats) if lats else 0,
            "reliability": round(0.5 ** min(failures, 5), 4),
        })
    return rows

# Exposed via GET /tracker/scores in server.py
```

## SKILL: Enrich peer list with tracker diagnostics
```python
# GET /peers — merge PeerTracker.dump() keyed by node_id into each peer dict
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
# New fields appear automatically in GET /peers/{node_id} (all-keys print in CLI)
```

## SKILL: Consolidated diagnostics endpoint
```python
# GET /diagnostics — one-call snapshot for external monitoring / dashboards
@app.get("/diagnostics")
async def diagnostics(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
    uptime = round(time.time() - _state.start_time, 2) if _state.start_time else 0.0
    hist_count = len(_state.inference_history) if _state.inference_history else 0
    tracker_count = len(_state.dispatcher.tracker.dump()) if _state.dispatcher else 0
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
        "peer_count": len(_state.remote_peers),
        "tracker_node_count": tracker_count,
        "shard_count": _state.shard_count,
        "inference_history_count": hist_count,
    }
# dscp diagnostics → prints all key:value pairs
```

## SKILL: Prometheus — always-on vs conditional gauges (Sprint 101-105 pattern)
```python
# Always-on gauges (emitted even when 0/empty):
# dscp_rate_limit_enabled, dscp_min_peers, dscp_max_concurrent_tasks,
# dscp_inference_avg_latency_ms, dscp_shard_history_count

rl_enabled_int = 1 if _state.rate_limiter is not None else 0
shard_lats_sorted = sorted(s["latency_ms"] for s in _state.shard_history if "latency_ms" in s)
_sn = len(shard_lats_sorted)
lines += [
    f"dscp_rate_limit_enabled {rl_enabled_int}",
    f"dscp_shard_history_count {len(_state.shard_history)}",  # count ALL entries, not just those with latency_ms
]

# Conditional gauges (only emitted when data exists):
if shard_lats_sorted:
    shard_p95 = shard_lats_sorted[min(int(_sn * 0.95), _sn - 1)]
    lines += [f"dscp_shard_p95_latency_ms {round(shard_p95, 1)}"]
```

## SKILL: Live config toggle via PATCH /config (Sprint 102 pattern)
```python
# ConfigPatch at module level (NOT inside function — FastAPI misclassifies inner models)
class ConfigPatch(BaseModel):
    rate_limit_enabled: bool | None = None
    max_requests_per_minute: int | None = Field(default=None, ge=1)

@app.patch("/config")
async def patch_config(patch: ConfigPatch, cfg: Settings = Depends(get_settings)):
    if patch.rate_limit_enabled is not None:
        if patch.rate_limit_enabled and _state.rate_limiter is None:
            _state.rate_limiter = RateLimiter(cfg.max_requests_per_minute)
        elif not patch.rate_limit_enabled:
            _state.rate_limiter = None
    return {"rate_limit_enabled": _state.rate_limiter is not None, ...}
# dscp config-set rate_limit_enabled=true  (CLI uses key=value parsing)
```

## SKILL: Group ring buffer by field (by-model / by-hour pattern)
```python
# GET /inference/history/by-model — group by model name, sorted by count desc
@app.get("/inference/history/by-model")
async def inference_history_by_model() -> dict[str, Any]:
    model_map: dict[str, dict[str, Any]] = {}
    for j in _state.inference_history:
        mname = j.get("model_name") or "unknown"
        if mname not in model_map:
            model_map[mname] = {"model": mname, "count": 0, "latencies": []}
        model_map[mname]["count"] += 1
        if "latency_ms" in j:
            model_map[mname]["latencies"].append(j["latency_ms"])
    rows = [
        {"model": e["model"], "count": e["count"],
         "avg_latency_ms": round(sum(e["latencies"]) / len(e["latencies"]), 1) if e["latencies"] else None}
        for e in model_map.values()
    ]
    rows.sort(key=lambda r: r["count"], reverse=True)
    return {"models": len(rows), "rows": rows}
# Route must be registered BEFORE /export and /{job_id} (literal paths before path-param)
```

## SKILL: Layer range filter on shard/history (Sprint 104 pattern)
```python
# GET /shard/history ?layer_start=N ?layer_end=N
@app.get("/shard/history")
async def shard_history(
    limit: int = 50,
    since: float | None = None,
    caller: str | None = None,
    layer_start: int | None = None,
    layer_end: int | None = None,
) -> dict[str, Any]:
    shards = list(_state.shard_history)
    if layer_start is not None:
        shards = [s for s in shards if (s.get("layer_start") or 0) >= layer_start]
    if layer_end is not None:
        shards = [s for s in shards if (s.get("layer_end") or 0) <= layer_end]
    ...
# dscp shard-history --layer-start 11 --layer-end 22
```
