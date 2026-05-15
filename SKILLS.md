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
