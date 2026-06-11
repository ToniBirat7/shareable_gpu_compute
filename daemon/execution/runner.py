"""Execute a forward-pass shard on this node and return activations."""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class TaskRequest(BaseModel):
    task_id: str
    model_name: str
    layer_start: int
    layer_end: int
    input_tensor_b64: str  # safetensors bytes, base64-encoded
    caller_node_id: str = ""


class TaskResult(BaseModel):
    task_id: str
    output_tensor_b64: str
    gpu_seconds: float
    node_id: str


def encode_tensor(tensor: Any) -> str:
    import safetensors.torch as st  # type: ignore[import]
    import torch

    buf = io.BytesIO()
    st.save({"t": tensor.cpu() if isinstance(tensor, torch.Tensor) else tensor}, buf)
    return base64.b64encode(buf.getvalue()).decode()


def decode_tensor(b64: str) -> Any:
    import safetensors.torch as st
    import torch

    buf = io.BytesIO(base64.b64decode(b64))
    tensors = st.load(buf.read())
    return tensors["t"]


async def run_shard(request: TaskRequest, model: Any, node_id: str) -> TaskResult:
    """Run layers [layer_start, layer_end) on `model` and return encoded activations."""
    import torch

    input_tensor = decode_tensor(request.input_tensor_b64)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()

    with torch.inference_mode():
        hidden = input_tensor
        layers = list(model.model.layers)  # HuggingFace LLaMA-family
        for idx in range(request.layer_start, request.layer_end):
            hidden = layers[idx](hidden)[0]

    end_event.record()
    torch.cuda.synchronize()
    gpu_seconds = start_event.elapsed_time(end_event) / 1000.0

    return TaskResult(
        task_id=request.task_id,
        output_tensor_b64=encode_tensor(hidden),
        gpu_seconds=gpu_seconds,
        node_id=node_id,
    )
