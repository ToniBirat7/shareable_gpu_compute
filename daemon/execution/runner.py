"""Execute a forward-pass shard on this node and return activations.

The layer call goes through `daemon.models.boundary`, which Spike 5 validated
against real weights: split and unsplit forwards agree bit for bit.

Two known-stale things remain here, both pre-existing and both documented in
CLAUDE.md rather than fixed as part of that spike: tensors are base64-encoded,
which wastes a third of every payload, and `POST /shard` still has no callers.
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Any

from pydantic import BaseModel

from daemon.models.boundary import boundary_kwargs, find_decoder_layers, run_layers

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
    import safetensors.torch as st
    import torch

    buf = io.BytesIO()
    st.save({"t": tensor.cpu() if isinstance(tensor, torch.Tensor) else tensor}, buf)  # type: ignore[arg-type]
    return base64.b64encode(buf.getvalue()).decode()


def decode_tensor(b64: str) -> Any:
    import safetensors.torch as st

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
        # This used to be `layers[idx](hidden)[0]`, which had no callers and so
        # was never run. It could not have worked: Spike 5 measured what a block
        # is actually handed, and `position_embeddings` is required. The rotary
        # embeddings and positions are rebuilt here from the activation's own
        # shape, so a peer still sends nothing but the tensor.
        _, layers = find_decoder_layers(model)
        kwargs, _ = boundary_kwargs(model, input_tensor)
        hidden = run_layers(
            layers, input_tensor, kwargs, request.layer_start, request.layer_end
        )

    end_event.record()
    torch.cuda.synchronize()
    gpu_seconds = start_event.elapsed_time(end_event) / 1000.0

    return TaskResult(
        task_id=request.task_id,
        output_tensor_b64=encode_tensor(hidden),
        gpu_seconds=gpu_seconds,
        node_id=node_id,
    )
