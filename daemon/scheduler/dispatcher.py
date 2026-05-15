"""Job dispatcher: build pipeline allocation and route shards to peers."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from uuid import uuid4

from daemon.scheduler.pipeline import LayerAllocation, allocate_layers, build_pipeline

logger = logging.getLogger(__name__)


@dataclass
class InferenceJob:
    job_id: str = field(default_factory=lambda: str(uuid4()))
    model_name: str = ""
    prompt: str = ""
    max_tokens: int = 256
    created_at: float = field(default_factory=time.time)


@dataclass
class InferenceResult:
    job_id: str
    text: str
    latency_ms: float
    node_path: list[str]  # node_ids that handled each stage


class Dispatcher:
    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max_retries

    def plan(
        self,
        model_info: dict[str, object],
        peers: list[dict[str, object]],
    ) -> tuple[list[LayerAllocation], list[tuple[str, tuple[int, int]]]]:
        total_layers = int(str(model_info["total_layers"]))
        bpl = float(str(model_info["bytes_per_layer_gb"]))
        allocations = allocate_layers(total_layers, peers, bpl)
        pipeline = build_pipeline(allocations)
        logger.info("Pipeline planned: %d stage(s) for %d layer(s)", len(pipeline), total_layers)
        return allocations, pipeline
