"""Job dispatcher: build pipeline allocation and route shards to peers."""

from __future__ import annotations

import asyncio
import hashlib
import json as _json
import logging
import random
import time
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from threading import Thread
from typing import Any
from uuid import uuid4

import httpx

from daemon.scheduler.peer_tracker import PeerTracker
from daemon.scheduler.pipeline import LayerAllocation, allocate_layers, build_pipeline

_INFER_TIMEOUT = 300.0
_TOKEN_IDLE_TIMEOUT = 30.0  # max seconds between tokens from a remote SSE stream


async def _timeout_aiter(it: AsyncIterator[str], timeout_s: float) -> AsyncGenerator[str, None]:
    """Yield from async iterator; raise asyncio.TimeoutError if idle > timeout_s."""
    while True:
        async with asyncio.timeout(timeout_s):
            try:
                item = await it.__anext__()
            except StopAsyncIteration:
                return
        yield item

logger = logging.getLogger(__name__)

_SPOT_CHECK_RATE = 0.05  # 5% of inferences are re-executed and hash-verified


def _hash_output(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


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
    output_hash: str = ""
    spot_check_passed: bool | None = None


class Dispatcher:
    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max_retries
        self.tracker = PeerTracker()
        self._http = httpx.AsyncClient(
            timeout=_INFER_TIMEOUT,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )

    async def aclose(self) -> None:
        await self._http.aclose()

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

    async def _proxy_to_peer(self, job: InferenceJob, peer: dict[str, object]) -> InferenceResult:
        """Forward inference job to a remote peer's /inference endpoint."""
        api_url = str(peer["api_url"])
        payload = {
            "prompt": job.prompt,
            "model_name": job.model_name,
            "max_tokens": job.max_tokens,
            "caller_node_id": "",
        }
        resp = await self._http.post(f"{api_url}/inference", json=payload)
        resp.raise_for_status()
        data = resp.json()

        text: str = str(data.get("text", ""))
        return InferenceResult(
            job_id=job.job_id,
            text=text,
            latency_ms=float(data.get("latency_ms", 0.0)),
            node_path=[str(peer.get("node_id", ""))],
            output_hash=_hash_output(text),
        )

    async def _proxy_to_peer_stream(
        self, job: InferenceJob, peer: dict[str, object]
    ) -> AsyncGenerator[str, None]:
        """Stream tokens from a remote peer's /inference/stream SSE endpoint."""
        api_url = str(peer["api_url"])
        payload = {
            "prompt": job.prompt,
            "model_name": job.model_name,
            "max_tokens": job.max_tokens,
            "caller_node_id": "",
        }
        async with self._http.stream("POST", f"{api_url}/inference/stream", json=payload) as resp:
            resp.raise_for_status()
            async for line in _timeout_aiter(resp.aiter_lines(), _TOKEN_IDLE_TIMEOUT):
                if not line.startswith("data: "):
                    continue
                event: dict[str, object] = _json.loads(line[6:])
                if event.get("done"):
                    return
                token = str(event.get("token", ""))
                if token:
                    yield token

    async def dispatch(
        self,
        job: InferenceJob,
        model: Any,
        tokenizer: Any,
        peers: list[dict[str, object]],
        local_node_id: str = "",
    ) -> InferenceResult:
        from daemon.models.loader import SUPPORTED_MODELS

        t0 = time.time()
        model_info = SUPPORTED_MODELS.get(
            job.model_name,
            {"total_layers": 22, "bytes_per_layer_gb": 0.05, "min_vram_gb": 1.2},
        )
        allocs, pipeline = self.plan(model_info, peers)
        node_path = [node_id for node_id, _ in pipeline]
        logger.info("Dispatching job %s via %d stage(s): %s", job.job_id, len(pipeline), node_path)

        # Request-level routing: proxy to best-scored remote peer if available.
        best_peer = self.tracker.best_remote(peers, local_node_id)
        if best_peer is not None:
            t_remote = time.time()
            try:
                logger.info(
                    "Routing job %s to remote peer %s (score=%.2f)",
                    job.job_id,
                    best_peer.get("node_id"),
                    self.tracker.score(best_peer),
                )
                result = await self._proxy_to_peer(job, best_peer)
                self.tracker.record_success(
                    str(best_peer.get("node_id", "")),
                    (time.time() - t_remote) * 1000,
                )
                return result
            except Exception as exc:
                self.tracker.record_failure(str(best_peer.get("node_id", "")))
                logger.warning(
                    "Remote dispatch to %s failed (score now penalised), falling back: %s",
                    best_peer.get("api_url"),
                    exc,
                )

        # Local execution path
        device = next(model.parameters()).device
        input_ids = tokenizer(job.prompt, return_tensors="pt")["input_ids"].to(device)

        loop = asyncio.get_running_loop()
        output_ids = await loop.run_in_executor(
            None,
            lambda: model.generate(
                input_ids,
                max_new_tokens=job.max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            ),
        )

        new_tokens = output_ids[0][input_ids.shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        output_hash = _hash_output(text)

        spot_check_passed: bool | None = None
        if random.random() < _SPOT_CHECK_RATE:
            check_ids = await loop.run_in_executor(
                None,
                lambda: model.generate(
                    input_ids,
                    max_new_tokens=job.max_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                ),
            )
            check_text = tokenizer.decode(
                check_ids[0][input_ids.shape[1] :], skip_special_tokens=True
            )
            spot_check_passed = _hash_output(check_text) == output_hash
            if not spot_check_passed:
                logger.warning(
                    "Spot-check FAILED job %s: hash mismatch (%s vs %s)",
                    job.job_id,
                    output_hash,
                    _hash_output(check_text),
                )
            else:
                logger.debug("Spot-check passed for job %s", job.job_id)

        return InferenceResult(
            job_id=job.job_id,
            text=text,
            latency_ms=round((time.time() - t0) * 1000, 1),
            node_path=node_path,
            output_hash=output_hash,
            spot_check_passed=spot_check_passed,
        )

    async def dispatch_stream(
        self,
        job: InferenceJob,
        model: Any,
        tokenizer: Any,
        peers: list[dict[str, object]],
        local_node_id: str = "",
    ) -> AsyncGenerator[str, None]:
        """Yield text tokens as they're generated (local) or as a single chunk (remote)."""
        from daemon.models.loader import SUPPORTED_MODELS

        model_info = SUPPORTED_MODELS.get(
            job.model_name,
            {"total_layers": 22, "bytes_per_layer_gb": 0.05, "min_vram_gb": 1.2},
        )
        _, pipeline = self.plan(model_info, peers)
        logger.info("Stream dispatch job %s via %d stage(s)", job.job_id, len(pipeline))

        best_peer = self.tracker.best_remote(peers, local_node_id)
        if best_peer is not None:
            t_remote = time.time()
            try:
                async for token in self._proxy_to_peer_stream(job, best_peer):
                    yield token
                self.tracker.record_success(
                    str(best_peer.get("node_id", "")),
                    (time.time() - t_remote) * 1000,
                )
                return
            except Exception as exc:
                self.tracker.record_failure(str(best_peer.get("node_id", "")))
                logger.warning("Remote stream proxy failed, falling back to local: %s", exc)

        # Local streaming: TextIteratorStreamer bridges generate thread → asyncio queue
        from transformers import TextIteratorStreamer  # lazy: gpu optional dep

        device = next(model.parameters()).device
        input_ids = tokenizer(job.prompt, return_tensors="pt")["input_ids"].to(device)

        streamer: Any = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=60.0
        )
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def _enqueue() -> None:
            try:
                for token in streamer:
                    loop.call_soon_threadsafe(queue.put_nowait, token)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        Thread(
            target=lambda: model.generate(
                input_ids,
                max_new_tokens=job.max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                streamer=streamer,
            ),
            daemon=True,
        ).start()
        Thread(target=_enqueue, daemon=True).start()

        while True:
            item: str | None = await queue.get()
            if item is None:
                break
            yield item
