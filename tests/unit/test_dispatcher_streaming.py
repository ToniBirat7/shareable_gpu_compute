"""Unit tests for Dispatcher.dispatch_stream()."""

from __future__ import annotations

import asyncio
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

from daemon.scheduler.dispatcher import Dispatcher, InferenceJob, InferenceResult

LOCAL_PEER = {"node_id": "local", "vram_free_gb": 4.0}
REMOTE_PEER = {"node_id": "remote", "vram_free_gb": 6.0, "api_url": "http://remote:8001"}


def _make_job() -> InferenceJob:
    return InferenceJob(
        job_id="stream-test",
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        prompt="Hello",
        max_tokens=5,
    )


def _fake_model():
    m = MagicMock()
    m.parameters.return_value = iter([MagicMock(device="cpu")])
    m.generate = MagicMock()
    return m


def _fake_tokenizer():
    tok = MagicMock()
    inner = MagicMock()
    inner.shape = [1, 3]
    tok.return_value = {"input_ids": inner}
    inner.to = MagicMock(return_value=inner)
    tok.eos_token_id = 2
    return tok


def _make_fake_transformers(fake_streamer_instance):
    """Return a fake `transformers` module with TextIteratorStreamer pre-set."""
    mod = types.ModuleType("transformers")
    mod.TextIteratorStreamer = MagicMock(return_value=fake_streamer_instance)  # type: ignore[attr-defined]
    return mod


async def _collect_stream(gen) -> list[str]:
    out: list[str] = []
    async for token in gen:
        out.append(token)
    return out


async def test_stream_remote_yields_single_chunk():
    """Remote peer with more VRAM → proxy to remote, yield full text as one chunk."""
    dispatcher = Dispatcher()

    proxy_result = InferenceResult(
        job_id="stream-test",
        text="remote response",
        latency_ms=30.0,
        node_path=["remote"],
        output_hash="abc",
    )

    with patch.object(
        dispatcher, "_proxy_to_peer", new_callable=AsyncMock, return_value=proxy_result
    ):
        collected = await _collect_stream(
            dispatcher.dispatch_stream(
                _make_job(),
                MagicMock(),
                MagicMock(),
                [LOCAL_PEER, REMOTE_PEER],
                local_node_id="local",
            )
        )

    assert collected == ["remote response"]


async def test_stream_local_only_yields_tokens():
    """Local-only peers → TextIteratorStreamer tokens yielded via asyncio queue."""
    dispatcher = Dispatcher()
    fake_tokens = ["Hello", " world", "!"]

    class FakeStreamer:
        def __iter__(self):
            yield from fake_tokens

    fake_xfm = _make_fake_transformers(FakeStreamer())
    started: list = []

    def _fake_thread(target=None, daemon=False, **_kwargs):
        t = MagicMock()
        t.start = lambda: started.append(target)
        return t

    with (
        patch.dict(sys.modules, {"transformers": fake_xfm}),
        patch("daemon.scheduler.dispatcher.Thread", side_effect=_fake_thread),
    ):
        gen = dispatcher.dispatch_stream(
            _make_job(), _fake_model(), _fake_tokenizer(), [LOCAL_PEER], local_node_id="local"
        )

        collected: list[str] = []

        async def drain():
            task = asyncio.create_task(_collect_stream(gen))
            # Let the task reach queue.get() (first await)
            await asyncio.sleep(0)
            # started[1] is _enqueue (fills the asyncio queue synchronously)
            if len(started) >= 2:
                started[1]()
            return await task

        collected = await drain()

    assert collected == fake_tokens


async def test_stream_falls_back_to_local_on_remote_error():
    """Remote proxy failure → fall back to local streaming."""
    dispatcher = Dispatcher()

    class FakeStreamer:
        def __iter__(self):
            yield "fallback"

    fake_xfm = _make_fake_transformers(FakeStreamer())
    started: list = []

    def _fake_thread(target=None, daemon=False, **_kwargs):
        t = MagicMock()
        t.start = lambda: started.append(target)
        return t

    with (
        patch.object(
            dispatcher,
            "_proxy_to_peer",
            new_callable=AsyncMock,
            side_effect=Exception("refused"),
        ),
        patch.dict(sys.modules, {"transformers": fake_xfm}),
        patch("daemon.scheduler.dispatcher.Thread", side_effect=_fake_thread),
    ):
        gen = dispatcher.dispatch_stream(
            _make_job(),
            _fake_model(),
            _fake_tokenizer(),
            [LOCAL_PEER, REMOTE_PEER],
            local_node_id="local",
        )

        collected: list[str] = []

        async def drain():
            task = asyncio.create_task(_collect_stream(gen))
            await asyncio.sleep(0)
            if len(started) >= 2:
                started[1]()
            return await task

        collected = await drain()

    assert "fallback" in collected
