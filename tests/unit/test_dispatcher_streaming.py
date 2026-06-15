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


# ── remote proxy ─────────────────────────────────────────────────────────────


async def test_stream_remote_proxies_tokens():
    """Remote peer with more VRAM → SSE stream proxy; tokens arrive individually."""
    dispatcher = Dispatcher()

    async def _fake_stream(*args, **kwargs):
        yield "remote"
        yield " response"

    with patch.object(dispatcher, "_proxy_to_peer_stream", _fake_stream):
        collected = await _collect_stream(
            dispatcher.dispatch_stream(
                _make_job(),
                MagicMock(),
                MagicMock(),
                [LOCAL_PEER, REMOTE_PEER],
                local_node_id="local",
            )
        )

    assert collected == ["remote", " response"]


async def test_proxy_to_peer_stream_parses_sse():
    """_proxy_to_peer_stream parses SSE data frames and yields only non-empty tokens."""
    dispatcher = Dispatcher()
    job = _make_job()

    sse_lines = [
        'data: {"token": "Hello", "done": false}',
        'data: {"token": " world", "done": false}',
        'data: {"token": "", "done": true, "latency_ms": 55.0}',
    ]

    async def _alines():
        for line in sse_lines:
            yield line

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.aiter_lines = MagicMock(return_value=_alines())

    mock_stream_ctx = AsyncMock()
    mock_stream_ctx.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_stream_ctx.__aexit__ = AsyncMock(return_value=False)

    mock_http = MagicMock()
    mock_http.stream = MagicMock(return_value=mock_stream_ctx)

    with patch.object(dispatcher, "_http", mock_http):
        tokens: list[str] = []
        async for token in dispatcher._proxy_to_peer_stream(job, REMOTE_PEER):
            tokens.append(token)

    assert tokens == ["Hello", " world"]
    call_kwargs = mock_http.stream.call_args
    assert call_kwargs[0][0] == "POST"
    assert call_kwargs[0][1] == "http://remote:8001/inference/stream"
    assert call_kwargs[1]["json"]["prompt"] == "Hello"


async def test_timeout_aiter_raises_on_idle():
    """_timeout_aiter raises asyncio.TimeoutError when source stalls beyond timeout."""
    import pytest

    from daemon.scheduler.dispatcher import _timeout_aiter

    async def _slow():
        yield "first"
        await asyncio.sleep(9999)  # stall
        yield "never"

    collected: list[str] = []
    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        async for item in _timeout_aiter(_slow(), 0.01):
            collected.append(item)

    assert collected == ["first"]


async def test_proxy_to_peer_stream_timeout_triggers_fallback():
    """asyncio.TimeoutError from _proxy_to_peer_stream → dispatch_stream falls back to local."""
    dispatcher = Dispatcher()

    async def _timeout_stream(*args, **kwargs):
        if False:
            yield  # makes it an async generator
        raise TimeoutError("stalled peer")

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
        patch.object(dispatcher, "_proxy_to_peer_stream", _timeout_stream),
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

        async def drain():
            task = asyncio.create_task(_collect_stream(gen))
            await asyncio.sleep(0)
            if len(started) >= 2:
                started[1]()
            return await task

        collected = await drain()

    assert "fallback" in collected


async def test_proxy_to_peer_stream_stops_on_done_flag():
    """_proxy_to_peer_stream stops when it receives done=true even if more lines follow."""
    dispatcher = Dispatcher()

    sse_lines = [
        'data: {"token": "first", "done": false}',
        'data: {"token": "", "done": true}',
        'data: {"token": "should-not-appear", "done": false}',
    ]

    async def _alines():
        for line in sse_lines:
            yield line

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.aiter_lines = MagicMock(return_value=_alines())

    mock_stream_ctx = AsyncMock()
    mock_stream_ctx.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_stream_ctx.__aexit__ = AsyncMock(return_value=False)

    mock_http = MagicMock()
    mock_http.stream = MagicMock(return_value=mock_stream_ctx)

    with patch.object(dispatcher, "_http", mock_http):
        tokens: list[str] = []
        async for token in dispatcher._proxy_to_peer_stream(_make_job(), REMOTE_PEER):
            tokens.append(token)

    assert tokens == ["first"]
    assert "should-not-appear" not in tokens


# ── local streaming ──────────────────────────────────────────────────────────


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
    """Remote stream proxy failure → fall back to local streaming."""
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
            "_proxy_to_peer_stream",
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


# ── non-streaming remote path (dispatch, not dispatch_stream) ─────────────────


async def test_dispatch_remote_still_uses_non_streaming_proxy():
    """dispatch() (non-streaming) still uses _proxy_to_peer, not _proxy_to_peer_stream."""
    dispatcher = Dispatcher()

    proxy_result = InferenceResult(
        job_id="stream-test",
        text="remote response",
        latency_ms=30.0,
        node_path=["remote"],
        output_hash="abc",
    )

    with (
        patch.object(
            dispatcher, "_proxy_to_peer", new_callable=AsyncMock, return_value=proxy_result
        ) as mock_proxy,
        patch.object(dispatcher, "_proxy_to_peer_stream") as mock_stream_proxy,
    ):
        result = await dispatcher.dispatch(
            _make_job(),
            MagicMock(),
            MagicMock(),
            [LOCAL_PEER, REMOTE_PEER],
            local_node_id="local",
        )

    mock_proxy.assert_awaited_once()
    mock_stream_proxy.assert_not_called()
    assert result.text == "remote response"
