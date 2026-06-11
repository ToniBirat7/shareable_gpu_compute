"""Unit tests for dispatcher request-level routing."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from daemon.scheduler.dispatcher import Dispatcher, InferenceJob, InferenceResult


def _make_job(**kwargs) -> InferenceJob:
    return InferenceJob(
        job_id="test-job",
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        prompt="Hello",
        max_tokens=10,
        **kwargs,
    )


def _make_model():
    model = MagicMock()
    model.parameters.return_value = iter([MagicMock(device="cpu")])
    return model


def _make_tokenizer(text_output: str = "world"):
    tok = MagicMock()
    tok.return_value = {"input_ids": MagicMock()}
    tok.return_value["input_ids"].to = MagicMock(return_value=MagicMock(shape=[1, 3]))
    tok.eos_token_id = 2
    tok.decode = MagicMock(return_value=text_output)
    return tok


LOCAL_PEER = {"node_id": "local-node", "vram_free_gb": 3.0}
REMOTE_PEER_BETTER = {
    "node_id": "remote-node",
    "vram_free_gb": 5.0,
    "api_url": "http://remote:8001",
}
REMOTE_PEER_WORSE = {
    "node_id": "remote-node",
    "vram_free_gb": 1.0,
    "api_url": "http://remote:8001",
}


async def test_single_local_peer_runs_locally():
    dispatcher = Dispatcher()
    model = _make_model()
    tok = _make_tokenizer("hi")

    fake_generate = MagicMock(return_value=MagicMock())
    fake_generate.return_value.__getitem__ = MagicMock(return_value=MagicMock())
    model.generate = fake_generate

    with patch(
        "daemon.scheduler.dispatcher.Dispatcher._proxy_to_peer",
        new_callable=AsyncMock,
    ) as mock_proxy:
        # Patch run_in_executor to return fake output_ids
        import asyncio

        async def fake_run_in_executor(pool, fn):
            class FakeIds:
                def __getitem__(self, i):
                    class FakeTensor:
                        shape = [1, 3]

                        def __getitem__(self, s):
                            return []
                    return FakeTensor()
            return FakeIds()

        loop = asyncio.get_event_loop()
        with patch.object(loop, "run_in_executor", side_effect=fake_run_in_executor):
            await dispatcher.dispatch(
                _make_job(), model, tok, [LOCAL_PEER], local_node_id="local-node"
            )

        mock_proxy.assert_not_called()


async def test_remote_peer_better_vram_proxied():
    dispatcher = Dispatcher()

    proxy_result = InferenceResult(
        job_id="test-job",
        text="proxied response",
        latency_ms=50.0,
        node_path=["remote-node"],
        output_hash="abc123",
    )

    with patch.object(
        dispatcher, "_proxy_to_peer", new_callable=AsyncMock, return_value=proxy_result
    ) as mock_proxy:
        result = await dispatcher.dispatch(
            _make_job(),
            MagicMock(),
            MagicMock(),
            [LOCAL_PEER, REMOTE_PEER_BETTER],
            local_node_id="local-node",
        )

    mock_proxy.assert_awaited_once()
    assert result.text == "proxied response"
    assert result.node_path == ["remote-node"]


async def test_remote_peer_worse_vram_runs_locally():
    """When local has more VRAM than remote, run locally."""
    dispatcher = Dispatcher()

    with patch.object(
        dispatcher, "_proxy_to_peer", new_callable=AsyncMock
    ) as mock_proxy, patch(
        "daemon.scheduler.dispatcher.asyncio.get_running_loop"
    ) as mock_loop:
        mock_loop.return_value.run_in_executor = AsyncMock(
            return_value=_fake_output_ids()
        )
        with patch("daemon.scheduler.dispatcher.random.random", return_value=1.0):
            await dispatcher.dispatch(
                _make_job(),
                _make_model(),
                _fake_tokenizer(),
                [LOCAL_PEER, REMOTE_PEER_WORSE],
                local_node_id="local-node",
            )

    mock_proxy.assert_not_called()


async def test_remote_dispatch_failure_falls_back_locally():
    """If remote /inference call fails, fall back to local execution."""
    dispatcher = Dispatcher()

    with patch.object(
        dispatcher,
        "_proxy_to_peer",
        new_callable=AsyncMock,
        side_effect=Exception("connection refused"),
    ) as mock_proxy, patch(
        "daemon.scheduler.dispatcher.asyncio.get_running_loop"
    ) as mock_loop:
        mock_loop.return_value.run_in_executor = AsyncMock(
            return_value=_fake_output_ids()
        )
        with patch("daemon.scheduler.dispatcher.random.random", return_value=1.0):
            result = await dispatcher.dispatch(
                _make_job(),
                _make_model(),
                _fake_tokenizer(),
                [LOCAL_PEER, REMOTE_PEER_BETTER],
                local_node_id="local-node",
            )

    mock_proxy.assert_awaited_once()
    assert result.text == "hello world"  # from _fake_tokenizer


async def test_proxy_to_peer_posts_correctly():
    """_proxy_to_peer POSTs to api_url/inference and parses response."""
    dispatcher = Dispatcher()
    job = _make_job()

    mock_response = MagicMock()
    mock_response.json.return_value = {
        "text": "remote output",
        "latency_ms": 42.0,
        "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    }
    mock_response.raise_for_status = MagicMock()

    mock_http = AsyncMock()
    mock_http.__aenter__ = AsyncMock(return_value=mock_http)
    mock_http.__aexit__ = AsyncMock(return_value=False)
    mock_http.post = AsyncMock(return_value=mock_response)

    with patch("daemon.scheduler.dispatcher.httpx.AsyncClient", return_value=mock_http):
        result = await dispatcher._proxy_to_peer(job, REMOTE_PEER_BETTER)

    mock_http.post.assert_awaited_once()
    call_args = mock_http.post.call_args
    assert call_args[0][0] == "http://remote:8001/inference"
    assert call_args[1]["json"]["prompt"] == "Hello"
    assert result.text == "remote output"
    assert result.latency_ms == 42.0
    assert result.node_path == ["remote-node"]


# ── helpers ─────────────────────────────────────────────────────────────────

def _fake_output_ids():
    class FakeIds:
        def __getitem__(self, _):
            class Inner:
                shape = [1, 3]
                def __getitem__(self, s): return []
            return Inner()
    return FakeIds()


def _fake_tokenizer(text: str = "hello world"):
    tok = MagicMock()
    inner = MagicMock()
    inner.shape = [1, 3]
    inner.__getitem__ = MagicMock(return_value=[])
    tok.return_value = {"input_ids": inner}
    tok.return_value["input_ids"].to = MagicMock(return_value=inner)
    tok.eos_token_id = 2
    tok.decode = MagicMock(return_value=text)
    return tok
