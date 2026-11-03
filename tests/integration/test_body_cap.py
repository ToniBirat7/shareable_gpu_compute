"""A request body is measured before anything reads it (D2).

Every JSON route parses its whole body before its handler runs, so before any
credential is checked: one 300 MB POST to an open route took a real coordinator
from 83 MB to 983 MB, and was answered. These run against the app the binary
serves, `coordinator.create_app()`.
"""

from __future__ import annotations

import httpx
import pytest

from daemon import coordinator

OPEN = "/api/v1/devices/challenge"


@pytest.fixture
async def client():
    from daemon.api.orchestrator import reset_state

    reset_state()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=coordinator.create_app(db_path=None)), base_url="http://test"
    ) as c:
        yield c
    reset_state()


async def test_a_body_declared_over_the_cap_is_refused_unread(client):
    big = b'{"device_id": "' + b"a" * coordinator.MAX_BODY + b'"}'
    r = await client.post(OPEN, content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413


async def test_a_chunked_body_is_cut_off_where_it_passes_the_cap():
    """No length declared: what the app is handed is counted, and past the cap
    it is told the client has gone instead of being handed more."""
    read: list[int] = []
    gone: list[bool] = []

    async def app(scope, receive, send):
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                gone.append(True)
                return
            read.append(len(message.get("body", b"")))
            if not message.get("more_body"):
                return

    mb = 1 << 20
    messages = iter([{"type": "http.request", "body": b"a" * mb, "more_body": True}] * 40
                    + [{"type": "http.request", "body": b"", "more_body": False}])

    async def receive():
        return next(messages)

    await coordinator.BodyCap(app)({"type": "http", "path": OPEN, "headers": []}, receive, None)
    assert gone == [True]
    assert sum(read) <= coordinator.MAX_BODY


async def test_an_ordinary_body_is_untouched(client):
    r = await client.post(OPEN, json={"device_id": "dev-1"})
    assert r.status_code != 413


async def test_the_routes_that_take_files_keep_their_own_caps():
    assert coordinator.STREAMED.match("/api/v1/jobs/j1/adapter")
    assert coordinator.STREAMED.match("/api/v1/jobs/j1/sync/3")
    assert coordinator.STREAMED.match("/api/v1/jobs/j1/sync/3/share")
    assert coordinator.STREAMED.match("/api/v1/datasets")
    assert coordinator.STREAMED.match("/api/v1/corpora/c1")
    assert not coordinator.STREAMED.match(OPEN)
    assert not coordinator.STREAMED.match("/api/v1/jobs/j1/progress")
