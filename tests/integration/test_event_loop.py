"""An async route never waits on the shared lock on the event loop (D6).

Every `def` route runs on a worker thread, so one waiting on the lock waits
alone. An `async def` route runs on the event loop, and one that took the
lock there while a thread held it for seconds - a barrier, a merge, a
checkpoint rotation - stopped uvicorn accepting anything: heartbeats, the
event stream and the page all stalled, and the detector condemned machines
that were fine.
"""

from __future__ import annotations

import asyncio
import threading

import httpx
import pytest

# How long the test's thread holds the lock when nothing answers the page.
LIMIT_S = 10.0


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    yield
    reset_state()


@pytest.mark.parametrize("method,path", [
    ("POST", "/api/v1/jobs/j/sync/0?node_id=lab0"),
    ("POST", "/api/v1/jobs/j/adapter?node_id=lab0&rank=8&alpha=16&targets=q_proj&step=0"),
    ("GET", "/api/v1/jobs/j/requests?node_id=lab0&wait=0"),
    ("POST", "/v1/chat/completions"),
])
async def test_a_route_waiting_on_the_lock_does_not_stop_the_others(method, path):
    from daemon.api import orchestrator
    from daemon.coordinator import create_app

    app = create_app()
    held = threading.Event()
    answered = threading.Event()
    released = threading.Event()

    def hold() -> None:
        # Until the page is answered. A page that waits on this lock is
        # answered only once it is let go, after `LIMIT_S`, and that is the
        # failure. No figure of seconds stands in for it: a limit of 0.75 s
        # failed on a loaded machine with nothing waiting on the lock.
        with orchestrator._jobs.lock:
            held.set()
            answered.wait(LIMIT_S)
            released.set()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        holder = threading.Thread(target=hold)
        holder.start()
        held.wait()
        body = {"json": {"model": "m", "messages": [{"role": "user", "content": "hi"}]}} \
            if path.startswith("/v1/") else {"content": b"x"}
        waiting = asyncio.create_task(c.request(method, path, **body))
        await asyncio.sleep(0.05)
        r = await c.get("/api/v1/pool")
        while_held = not released.is_set()
        answered.set()
        await waiting
        holder.join()
    assert r.status_code == 200
    assert while_held, f"the page was answered only after the lock was let go, behind {method} {path}"
