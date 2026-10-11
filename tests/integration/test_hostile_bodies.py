"""No route answers a hostile body with a crash (ZERO_SETUP 4.15, Sprint T).

`test_route_owners.py` asks every route with a body its own validation takes.
This asks with one that is wrong: each field in turn replaced by something of
another type, absurdly large, or built to be taken for a path, and the whole
body replaced by something that is not an object. Whatever the answer, it must
be an answer: a 4xx, or a 200 for something harmless. A 500, or an exception
out of the handler, is a route that trusts its caller's types.

Every credential the pool has is tried, because a route is only reached past
its own check, and the owner's token reaches most of them.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import pytest

from tests.integration.test_route_owners import OPERATOR, SECRET, V1, _dummy

# Routes that act on the machine they run on rather than on the pool's state:
# a hostile body is a reason to read them, not to call them here.
SKIP = {
    ("POST", f"{V1}/pool/takeover"),
    ("POST", f"{V1}/pool/handover/done"),
}

BAD = [None, -1, 2**63, 2**200, 1e308, "x" * 5000, "../../../etc/passwd", "\x00", True, [], {}, [[]], {"a": {"b": [None]}}]
WHOLE = [None, [], "text", 0, [1, 2, 3]]


@pytest.fixture(autouse=True)
def _secured(monkeypatch, tmp_path):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    monkeypatch.setenv("DSCP_HOME", str(tmp_path))
    monkeypatch.delenv("DSCP_POOL_VERSION", raising=False)
    from daemon.api import auth
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    # A database, because the routes that keep devices, pairings and invitations
    # answer 503 ("keeps no store") without one, and so would not be tried.
    reset_state(str(tmp_path / "pool.db"))
    auth.configure(SECRET, OPERATOR)
    yield
    auth.configure("", "")
    reset_state()


def _bodies(good: Any):
    yield from WHOLE
    if isinstance(good, dict):
        for name in good:
            for bad in BAD:
                yield {**good, name: bad}
        for name in good:
            yield {k: v for k, v in good.items() if k != name}


async def test_a_hostile_body_never_crashes_a_route():
    from daemon.coordinator import create_app

    app = create_app()
    spec = app.openapi()
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    crashed: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        device = (await client.post(f"{V1}/workers/register", json={
            "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0,
        }, headers={"authorization": f"Bearer {SECRET}"})).json()["token"]
        credentials = [OPERATOR, device, SECRET]
        asked = reached = 0
        for path, methods in sorted(spec["paths"].items()):
            for method, op in methods.items():
                content = op.get("requestBody", {}).get("content", {})
                if "application/json" not in content or (method.upper(), path) in SKIP:
                    continue
                good = _dummy(content["application/json"]["schema"], spec)
                url = re.sub(r"\{(\w+)\}", "1", path)
                for body in _bodies(good):
                    for token in credentials:
                        r = await client.request(
                            method, url, json=body,
                            headers={"authorization": f"Bearer {token}"},
                        )
                        asked += 1
                        reached += r.status_code not in (401, 403, 422)
                        if r.status_code >= 500:
                            crashed.append(f"{method.upper()} {path} {str(body)[:80]!r} -> {r.status_code}")
        assert asked > 500
        # Most are turned away by validation (a dummy body is type-correct, not
        # meaningful, so "ab" is rarely a real id) or by a credential. Some get
        # to a handler, and this would notice if none did.
        assert reached > 50, f"only {reached} of {asked} reached a handler"
    assert not crashed, "\n".join(sorted(set(crashed))[:40])
