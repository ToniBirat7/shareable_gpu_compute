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


def _crashed(path: str, status: int) -> bool:
    """A 5xx, except the mirror's own two: 502 (it lacks the model and its
    upstream did not answer) and 503 (it is fetching it), both by design."""
    return status >= 500 and not (path.startswith("/mirror/") and status in (502, 503))


@pytest.fixture(autouse=True)
def _secured(monkeypatch, tmp_path):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    monkeypatch.setenv("DSCP_HOME", str(tmp_path))
    monkeypatch.delenv("DSCP_POOL_VERSION", raising=False)
    # The mirror fetches what it lacks from upstream; here nothing answers, so
    # no test reaches the Hub.
    monkeypatch.setenv("DSCP_MIRROR_UPSTREAM", "http://127.0.0.1:9/nowhere")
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


async def _pool(client):
    """The registered machine's token, so a device route has someone to ask as."""
    return (await client.post(f"{V1}/workers/register", json={
        "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0,
    }, headers={"authorization": f"Bearer {SECRET}"})).json()["token"]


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
                        if _crashed(path, r.status_code):
                            crashed.append(f"{method.upper()} {path} {str(body)[:80]!r} -> {r.status_code}")
        assert asked > 500
        # Most are turned away by validation (a dummy body is type-correct, not
        # meaningful, so "ab" is rarely a real id) or by a credential. Some get
        # to a handler, and this would notice if none did.
        assert reached > 50, f"only {reached} of {asked} reached a handler"
    assert not crashed, "\n".join(sorted(set(crashed))[:40])


ODD_PATHS = ["../../etc/passwd", "%2e%2e%2f", "a" * 3000, "%00", "-1", "2147483648"]
ODD_QUERIES = ["", "-1", "9" * 40, "NaN", "../x", "a" * 3000, "%00"]
RAW = [b"", b"\x00" * 64, b"{" * 5000, bytes(range(256)) * 8]


async def test_a_hostile_path_query_or_raw_body_never_crashes_a_route():
    """The other three places a stranger's text arrives: what stands where an
    id goes, every query parameter, and a body that is bytes and not JSON."""
    from daemon.coordinator import create_app

    app = create_app()
    spec = app.openapi()
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    crashed: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        credentials = [OPERATOR, await _pool(client), SECRET]
        asked = 0
        for path, methods in sorted(spec["paths"].items()):
            if path == f"{V1}/events":  # a stream that never ends
                continue
            for method, op in methods.items():
                if (method.upper(), path) in SKIP:
                    continue
                queries = [p["name"] for p in op.get("parameters", []) if p["in"] == "query"]
                raw = "application/json" not in op.get("requestBody", {}).get("content", {}) \
                    and bool(op.get("requestBody"))
                for odd in ODD_PATHS:
                    url = re.sub(r"\{(\w+)\}", lambda _, odd=odd: odd, path) if "{" in path else None
                    if url is None:
                        break
                    for token in credentials:
                        r = await client.request(method, url, headers={"authorization": f"Bearer {token}"})
                        asked += 1
                        if _crashed(path, r.status_code):
                            crashed.append(f"{method.upper()} {path} as {odd[:20]!r} -> {r.status_code}")
                base = re.sub(r"\{(\w+)\}", "1", path)
                for q in ODD_QUERIES if queries else ():
                    for token in credentials:
                        r = await client.request(
                            method, base, params={name: q for name in queries},
                            headers={"authorization": f"Bearer {token}"},
                        )
                        asked += 1
                        if _crashed(path, r.status_code):
                            crashed.append(f"{method.upper()} {path} ?{q[:20]!r} -> {r.status_code}")
                for blob in RAW if raw else ():
                    for token in credentials:
                        r = await client.request(
                            method, base, content=blob,
                            headers={"authorization": f"Bearer {token}"},
                        )
                        asked += 1
                        if _crashed(path, r.status_code):
                            crashed.append(f"{method.upper()} {path} raw {len(blob)} bytes -> {r.status_code}")
        assert asked > 500
    assert not crashed, "\n".join(sorted(set(crashed))[:40])


ODD_HEADERS = [
    ("content-range", "bytes 5-2/10"), ("content-range", "bytes */x"), ("content-range", "bytes */*"),
    ("content-range", "bytes 0-99999999999999999999/1"), ("content-range", "bytes -1-3/4"),
    ("content-range", "garbage"), ("content-range", "bytes 0-1/0"), ("content-range", "bytes " + "9" * 400 + "-1/2"),
    ("range", "bytes=5-2"), ("range", "bytes=-"), ("range", "bytes=-0"), ("range", "bytes=0-99999999999999999999"),
    ("range", "bytes=,"), ("range", "bytes=0-1,2-3,4-5"), ("range", "garbage"), ("range", "bytes=" + "9" * 400),
    ("x-dscp-sha256", "x"), ("x-dscp-sha256", "0" * 64), ("x-dscp-sha256", "Z" * 5000),
    ("x-dscp-node-id", "../../x"), ("x-dscp-node-id", "a" * 5000), ("x-request-id", "a" * 5000),
    ("authorization", "Bearer"), ("authorization", "Bearer "), ("authorization", "Basic abc"),
    ("authorization", "Bearer " + "a" * 5000), ("authorization", ""), ("content-length", "-1"),
]


async def test_a_hostile_header_never_crashes_a_route():
    """Content-Range and Range are parsed by hand, and a few more headers are
    read, so each is sent in forms nothing legitimate sends."""
    from daemon.coordinator import create_app

    app = create_app()
    spec = app.openapi()
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    crashed: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        credentials = [OPERATOR, await _pool(client)]
        asked = 0
        for path, methods in sorted(spec["paths"].items()):
            if path == f"{V1}/events":
                continue
            for method, op in methods.items():
                if (method.upper(), path) in SKIP:
                    continue
                base = re.sub(r"\{(\w+)\}", "1", path)
                body = b"\x00" * 16 if op.get("requestBody") else None
                for name, value in ODD_HEADERS:
                    for token in credentials:
                        headers = {"authorization": f"Bearer {token}"}
                        headers[name] = value
                        try:
                            r = await client.request(method, base, content=body, headers=headers)
                        except httpx.InvalidURL:
                            continue
                        asked += 1
                        if _crashed(path, r.status_code):
                            crashed.append(f"{method.upper()} {path} {name}: {value[:30]!r} -> {r.status_code}")
        assert asked > 500
    assert not crashed, "\n".join(sorted(set(crashed))[:40])
