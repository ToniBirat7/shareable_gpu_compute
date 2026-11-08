"""What a browser is told about the coordinator's answers (UI review, 2026-11-08).

The operator's token lives in the dashboard origin's storage, and much of what
the pages show a Tier 2 laptop chose. The pages had no policy, could be framed,
and any page anyone on the network opened could read the API.
"""

from __future__ import annotations

import httpx
import pytest

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    yield
    reset_state()


def _client(web_dir: str | None) -> httpx.AsyncClient:
    from daemon.coordinator import create_app

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(web_dir=web_dir)),
                             base_url="http://test")


async def test_the_pages_carry_a_policy_and_cannot_be_framed(tmp_path):
    (tmp_path / "index.html").write_text("<html><body>pool</body></html>")
    async with _client(str(tmp_path)) as c:
        page = await c.get("/")
        assert page.status_code == 200
        csp = page.headers.get("content-security-policy", "")
        assert "frame-ancestors 'none'" in csp and "object-src 'none'" in csp, csp
        assert page.headers.get("x-frame-options") == "DENY"
        assert page.headers.get("x-content-type-options") == "nosniff"
        api = await c.get("/api/v1/workers")
        assert api.headers.get("x-content-type-options") == "nosniff"


async def test_another_origin_cannot_read_the_api_of_a_coordinator_serving_its_pages(tmp_path):
    (tmp_path / "index.html").write_text("<html></html>")
    async with _client(str(tmp_path)) as c:
        r = await c.get("/api/v1/workers", headers={"origin": "https://evil.example"})
        assert "access-control-allow-origin" not in r.headers
    # Without the pages, in development, the dashboard is another origin.
    async with _client(None) as c:
        r = await c.get("/api/v1/workers", headers={"origin": "http://localhost:3000"})
        assert r.headers.get("access-control-allow-origin") == "*"
