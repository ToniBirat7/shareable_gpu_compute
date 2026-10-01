"""The coordinator serves the dashboard's static export beside its API (D36)."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from daemon.coordinator import create_app


@pytest.fixture
def web(tmp_path):
    """Shaped like `DSCP_EXPORT=1 next build`: a directory per page."""
    out = tmp_path / "web"
    (out / "fleet").mkdir(parents=True)
    (out / "_next" / "static").mkdir(parents=True)
    (out / "index.html").write_text("<html>home</html>")
    (out / "fleet" / "index.html").write_text("<html>fleet</html>")
    (out / "404.html").write_text("<html>not here</html>")
    (out / "_next" / "static" / "a.js").write_text("console.log(1)")
    return out


def test_the_pages_and_the_api_share_one_port(tmp_path, web):
    with TestClient(create_app(str(tmp_path / "o.db"), str(web))) as client:
        assert client.get("/").text == "<html>home</html>"
        assert client.get("/fleet/").text == "<html>fleet</html>"
        assert client.get("/_next/static/a.js").status_code == 200
        # The pages take what is left, never the API's paths.
        assert client.get("/api/v1/workers").json().keys() >= {"workers"}
        assert client.get("/health").json()["status"] == "ok"
        missing = client.get("/no-such-page/")
        assert missing.status_code == 404 and "not here" in missing.text
        assert client.get("/api/v1/no-such-route").status_code == 404


def test_a_coordinator_without_the_pages_is_still_the_api(tmp_path):
    """A build made before the dashboard was exported carries none, and a
    directory that is not an export is not served as one."""
    for web_dir in (None, str(tmp_path / "absent"), str(tmp_path)):
        with TestClient(create_app(str(tmp_path / "o.db"), web_dir)) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/").status_code == 404
