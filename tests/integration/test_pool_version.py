"""One version per pool, said at registration (4.7, Sprint P's first step).

The frame header carries no version, so two releases in one pool fail as
`FrameTooLarge` in the middle of a job. A coordinator that knows what it runs
refuses another version at the door, with the command that fixes it.
"""

from __future__ import annotations

import httpx
import pytest

BODY = {"node_id": "lab0", "tier": 1, "vram_free_gb": 12.0, "vram_total_gb": 12.0,
        "tflops": 12.7, "gpu_name": "RTX 3060", "host": "10.0.0.1"}


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    monkeypatch.delenv("DSCP_POOL_VERSION", raising=False)
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    yield
    reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


async def test_a_coordinator_that_was_not_told_a_version_enforces_none(client):
    r = await client.post("/api/v1/workers/register", json={**BODY, "version": "0.3.0"})
    assert r.status_code == 200 and r.json()["pool_version"] == ""
    r = await client.post("/api/v1/workers/register", json=BODY)
    assert r.status_code == 200


async def test_the_same_version_joins_and_is_shown(client, monkeypatch):
    monkeypatch.setenv("DSCP_POOL_VERSION", "0.11.0")
    r = await client.post("/api/v1/workers/register", json={**BODY, "version": "0.11.0"})
    assert r.status_code == 200 and r.json()["pool_version"] == "0.11.0"
    (worker,) = (await client.get("/api/v1/workers")).json()["workers"]
    assert worker["version"] == "0.11.0"


@pytest.mark.parametrize("said", ["0.10.1", "0.12.0", ""])
async def test_another_version_is_refused_with_the_command_that_fixes_it(client, monkeypatch, said):
    monkeypatch.setenv("DSCP_POOL_VERSION", "0.11.0")
    body = {**BODY, "version": said} if said else BODY
    r = await client.post("/api/v1/workers/register", json=body)
    assert r.status_code == 409
    assert r.headers["x-dscp-pool-version"] == "0.11.0"
    assert "dscp upgrade v0.11.0" in r.json()["detail"]
    # And it is not in the pool: nothing can be planned onto it.
    assert (await client.get("/api/v1/workers")).json()["count"] == 0


async def test_what_a_machine_says_is_wrong_is_shown_and_then_gone(client):
    """Its problems ride the heartbeat, cut to the catalogue, and an empty list
    is how the pool learns one was fixed."""
    await client.post("/api/v1/workers/register", json=BODY)
    low = {"code": "disk-low", "kind": "one-action", "sentence": "1.2 GB is left.",
           "remedy": "dscp storage clear"}
    r = await client.post("/api/v1/workers/heartbeat", json={
        "node_id": "lab0", "problems": [low, {"code": "made-up", "sentence": "x"}]})
    assert r.status_code == 200, r.text
    (worker,) = (await client.get("/api/v1/workers")).json()["workers"]
    assert worker["problems"] == [low]

    # A beat that says nothing about problems (an older worker) changes nothing.
    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0"})
    (worker,) = (await client.get("/api/v1/workers")).json()["workers"]
    assert worker["problems"] == [low]

    await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0", "problems": []})
    (worker,) = (await client.get("/api/v1/workers")).json()["workers"]
    assert worker["problems"] == []


async def test_the_pools_release_is_served_to_a_machine_on_another_version(client, monkeypatch, tmp_path):
    # What `dscp coordinator` holds (`worker/src/release.rs`, `mirror`): the
    # signed list and the assets it names, and nothing else in that folder.
    asset = "dscp-worker-x86_64-unknown-linux"
    (tmp_path / "SHA256SUMS").write_text(f"{'ab' * 32}  {asset}\n")
    (tmp_path / "SHA256SUMS.sig").write_bytes(b"\x01" * 64)
    (tmp_path / asset).write_bytes(b"the release")
    (tmp_path / "secrets.json").write_text("{}")
    r = await client.get(f"/api/v1/release/{asset}")
    assert r.status_code == 404 and "holds no release" in r.json()["detail"]

    monkeypatch.setenv("DSCP_RELEASE_DIR", str(tmp_path))
    assert (await client.get(f"/api/v1/release/{asset}")).content == b"the release"
    assert (await client.get("/api/v1/release/SHA256SUMS.sig")).content == b"\x01" * 64
    for name in ["secrets.json", "..%2Fsecrets.json", "missing"]:
        assert (await client.get(f"/api/v1/release/{name}")).status_code == 404, name


async def test_another_platforms_release_is_fetched_once_and_only_when_it_hashes_right(
        client, monkeypatch, tmp_path):
    """A Linux coordinator holds its own build only, so a Windows laptop or a
    Mac in its pool had no release to align to (D40)."""
    import hashlib

    from daemon.api import orchestrator

    good, bad = b"a windows build", b"something else"
    win, mac = "dscp-worker-x86_64-pc-windows.exe", "dscp-worker-aarch64-apple-darwin"
    (tmp_path / "SHA256SUMS").write_text(
        f"{hashlib.sha256(good).hexdigest()}  {win}\n{hashlib.sha256(good).hexdigest()}  {mac}\n")
    (tmp_path / "SHA256SUMS.sig").write_bytes(b"\x01" * 64)
    monkeypatch.setenv("DSCP_RELEASE_DIR", str(tmp_path))
    asked: list[str] = []

    class Answer:
        def __init__(self, body: bytes) -> None:
            self.body = [body, b""]

        def read(self, _n: int) -> bytes:
            return self.body.pop(0)

        def __enter__(self) -> Answer:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    def urlopen(req, timeout):  # noqa: ARG001
        asked.append(req.full_url)
        return Answer(bad if req.full_url.endswith(mac) else good)

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    # No upstream named: nothing is fetched.
    assert (await client.get(f"/api/v1/release/{win}")).status_code == 404 and asked == []
    monkeypatch.setenv("DSCP_RELEASE_UPSTREAM", "https://github.com/o/r/releases/download/v1")
    assert (await client.get(f"/api/v1/release/{win}")).content == good
    assert (await client.get(f"/api/v1/release/{win}")).content == good
    assert asked == [f"https://github.com/o/r/releases/download/v1/{win}"], "fetched once"
    # A copy that does not hash to the signed list is not kept or served.
    assert (await client.get(f"/api/v1/release/{mac}")).status_code == 404
    assert not (tmp_path / mac).exists() and not list(tmp_path.glob(".*part"))
    assert orchestrator.RELEASE_ASSET_MAX > 50 * 1024 * 1024


async def test_the_python_a_runtime_is_built_on_is_served_and_nothing_beside_it(client, monkeypatch, tmp_path):
    build = "cpython-3.12.15+20261003-x86_64-unknown-linux-gnu-install_only.tar.gz"
    (tmp_path / build).write_bytes(b"python")
    (tmp_path / "secrets.json").write_text("{}")
    assert (await client.get(f"/api/v1/runtime/{build}")).status_code == 404
    monkeypatch.setenv("DSCP_RUNTIME_DIR", str(tmp_path))
    assert (await client.get(f"/api/v1/runtime/{build.replace('+', '%2B')}")).content == b"python"
    for name in ["secrets.json", "..%2Fsecrets.json", build.replace("3.12.15", "3.11.1")]:
        assert (await client.get(f"/api/v1/runtime/{name}")).status_code == 404, name
