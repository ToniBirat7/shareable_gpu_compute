"""The campus model mirror, over its real HTTP surface (#34).

The property that matters is that **a worker needs no new code to use it**.
`daemon/models/fetch.py` already speaks the Hub's two paths and already reads
`DSCP_MODEL_MIRROR`, so the test that settles this issue is the one that points
a real `fetch()` at a real orchestrator and gets a verified model out - not one
that checks the routes return plausible JSON.

Everything else here is about the two ways a mirror can be wrong. It can be
**cold**, which must be a wait rather than a failure, and it can be **fed the
wrong bytes**, which must be caught by the client rather than trusted.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import httpx
import pytest
import uvicorn

from daemon.models import fetch

WEIGHTS = b"\x11" * 8192
CONFIG = b'{"model_type": "llama", "num_hidden_layers": 2}'
REPO = "org/tiny"


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


@pytest.fixture
def mirror_dir(tmp_path, monkeypatch):
    root = tmp_path / "mirror"
    monkeypatch.setenv("DSCP_MIRROR_DIR", str(root))
    # The mirror's own cache is not under D15's cap, and these tests should not
    # depend on how full the developer's disk is either.
    monkeypatch.setattr("daemon.models.cache.DISK_FLOOR", 0.0)
    return root


def seed(root: Path, blobs: dict[str, bytes] = None) -> dict[str, bytes]:
    """A pre-warmed mirror, which is the closed-network case: an operator put
    the weights there and there is no Hub to ask."""
    blobs = blobs or {"model.safetensors": WEIGHTS, "config.json": CONFIG}
    model_dir = root / "org" / "tiny"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, data in blobs.items():
        (model_dir / name).write_bytes(data)
    (model_dir / fetch.MANIFEST).write_text(json.dumps({
        "repo": REPO,
        "files": [
            {"name": n, "size": len(d),
             "sha256": digest(d) if n.endswith(".safetensors") else ""}
            for n, d in sorted(blobs.items())
        ],
    }))
    return blobs


@pytest.fixture
def served(mirror_dir, monkeypatch):
    """The mirror router, on a real socket.

    A real server rather than `ASGITransport`, and that is the point: `fetch.py`
    reaches for `urllib` against a URL, so the only way to test the shipped
    client unchanged is to give it something to connect to.

    The app the binary runs, `coordinator.create_app()`, and not the router on
    an app of the test's own: that is how these passed while the shipped
    coordinator answered every mirror request 404. Its lifespan is off, so no
    dispatcher thread starts; nothing here is about startup.
    """
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings
    from daemon.coordinator import create_app
    from daemon.models import mirror

    get_settings.cache_clear()
    reset_state()
    # A warm that failed in one test is not that of the next (D112).
    monkeypatch.setattr(mirror, "_failed", {})
    app = create_app(db_path=None)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", lifespan="off")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            pytest.fail("the orchestrator did not start")
    port = server.servers[0].sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{port}/mirror"
    monkeypatch.setenv("DSCP_MODEL_MIRROR", base)
    # Upstream is somewhere nothing listens, so no test here waits on the real
    # Hub's latency; the one that wants a named upstream sets its own.
    monkeypatch.setenv("DSCP_MIRROR_UPSTREAM", "http://127.0.0.1:9/nowhere")
    yield base, mirror_dir
    server.should_exit = True
    thread.join(timeout=10)
    reset_state()


# ─────────────── the thing the issue is actually about ───────────────


def test_a_worker_fetches_a_whole_model_from_the_mirror(served, tmp_path):
    """The one that settles #34: the shipped `fetch()`, pointed at the
    orchestrator instead of the Hub, produces a verified model.

    No new client code, no new protocol - `DSCP_MODEL_MIRROR` is the entire
    change on a worker, which is what makes this deployable rather than a
    second thing to keep in step.
    """
    base, root = served
    blobs = seed(root)

    got = fetch.fetch(REPO, tmp_path / "models", name="tiny")

    assert got["verified"] is True
    assert got["files"] == len(blobs)
    for name, data in blobs.items():
        assert (tmp_path / "models" / "tiny" / name).read_bytes() == data


def test_the_second_worker_downloads_the_same_bytes_without_touching_the_hub(
    served, tmp_path
):
    """Thirty laptops pulling one model is what this exists to stop being 150 GB
    over the uplink. Two is enough to show the shape: the mirror answers both
    from its own disk, and neither goes upstream."""
    base, root = served
    seed(root)
    first = fetch.fetch(REPO, tmp_path / "a", name="tiny")
    second = fetch.fetch(REPO, tmp_path / "b", name="tiny")
    assert first["verified"] and second["verified"]
    assert (tmp_path / "a" / "tiny" / "model.safetensors").read_bytes() == WEIGHTS
    assert (tmp_path / "b" / "tiny" / "model.safetensors").read_bytes() == WEIGHTS


def test_a_resumed_download_asks_for_a_range_and_gets_one(served, tmp_path):
    """A worker's resume is the reason the mirror has to speak Range at all, and
    it is the path #30 built. A mirror that answered 200 to a Range request
    would make the client append a whole file to a partial one."""
    base, root = served
    seed(root)
    target = tmp_path / "models" / "tiny"
    target.mkdir(parents=True)
    # Half a file already there, as an interrupted transfer leaves it.
    (target / "model.safetensors.part").write_bytes(WEIGHTS[:4096])

    got = fetch.fetch(REPO, tmp_path / "models", name="tiny")

    assert got["verified"] is True
    assert (target / "model.safetensors").read_bytes() == WEIGHTS
    # Only the missing half crossed the wire.
    assert got["downloaded"] < len(WEIGHTS)


# ───────────────────────── ranges, directly ─────────────────────────


def test_a_range_request_returns_exactly_those_bytes(served):
    base, root = served
    seed(root)
    url = f"{base}/{REPO}/resolve/main/model.safetensors"
    r = httpx.get(url, headers={"range": "bytes=100-199"})
    assert r.status_code == 206
    assert r.content == WEIGHTS[100:200]
    assert r.headers["content-range"] == f"bytes 100-199/{len(WEIGHTS)}"


def test_an_open_ended_range_runs_to_the_end(served):
    base, root = served
    seed(root)
    r = httpx.get(f"{base}/{REPO}/resolve/main/model.safetensors",
                  headers={"range": f"bytes={len(WEIGHTS) - 10}-"})
    assert r.status_code == 206
    assert r.content == WEIGHTS[-10:]


def test_a_range_past_the_end_is_a_416_and_not_a_short_body(served):
    """A short body would be read as the file, and the digest check would then
    blame the wrong thing."""
    base, root = served
    seed(root)
    r = httpx.get(f"{base}/{REPO}/resolve/main/model.safetensors",
                  headers={"range": f"bytes={len(WEIGHTS) + 10}-"})
    assert r.status_code == 416


def test_no_range_returns_the_whole_file(served):
    base, root = served
    seed(root)
    r = httpx.get(f"{base}/{REPO}/resolve/main/model.safetensors")
    assert r.status_code == 200
    assert r.content == WEIGHTS
    assert r.headers["accept-ranges"] == "bytes"


# ───────────────────── what the mirror is not trusted for ─────────────────────


def test_a_mirror_serving_the_wrong_bytes_is_caught_by_the_client(served, tmp_path):
    """The property that makes a mirror safe to run at all: it can **withhold** a
    model but cannot substitute one.

    The digest comes from the manifest and the bytes come from the mirror, and a
    worker checks one against the other. This is the same argument
    `DSCP_RELEASE_BASE` rests on in #28 - and it matters more here, because "an
    operator put the wrong weights in the cache" is a likelier accident than an
    attack.
    """
    base, root = served
    seed(root)
    # The manifest still says the real digest; the file no longer matches it.
    (root / "org" / "tiny" / "model.safetensors").write_bytes(b"\x22" * 8192)

    with pytest.raises(fetch.FetchError, match="do not match the published sha256"):
        fetch.fetch(REPO, tmp_path / "models", name="tiny")

    # And the bad partial is gone, so a retry does not resume from known-bad bytes.
    assert not (tmp_path / "models" / "tiny" / "model.safetensors.part").exists()


def test_the_mirror_refuses_to_serve_outside_its_own_directory(served):
    """A path traversal here reads any file the orchestrator can, which on a lab
    machine is a great deal more than model weights."""
    base, root = served
    seed(root)
    for name in ("../../etc/passwd", "..%2f..%2fetc%2fpasswd", "/etc/passwd"):
        r = httpx.get(f"{base}/{REPO}/resolve/main/{name}")
        assert r.status_code in (400, 404), f"{name} was not refused: {r.status_code}"


# ─────────────────────────── the cold cache ───────────────────────────


def a_job_on(base: str, repo: str) -> None:
    """A job in the pool that trains `repo`, which is what the mirror warms for."""
    configs = Path(__file__).resolve().parents[1] / "fixtures" / "configs"
    api = f"{base.removesuffix('/mirror')}/api/v1"
    httpx.post(f"{api}/workers/register", json={
        "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
    }).raise_for_status()
    r = httpx.post(f"{api}/jobs", json={
        "model_name": repo, "config": json.loads((configs / "smollm2-135m.json").read_text()),
        "seq_len": 256, "dtype": "bfloat16",
    })
    assert r.status_code == 200, r.text


def test_a_model_the_mirror_does_not_have_is_a_503_and_not_a_404(served):
    """503 says "come back", 404 says "there is no such thing". A worker told
    404 would fail its job over a model that is on its way."""
    base, root = served
    a_job_on(base, "org/absent")
    r = httpx.get(f"{base}/org/absent/resolve/main/model.safetensors")
    assert r.status_code == 503
    assert int(r.headers["retry-after"]) > 0
    assert "warm" in r.text


def test_the_mirror_downloads_only_what_a_job_in_the_pool_trains(served):
    """D86. Any enrolled worker could make the mirror download any repository
    on the Hub, and make room for it by evicting the pool's own models."""
    from daemon.models import mirror

    base, root = served
    r = httpx.get(f"{base}/someone/huge-model/resolve/main/model.safetensors")
    assert r.status_code == 404, r.text
    assert "no job" in r.text
    assert not mirror.is_warming("someone/huge-model")


def test_a_job_named_by_basename_is_fetched_by_the_repo_its_workers_ask_for(served):
    """A job's `model_name` may be a folder under `models/`, and a worker with
    `DSCP_MODEL_REPO` set asks the mirror for that repository: the mirror
    refused it as no job's, and the job failed (review of D86)."""
    base, root = served
    a_job_on(base, "absent")
    r = httpx.get(f"{base}/org/absent/resolve/main/model.safetensors")
    assert r.status_code == 503, r.text


def test_the_mirror_warms_a_few_models_at_a_time(served, monkeypatch):
    from daemon.models import mirror

    base, root = served
    gate = threading.Event()
    monkeypatch.setattr(mirror, "warm", lambda repo, **_: gate.wait(10) and {})
    try:
        started = [mirror.warm_in_background(f"org/m{i}") for i in range(mirror.MAX_WARMING + 2)]
        assert started == [True] * mirror.MAX_WARMING + [False, False]
    finally:
        gate.set()


def test_the_manifest_is_served_from_the_cache_when_there_is_no_hub(served):
    """The closed-network case. A mirror holding every byte of a model and
    unable to describe it is a mirror nobody can fetch from."""
    base, root = served
    seed(root)
    r = httpx.get(f"{base}/api/models/{REPO}", params={"blobs": "true"})
    assert r.status_code == 200
    got = r.json()
    names = {s["rfilename"] for s in got["siblings"]}
    assert names == {"model.safetensors", "config.json"}
    weights = next(s for s in got["siblings"] if s["rfilename"].endswith("safetensors"))
    assert weights["lfs"]["sha256"] == digest(WEIGHTS)
    # A file with no digest carries no `lfs` block, exactly as the Hub does for
    # something that is not an LFS object - inventing one would make
    # `File.verifiable` true for something there is nothing to verify against.
    config = next(s for s in got["siblings"] if s["rfilename"] == "config.json")
    assert "lfs" not in config


def test_an_unknown_repository_says_the_mirror_is_fine_and_upstream_is_not(served):
    """502 rather than 404, because those send an operator to different places."""
    base, root = served
    r = httpx.get(f"{base}/api/models/org/nothing-here", params={"blobs": "true"})
    assert r.status_code == 502


def test_the_mirror_does_not_ask_itself_for_what_it_lacks(served, monkeypatch):
    """Found by a test that timed out instead of failing.

    `DSCP_MODEL_MIRROR` points a *client* at a mirror, and the mirror is itself
    a client of the Hub. Reading that variable when going upstream made it ask
    itself for anything it did not have - and on an orchestrator host where an
    operator set the variable once for everything, the first request for an
    uncached model hung until it timed out rather than erroring.

    So the mirror's upstream is its own variable, and setting the client one
    must not change where it looks.
    """
    base, root = served
    # Exactly the mistake: the client variable points at this very server.
    monkeypatch.setenv("DSCP_MODEL_MIRROR", base)
    monkeypatch.setenv("DSCP_MIRROR_UPSTREAM", "http://127.0.0.1:9/nowhere")

    r = httpx.get(f"{base}/api/models/org/absent", params={"blobs": "true"},
                  timeout=15.0)
    # An error naming the unreachable upstream, not a hang and not a loop.
    assert r.status_code == 502
    assert "127.0.0.1:9" in r.text


def test_status_says_what_is_held(served):
    base, root = served
    seed(root)
    r = httpx.get(f"{base}/status")
    assert r.status_code == 200
    got = r.json()
    assert [m["repo"] for m in got["models"]] == [REPO]
    assert got["models"][0]["files"] >= 2
    assert got["models"][0]["manifest"] is True


# ───────────────────────── who may use the mirror ─────────────────────────


def test_an_unenrolled_host_cannot_pull_from_the_mirror(served):
    """The weights are public, so this is not about disclosure. An
    unauthenticated file server on the campus LAN is a bandwidth amplifier
    pointed at the department's own uplink."""
    from daemon.api import auth

    base, root = served
    seed(root)
    auth.configure("enrol-me", "operator-only")
    try:
        assert httpx.get(
            f"{base}/{REPO}/resolve/main/model.safetensors"
        ).status_code == 401
        assert httpx.get(f"{base}/api/models/{REPO}").status_code == 401
    finally:
        auth.configure("", "")


def test_an_enrolled_worker_may_pull_with_its_token(served, tmp_path, monkeypatch):
    """And the fetcher carries it, so the shipped client works against a secured
    mirror without a second code path."""
    from daemon.api import auth
    from daemon.api.orchestrator import get_registry
    from daemon.node.workers import WorkerReport

    base, root = served
    seed(root)
    auth.configure("enrol-me", "operator-only")
    try:
        get_registry().register(
            WorkerReport(node_id="lab0", tier=1, vram_free_gb=8.0, tflops=12.7),
            at=0.0,
        )
        token = auth.mint("lab0")
        monkeypatch.setenv("DSCP_MIRROR_TOKEN", token)
        got = fetch.fetch(REPO, tmp_path / "models", name="tiny")
        assert got["verified"] is True
    finally:
        auth.configure("", "")


def test_a_worker_behind_the_mirror_hears_why_the_hub_refused(served, tmp_path, monkeypatch):
    """The mirror says why in its 502, and the worker read only the status, so a
    gated model behind a mirror was "HTTP Error 502: Bad Gateway" (T13)."""
    from daemon.models import mirror
    from daemon.problems import say

    def gated(repo, base=""):
        raise fetch.FetchError(f"{repo} is gated on Hugging Face; set HF_TOKEN on the coordinator", 401,
                               say("model-gated", repo=repo, status=401))

    monkeypatch.setattr(mirror, "fetch_listing", gated)
    with pytest.raises(fetch.FetchError) as caught:
        fetch.fetch("org/gated", tmp_path / "models", name="gated")
    said = str(caught.value)
    assert "502" in said and "HF_TOKEN" in said, said
    # And the entry, so the agent behind it raises `model-gated` (T13b).
    assert caught.value.problem is not None and caught.value.problem["code"] == "model-gated"


def test_a_mirror_with_no_room_says_so_rather_than_fetching_it_forever(served, tmp_path, monkeypatch):
    """D112. The coordinator's disk was under the cache's floor, every warm
    raised `CacheError`, which the warm thread did not catch, and the mirror
    answered each request "fetching it now" until node-b's job failed with
    "fetching failed" and no reason (2026-11-09)."""
    from daemon.models import mirror
    from daemon.models.cache import CacheError

    base, root = served
    a_job_on(base, "org/full")

    def full(repo, **_):
        raise CacheError("need 2.8 GB more for full and only 0.0 GB is evictable.", need_bytes=2_800_000_000)

    monkeypatch.setattr(mirror, "warm", full)
    url = f"{base}/org/full/resolve/main/model.safetensors"
    assert httpx.get(url).status_code == 503
    mirror._warming["org/full"].join(5)
    r = httpx.get(url)
    assert r.status_code == 507, r.text
    assert not mirror.is_warming("org/full")
    # And a worker hears why, with the entry its owner's status shows.
    with pytest.raises(fetch.FetchError) as caught:
        fetch._download(url, tmp_path / "model.safetensors", len(WEIGHTS), "")
    assert "2.8 GB" in str(caught.value), caught.value
    assert caught.value.problem is not None and caught.value.problem["code"] == "mirror-no-room"
