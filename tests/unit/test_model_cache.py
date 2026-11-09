"""Tests for the model cache (D15) and the resumable fetcher (#30).

No network: the Hub is replaced with a local HTTP server that can be told to
drop a connection half way, which is the failure this exists for - the
three-GPU run recorded node-b's download stalling twice and stopping at 6.3 GB
of 8.06 on the office uplink, with no resume.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from daemon.models import cache, fetch


def model_at(root: Path, name: str, size: int = 1024, used_ago: float = 0.0) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.safetensors").write_bytes(b"\x00" * size)
    (d / cache.USED_MARKER).write_text(str(time.time() - used_ago), encoding="utf-8")
    return d


# ───────────────────────── the cache (D15) ─────────────────────────


def test_usage_reports_the_number_a_student_would_want(tmp_path):
    """D15's actual requirement is that the cap exists and is visible."""
    model_at(tmp_path, "big", 4000)
    model_at(tmp_path, "small", 1000)

    got = cache.usage(tmp_path, cap_gb=0.000004)
    assert got["count"] == 2
    # The marker files count too: they are real bytes on a real disk, and the
    # number a student sees should be what the directory actually occupies.
    assert 5000 <= got["bytes"] < 5200
    assert [m["name"] for m in got["models"]] == ["big", "small"]  # largest first
    assert got["over_cap"] is True
    assert got["free_gb"] > 0


def test_eviction_is_by_last_use_not_last_download(tmp_path):
    """A model fetched in September and used weekly is what the pool needs
    resident; one fetched yesterday for a job that failed is not."""
    model_at(tmp_path, "stale", 4000, used_ago=90 * 86400)
    model_at(tmp_path, "fresh", 4000, used_ago=60)

    evicted = cache.make_room(tmp_path, 3000, cap_gb=0.000008, floor=0.0)
    assert evicted == ["stale"]
    assert not (tmp_path / "stale").exists()
    assert (tmp_path / "fresh").exists()


def test_the_model_being_fetched_is_never_evicted_for_itself(tmp_path):
    model_at(tmp_path, "wanted", 4000, used_ago=90 * 86400)
    model_at(tmp_path, "other", 4000, used_ago=60)

    evicted = cache.make_room(tmp_path, 3000, cap_gb=0.000008, keep="wanted", floor=0.0)
    assert evicted == ["other"]
    assert (tmp_path / "wanted").exists()


def test_nothing_is_deleted_when_even_an_empty_cache_would_not_fit(tmp_path):
    """Deleting every model a machine has and *then* failing is strictly worse
    than failing first: the models were the useful part."""
    model_at(tmp_path, "a", 1000)
    model_at(tmp_path, "b", 1000)

    with pytest.raises(cache.CacheError, match="nothing has been deleted"):
        cache.make_room(tmp_path, 10 ** 15, cap_gb=0.000002, floor=0.0)
    assert (tmp_path / "a").exists() and (tmp_path / "b").exists()


def test_the_disk_floor_binds_even_when_the_cap_does_not(tmp_path, monkeypatch):
    """A 40 GB cap on a machine with 12 GB free would honour the cap and fill
    the disk, and a full disk is not a slow laptop, it is a broken one.

    The disk is faked so the test measures the rule rather than whatever the
    machine running it happens to have free.
    """
    model_at(tmp_path, "old", 4000, used_ago=90 * 86400)
    model_at(tmp_path, "new", 4000, used_ago=60)

    class Usage:
        total = 100_000
        # 12_000 free, so a 10% floor reserves 10_000 and leaves 2_000 usable.
        free = 12_000
        used = 88_000

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: Usage)

    # No cap at all - only the floor can refuse this.
    evicted = cache.make_room(tmp_path, 5_000, cap_gb=0.0, floor=cache.DISK_FLOOR)
    assert evicted, "the floor did not bind, so a full disk was allowed"


def test_an_idle_cache_is_not_pruned(tmp_path):
    """A cache, not a quota enforced against a disk nobody is using."""
    model_at(tmp_path, "kept", 4000, used_ago=365 * 86400)
    assert cache.make_room(tmp_path, 0, cap_gb=0.000001) == []
    assert (tmp_path / "kept").exists()


def test_a_hand_placed_model_still_has_an_age(tmp_path):
    """Every model on this pool arrived by hand before there was a downloader."""
    d = tmp_path / "manual"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"\x00" * 10)
    assert cache.last_used(d) > 0


def test_touch_never_fails_a_run(tmp_path, monkeypatch):
    """Failing to note a use must not fail the run that made it."""
    def refuse(*_a, **_k):
        raise OSError("read-only")

    monkeypatch.setattr(Path, "write_text", refuse)
    cache.touch(tmp_path / "somewhere")     # no exception


# ───────── the index, which is not where the hashes are ─────────


def test_the_index_gives_shards_and_a_total_but_no_hashes(tmp_path):
    """`model.safetensors.index.json` is a map from tensor to file plus a
    `total_size`. The digests come from the Hub's API, not from here."""
    d = tmp_path / "m"
    d.mkdir()
    (d / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 300},
        "weight_map": {"a": "s1.safetensors", "b": "s1.safetensors", "c": "s2.safetensors"},
    }), encoding="utf-8")

    shards, total = cache.index_shards(d)
    assert shards == {"s1.safetensors", "s2.safetensors"}
    assert total == 300


def test_a_single_file_model_has_no_index_and_that_is_fine(tmp_path):
    assert cache.index_shards(tmp_path) == (set(), 0)


def test_a_corrupt_index_is_refused_rather_than_ignored(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(cache.CacheError, match="not a usable weight index"):
        cache.index_shards(tmp_path)


# ───────────────────── the fetcher, against a local Hub ─────────────────────


class Hub:
    """A stand-in for huggingface.co that can drop a connection mid-file."""

    def __init__(self, tmp_path: Path, blobs: dict[str, bytes], cut_after: int = 0, cuts: int = 1,
                 pool: Any = None):
        self.blobs = blobs
        self.cut_after = cut_after
        self.cuts = cuts
        self.served = 0
        self.asked = 0
        self.ranges: list[str] = []
        self.pool = pool
        hub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):    # noqa: A003 - quiet
                pass

            def do_GET(self):     # noqa: N802
                hub.asked += 1
                if self.path.startswith("/api/models/"):
                    body = json.dumps({"siblings": [
                        {"rfilename": n, "size": len(b),
                         "lfs": {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)}}
                        for n, b in hub.blobs.items()
                    ]}).encode()
                    self.send_response(200)
                    self.send_header("content-length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                name = self.path.rsplit("/", 1)[-1]
                blob = hub.blobs.get(name)
                if blob is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                start = 0
                rng = self.headers.get("Range")
                if rng:
                    hub.ranges.append(rng)
                    start = int(rng.split("=")[1].split("-")[0])
                    self.send_response(206)
                    self.send_header("content-range",
                                     f"bytes {start}-{len(blob) - 1}/{len(blob)}")
                else:
                    self.send_response(200)
                body = blob[start:]
                if hub.cut_after and hub.cuts and len(body) > hub.cut_after:
                    # Announce the full length and send less: exactly what a
                    # stalled uplink looks like from the client's side.
                    body = body[: hub.cut_after]
                    hub.cuts -= 1
                self.send_header("content-length", str(len(blob) - start))
                self.end_headers()
                self.wfile.write(body)
                hub.served += 1

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        if pool is not None:
            # A coordinator's sealed port: TLS on the pool's own key (4.15).
            import ssl

            cert, key = pool.certificate()
            (tmp_path / "pool-cert.pem").write_bytes(cert)
            (tmp_path / "pool-key.pem").write_bytes(key)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(tmp_path / "pool-cert.pem", tmp_path / "pool-key.pem")
            self.server.socket = ctx.wrap_socket(self.server.socket, server_side=True)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        scheme = "https" if self.pool is not None else "http"
        return f"{scheme}://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake Hub, and a cache that does not care how full the real disk is.

    `DISK_FLOOR` is pinned to zero here. These tests are about eviction under a
    **cap**, and leaving the floor in place makes them a test of the host: on a
    machine above 90% full, `make_room` correctly refuses to fetch four kilobytes
    and every one of them fails with a message about gigabytes. That is D15
    working, and it is not what is being measured.

    The floor keeps its own tests in this file, against a stated disk size rather
    than against whatever the developer's laptop happens to have left.
    """
    made = {}
    monkeypatch.setattr("daemon.models.cache.DISK_FLOOR", 0.0)

    def build(blobs, cut_after=0, cuts=1, pool=None):
        h = Hub(tmp_path, blobs, cut_after, cuts, pool)
        made["h"] = h
        monkeypatch.setenv("DSCP_MODEL_MIRROR", h.url)
        return h

    yield build
    if "h" in made:
        made["h"].close()


WEIGHTS = b"\x11" * 4096
FILES = {"model.safetensors": WEIGHTS, "config.json": b'{"model_type": "llama"}'}


def test_a_pools_mirror_is_fetched_from_over_the_pools_own_key(hub, tmp_path, monkeypatch):
    """D106. A machine that joined by invitation holds the pool's id, not a
    certificate an authority signed, and fetched every model from the Hub over
    the uplink because the fetcher could not check the pool's: node-b pulled
    Yi-1.5-6B-Chat's 12 GB from huggingface.co beside the coordinator on a cable."""
    from daemon.models.pool import Pool

    pool = Pool(bytes(range(32)), name="lab", port=47615)
    hub(FILES, pool=pool)
    monkeypatch.setenv("DSCP_MIRROR_POOL", pool.pool_id)
    got = fetch.fetch("org/tiny", tmp_path / "cache")
    assert got["verified"] is True
    assert (tmp_path / "cache" / "tiny" / "model.safetensors").read_bytes() == WEIGHTS


def test_a_mirror_on_another_key_is_refused_before_anything_is_sent(hub, tmp_path, monkeypatch):
    """Checked after the handshake and before the request, which carries the
    pool's token: a machine on the cable that answers on the pool's address
    gets no token and serves no weights."""
    from daemon.models.pool import Pool

    impostor = Pool(bytes(range(1, 33)), name="lab", port=47615)
    h = hub(FILES, pool=impostor)
    monkeypatch.setenv("DSCP_MIRROR_POOL", Pool(bytes(range(32)), name="lab", port=47615).pool_id)
    monkeypatch.setenv("DSCP_MIRROR_TOKEN", "the-pools-token")
    with pytest.raises(fetch.FetchError, match="different pool"):
        fetch.fetch("org/tiny", tmp_path / "cache")
    assert h.asked == 0


def test_a_model_is_fetched_and_verified(hub, tmp_path):
    hub(FILES)
    root = tmp_path / "cache"
    got = fetch.fetch("org/tiny", root)

    assert got["verified"] is True and got["downloaded"] == len(WEIGHTS) + 23
    assert (root / "tiny" / "model.safetensors").read_bytes() == WEIGHTS
    # The manifest is written beside the weights, so the machine can check
    # itself offline afterwards.
    assert (root / "tiny" / fetch.MANIFEST).exists()
    assert fetch.stored_manifest(root / "tiny")


def test_a_fetch_says_its_size_before_its_first_byte(hub, tmp_path, monkeypatch):
    """The app draws a model's download from the folder it fills, which cannot
    say what it will come to; the fetcher knows from the manifest before it
    starts (F22)."""
    server = hub(FILES)
    total = tmp_path / "fetch.size"
    sizes: list[str] = []
    real = fetch._download

    def watched(*args, **kwargs):
        sizes.append(total.read_text(encoding="utf-8"))
        return real(*args, **kwargs)

    monkeypatch.setattr(fetch, "_download", watched)
    fetch.fetch("org/tiny", tmp_path / "cache", total_file=total)
    assert sizes and set(sizes) == {str(len(WEIGHTS) + 23)}
    assert server.served


def test_fetching_twice_downloads_nothing(hub, tmp_path):
    server = hub(FILES)
    root = tmp_path / "cache"
    fetch.fetch("org/tiny", root)
    before = server.served

    again = fetch.fetch("org/tiny", root)
    assert again["downloaded"] == 0 and again["verified"] is True
    assert server.served == before, "a verified model was downloaded again"


def test_a_stalled_download_resumes_rather_than_starting_again(hub, tmp_path, monkeypatch):
    """The failure this exists for: node-b stopped at 6.3 GB of 8.06 and had no
    way to continue. And within the same fetch: a stall at 3.7 GB of a 12 GB
    model ended the job whose stage was fetching it (D105, 2026-11-09)."""
    monkeypatch.setattr(fetch, "RETRY_PAUSE_S", 0.0)
    server = hub(FILES, cut_after=1000)
    root = tmp_path / "cache"

    got = fetch.fetch("org/tiny", root)
    assert got["verified"] is True
    assert any(r.startswith("bytes=1000-") for r in server.ranges), server.ranges
    assert got["downloaded"] == len(WEIGHTS) + 23, "counted once, across the resume"
    assert (root / "tiny" / "model.safetensors").read_bytes() == WEIGHTS


def test_a_download_that_keeps_stalling_fails_and_keeps_its_resume_point(hub, tmp_path, monkeypatch):
    """A few resumes, not forever: an uplink that is down stays down, and the
    stage's machine is needed elsewhere. What came is kept for the next try."""
    monkeypatch.setattr(fetch, "RETRY_PAUSE_S", 0.0)
    server = hub(FILES, cut_after=100, cuts=1000)
    root = tmp_path / "cache"

    with pytest.raises(fetch.FetchError, match="expected"):
        fetch.fetch("org/tiny", root)
    part = root / "tiny" / "model.safetensors.part"
    assert part.exists() and part.stat().st_size == 100 * (fetch.STALL_RETRIES + 1)
    assert len(server.ranges) == fetch.STALL_RETRIES


def test_wrong_bytes_are_refused_and_the_partial_removed(hub, tmp_path):
    """A resume that continued from bytes already known to be wrong would
    produce a file of exactly the right length that loads and is wrong."""
    server = hub(FILES)
    root = tmp_path / "cache"
    server.blobs = {**FILES, "model.safetensors": b"\x22" * 4096}   # after the listing

    # The listing was built from the original bytes, so the digest will not match.
    manifest = fetch.manifest("org/tiny")
    server.blobs["model.safetensors"] = b"\x33" * 4096
    with pytest.raises(fetch.FetchError, match="do not match the published sha256"):
        fetch._download(f"{server.url}/org/tiny/resolve/main/model.safetensors",
                        root / "tiny" / "model.safetensors",
                        4096, next(f.sha256 for f in manifest if f.name.endswith("safetensors")))
    assert not (root / "tiny" / "model.safetensors.part").exists()


def test_a_repository_with_no_safetensors_is_refused(hub, tmp_path):
    """D1 chose safetensors over pickle deliberately: peers are other people's
    laptops, and `torch.save` invites a repository to influence deserialisation."""
    hub({"pytorch_model.bin": b"\x00" * 10, "config.json": b"{}"})
    with pytest.raises(fetch.FetchError, match="no safetensors weights"):
        fetch.manifest("org/pickled")


def test_a_fetch_evicts_to_make_room(hub, tmp_path):
    hub(FILES)
    root = tmp_path / "cache"
    model_at(root, "ancient", 8000, used_ago=200 * 86400)

    got = fetch.fetch("org/tiny", root, cap_gb=0.00001)
    assert got["evicted"] == ["ancient"]
    assert not (root / "ancient").exists()
    assert (root / "tiny" / "model.safetensors").exists()


def test_verify_reports_a_truncated_shard(tmp_path):
    files = [fetch.File(name="model.safetensors", size=4096,
                        sha256=hashlib.sha256(WEIGHTS).hexdigest())]
    d = tmp_path / "m"
    d.mkdir()
    (d / "model.safetensors").write_bytes(WEIGHTS[:100])

    problems = fetch.verify(d, files)
    assert problems and "100 bytes, expected 4096" in problems[0]


def test_verify_reports_a_shard_the_index_names_and_disk_lacks(tmp_path):
    """The index is the second opinion: a download satisfying the manifest but
    not the index is missing a shard."""
    d = tmp_path / "m"
    d.mkdir()
    (d / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 8192},
        "weight_map": {"a": "model-00001-of-00002.safetensors",
                       "b": "model-00002-of-00002.safetensors"},
    }), encoding="utf-8")
    (d / "model-00001-of-00002.safetensors").write_bytes(b"\x00" * 4096)

    problems = fetch.verify(d, [])
    assert any("model-00002-of-00002" in p and "not present" in p for p in problems)
