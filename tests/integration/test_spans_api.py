"""`GET /corpora/<name>/span`: the leased windows, not the corpus (D25, N6)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from daemon.data.schedule import permute
from daemon.data.store import Corpus, Span, write

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"
NAME = "0123456789abcdef0123456789abcdef.bin"
URL = f"/api/v1/corpora/{NAME}/span"
WIDTH = 513
SEED = 7


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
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


def a_corpus(tmp_path, windows: int = 5000) -> Corpus:
    """A corpus where the coordinator keeps them, as if it had been built there."""
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orchestrator.db"))
    path = tmp_path / "datasets" / "corpora" / NAME
    path.parent.mkdir(parents=True)
    tokens = WIDTH + (windows - 1) * (WIDTH - 1)
    write(path, [(i * 37) % 49_000 for i in range(tokens)], vocab_size=49_152)
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    return Corpus(path)


def read(tmp_path, r: httpx.Response) -> Span:
    assert r.status_code == 200, r.text
    assert r.headers["x-dscp-sha256"] == hashlib.sha256(r.content).hexdigest()
    at = tmp_path / "got.span"
    at.write_bytes(r.content)
    return Span(at)


async def test_named_positions_come_back_as_those_windows_and_nothing_else(client, tmp_path):
    corpus = a_corpus(tmp_path)
    total = corpus.windows(WIDTH)
    r = await client.get(URL, params={
        "node_id": "lab0", "width": WIDTH, "seed": SEED,
        "start": 40, "end": 60, "epoch": 3, "wrap": 4,
    })
    span = read(tmp_path, r)
    assert (span.start, span.epoch, span.windows, span.wrap, span.total) == (40, 3, 24, 4, total)
    assert span.window(0) == corpus.window(permute(40, total, SEED, 3), WIDTH)
    assert span.window(20) == corpus.window(permute(40, total, SEED, 4), WIDTH)
    # A twentieth of a percent of the corpus, which is the point.
    assert len(r.content) < corpus.path.stat().st_size // 100


async def test_a_claims_windows_come_back_by_their_ids(client, tmp_path):
    """What a verifier recomputes a leased claim from (D20): the windows the
    claim names, by id, in its order, and nothing else."""
    corpus = a_corpus(tmp_path)
    r = await client.get(URL, params={"node_id": "lab0", "width": WIDTH, "windows": "4017,12,999"})
    span = read(tmp_path, r)
    assert span.windows == 3
    assert [span.window(i) for i in range(3)] == [corpus.window(w, WIDTH) for w in (4017, 12, 999)]
    for bad in ("5000", "-1", "x", ",".join(["1"] * 5000)):
        r = await client.get(URL, params={"node_id": "lab0", "width": WIDTH, "windows": bad})
        assert r.status_code == 422, (bad, r.text)


async def test_the_held_out_set_is_a_span_too(client, tmp_path):
    a_corpus(tmp_path)
    r = await client.get(URL, params={
        "node_id": "lab0", "width": WIDTH, "seed": SEED, "held": 16, "holdout": 0.1,
    })
    assert read(tmp_path, r).windows == 16


async def test_what_is_not_a_span_is_answered_with_what_to_fetch_instead(client, tmp_path):
    asked = {"node_id": "lab0", "width": WIDTH, "seed": SEED}
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orchestrator.db"))
    absent = await client.get(URL, params={**asked, "start": 0, "end": 10})
    assert absent.status_code == 202 and absent.json() == {"state": "absent"}

    a_corpus(tmp_path, windows=100)
    # Most of the corpus: the corpus is the cheaper thing to send.
    most = await client.get(URL, params={**asked, "start": 0, "end": 60})
    assert most.status_code == 202 and most.json() == {"state": "whole"}
    # No positions and no job to find a lease in.
    none = await client.get(URL, params=asked)
    assert none.status_code == 202 and none.json() == {"state": "whole"}
    # Positions the corpus does not have are a mistake, not a span.
    assert (await client.get(URL, params={**asked, "start": 500, "end": 510})).status_code == 422
    assert (await client.get("/api/v1/corpora/not-a-corpus/span", params=asked)).status_code == 404


async def test_a_stage_with_no_lease_yet_is_given_one_and_its_span(client, tmp_path):
    """The coordinator built the corpus, so no stage has said how large it is,
    and the stage that asks was started before there was anything to lease."""
    corpus = a_corpus(tmp_path)
    ids = [f"lab{i}" for i in range(4)]
    for n in ids:
        await client.post("/api/v1/workers/register", json={
            "node_id": n, "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
            "tflops": 12.7, "gpu_name": "RTX 3060",
        })
    for a in ids:
        for b in ids:
            if a != b:
                await client.post("/api/v1/workers/link", json={"src": a, "dst": b, "mb_s": 25.0})
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M",
        "config": json.loads((CONFIGS / "smollm2-135m.json").read_text()),
        "seq_len": 512, "dtype": "bfloat16", "steps": 40, "sync_every": 10,
        # The seed it is read at: the coordinator counts a corpus only at the
        # job's own width and seed (input review, 2026-11-09).
        "dataset": {"source": "hf:org/corpus", "format": "text", "seed": SEED},
    })).json()
    groups = job["plan"]["assignments"]
    assert len(groups) > 1, job["plan"]

    firsts = [group["stages"][0]["node_id"] for group in groups]
    for node in firsts:
        assert (await client.get(f"/api/v1/workers/{node}/assignment")).json()["span_start"] == -1

    got = {}
    for node in firsts:
        r = await client.get(URL, params={
            "node_id": node, "job_id": job["job_id"], "width": WIDTH, "seed": SEED, "wrap": 3,
        })
        span = read(tmp_path, r)
        got[node] = (span.start, span.start + span.windows - span.wrap)
        # And the assignment now says the same lease the span was cut for.
        a = (await client.get(f"/api/v1/workers/{node}/assignment")).json()
        assert (a["span_start"], a["span_end"]) == got[node]
        assert span.total == corpus.windows(WIDTH)

    ordered = sorted(got.values())
    for (_, end), (start, _) in zip(ordered, ordered[1:], strict=False):
        assert end <= start, f"two groups were leased overlapping positions: {got}"
