"""What an untrusted host on the LAN can do, before and after (#27).

Every row of the issue's table is a test here. They are written as the attack
rather than as the feature, because the feature is only interesting insofar as
it stops these: `GET /workers` publishes every `node_id`, so none of this needed
guessing, and the pool is a room full of student laptops.

The rest of the suite runs with authentication **off**, deliberately - a pool
that has not been given a secret keeps working, because turning this on silently
would lock every existing deployment out of its own orchestrator on upgrade.
These are the tests that turn it on.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"
SECRET = "enrol-me-please"
OPERATOR = "operator-only"


@pytest.fixture(autouse=True)
def _secured(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api import auth
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    auth.configure(SECRET, OPERATOR)
    yield
    auth.configure("", "")
    reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def bearer(token: str) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


async def enrol(client, node_id: str, token: str = SECRET):
    return await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": 1, "vram_free_gb": 8.0,
        "vram_total_gb": 8.0, "tflops": 12.7,
    }, headers=bearer(token))


# ───────────────────────── enrolment ─────────────────────────


async def test_joining_the_pool_needs_the_enrolment_secret(client):
    """The first row of the table: a host that can register as Tier 1 is planned
    into pipelines and receives other students' activations, which is the
    reconstruction risk D12 exists to bound."""
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "attacker", "tier": 1, "vram_free_gb": 8.0,
        "vram_total_gb": 8.0, "tflops": 12.7,
    })
    assert r.status_code == 401
    assert "enrolment secret" in r.text
    assert r.headers.get("www-authenticate") == "Bearer"


async def test_a_wrong_secret_is_refused(client):
    assert (await enrol(client, "attacker", token="not-the-secret")).status_code == 401


async def test_enrolling_returns_a_token_bound_to_the_node(client):
    r = await enrol(client, "lab0")
    assert r.status_code == 200
    token = r.json()["token"]
    assert token.startswith("lab0.")
    assert (await client.get(
        "/api/v1/workers/lab0/assignment", headers=bearer(token)
    )).status_code == 200


async def test_a_machine_whose_name_has_dots_keeps_its_token(client):
    """A lab machine's FQDN, or any Mac's `*.local`, registered and then was
    refused on every request after: its token was read up to the first dot, so
    it re-registered forever (D4)."""
    r = await enrol(client, "lab3.cs.example.edu")
    assert r.status_code == 200
    token = r.json()["token"]
    assert (await client.get(
        "/api/v1/workers/lab3.cs.example.edu/assignment", headers=bearer(token)
    )).status_code == 200
    assert (await client.post("/api/v1/workers/heartbeat", json={
        "node_id": "lab3.cs.example.edu",
    }, headers=bearer(token))).status_code != 401


@pytest.mark.parametrize("name", ["../../escape", "a/b", "..", ".hidden", "x" * 201, "lab 0"])
async def test_a_name_that_is_not_a_machine_name_is_refused_at_the_door(client, name):
    """A name reaches file names (`sync-{node_id}.safetensors`), so one that is
    a path is refused before it is a machine, with what to do about it."""
    r = await enrol(client, name)
    assert r.status_code == 422
    assert "DSCP_NODE_ID" in r.text
    refused = (await client.get("/api/v1/workers", headers=bearer(OPERATOR))).json()["refused"]
    assert [row["code"] for row in refused] == ["machine-name"]


async def test_an_open_pool_refuses_a_path_for_a_name_before_it_is_a_file_name(client):
    """With no secret every name is taken at its word, and the sync upload
    streams to `shards/<job>/sync-<name>.safetensors` before anything else, so
    `../..` in the query wrote outside the pool's folders (D4)."""
    from daemon.api import auth

    auth.configure("", "")
    r = await client.post("/api/v1/jobs/j/sync/0?node_id=../../../escape", content=b"x")
    assert r.status_code == 422
    assert "DSCP_NODE_ID" in r.text


# ───────── the binding, which is the point of a per-node token ─────────


async def test_a_token_cannot_act_as_another_node(client):
    """A token stolen from one laptop must not heartbeat as an anchor or fetch
    another machine's assignment - both are the same request with a different
    name in it."""
    mine = (await enrol(client, "lab0")).json()["token"]
    await enrol(client, "lab1")

    r = await client.post("/api/v1/workers/heartbeat",
                          json={"node_id": "lab1"}, headers=bearer(mine))
    assert r.status_code == 403
    assert "belongs to lab0" in r.text

    assert (await client.get("/api/v1/workers/lab1/assignment",
                             headers=bearer(mine))).status_code == 403


async def test_link_measurements_are_bound_to_the_reporting_end(client):
    """Fabricated throughput feeds `_order_by_link` and `_link_owners` directly,
    so a node able to report links it is not an end of steers the topology."""
    mine = (await enrol(client, "lab0")).json()["token"]
    await enrol(client, "lab1")
    await enrol(client, "lab2")

    ok = await client.post("/api/v1/workers/link",
                           json={"src": "lab0", "dst": "lab1", "mb_s": 25.0},
                           headers=bearer(mine))
    assert ok.status_code == 200

    forged = await client.post("/api/v1/workers/link",
                               json={"src": "lab1", "dst": "lab2", "mb_s": 999.0},
                               headers=bearer(mine))
    assert forged.status_code == 403


async def test_progress_cannot_be_forged_for_another_node(client):
    """A `ready` event's `tokens_per_step` multiplies straight into D14 credit,
    so forging progress for another node is forging its pay."""
    mine = (await enrol(client, "lab0")).json()["token"]
    for i in range(1, 4):
        await enrol(client, f"lab{i}")
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "Qwen3-8B",
        "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
        "seq_len": 256, "dtype": "bfloat16",
    }, headers=bearer(OPERATOR))).json()
    victim = next(
        s["node_id"] for s in job["progress"]["stages"] if s["node_id"] != "lab0"
    )

    r = await client.post(f"/api/v1/jobs/{job['job_id']}/progress", json={
        "node_id": victim,
        "events": [{"event": "ready", "microbatches": 1, "tokens_per_step": 10 ** 9}],
    }, headers=bearer(mine))
    assert r.status_code == 403


async def test_an_adapter_cannot_be_uploaded_over_another_stages(client):
    """Uploading over another stage's shard is how a merged adapter comes out as
    somebody else's weights."""
    mine = (await enrol(client, "lab0")).json()["token"]
    r = await client.post("/api/v1/jobs/whatever/adapter",
                          params={"node_id": "lab1"}, content=b"\x00" * 16,
                          headers=bearer(mine))
    assert r.status_code == 403


# ───────────────────────── operator actions ─────────────────────────


async def test_a_worker_token_cannot_evict_or_submit_or_cancel(client):
    mine = (await enrol(client, "lab0")).json()["token"]

    assert (await client.delete("/api/v1/workers/lab0",
                                headers=bearer(mine))).status_code == 401
    assert (await client.post("/api/v1/jobs", json={"model_name": "x", "config": {}},
                              headers=bearer(mine))).status_code == 401
    assert (await client.delete("/api/v1/jobs/anything",
                                headers=bearer(mine))).status_code == 401
    assert (await client.post("/api/v1/dispatcher/tick",
                              headers=bearer(mine))).status_code == 401


async def test_the_artefact_needs_the_operator_token(client):
    """D2 says the submitter owns these weights, and until now anyone who could
    reach the port could take them."""
    mine = (await enrol(client, "lab0")).json()["token"]
    for path in ("adapter", "adapter/config"):
        assert (await client.get(f"/api/v1/jobs/j/{path}")).status_code == 401
        assert (await client.get(f"/api/v1/jobs/j/{path}",
                                 headers=bearer(mine))).status_code == 401


async def test_a_ticket_opens_one_artefact_file_for_a_few_minutes(client):
    """A download fetched with the token in a header is read whole into the
    tab before it can be saved, gigabytes for a pre-trained model (U39). A
    ticket lets the browser follow a plain link and stream the file to disk:
    for the one path it names, by GET, for minutes, from the operator alone."""
    import time

    from daemon.api import auth

    path = "/api/v1/jobs/j/adapter"
    mine = (await enrol(client, "lab0")).json()["token"]
    assert (await client.post("/api/v1/tickets", json={"path": path})).status_code == 401
    assert (await client.post("/api/v1/tickets", json={"path": path},
                              headers=bearer(mine))).status_code == 401
    r = await client.post("/api/v1/tickets", json={"path": path}, headers=bearer(OPERATOR))
    assert r.status_code == 200
    ticket = r.json()["ticket"]

    # Past the door: the 404 is the route answering about the job.
    assert (await client.get(path, params={"ticket": ticket})).status_code == 404
    # No other file, and no other job's.
    for other in ("/api/v1/jobs/j/adapter/config", "/api/v1/jobs/k/adapter"):
        assert (await client.get(other, params={"ticket": ticket})).status_code == 401
    # Not a way into a route that takes none, even one minted for it.
    keys = (await client.post("/api/v1/tickets", json={"path": "/api/v1/keys"},
                              headers=bearer(OPERATOR))).json()["ticket"]
    assert (await client.get("/api/v1/keys", params={"ticket": keys})).status_code == 401
    # Not for long, and not forged.
    stale = auth.ticket(path, now=time.time() - auth.TICKET_TTL_S - 1)
    for bad in (stale, "9999999999.00", "9" * 5000 + ".00", ticket + "0"):
        assert (await client.get(path, params={"ticket": bad})).status_code == 401


async def test_a_worker_may_still_fetch_what_it_needs_to_run(client):
    """Any enrolled worker, not a named one: a re-plan can hand a job's stages
    to any machine in the pool."""
    mine = (await enrol(client, "lab0")).json()["token"]
    # 404 rather than 401: authenticated, and there is simply no such dataset.
    assert (await client.get("/api/v1/datasets/nothing.jsonl",
                             headers=bearer(mine))).status_code == 404
    assert (await client.get("/api/v1/datasets/nothing.jsonl")).status_code == 401


async def test_a_built_corpus_is_shared_between_enrolled_machines_only(client):
    """A corpus is what a job trains on. Whoever can write one chooses the
    data, so it takes a worker's token, and that worker's own name."""
    mine = (await enrol(client, "lab0")).json()["token"]
    theirs = (await enrol(client, "laptop1")).json()["token"]
    url = "/api/v1/corpora/0123456789abcdef0123456789abcdef.bin"

    assert (await client.get(url)).status_code == 401
    assert (await client.put(url, content=b"ids")).status_code == 401
    assert (await client.put(url, content=b"ids", headers=bearer(OPERATOR))).status_code == 401
    # A token is bound to the machine it was issued to.
    assert (await client.get(url, params={"node_id": "lab0"},
                             headers=bearer(theirs))).status_code == 403
    # Its windows are its contents: a span of it asks for the same.
    span = {"node_id": "lab0", "width": 513, "start": 0, "end": 8}
    assert (await client.get(f"{url}/span", params=span)).status_code == 401
    assert (await client.get(f"{url}/span", params=span,
                             headers=bearer(theirs))).status_code == 403
    assert (await client.get(f"{url}/span", params=span,
                             headers=bearer(mine))).status_code == 202

    asked = await client.get(url, params={"node_id": "lab0"}, headers=bearer(mine))
    assert asked.json() == {"state": "build", "builder": "lab0"}
    # Giving a claim up is the holder's to do: not a stranger's, not another machine's.
    assert (await client.delete(url)).status_code == 401
    assert (await client.delete(url, params={"node_id": "lab0"},
                                headers=bearer(theirs))).status_code == 403
    assert (await client.delete(url, headers=bearer(theirs))).json() == {"released": False}
    # The claim is the token's, whatever name the request leaves out.
    assert (await client.get(url, headers=bearer(theirs))).json()["builder"] == "lab0"
    put = await client.put(url, params={"node_id": "lab0"}, content=b"ids", headers=bearer(mine))
    assert put.json()["stored"] is True
    assert (await client.get(url, headers=bearer(theirs))).content == b"ids"


# ───────────────────────── revocation ─────────────────────────


async def test_evicting_a_node_invalidates_its_token(client):
    """Dropping a node that keeps a working token is an eviction it can undo by
    carrying on as if nothing happened."""
    mine = (await enrol(client, "lab0")).json()["token"]
    assert (await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0"},
                              headers=bearer(mine))).status_code == 200

    assert (await client.delete("/api/v1/workers/lab0",
                                headers=bearer(OPERATOR))).status_code == 200

    r = await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0"},
                          headers=bearer(mine))
    assert r.status_code == 401
    assert "revoked" in r.text


async def test_a_forged_token_does_not_verify(client):
    await enrol(client, "lab0")
    for forged in ("lab0.0." + "0" * 64, "lab0.0.deadbeef", "lab0", "", "nonsense"):
        r = await client.post("/api/v1/workers/heartbeat", json={"node_id": "lab0"},
                              headers=bearer(forged))
        assert r.status_code == 401, forged


async def test_a_bearer_that_is_not_ascii_is_refused_not_a_crash(client):
    """`hmac.compare_digest` raises on a str that is not ASCII, so one byte in
    a header made the open fleet read and every route that checks a token
    answer 500 (D10). So did a worker token whose epoch is a digit `int()`
    refuses, such as a superscript two."""
    await enrol(client, "lab0")
    for value in ("Bearer \xe9", "Bearer lab0.\xb2." + "0" * 64):
        odd = {"authorization": value.encode("latin-1")}
        r = await client.get("/api/v1/workers", headers=odd)
        assert r.status_code == 200, (value, r.status_code)
        for path, body in (
            ("/api/v1/workers/register", {"node_id": "lab9", "tier": 1, "vram_free_gb": 8.0}),
            ("/api/v1/workers/heartbeat", {"node_id": "lab0"}),
            ("/api/v1/jobs", {"model_name": "m", "config": {}}),
        ):
            r = await client.post(path, json=body, headers=odd)
            assert r.status_code == 401, (value, path, r.status_code)


# ───────────────────────── a machine's share ─────────────────────────


async def test_one_machine_cannot_ask_until_nobody_else_is_answered(client, monkeypatch):
    """Enrolled is not the same as well behaved: a ceiling on what one machine
    may ask in a minute, counted against it and nobody else."""
    from daemon.api import auth

    auth.configure(SECRET, OPERATOR, machine_rpm=5)
    clock = [120.0]
    monkeypatch.setattr(auth, "_clock", lambda: clock[0])
    loud = (await enrol(client, "lab0")).json()["token"]
    quiet = (await enrol(client, "lab1")).json()["token"]

    async def beat(node, token):
        return await client.post("/api/v1/workers/heartbeat", json={"node_id": node},
                                 headers=bearer(token))

    for _ in range(5):
        assert (await beat("lab0", loud)).status_code == 200
    over = await beat("lab0", loud)
    assert over.status_code == 429 and "lab0" in over.text
    assert over.headers["retry-after"] == "60"
    # Its neighbour is answered, and so is the owner.
    assert (await beat("lab1", quiet)).status_code == 200
    assert (await client.get("/api/v1/workers", headers=bearer(OPERATOR))).status_code == 200
    # A token that does not verify is refused as that, and counts against nobody.
    assert (await beat("lab1", loud)).status_code == 403
    assert (await beat("lab1", quiet)).status_code == 200

    clock[0] += 45
    assert (await beat("lab0", loud)).status_code == 429
    clock[0] += 15
    assert (await beat("lab0", loud)).status_code == 200


# ───────────────────── what stays open, and why ─────────────────────


async def test_health_says_which_mode_the_pool_is_in(client):
    """An open pool is a legitimate way to run this on one laptop. It should be
    reported rather than guessed at."""
    r = await client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["security"] == {
        "enforced": True, "operator_token_set": True, "detail": "",
    }


async def test_an_open_pool_still_works_and_says_so(client):
    """Turning this on silently would lock every existing deployment out of its
    own orchestrator on upgrade."""
    from daemon.api import auth

    auth.configure("", "")
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "anyone", "tier": 1, "vram_free_gb": 8.0,
        "vram_total_gb": 8.0, "tflops": 12.7,
    })
    assert r.status_code == 200
    health = (await client.get("/api/v1/health")).json()
    assert health["security"]["enforced"] is False
    assert "open to anyone" in health["security"]["detail"]
