"""Device identity, sessions, and pairing (D24, Sprint F).

`node_id` is `DSCP_NODE_ID`, an environment variable somebody typed, and until
these routes it was the whole of identity: two machines can claim one, one
machine can claim two, and every credit and every hour attached hangs off it.

**The key is the identity and the fingerprint is metadata bound to it.** That
ordering is the thing to defend, so most of what is below is about what a caller
who does *not* hold the key cannot do: enrol as somebody else, resume as them,
replay a nonce, guess a pairing code, or have a session credited to a device
they do not hold.
"""

from __future__ import annotations

import json

import httpx
import pytest

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch, tmp_path):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api.orchestrator import reset_state, start, stop
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    # A store, because every route here is about what outlives a process.
    start(str(tmp_path / "o.db"))
    yield
    stop()
    reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def keypair():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    return key, key.public_key().public_bytes_raw()


async def enrol_device(client, node_id: str = "lab0", **extra):
    key, pub = keypair()
    body = {
        "public_key": pub.hex(), "node_id": node_id, "tier": 1,
        "gpu_name": "RTX 3060", "vram_total_mb": 6144,
        "fingerprint": "cafe" * 8, **extra,
    }
    r = await client.post("/api/v1/devices/enrol", json=body)
    assert r.status_code == 200, r.text
    return key, pub, r.json()


# ───────────────────────── enrolment ─────────────────────────


async def test_a_device_is_named_by_its_key_and_not_by_what_it_asks_for(client):
    """`device_id` is `blake2b(public_key)`, derived rather than assigned.

    Two orchestrators reach the same id for the same key, and a device can say
    who it is before anybody has heard of it - which is what `/devices/resume`
    needs in order to work at all.
    """
    from daemon.models import identity

    _, pub, got = await enrol_device(client)
    assert got["device_id"] == identity.device_id(pub)
    assert got["new"] is True
    assert len(got["device_id"]) == 32


async def test_enrolling_the_same_key_twice_is_one_machine(client):
    """A worker reinstalled, or an orchestrator restarted. The ordinary case."""
    key, pub, first = await enrol_device(client)
    r = await client.post("/api/v1/devices/enrol", json={
        "public_key": pub.hex(), "node_id": "lab0", "tier": 1,
        "gpu_name": "RTX 4090",          # somebody changed the card
    })
    assert r.status_code == 200
    assert r.json()["device_id"] == first["device_id"]
    assert r.json()["new"] is False

    one = (await client.get("/api/v1/devices")).json()
    assert one["count"] == 1, "the same laptop enrolled as two machines"
    assert one["devices"][0]["gpu_name"] == "RTX 4090"


async def test_a_malformed_key_is_refused_rather_than_hashed(client):
    for bad in ("not-hex", "ab", "ff" * 31, "ff" * 33):
        r = await client.post("/api/v1/devices/enrol", json={
            "public_key": bad, "node_id": "lab0",
        })
        assert r.status_code == 422, bad


async def test_the_fleet_never_publishes_a_fingerprint(client):
    """It is a stable cross-context identifier for somebody's personal machine.
    A list of them is exactly what the privacy constraint exists to prevent."""
    await enrol_device(client)
    listed = (await client.get("/api/v1/devices")).json()
    one = (await client.get(
        f"/api/v1/devices/{listed['devices'][0]['device_id']}"
    )).json()
    assert "fingerprint" not in listed["devices"][0]
    assert "fingerprint" not in one


# ───────────────────────── challenge and resume ─────────────────────────


async def test_a_laptop_on_a_different_subnet_is_still_itself(client):
    """The whole point of challenge-response. Before it, a worker that restarted
    re-registered with the enrolment secret and was issued a fresh token with
    nothing to tell it apart from a machine nobody had ever seen."""
    from daemon.models import identity

    key, _, got = await enrol_device(client)
    device = got["device_id"]

    ch = (await client.post("/api/v1/devices/challenge",
                            json={"device_id": device})).json()
    assert ch["nonce"] and ch["expires_in"] > 0

    sig = key.sign(identity.resume_message(ch["nonce"], device))
    r = await client.post("/api/v1/devices/resume", json={
        "device_id": device, "nonce": ch["nonce"], "signature": sig.hex(),
    })
    assert r.status_code == 200, r.text
    assert r.json()["device_id"] == device
    assert r.json()["node_id"] == "lab0"


async def test_a_nonce_is_spent_even_when_the_signature_is_wrong(client):
    """Otherwise single use is only single *success*, and a caller can sit on
    one nonce trying signatures until something works."""
    from daemon.models import identity

    key, _, got = await enrol_device(client)
    device = got["device_id"]
    ch = (await client.post("/api/v1/devices/challenge",
                            json={"device_id": device})).json()

    bad = await client.post("/api/v1/devices/resume", json={
        "device_id": device, "nonce": ch["nonce"], "signature": "00" * 64,
    })
    assert bad.status_code == 401

    # The right signature over a nonce that has already been spent.
    sig = key.sign(identity.resume_message(ch["nonce"], device))
    again = await client.post("/api/v1/devices/resume", json={
        "device_id": device, "nonce": ch["nonce"], "signature": sig.hex(),
    })
    assert again.status_code == 401, "a spent nonce was accepted"


async def test_a_signature_from_another_device_does_not_resume_this_one(client):
    """The device id is inside the signed bytes. Without it, a signature
    collected from one device could be replayed to claim another, because the
    orchestrator would be checking bytes that say nothing about who made them."""
    from daemon.models import identity

    _, _, mine = await enrol_device(client, "lab0")
    thief_key, _, theirs = await enrol_device(client, "lab1")

    ch = (await client.post("/api/v1/devices/challenge",
                            json={"device_id": mine["device_id"]})).json()
    # Signed with the wrong key, over the right message.
    sig = thief_key.sign(identity.resume_message(ch["nonce"], mine["device_id"]))
    r = await client.post("/api/v1/devices/resume", json={
        "device_id": mine["device_id"], "nonce": ch["nonce"], "signature": sig.hex(),
    })
    assert r.status_code == 401
    assert theirs["device_id"] != mine["device_id"]


async def test_a_nonce_issued_for_one_device_cannot_resume_another(client):
    from daemon.models import identity

    key_a, _, a = await enrol_device(client, "lab0")
    _, _, b = await enrol_device(client, "lab1")
    ch = (await client.post("/api/v1/devices/challenge",
                            json={"device_id": b["device_id"]})).json()
    sig = key_a.sign(identity.resume_message(ch["nonce"], a["device_id"]))
    r = await client.post("/api/v1/devices/resume", json={
        "device_id": a["device_id"], "nonce": ch["nonce"], "signature": sig.hex(),
    })
    assert r.status_code == 401


async def test_a_device_id_that_is_not_ascii_is_refused_not_a_crash(client):
    """The nonce is spent by comparing device ids before any signature is
    checked, and `hmac.compare_digest` raised on a str that is not ASCII, so
    anyone who could reach the port got a 500 (D10)."""
    _, _, a = await enrol_device(client, "lab0")
    ch = (await client.post("/api/v1/devices/challenge",
                            json={"device_id": a["device_id"]})).json()
    r = await client.post("/api/v1/devices/resume", json={
        "device_id": "\xe9" * 32, "nonce": ch["nonce"], "signature": "00" * 64,
    })
    assert r.status_code in (401, 422), r.status_code


async def test_challenging_an_unknown_device_says_nothing_about_it(client):
    """Whether a given `device_id` is enrolled is not something an
    unauthenticated caller gets to learn by asking."""
    r = await client.post("/api/v1/devices/challenge", json={"device_id": "00" * 16})
    assert r.status_code == 200
    assert r.json()["nonce"]


# ───────────────────────── pairing ─────────────────────────


async def test_a_code_is_claimed_once_and_only_once(client):
    _, _, got = await enrol_device(client)
    device = got["device_id"]
    code = (await client.post(f"/api/v1/devices/{device}/pair")).json()["code"]
    assert code.startswith("GPU-") and len(code) == 8

    first = await client.post("/api/v1/pair/claim", json={"code": code})
    assert first.status_code == 200 and first.json()["device_id"] == device

    second = await client.post("/api/v1/pair/claim", json={"code": code})
    assert second.status_code == 404, "a spent code was claimed twice"


async def test_a_code_is_read_the_way_a_person_types_it(client):
    """Somebody reading `GPU-7X2K` off a screen types `gpu7x2k` about as often
    as not, and refusing that is refusing the person rather than the code."""
    _, _, got = await enrol_device(client)
    code = (await client.post(
        f"/api/v1/devices/{got['device_id']}/pair"
    )).json()["code"]
    typed = code.replace("GPU-", "").lower()
    r = await client.post("/api/v1/pair/claim", json={"code": typed})
    assert r.status_code == 200 and r.json()["device_id"] == got["device_id"]


async def test_an_unclaimable_code_answers_the_same_way_whatever_is_wrong(client):
    """Expired, already claimed and never existed are one answer. Distinguishing
    them tells a guesser which half of a guess was right."""
    r = await client.post("/api/v1/pair/claim", json={"code": "GPU-2345"})
    assert r.status_code == 404
    bad = await client.post("/api/v1/pair/claim", json={"code": "GPU-0OI1"})
    assert bad.status_code == 422        # not a code at all, which is different


async def test_claiming_is_rate_limited_because_the_code_is_short(client):
    """32^4 is about a million, which is nothing to a machine. The entropy is
    not what makes a four-character code safe; this is."""
    seen = set()
    for _ in range(40):
        r = await client.post("/api/v1/pair/claim", json={"code": "GPU-2345"})
        seen.add(r.status_code)
        if r.status_code == 429:
            break
    assert 429 in seen, "a guesser was allowed forty attempts in a row"


async def test_pairing_a_device_that_does_not_exist_is_a_404(client):
    r = await client.post("/api/v1/devices/deadbeef/pair")
    assert r.status_code == 404


# ───────────────────────── sessions and credit ─────────────────────────


async def test_a_session_belongs_to_the_laptop_and_not_to_the_label(client):
    _, _, got = await enrol_device(client, "lab0")
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
        "tflops": 12.7, "gpu_name": "RTX 3060", "device_id": got["device_id"],
    })
    assert r.status_code == 200

    one = (await client.get(f"/api/v1/devices/{got['device_id']}")).json()
    assert one["session"] is not None, "registering opened no session for the device"
    assert one["totals"]["sessions"] == 1

    history = (await client.get(
        f"/api/v1/devices/{got['device_id']}/sessions"
    )).json()
    assert history["count"] == 1
    assert history["sessions"][0]["ended_at"] is None


async def test_a_worker_cannot_claim_a_device_it_does_not_hold(client):
    """A body that names a device is a body anyone can write, and a session
    credited to somebody else's device is credit taken from them."""
    _, _, victim = await enrol_device(client, "lab0")
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "lab9", "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
        "tflops": 12.7, "device_id": victim["device_id"],
    })
    assert r.status_code == 200          # registering is fine
    one = (await client.get(f"/api/v1/devices/{victim['device_id']}")).json()
    assert one["session"] is None, "lab9 opened a session on lab0's device"
    assert one["totals"]["sessions"] == 0


async def test_a_pool_with_no_keys_behaves_exactly_as_it_did(client):
    """What makes turning identity on unable to break a running deployment."""
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
        "tflops": 12.7,
    })
    assert r.status_code == 200 and r.json()["registered"] is True
    assert (await client.get("/api/v1/devices")).json()["count"] == 0
    assert (await client.get("/api/v1/workers")).json()["count"] == 1


async def test_a_device_with_no_history_reports_zeroes_rather_than_nothing(client):
    _, _, got = await enrol_device(client)
    one = (await client.get(f"/api/v1/devices/{got['device_id']}")).json()
    assert one["totals"] == {
        "sessions": 0, "attached_seconds": 0.0, "credits": 0.0,
        "verified_credits": 0.0, "jobs": 0,
    }
    credits = (await client.get(
        f"/api/v1/devices/{got['device_id']}/credits"
    )).json()
    assert credits["count"] == 0 and credits["credits"] == 0.0


async def test_runs_joined_counts_what_it_joined_and_not_what_it_was_paid_for(client):
    """A run a machine joined and was not paid for - excused, or cancelled before
    anything settled - is still a run it joined. Counting credit entries reports
    a smaller number under a label that promises a larger one."""
    from daemon.api.orchestrator import get_store

    _, _, got = await enrol_device(client, "lab0")
    device = got["device_id"]
    await client.post("/api/v1/workers/register", json={
        "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
        "tflops": 12.7, "device_id": device,
    })
    store = get_store()
    assert store is not None
    session = store.open_session_for(device)
    assert session is not None
    store.join_session_job(session["session_id"], "paid-job", 0, 100.0)
    store.join_session_job(session["session_id"], "unpaid-job", 1, 200.0)

    one = (await client.get(f"/api/v1/devices/{device}")).json()
    assert one["totals"]["jobs"] == 2, "a run it joined but was not paid for was not counted"
    assert one["totals"]["credits"] == 0.0


async def test_taking_an_assignment_joins_the_run_and_its_end_leaves_it(client):
    """Through the routes. The test above writes `session_jobs` itself, and
    nothing in the orchestrator did, so on real machines every device had joined
    no runs and every job had no participants (found accepting Sprint F)."""
    from pathlib import Path

    _, _, got = await enrol_device(client, "lab0")
    device = got["device_id"]
    await client.post("/api/v1/workers/register", json={
        "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
        "tflops": 12.7, "device_id": device,
    })
    cfg = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / "smollm2-135m.json"
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": json.loads(cfg.read_text()),
        "seq_len": 256, "dtype": "bfloat16",
    })).json()
    for _ in range(2):  # a re-read after a restart is not a second run
        a = (await client.get("/api/v1/workers/lab0/assignment")).json()
        assert a["assigned"] and a["job_id"] == job["job_id"]

    who = (await client.get(f"/api/v1/jobs/{job['job_id']}/participants")).json()
    assert who["count"] == 1 and who["here"] == 1
    assert who["participants"][0]["device_id"] == device
    assert (await client.get(f"/api/v1/devices/{device}")).json()["totals"]["jobs"] == 1

    await client.delete(f"/api/v1/jobs/{job['job_id']}")
    who = (await client.get(f"/api/v1/jobs/{job['job_id']}/participants")).json()
    assert who["count"] == 1 and who["here"] == 0, "a finished run still listed its machines"


async def test_attached_is_not_the_same_as_working(client):
    """The portal's chip read an open session as Working, so an idle machine and
    one its owner had paused both said Working (found walking it for Sprint G)."""
    from pathlib import Path

    _, _, got = await enrol_device(client, "lab0")
    device = got["device_id"]
    await client.post("/api/v1/workers/register", json={
        "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
        "tflops": 12.7, "device_id": device,
    })

    async def live():
        return (await client.get(f"/api/v1/devices/{device}")).json()["live"]

    assert (await live())["job_id"] is None, "waiting for a run is not working"

    cfg = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / "smollm2-135m.json"
    job = (await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": json.loads(cfg.read_text()),
        "seq_len": 256, "dtype": "bfloat16",
    })).json()
    await client.post(f"/api/v1/jobs/{job['job_id']}/progress", json={
        "node_id": "lab0", "events": [{"event": "step", "step": 0, "loss": 3.0}],
    })
    assert (await live())["job_id"] == job["job_id"]

    await client.post("/api/v1/workers/heartbeat", json={
        "node_id": "lab0", "yielded": True, "yield_reason": "battery",
    })
    now = await live()
    assert now["health"] == "yielded" and now["yield_reason"] == "battery"


async def test_an_unknown_device_is_a_404_and_not_an_empty_one(client):
    r = await client.get("/api/v1/devices/" + "00" * 16)
    assert r.status_code == 404


# ───────────────────────── live state (F.4) ─────────────────────────


async def test_the_event_stream_carries_what_a_real_route_did(client):
    """Through the endpoint, not around it.

    A test that publishes to the hub itself proves the hub works and says
    nothing about whether anything is wired to it - which is exactly how
    `sync_every` sat on both sides of the wire while DiLoCo had never run.
    """
    import asyncio

    from daemon.api import events

    hub = events.hub()
    stream = hub.stream()
    first = asyncio.create_task(anext(stream))    # type: ignore[arg-type]
    await asyncio.sleep(0)
    assert hub.subscribers == 1

    # A real registration, through the real route.
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
        "tflops": 12.7, "gpu_name": "RTX 3060",
    })
    assert r.status_code == 200

    payload = await asyncio.wait_for(first, timeout=2.0)
    kind, _, data = payload.partition("\n")
    assert kind == "event: cluster"
    body = json.loads(data.removeprefix("data: ").strip())
    assert body["registered"] == 1
    assert body["why"] == "lab0 joined"
    assert [n["node_id"] for n in body["nodes"]] == ["lab0"]
    await stream.aclose()


async def test_the_stream_answers_as_an_event_stream():
    """The headers are not decoration: `x-accel-buffering: no` is what stops a
    reverse proxy holding a live feed until it has enough to be worth
    forwarding, which delivers it minutes late in a batch.

    **Not through the client.** An SSE body never ends, and `httpx`'s ASGI
    transport runs the application to completion - so opening this with
    `client.stream` hangs the suite rather than testing it, which it did once.
    The response object is what carries the headers, so that is what is asked.
    """
    from daemon.api.orchestrator import stream_events

    class Never:
        async def is_disconnected(self) -> bool:
            return False

    r = await stream_events(Never())        # type: ignore[arg-type]
    assert r.media_type == "text/event-stream"
    assert r.headers["cache-control"] == "no-cache"
    assert r.headers["x-accel-buffering"] == "no"
    assert r.headers["connection"] == "keep-alive"


async def test_a_challenge_is_asked_only_for_a_device_id(client):
    """The open route stored a `device_id` of any size for a minute: 1 MB a
    post, about 480 MB a minute from one address (input review, 2026-11-09)."""
    for bad in ("x" * (1 << 20), "../a", "A" * 32, "0" * 31):
        r = await client.post("/api/v1/devices/challenge", json={"device_id": bad})
        assert r.status_code == 422, (len(bad), r.status_code)
    r = await client.post("/api/v1/devices/resume", json={
        "device_id": "0" * 32, "nonce": "n" * 4096, "signature": "00"})
    assert r.status_code == 422
    assert (await client.post("/api/v1/devices/challenge", json={"device_id": "0" * 32})).status_code == 200
