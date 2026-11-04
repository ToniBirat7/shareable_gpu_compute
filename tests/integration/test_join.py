"""Joining by invitation instead of by the pool's shared secret (D36).

The secret never expired, was the same for a lab server and a student's laptop,
and the laptop then declared its own tier. An invitation is what a person is
handed instead, so these are written as what its holder cannot do: outlive it,
promote themselves, take another machine's name, or register as anything but
the device they enrolled.
"""

from __future__ import annotations

import httpx
import pytest

pytestmark = pytest.mark.asyncio

SECRET = "enrol-me-please"
OPERATOR = "operator-only"


@pytest.fixture(autouse=True)
def _secured(monkeypatch, tmp_path):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api import auth
    from daemon.api import orchestrator as orch
    from daemon.config import get_settings
    from daemon.models import pool as pools

    get_settings.cache_clear()
    orch.reset_state()
    orch.start(str(tmp_path / "o.db"))
    orch.configure_pool(pools.Pool.ephemeral("physics lab", 47615))
    auth.configure(SECRET, OPERATOR)
    # Whatever interfaces the machine running the suite has are not the point.
    monkeypatch.setattr(pools, "dialable_addresses", lambda first="": ["192.168.10.5"])
    yield
    auth.configure("", "")
    orch.stop()
    orch.configure_pool(None)
    orch.reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def bearer(token: str) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


def keypair():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    return key, key.public_key().public_bytes_raw()


def token_of(link: str) -> str:
    from daemon.models.pool import parse_link

    return str(parse_link(link)["token"])


async def invite(client, tier: int = 2, **extra):
    r = await client.post("/api/v1/invites", json={"tier": tier, **extra},
                          headers=bearer(OPERATOR))
    assert r.status_code == 200, r.text
    return r.json()


async def join(client, token: str, node_id: str = "laptop", pub: bytes | None = None,
               tier: int = 1):
    """Enrol a key with an invitation, claiming `tier` for good measure."""
    key = None
    if pub is None:
        key, pub = keypair()
    r = await client.post("/api/v1/devices/enrol", json={
        "public_key": pub.hex(), "node_id": node_id, "tier": tier,
        "gpu_name": "RTX 3060", "vram_total_mb": 6144,
    }, headers=bearer(token))
    return key, pub, r


async def register(client, node_id: str, token: str, tier: int = 1, device_id: str = ""):
    return await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": tier, "vram_free_gb": 5.0, "vram_total_gb": 6.0,
        "device_id": device_id,
    }, headers=bearer(token))


# ───────────────────────── the pool proves itself ─────────────────────────


async def test_the_pool_says_which_it_is_and_proves_it(client):
    from daemon.models import identity
    from daemon.models.pool import proof_message

    info = (await client.get("/api/v1/pool")).json()
    assert info["name"] == "physics lab" and info["secured"] is True
    nonce = "ab" * 16
    got = (await client.post("/api/v1/pool/prove", json={"nonce": nonce})).json()
    public = bytes.fromhex(got["public_key"])
    assert identity.device_id(public) == info["pool_id"] == got["pool_id"]
    assert identity.verify(public, bytes.fromhex(got["signature"]), proof_message(nonce))


async def test_the_pool_does_not_sign_what_a_caller_composes(client):
    r = await client.post("/api/v1/pool/prove", json={"nonce": "DSCP-RESUME-V1:n:dev"})
    assert r.status_code == 422


# ───────────────────────── minting ─────────────────────────


async def test_only_the_owner_makes_an_invitation(client):
    assert (await client.post("/api/v1/invites", json={})).status_code == 401
    r = await client.post("/api/v1/invites", json={}, headers=bearer("a-guess"))
    assert r.status_code == 401


async def test_an_invitation_is_a_link_a_code_and_a_deadline(client):
    from daemon.models.pool import parse_link

    got = await invite(client)
    assert got["tier"] == 2 and got["name"] == "physics lab"
    assert got["link"].startswith("http://192.168.10.5:47615/join#dscp1,")
    parsed = parse_link(got["link"])
    assert parsed["pool_id"] == got["pool_id"] and parsed["addrs"] == ["192.168.10.5"]
    claimed = await client.post("/api/v1/invites/claim", json={"code": got["code"]})
    assert claimed.status_code == 200 and claimed.json()["link"] == got["link"]


async def test_a_wrong_code_has_one_answer(client):
    for code in ("GPU-AAAA-AAAA", "nonsense", ""):
        r = await client.post("/api/v1/invites/claim", json={"code": code})
        assert r.status_code == 404 and "not usable" in r.text


async def test_guessing_codes_is_slowed_to_a_crawl(client):
    """The code stands for an invitation, so the limit is what stops a search
    of it: ten tries a minute from one address, then a refusal that does not
    say whether the code was right."""
    code = (await invite(client))["code"]
    for _ in range(10):
        await client.post("/api/v1/invites/claim", json={"code": "GPU-AAAA-AAAA"})
    r = await client.post("/api/v1/invites/claim", json={"code": code})
    assert r.status_code == 429
    # Pairing a browser is a different limit: a room joining does not use it up.
    paired = await client.post("/api/v1/pair/claim", json={"code": "GPU-AAAA"})
    assert paired.status_code == 404


# ───────────────────────── the invitations out there (F6) ─────────────────────────


async def test_the_owner_sees_the_invitations_and_none_of_their_secrets(client):
    """An invitation went out and nothing kept a record of it: the owner could
    not say what was still open, to whom, or until when."""
    lab = await invite(client, tier=1, ttl_s=3600)
    room = await invite(client, tier=2)
    assert (await client.get("/api/v1/invites")).status_code == 401
    r = await client.get("/api/v1/invites", headers=bearer(OPERATOR))
    assert r.status_code == 200, r.text
    listed = r.json()["invites"]
    assert [i["tier"] for i in listed] == [2, 1]          # newest first
    assert set(listed[0]) == {
        "id", "tier", "code_hint", "created_at", "expires_at", "uses", "revoked_at", "state",
    }
    assert listed[1]["expires_at"] == lab["expires_at"] and listed[1]["state"] == "open"
    assert room["code"].startswith(listed[0]["code_hint"])
    # A listing shows enough to tell them apart and not enough to use one.
    for got in (lab, room):
        assert token_of(got["link"]) not in r.text and got["code"] not in r.text


async def test_a_revoked_invitation_lets_nobody_in(client):
    got = await invite(client)
    token = token_of(got["link"])
    [listed] = (await client.get("/api/v1/invites", headers=bearer(OPERATOR))).json()["invites"]
    assert (await client.delete(f"/api/v1/invites/{listed['id']}")).status_code == 401
    r = await client.delete(f"/api/v1/invites/{listed['id']}", headers=bearer(OPERATOR))
    assert r.status_code == 200, r.text
    assert r.json() == {"id": listed["id"], "revoked": True, "state": "revoked"}

    _, _, joined = await join(client, token)
    assert joined.status_code == 401
    claimed = await client.post("/api/v1/invites/claim", json={"code": got["code"]})
    assert claimed.status_code == 404 and "not usable" in claimed.text
    [after] = (await client.get("/api/v1/invites", headers=bearer(OPERATOR))).json()["invites"]
    assert after["state"] == "revoked" and after["revoked_at"] > 0

    # Again, because a page cannot know whether the first press landed.
    again = await client.delete(f"/api/v1/invites/{listed['id']}", headers=bearer(OPERATOR))
    assert again.json()["revoked"] is False
    missing = await client.delete("/api/v1/invites/0123456789abcdef", headers=bearer(OPERATOR))
    assert missing.status_code == 404


async def test_an_invitation_counts_the_machines_it_let_in(client):
    """One code on a projector is how a room joins, so an invitation is used
    many times until it ends, and the owner sees how many."""
    token = token_of((await invite(client))["link"])
    for name in ("laptop", "tablet"):
        _, _, r = await join(client, token, node_id=name)
        assert r.status_code == 200, r.text
    [listed] = (await client.get("/api/v1/invites", headers=bearer(OPERATOR))).json()["invites"]
    assert listed["uses"] == 2 and listed["state"] == "open"


# ───────────────────────── joining ─────────────────────────


async def test_a_machine_joins_with_an_invitation_and_no_secret(client):
    token = token_of((await invite(client))["link"])
    _, _, r = await join(client, token)
    assert r.status_code == 200, r.text
    got = r.json()
    # It asked for tier 1. The invitation says 2, and the invitation wins.
    assert got["new"] is True and got["tier"] == 2
    listed = (await client.get("/api/v1/devices")).json()["devices"]
    assert [(d["node_id"], d["tier"]) for d in listed] == [("laptop", 2)]

    # The token it was given registers it, at the record's tier, not the body's.
    reg = await register(client, "laptop", got["token"], tier=1, device_id=got["device_id"])
    assert reg.status_code == 200, reg.text
    assert reg.json()["tier"] == 2
    workers = (await client.get("/api/v1/workers")).json()["workers"]
    assert [(w["node_id"], w["tier"]) for w in workers] == [("laptop", 2)]


async def test_an_anchor_invitation_makes_an_anchor(client):
    token = token_of((await invite(client, tier=1))["link"])
    _, _, r = await join(client, token, "lab-server", tier=2)
    assert r.json()["tier"] == 1
    reg = await register(client, "lab-server", r.json()["token"], tier=2)
    assert reg.json()["tier"] == 1


async def test_an_expired_or_forged_invitation_joins_nothing(client):
    from daemon.api.orchestrator import get_pool

    stale, _ = get_pool().mint_invite(2, ttl_s=60, at=1000.0)
    real = token_of((await invite(client))["link"])
    # One character off, whichever character the real one ends in.
    forged = real[:-1] + ("0" if real[-1] != "0" else "1")
    for token in (stale, forged, "inv1.9999999999.1.deadbeef"):
        _, _, r = await join(client, token)
        assert r.status_code == 401, token
    assert (await client.get("/api/v1/devices")).json()["count"] == 0


async def test_an_invitation_registers_nothing_by_itself(client):
    """It buys enrolling a key. Presented at registration it is nothing, or a
    holder could register under any name and be told every peer's address."""
    token = token_of((await invite(client))["link"])
    assert (await register(client, "laptop", token)).status_code == 401


async def test_a_joining_machine_cannot_take_a_name_somebody_holds(client):
    """The token is bound to the name, and registration under a name overwrites
    the `host` and `port` its peers dial."""
    token = token_of((await invite(client))["link"])
    _, pub, first = await join(client, token, "laptop")
    assert first.status_code == 200

    _, _, second = await join(client, token, "laptop")
    assert second.status_code == 409 and "already called laptop" in second.text
    # The same key again is the same machine: reinstalled, or joining twice.
    _, _, again = await join(client, token, "laptop", pub=pub)
    assert again.status_code == 200 and again.json()["new"] is False

    # A name held by a machine that registered with the secret is held too.
    legacy = await register(client, "lab0", SECRET)
    assert legacy.status_code == 200
    _, _, third = await join(client, token, "lab0")
    assert third.status_code == 409

    _, _, nameless = await join(client, token, "")
    assert nameless.status_code == 422


async def test_a_token_registers_only_the_machine_it_was_minted_for(client):
    token = token_of((await invite(client))["link"])
    _, _, mine = await join(client, token, "laptop")
    _, _, theirs = await join(client, token, "other")
    assert theirs.status_code == 200
    r = await register(client, "other", mine.json()["token"])
    assert r.status_code == 401


async def test_a_joined_machine_comes_back_by_its_key_alone(client):
    """After a coordinator restart every token is void and the invitation may
    have expired. The key is what is left, and it is enough."""
    from daemon.api import auth
    from daemon.models import identity

    token = token_of((await invite(client))["link"])
    key, _, r = await join(client, token)
    device = r.json()["device_id"]
    auth.revoke("laptop")      # what a restart does to a token
    assert (await register(client, "laptop", r.json()["token"])).status_code == 401

    nonce = (await client.post("/api/v1/devices/challenge",
                               json={"device_id": device})).json()["nonce"]
    resumed = await client.post("/api/v1/devices/resume", json={
        "device_id": device, "nonce": nonce,
        "signature": key.sign(identity.resume_message(nonce, device)).hex(),
    })
    assert resumed.status_code == 200, resumed.text
    reg = await register(client, "laptop", resumed.json()["token"], tier=1)
    assert reg.status_code == 200 and reg.json()["tier"] == 2


async def test_the_owner_makes_a_machine_an_anchor_and_it_holds_at_once(client):
    token = token_of((await invite(client))["link"])
    _, _, r = await join(client, token)
    got = r.json()
    assert (await register(client, "laptop", got["token"])).json()["tier"] == 2

    path = f"/api/v1/devices/{got['device_id']}/tier"
    assert (await client.post(path, json={"tier": 1})).status_code == 401
    assert (await client.post(path, json={"tier": 3}, headers=bearer(OPERATOR))).status_code == 422
    done = await client.post(path, json={"tier": 1}, headers=bearer(OPERATOR))
    assert done.status_code == 200 and done.json()["tier"] == 1
    # Its token stopped working, which is what makes it register again.
    beat = await client.post("/api/v1/workers/heartbeat", json={"node_id": "laptop"},
                             headers=bearer(got["token"]))
    assert beat.status_code == 401


async def test_demoting_machine_tier_updates_registry_immediately(client):
    """Reproduce 3825a6a76ff2: demoting an anchor machine from Tier 1 to Tier 2
    must update WorkerRegistry immediately, without waiting for the worker's
    next heartbeat, so admission does not plan against it as Tier 1."""
    from daemon.api.orchestrator import get_registry

    # Join and register an anchor machine (Tier 1)
    token = token_of((await invite(client, tier=1))["link"])
    _, _, r = await join(client, token, "anchor-node")
    got = r.json()
    device_id = got["device_id"]
    worker_token = got["token"]
    assert (await register(client, "anchor-node", worker_token, tier=1, device_id=device_id)).status_code == 200

    reg = get_registry()
    assert any(p.node_id == "anchor-node" for p in reg.tier1_peers()), "must be Tier 1 initially"

    # Demote to Tier 2 as operator
    path = f"/api/v1/devices/{device_id}/tier"
    res = await client.post(path, json={"tier": 2}, headers=bearer(OPERATOR))
    assert res.status_code == 200

    # Registry must reflect demotion immediately
    assert not any(p.node_id == "anchor-node" for p in reg.tier1_peers()), (
        "anchor-node must be excluded from tier1_peers immediately upon demotion"
    )


async def test_a_refused_machine_stays_out_by_every_door_until_it_is_admitted(client):
    """Evicting revokes a token and the key buys another. Refusing is kept on
    the device, so the key, the name and the token all stop buying anything."""
    from daemon.models import identity

    invitation = token_of((await invite(client))["link"])
    key, pub, r = await join(client, invitation)
    got = r.json()
    device = got["device_id"]
    assert (await register(client, "laptop", got["token"], device_id=device)).status_code == 200

    path = f"/api/v1/devices/{device}/refuse"
    assert (await client.post(path, json={})).status_code == 401
    assert (await client.post(path, json={}, headers=bearer(got["token"]))).status_code == 401
    assert (await client.post("/api/v1/devices/nobody/refuse", json={},
                              headers=bearer(OPERATOR))).status_code == 404
    done = await client.post(path, json={"reason": "left the department"},
                             headers=bearer(OPERATOR))
    assert done.status_code == 200 and done.json()["refused"] is True

    # It is gone from the pool, and its token with it.
    listed = (await client.get("/api/v1/workers", headers=bearer(OPERATOR))).json()["workers"]
    assert "laptop" not in [w["node_id"] for w in listed]
    assert (await client.post("/api/v1/workers/heartbeat", json={"node_id": "laptop"},
                              headers=bearer(got["token"]))).status_code == 401
    shown = (await client.get(f"/api/v1/devices/{device}")).json()
    assert shown["refused"] is True and "left the department" not in str(shown)

    async def resume():
        nonce = (await client.post("/api/v1/devices/challenge",
                                   json={"device_id": device})).json()["nonce"]
        return await client.post("/api/v1/devices/resume", json={
            "device_id": device, "nonce": nonce,
            "signature": key.sign(identity.resume_message(nonce, device)).hex(),
        })

    # The three ways a machine gets a token: its key, its invitation, the secret.
    for refused in (
        await resume(),
        (await join(client, invitation, pub=pub))[2],
        (await join(client, SECRET, pub=pub))[2],
        await register(client, "laptop", SECRET, device_id=device),
        # And leaving the key out does not make it somebody else.
        await register(client, "laptop", SECRET),
    ):
        assert refused.status_code == 403, refused.text
        assert refused.headers["x-dscp-refused"] == "1"
        assert "refused this machine" in refused.json()["detail"]
    # Only the machine itself is told: a signature that does not check is a 401.
    nonce = (await client.post("/api/v1/devices/challenge",
                               json={"device_id": device})).json()["nonce"]
    stranger = await client.post("/api/v1/devices/resume", json={
        "device_id": device, "nonce": nonce, "signature": "00" * 64})
    assert stranger.status_code == 401

    # Nobody else is touched.
    assert (await join(client, invitation, "laptop2"))[2].status_code == 200

    assert (await client.delete(path)).status_code == 401
    back = await client.delete(path, headers=bearer(OPERATOR))
    assert back.status_code == 200 and back.json()["refused"] is False
    resumed = await resume()
    assert resumed.status_code == 200, resumed.text
    assert (await register(client, "laptop", resumed.json()["token"],
                           device_id=device)).status_code == 200


async def test_a_store_from_before_devices_could_be_refused_gains_the_column(tmp_path):
    import sqlite3

    from daemon.store.sqlite import Store

    path = tmp_path / "old.db"
    Store(str(path)).close()
    db = sqlite3.connect(path)
    db.execute("ALTER TABLE devices DROP COLUMN refused_at")
    db.execute("ALTER TABLE devices DROP COLUMN refused_why")
    db.execute("INSERT INTO devices (device_id, public_key, first_seen, last_seen) "
               "VALUES ('d1', x'00', 1, 1)")
    db.commit()
    db.close()
    store = Store(str(path))
    assert store.device("d1")["refused_at"] == 0
    assert store.refuse_device("d1", 5.0, "why") and store.device("d1")["refused_at"] == 5.0
    assert not store.refuse_device("nobody", 5.0)


async def test_the_secret_still_works_as_it_did(client):
    """An imaged lab fleet has the secret in a unit file and declares its tier."""
    reg = await register(client, "lab0", SECRET, tier=1)
    assert reg.status_code == 200 and reg.json()["tier"] == 1
    _, _, r = await join(client, SECRET, "lab1", tier=1)
    assert r.status_code == 200 and r.json()["tier"] == 1
