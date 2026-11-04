"""A pool's key, its invitations and its join link (D36)."""

from __future__ import annotations

import stat

import httpx
import pytest

from daemon.models import identity
from daemon.models.pool import (
    INVITE_MAX_TTL_S,
    Pool,
    PoolError,
    is_invite_code,
    normalise_invite_code,
    parse_link,
    pool_words,
    proof_message,
)

SEED = bytes(range(32))
NONCE = "00112233445566778899aabbccddeeff"


@pytest.mark.parametrize(("pool_id", "expected"), [
    ("40bca4eaf9d2b097ff8dbaa4d61767ed", "scuff syrup zesty clash"),
    ("00000000000000000000000000000000", "acid acid acid acid"),
    ("ffffffffffffffffffffffffffffffff", "snack snap colt area"),
])
def test_a_pool_id_has_four_words(pool_id, expected):
    assert pool_words(pool_id) == expected


@pytest.mark.asyncio
async def test_the_invite_and_pool_routes_show_the_same_words():
    from daemon.api import auth, orchestrator
    from daemon.coordinator import create_app

    pool = Pool(SEED, "lab", port=47615, host="127.0.0.1")
    orchestrator.reset_state()
    orchestrator.configure_pool(pool)
    auth.configure("enrol", "operator")
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:47615"
        ) as client:
            invite = await client.post(
                "/api/v1/invites", json={"tier": 2},
                headers={"authorization": "Bearer operator"},
            )
            assert invite.status_code == 200, invite.text
            assert invite.json()["words"] == "scuff syrup zesty clash"
            info = await client.get("/api/v1/pool")
            assert info.status_code == 200, info.text
            assert info.json()["words"] == invite.json()["words"]
    finally:
        auth.configure("", "")
        orchestrator.configure_pool(None)
        orchestrator.reset_state()


def test_a_pool_is_named_by_its_key():
    pool = Pool(SEED, "lab")
    assert pool.pool_id == identity.device_id(pool.public_key)
    assert Pool(SEED).pool_id == pool.pool_id
    assert Pool(bytes(32)).pool_id != pool.pool_id


def test_the_proof_verifies_against_the_public_key_and_nothing_else():
    pool = Pool(SEED)
    signature = pool.prove(NONCE)
    assert identity.verify(pool.public_key, signature, proof_message(NONCE))
    assert not identity.verify(pool.public_key, signature, proof_message(NONCE[::-1]))
    # Not a resume signature: the prefix is inside the signed bytes.
    assert not identity.verify(
        pool.public_key, signature, identity.resume_message(NONCE, pool.pool_id)
    )


@pytest.mark.parametrize(
    "nonce", ["", "short", "zz" * 16, "AA" * 16, "a" * 129, "DSCP-RESUME-V1:x:y"]
)
def test_only_a_plain_hex_nonce_is_signed(nonce):
    with pytest.raises(PoolError):
        Pool(SEED).prove(nonce)


def test_the_key_file_is_private_and_is_the_same_pool_next_time(tmp_path):
    path = tmp_path / "coordinator" / "pool.key"
    first = Pool.load_or_create(path, "lab", 47615)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    again = Pool.load_or_create(path, "lab", 47615)
    assert again.pool_id == first.pool_id
    token, _ = first.mint_invite(2)
    assert again.invite_tier(token) == 2, "an invitation survives a restart"


def test_an_invitation_grants_its_tier_until_it_expires():
    pool = Pool(SEED)
    token, expires = pool.mint_invite(1, ttl_s=3600, at=1000.0)
    assert expires == 4600
    assert pool.invite_tier(token, at=1001.0) == 1
    assert pool.invite_tier(token, at=4599.0) == 1
    assert pool.invite_tier(token, at=4600.0) is None


def test_an_invitation_cannot_be_edited_or_borrowed():
    pool = Pool(SEED)
    token, _ = pool.mint_invite(2, at=1000.0)
    prefix, expires, tier, mac = token.split(".")
    # A contributor's link made into an anchor's, or made to last longer.
    assert pool.invite_tier(f"{prefix}.{expires}.1.{mac}", at=1001.0) is None
    assert pool.invite_tier(f"{prefix}.{int(expires) + 9}.{tier}.{mac}", at=1001.0) is None
    # Another pool's invitation.
    assert Pool(bytes(32)).invite_tier(token, at=1001.0) is None
    for junk in ("", "inv1", "inv1.x.2.y", "lab0.0.abc", "inv2." + token[5:]):
        assert pool.invite_tier(junk, at=1001.0) is None
    # What a header can carry that is not ASCII raised instead of refusing (D10).
    for odd in (f"{prefix}.{expires}.{tier}.\xe9", f"{prefix}.\xb2.{tier}.{mac}"):
        assert pool.invite_tier(odd, at=1001.0) is None


def test_an_invitation_has_a_bounded_life():
    pool = Pool(SEED)
    for ttl in (0, 59, INVITE_MAX_TTL_S + 1):
        with pytest.raises(PoolError):
            pool.mint_invite(2, ttl_s=ttl)
    with pytest.raises(PoolError):
        pool.mint_invite(3)


def test_the_link_round_trips_and_is_one_shell_word():
    pool = Pool(SEED, port=47615)
    token, _ = pool.mint_invite(2)
    link = pool.link(token, ["192.168.10.5", "2001:db8::7"])
    assert link.startswith("http://192.168.10.5:47615/join#dscp1,")
    got = parse_link(link)
    assert got == {"pool_id": pool.pool_id, "port": 47615,
                   "addrs": ["192.168.10.5", "2001:db8::7"], "token": token}
    # Just the fragment is enough, which is what a `dscp://` handler is given.
    assert parse_link(link.split("#", 1)[1]) == got
    # Nothing bash or zsh treats specially: the link needs no quoting.
    fragment = link.split("#", 1)[1]
    assert not set(fragment) & set(" ;&|<>()[]{}*?!$`'\"\\~^#")


@pytest.mark.parametrize("bad", [
    "", "http://192.168.10.5:47615/join", "dscp1,p=abc",
    "dscp1,p=" + "a" * 32 + ",o=47615,a=,t=x",
    "dscp1,p=" + "a" * 32 + ",o=0,a=10.0.0.1,t=x",
    "dscp1,p=" + "a" * 32 + ",o=47615,a=not-an-address,t=x",
])
def test_a_link_that_is_not_one_is_refused(bad):
    with pytest.raises(PoolError):
        parse_link(bad)


def test_a_code_stands_for_its_invitation_until_that_expires():
    pool = Pool(SEED)
    token, expires = pool.mint_invite(2)
    code = pool.put_code(token, expires)
    assert is_invite_code(code) and len(code) == len("GPU-XXXX-XXXX")
    # A room joins on one code: it is not spent by the first machine.
    assert pool.claim_code(code) == token
    assert pool.claim_code(code.lower().replace("-", "")) == token
    assert pool.claim_code("GPU-AAAA-AAAA") is None
    assert pool.claim_code(code, at=expires + 1) is None
    assert pool.claim_code(code) is None, "swept once expired"


def test_what_a_person_types_is_read_as_the_code_they_meant():
    assert normalise_invite_code("gpu7x2k-m4qp") == "GPU-7X2K-M4QP"
    assert normalise_invite_code(" GPU 7X2K M4QP ") == "GPU-7X2K-M4QP"
    assert not is_invite_code("GPU-7X2K")
    assert not is_invite_code("GPU-7X2K-M4Q0"), "0 is not in the alphabet"


def test_the_bytes_the_worker_checks_are_pinned():
    """`worker/src/pool.rs` verifies these same vectors. Ed25519 is
    deterministic, so two implementations that disagree about the signed
    message, the id's digest or the link's layout disagree here."""
    pool = Pool(SEED, port=47615)
    assert pool.public_key.hex() == (
        "03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8"
    )
    assert pool.pool_id == "40bca4eaf9d2b097ff8dbaa4d61767ed"
    assert pool.prove(NONCE).hex() == (
        "56a0b4f7e07ee06a0b70ea0c4e5262ac946b6b154725319e4e3764657eb87688"
        "310b292187f856445af87f6c5591ef392fac43568dafb900abbd4f25b6fdd708"
    )
    token, _ = pool.mint_invite(2, ttl_s=3600, at=1000.0)
    assert pool.link(token, ["192.168.10.5", "2001:db8::7"]) == (
        "http://192.168.10.5:47615/join#dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,"
        "o=47615,a=192.168.10.5+2001:db8::7,t=inv1.4600.2.89913c18bfeaf56c128a88fe09a294b8"
    )


def test_a_coordinator_bound_to_one_address_invites_to_that_one():
    """Bound to loopback it answers nowhere else, so nothing else goes in the
    link: a pool tried out on one machine joins itself."""
    assert Pool(SEED, port=47615, host="127.0.0.1").addresses(first="192.168.10.5") == ["127.0.0.1"]
    for everywhere in ("0.0.0.0", "::", ""):
        assert Pool(SEED, host=everywhere).host == ""
