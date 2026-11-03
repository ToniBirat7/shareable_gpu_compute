"""Device identity, and the numbers two languages have to agree about (D24).

`device_id` and the hardware fingerprint are computed on the worker, in Rust,
and on the orchestrator, in Python. **Two implementations that disagreed would
be two devices for one laptop** - the machine would enrol, be given an id it did
not expect, and start again tomorrow with a fresh record and no history.

So the canonical block is written out in full on both sides, and the literals
below are pinned against `worker/src/identity.rs`'s
`the_canonical_block_is_the_one_the_orchestrator_hashes`. If one changes, the
other has to, and a test on each side is what says so.
"""

from __future__ import annotations

import pytest

from daemon.models import identity


def keypair():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    return key, key.public_key().public_bytes_raw()


# ───────────────────────── the shared definitions ─────────────────────────


def test_the_canonical_block_is_the_one_the_worker_hashes():
    """Pinned, character for character, against `worker/src/identity.rs`."""
    got = identity.hwid_block({
        "os": "linux", "machine_id": "abc", "chassis_uuid": "",
        "gpu_uuid": "GPU-1234", "cpu": "Ryzen/16",
    })
    assert got == (
        "DSCP-HWID-V1\n"
        "os:linux\n"
        "machine_id:abc\n"
        "chassis_uuid:\n"
        "gpu_uuid:GPU-1234\n"
        "cpu:Ryzen/16\n"
    )


def test_the_digests_are_the_ones_the_worker_computes():
    """The block being identical text is necessary and not sufficient.

    These are what the orchestrator actually stores, so a blake2b that differed
    in digest size or encoding would still pass the text comparison above and
    give one laptop two identities. Pinned against
    `worker/src/identity.rs::the_digests_are_the_ones_the_orchestrator_computes`,
    which asserts the same three strings.
    """
    assert identity.fingerprint({
        "os": "linux", "machine_id": "abc", "chassis_uuid": "",
        "gpu_uuid": "GPU-1234", "cpu": "Ryzen/16",
    }) == "4e18173427320ca9f44a02facd5162c7"
    # The Ed25519 public key for a signing key of 32 bytes of 0x07.
    pub = bytes.fromhex(
        "ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22c"
    )
    assert identity.device_id(pub) == "3fc6400554884a5a14367e32e3e46885"


def test_a_missing_field_is_empty_and_not_absent():
    """A laptop with no readable chassis UUID must not hash to a different
    device than the same laptop after a BIOS update made it readable."""
    sparse = identity.hwid_block({"os": "linux"})
    explicit = identity.hwid_block({
        "os": "linux", "machine_id": "", "chassis_uuid": "",
        "gpu_uuid": "", "cpu": "",
    })
    assert sparse == explicit
    assert sparse.count("\n") == len(identity.HWID_FIELDS) + 1


def test_the_field_order_is_part_of_the_definition():
    """Two workers that hashed the same facts in a different order would be two
    devices."""
    facts = {"os": "linux", "machine_id": "a", "chassis_uuid": "b",
             "gpu_uuid": "c", "cpu": "d"}
    lines = identity.hwid_block(facts).splitlines()
    assert lines[0] == identity.HWID_PREFIX
    assert [line.split(":", 1)[0] for line in lines[1:]] == list(identity.HWID_FIELDS)


def test_a_fingerprint_moves_when_the_machine_does_and_not_otherwise():
    facts = {"os": "linux", "machine_id": "a", "gpu_uuid": "GPU-1"}
    assert identity.fingerprint(facts) == identity.fingerprint(dict(facts))
    assert identity.fingerprint(facts) != identity.fingerprint({**facts, "gpu_uuid": "GPU-2"})
    assert len(identity.fingerprint(facts)) == 32


def test_the_resume_message_names_the_device_as_well_as_the_nonce():
    """The nonce alone would let a signature collected from one device be
    replayed to claim another: the orchestrator would be checking bytes that say
    nothing about who made them."""
    got = identity.resume_message("cafe", "abc123")
    assert got == b"DSCP-RESUME-V1:cafe:abc123"


# ───────────────────────── the key is the identity ─────────────────────────


def test_a_device_is_named_by_its_key():
    _, pub = keypair()
    assert identity.device_id(pub) == identity.device_id(pub)
    assert len(identity.device_id(pub)) == 32
    _, other = keypair()
    assert identity.device_id(pub) != identity.device_id(other)


def test_a_key_that_is_not_a_key_is_refused_rather_than_hashed():
    for bad in (b"", b"\x00" * 31, b"\x00" * 33):
        with pytest.raises(identity.IdentityError):
            identity.device_id(bad)


def test_a_signature_verifies_only_over_the_bytes_it_was_made_for():
    key, pub = keypair()
    msg = identity.resume_message("nonce", "device")
    sig = key.sign(msg)
    assert identity.verify(pub, sig, msg)
    assert not identity.verify(pub, sig, identity.resume_message("nonce", "other"))
    assert not identity.verify(pub, sig, identity.resume_message("other", "device"))

    _, stranger = keypair()
    assert not identity.verify(stranger, sig, msg)


def test_a_malformed_signature_is_false_and_never_an_exception():
    """Every failure is one answer. A caller that could tell "bad signature"
    from "bad key" from "wrong length" can probe the shape of what it got
    wrong."""
    key, pub = keypair()
    msg = b"x"
    assert identity.verify(pub, b"", msg) is False
    assert identity.verify(pub, b"\x00" * 64, msg) is False
    assert identity.verify(b"\x00" * 31, key.sign(msg), msg) is False
    assert identity.verify(b"\x00" * 32, key.sign(msg), msg) is False


# ───────────────────────── nonces ─────────────────────────


def test_a_nonce_is_good_once():
    ch = identity.Challenges()
    got = ch.issue("device", at=100.0)
    assert ch.take(got.nonce, "device", at=101.0)
    assert not ch.take(got.nonce, "device", at=102.0), "a nonce was spent twice"


def test_a_nonce_issued_for_one_device_does_not_answer_for_another():
    ch = identity.Challenges()
    got = ch.issue("mine", at=100.0)
    assert not ch.take(got.nonce, "theirs", at=101.0)
    assert not ch.take(got.nonce, "mine", at=101.0), (
        "a wrong guess left the nonce usable, so it can be retried"
    )


def test_a_stale_nonce_is_refused_and_swept():
    ch = identity.Challenges(ttl=10.0)
    got = ch.issue("device", at=100.0)
    assert not ch.take(got.nonce, "device", at=111.0)
    ch.issue("device", at=200.0)
    assert len(ch) == 1, "expired nonces accumulate"


# ───────────────────────── pairing codes ─────────────────────────


def test_a_code_reads_the_way_a_person_types_it():
    code = identity.pairing_code()
    body = code.removeprefix("GPU-")
    assert identity.normalise_code(code) == code
    assert identity.normalise_code(body.lower()) == code
    assert identity.normalise_code(f"gpu {body.lower()}") == code
    assert identity.normalise_code(f"  {code}  ") == code


def test_the_alphabet_leaves_out_what_is_read_wrongly():
    """0/O and 1/I/L off a terminal. A code somebody cannot transcribe is a code
    that generates a support request rather than a pairing."""
    for banned in "01OIL":
        assert banned not in identity.PAIRING_ALPHABET
    for _ in range(200):
        assert set(identity.pairing_code()[4:]) <= set(identity.PAIRING_ALPHABET)


def test_something_that_is_not_a_code_is_refused_before_it_is_looked_up():
    for bad in ("", "GPU-", "GPU-0OI1", "GPU-12345", "hello"):
        with pytest.raises(identity.IdentityError):
            identity.normalise_code(bad)


# ───────────────────────── the rate limit that is load-bearing ────────────


def test_the_rate_limit_is_what_makes_a_four_character_code_safe():
    """32^4 is about a million, which is nothing to a machine. The entropy is
    not the protection; this is, together with single use and the TTL."""
    limit = identity.RateLimit(limit=3, window_s=60.0)
    assert [limit.allow("1.2.3.4", at=t) for t in (0, 1, 2, 3, 4)] == [
        True, True, True, False, False
    ]
    assert limit.allow("5.6.7.8", at=4), "one caller exhausted everybody's limit"
    assert limit.allow("1.2.3.4", at=61), "the window never reopened"


def test_the_limit_forgets_callers_that_stopped():
    limit = identity.RateLimit(limit=1, window_s=10.0)
    limit.allow("a", at=0)
    limit.sweep(at=100)
    assert limit.allow("a", at=100)


def test_the_limit_forgets_callers_by_itself():
    """`sweep` existed and nothing called it, so every address that ever asked
    on an open route stayed for good, and an IPv6 client rotates its address
    at will (D15)."""
    limit = identity.RateLimit(limit=1, window_s=10.0)
    for i in range(1000):
        limit.allow(f"2001:db8::{i:x}", at=float(i % 5))
    limit.allow("late", at=100.0)
    assert len(limit._seen) == 1


def test_challenges_issued_at_once_from_many_threads_do_not_collide():
    """`issue` and `take` run on the threadpool, and each sweeps. Two sweeps
    both deleting one expired nonce raised KeyError, a 500 on the open
    challenge route, most likely when a room of laptops starts together (D18)."""
    import threading

    store = identity.Challenges(ttl=1.0)
    # Expired, and enough of them that two sweeps overlap.
    store._live = {f"{i:032x}": identity.Challenge(f"{i:032x}", "d", 0.0) for i in range(100_000)}
    failed: list[BaseException] = []
    go = threading.Barrier(8)

    def ask(n: int) -> None:
        go.wait()
        try:
            for k in range(50):
                store.issue(f"{n:02d}{k:030x}", at=10.0)
        except BaseException as exc:  # noqa: BLE001 - the test reads it
            failed.append(exc)

    threads = [threading.Thread(target=ask, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert failed == []
    assert len(store) == 8 * 50
