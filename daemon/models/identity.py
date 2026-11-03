"""Which laptop this is, across a reboot, a dock, and a different subnet (D24).

`node_id` is `DSCP_NODE_ID`, an environment variable somebody typed. Two
machines can claim the same one and one machine can claim two, which is fine for
a pool of three run by one person and is not a product: every credit, every
session and every hour attached hangs off a string with no owner.

**The key is the identity. The fingerprint is metadata bound to it, never the
reverse** - that is the whole of D24 and it is the one thing here worth being
strict about. A fingerprint is a claim a machine makes about itself, and
anything a worker computes a worker can fabricate; a private key held on the
device is the only part of the scheme the identified thing cannot forge. The
external review proposed the fingerprint as primary with a fuzzy component match
promoting a partial match to the same record, which is a way to inherit a
stranger's credit balance by matching three attributes out of five.

So: `device_id = blake2b(public_key)`, and a signature is what proves it. The
fingerprint exists so an operator can see that two device records are probably
one laptop, and for Sybil heuristics later. It authorises nothing.

**Nothing here rolls its own crypto.** Verification is `cryptography`'s Ed25519,
which is the same primitive `ed25519-dalek` already gives the worker for release
signatures - this is the other end of it.

**The fingerprint is a privacy constraint, not just a field.** It is a stable
cross-context identifier for a student's personal machine. It is stored as a
hash, shown to nobody but that device's holder and an operator, and sent
nowhere. MAC addresses are deliberately not in it: they change with a dock and
are randomised per network on several platforms, so they buy brittleness and
nothing else.
"""

from __future__ import annotations

import hmac
import secrets
import threading
import time
from dataclasses import dataclass
from hashlib import blake2b
from typing import Any

# The string a device signs to prove it still holds its key. Versioned, and the
# version is inside the signed bytes: a scheme that ever needs a second one must
# not be able to accept a signature made under the first.
RESUME_PREFIX = "DSCP-RESUME-V1"

# The canonical fingerprint block's header, for the same reason.
HWID_PREFIX = "DSCP-HWID-V1"

# The fields of the block, in this order. Order is part of the definition: two
# workers that hashed the same facts in a different order would be two devices.
HWID_FIELDS = ("os", "machine_id", "chassis_uuid", "gpu_uuid", "cpu")

# How long a challenge nonce is good for. Short, because the only thing between
# issuing one and using it is a round trip - and a nonce that outlives the
# request that wanted it is a nonce somebody can collect.
NONCE_TTL_S = 60.0

# How long a pairing code lives before it is swept. Long enough to read a code
# off a terminal and type it into a phone, short enough that an unclaimed one is
# not left lying around.
PAIRING_TTL_S = 300.0

# `GPU-` plus four characters. The alphabet leaves out everything that is read
# wrongly off a terminal: 0/O, 1/I/L, and the letters that pair with them.
#
# **The size is a security parameter and it is small.** 32^4 is about a million,
# which is nothing to a machine and is not meant to be: the code is single-use,
# lives for five minutes, is rate-limited per caller, and carries no authority
# of its own - claiming one associates a browser with a device that has already
# enrolled, and grants no ability to act as it. What stops a guessing attack is
# the rate limit and the TTL, not the entropy, and the rate limit is therefore
# load-bearing rather than a nicety.
PAIRING_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"


class IdentityError(ValueError):
    """A key, signature, fingerprint or code that is not usable."""


def device_id(public_key: bytes) -> str:
    """The device's name for itself: `blake2b(public_key)`, 16 bytes, hex.

    Derived rather than assigned, so two orchestrators reach the same id for the
    same key and a device can say who it is before anybody has heard of it.
    """
    if len(public_key) != 32:
        raise IdentityError(
            f"an Ed25519 public key is 32 bytes, not {len(public_key)}"
        )
    return blake2b(public_key, digest_size=16).hexdigest()


def hwid_block(facts: dict[str, str]) -> str:
    """The canonical text a fingerprint is the hash of.

    Written out in full rather than hashed field by field, because the block is
    the definition: a worker on another platform reproduces *this text* and gets
    the same fingerprint, and anything missing is the empty string rather than
    absent - a laptop with no readable chassis UUID must not hash to a different
    device than the same laptop after a BIOS update made it readable.
    """
    lines = [HWID_PREFIX]
    lines += [f"{f}:{facts.get(f, '') or ''}" for f in HWID_FIELDS]
    return "\n".join(lines) + "\n"


def fingerprint(facts: dict[str, str]) -> str:
    """`blake2b` of the canonical block, 16 bytes, hex. Metadata, never authority."""
    return blake2b(hwid_block(facts).encode("utf-8"), digest_size=16).hexdigest()


def resume_message(nonce: str, device: str) -> bytes:
    """What a device signs to prove it is still itself.

    Both the nonce and the device id are inside it. The nonce alone would let a
    signature collected from one device be replayed to claim another, since the
    orchestrator would be checking a signature over bytes that say nothing about
    who made them.
    """
    return f"{RESUME_PREFIX}:{nonce}:{device}".encode()


def verify(public_key: bytes, signature: bytes, message: bytes) -> bool:
    """Did this key sign these bytes? False for anything malformed.

    Every failure is one answer. A caller that could tell "bad signature" from
    "bad key" from "wrong length" would be a caller that can probe the shape of
    what it got wrong, and there is nothing useful to do with the distinction.
    """
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if len(public_key) != 32 or len(signature) != 64:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(signature, message)
    except (InvalidSignature, ValueError):
        return False
    return True


def pairing_code() -> str:
    """A code a student can read off a terminal and type into a phone."""
    body = "".join(secrets.choice(PAIRING_ALPHABET) for _ in range(4))
    return f"GPU-{body}"


def normalise_code(raw: str) -> str:
    """What a person typed, as the code they meant.

    Upper-cased, `GPU-` optional, and the separator optional - somebody reading
    `GPU-7X2K` off a screen types `gpu7x2k` about as often as not, and refusing
    that is refusing the person rather than the code.
    """
    got = "".join(c for c in raw.upper() if c.isalnum())
    if got.startswith("GPU"):
        got = got[3:]
    if len(got) != 4 or any(c not in PAIRING_ALPHABET for c in got):
        raise IdentityError("that is not a pairing code")
    return f"GPU-{got}"


@dataclass
class Challenge:
    """One nonce, for one device, once."""

    nonce: str
    device_id: str
    issued_at: float


class Challenges:
    """Outstanding nonces. In memory, and deliberately.

    A table of live credentials is state to keep, restore and expire, which is
    the argument `auth.py` already makes for HMAC tokens over rows. The cost is
    that an orchestrator restart invalidates every outstanding challenge, and
    that is not a cost: a device that is refused asks for another nonce, which is
    one extra round trip on a path that is already two.
    """

    def __init__(self, ttl: float = NONCE_TTL_S) -> None:
        self.ttl = ttl
        self._live: dict[str, Challenge] = {}
        # `issue` and `take` run on the threadpool, and each sweeps: two sweeps
        # deleting one expired nonce raised KeyError, a 500 on an open route,
        # most likely when a room of laptops starts together (D18).
        self._lock = threading.Lock()

    def issue(self, device: str, at: float | None = None) -> Challenge:
        now = time.time() if at is None else at
        with self._lock:
            self._sweep(now)
            got = Challenge(secrets.token_hex(16), device, now)
            self._live[got.nonce] = got
        return got

    def take(self, nonce: str, device: str, at: float | None = None) -> bool:
        """Spend a nonce. False if it was never issued, is stale, or is not this
        device's - and it is spent either way, so a wrong guess cannot be retried.

        `hmac.compare_digest` on the device id: this runs before any signature
        has been checked, so it is reachable by anyone who can reach the port.
        As bytes, because on a str that is not ASCII it raises (D10).
        """
        now = time.time() if at is None else at
        with self._lock:
            self._sweep(now)
            got = self._live.pop(nonce, None)
        if got is None:
            return False
        if now - got.issued_at > self.ttl:
            return False
        return hmac.compare_digest(got.device_id.encode(), device.encode())

    def _sweep(self, now: float) -> None:
        for nonce, got in list(self._live.items()):
            if now - got.issued_at > self.ttl:
                del self._live[nonce]

    def __len__(self) -> int:
        return len(self._live)


class RateLimit:
    """A fixed window per caller, for the two routes that are open.

    `/devices/challenge` and `/pair/claim` take no credential, so they are the
    two places a stranger can spend the orchestrator's time and guess at a code.
    A fixed window rather than a bucket because the thing being bounded is
    "attempts per minute from one address" and nothing here needs to be smooth.

    Keyed by whatever the caller passes - an address, usually. On a campus NAT
    that is a whole building sharing a limit, which is the wrong side to err on
    for convenience and the right one for a code that lives five minutes.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = limit
        self.window_s = window_s
        self._seen: dict[str, tuple[float, int]] = {}
        self._swept = 0.0

    def allow(self, key: str, at: float | None = None) -> bool:
        now = time.time() if at is None else at
        # Once a window: nothing else called `sweep`, so every address that
        # ever asked stayed, and an IPv6 client picks its address (D15).
        if now - self._swept > self.window_s:
            self.sweep(now)
            self._swept = now
        started, count = self._seen.get(key, (now, 0))
        if now - started > self.window_s:
            started, count = now, 0
        if count >= self.limit:
            self._seen[key] = (started, count)
            return False
        self._seen[key] = (started, count + 1)
        return True

    def reset(self) -> None:
        """Forget every caller."""
        self._seen.clear()

    def sweep(self, at: float | None = None) -> None:
        now = time.time() if at is None else at
        for key, (started, _) in list(self._seen.items()):
            if now - started > self.window_s:
                del self._seen[key]


_ABSENT = object()


def device_json(
    row: Any, *, session: Any = _ABSENT, totals: Any = _ABSENT
) -> dict[str, Any]:
    """One device, as the portal reads it.

    The fingerprint is **not** in here. It is a stable cross-context identifier
    for somebody's personal machine, and a list of them is exactly the thing the
    privacy constraint exists to stop being published. An operator route can
    show it; `GET /devices` does not.
    """
    out = {
        "device_id": row["device_id"],
        "node_id": row["node_id"],
        "display_name": row["display_name"] or row["node_id"],
        "tier": row["tier"],
        "gpu_name": row["gpu_name"] or "",
        "vram_total_mb": row["vram_total_mb"] or 0,
        "first_seen": row["first_seen"],
        "last_seen": row["last_seen"],
        # Whether, and not why: the reason is the owner's note to themselves.
        "refused": bool(dict(row).get("refused_at")),
    }
    # A sentinel and not `None`, because `None` is an answer: "this device is not
    # attached right now" is a fact a reader needs, and a key that vanishes
    # instead makes the caller tell absent from null to learn it.
    if session is not _ABSENT:
        out["session"] = session
    if totals is not _ABSENT:
        out["totals"] = totals
    return out
