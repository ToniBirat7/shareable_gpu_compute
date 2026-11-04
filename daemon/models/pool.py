"""Which pool this is, and how a machine that has never heard of it joins (D36).

Until this, joining meant typing two things into an environment file on every
machine: the coordinator's address, and the pool's one shared enrolment secret.
The secret never expired, was the same for a lab server and a student's laptop,
and the laptop then declared its own tier.

**A pool has a key.** Its id is `blake2b(public_key)`, the same derivation a
device uses, so a pool is named by something it can prove rather than by an
address that changes with the network. A joining machine asks whoever answered
to sign a nonce and checks the answer against the id in its link: a machine
never joins a pool because something on the network said it was one.

**What that proof is worth, exactly.** It runs over plain HTTP, so somebody able
to rewrite traffic between the two machines can relay it. It stops the ordinary
mistakes - a stale address now held by another machine, a second coordinator on
the same network, a typo - and it is what the later rungs (DNS, mDNS, a cable)
need before a person is asked to confirm anything. It is not TLS.

**An invitation replaces the secret for people.** It expires, it names the tier
the pool's owner chose, and it buys exactly one thing: enrolling a device key.
From then on the key is the credential (`/devices/resume`), so nothing typed or
pasted stays on the laptop. Like worker tokens it is an HMAC rather than a row,
keyed from the pool's key so it survives a coordinator restart, which a worker
token deliberately does not.

**The link is one shell word.** Only characters no shell treats specially, so
`dscp join <link>` works unquoted: brackets around an IPv6 address are a glob
in zsh, and a `;` or `&` ends the command.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import secrets
import time
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from daemon.models import identity

# Inside the signed bytes, as `RESUME_PREFIX` is: a signature made to prove the
# pool cannot be replayed as anything else this key might ever sign.
PROOF_PREFIX = "DSCP-POOL-V1"

INVITE_PREFIX = "inv1"
LINK_PREFIX = "dscp1"

# A day by default: long enough to send a link in the morning and have a room
# join in the afternoon. A week at most; past that the owner makes another.
INVITE_TTL_S = 24 * 3600.0
INVITE_MAX_TTL_S = 7 * 24 * 3600.0

# `GPU-XXXX-XXXX`. Twice the pairing code's length, because this one carries
# authority: it stands for an invitation, and 32^4 guesses is a morning's work
# for a few machines sharing a NAT. 32^8 at ten tries a minute is not.
CODE_GROUPS = 2

# Interfaces whose addresses no other machine can dial: loopback, and the
# virtual ones the worker skips too, from the list both read (S17).
_LOCAL_ONLY = ("lo", *json.loads(
    (Path(__file__).parent.parent / "interfaces.json").read_text(encoding="utf-8"))["virtual"])

# What a nonce may be. Hex and bounded, so the bytes this key signs are always
# `PREFIX:hex` and never something a caller composed.
_NONCE_MIN, _NONCE_MAX = 16, 128


class PoolError(ValueError):
    """A key file, nonce, invitation or link that is not usable."""


@cache
def _pool_word_list() -> tuple[str, ...]:
    return tuple(
        line.strip() for line in (Path(__file__).parent.parent / "words.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )


def pool_words(pool_id: str) -> str:
    """Four words a person compares on two screens when DNS found the coordinator,
    without a link. The word list's order is part of the contract."""
    words = _pool_word_list()
    n = int(pool_id[:16], 16)
    return " ".join(words[(n // 1296**i) % 1296] for i in range(4))


# What the pool signs to say a machine may coordinate it (D37).
COORD_PREFIX = "DSCP-COORD-V1"
# How long that holds. A weekend without the coordinator still has an heir,
# and a machine refused on Monday is no heir by the Monday after. Renewed at
# every copy of the pool's state, so a machine that is in the pool never
# holds one near its end.
STATEMENT_TTL_S = 7 * 86400.0


def statement_message(pool_id: str, device_id: str, device_key: str, expires: int) -> bytes:
    """The bytes under a statement. Every field is fixed in form (hex, hex,
    hex, a whole number), so nothing a machine names can be read as another."""
    return f"{COORD_PREFIX}:{pool_id}:{device_id}:{device_key}:{expires}".encode()


def verify_statement(pool_id: str, statement: dict[str, object], at: float | None = None) -> None:
    """Whether `statement` is this pool's word that a device may coordinate it.

    Raises `PoolError` saying which part failed. The same check is in
    `worker/src/pool.rs`, and `worker/coord.selftest.json` is the statement
    both are held to.
    """
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        pool_key = bytes.fromhex(str(statement["pool_key"]))
        device_key = bytes.fromhex(str(statement["device_key"]))
        signature = bytes.fromhex(str(statement["signature"]))
        device_id = str(statement["device_id"])
        expires = statement["expires"]
        if not isinstance(expires, int) or isinstance(expires, bool):
            raise ValueError("expires is not a whole number")
        if identity.device_id(pool_key) != pool_id:
            raise PoolError("the statement is another pool's")
        if identity.device_id(device_key) != device_id:
            raise PoolError("the statement names a key that is not that device's")
        Ed25519PublicKey.from_public_bytes(pool_key).verify(
            signature, statement_message(pool_id, device_id, device_key.hex(), expires)
        )
    except InvalidSignature as exc:
        raise PoolError("the statement is not signed by the pool's key") from exc
    except (KeyError, ValueError, identity.IdentityError) as exc:
        if isinstance(exc, PoolError):
            raise
        raise PoolError(f"the statement is not one: {exc}") from exc
    if (time.time() if at is None else at) >= expires:
        raise PoolError("the statement has run out")


def proof_message(nonce: str) -> bytes:
    """What the pool signs to show it holds its key."""
    return f"{PROOF_PREFIX}:{nonce}".encode()


def _check_nonce(nonce: str) -> None:
    if not _NONCE_MIN <= len(nonce) <= _NONCE_MAX or any(
        c not in "0123456789abcdef" for c in nonce
    ):
        raise PoolError("a nonce is 16 to 128 lowercase hex characters")


class Pool:
    """One pool: its key, its name, and the invitations it has handed out."""

    def __init__(self, private_key: bytes, name: str = "", port: int = 0,
                 host: str = "") -> None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        if len(private_key) != 32:
            raise PoolError(f"a pool key is 32 bytes, not {len(private_key)}")
        self._key = Ed25519PrivateKey.from_private_bytes(private_key)
        self.public_key = self._key.public_key().public_bytes_raw()
        self.pool_id = identity.device_id(self.public_key)
        self.name = name
        self.port = port
        # The one address the coordinator was bound to, when it was bound to
        # one. Empty when it listens on every address.
        self.host = "" if host in ("0.0.0.0", "::") else host
        # The port this pool answers on over TLS with `certificate()`, once
        # the coordinator has one listening. 0 when it does not.
        self.sealed_port = 0
        # What a machine that took this pool over shows to be believed
        # (`election.Regent`). None on the machine that made the pool.
        self.claim: dict[str, Any] | None = None
        # Derived, so the bytes that sign are never the bytes that MAC.
        self._invite_key = sha256(b"dscp-invite-key:" + private_key).digest()
        # Short codes for live invitations. In memory: a code lives as long as
        # its invitation at most, and a restart costs the owner one click.
        self._codes: dict[str, tuple[str, float]] = {}

    @classmethod
    def load_or_create(cls, path: str | Path, name: str = "", port: int = 0,
                       host: str = "") -> Pool:
        """The key at `path`, made on first use. 0600 before a byte goes in."""
        p = Path(path)
        if p.is_file():
            return cls(p.read_bytes()[:32], name, port, host)
        p.parent.mkdir(parents=True, exist_ok=True)
        seed = secrets.token_bytes(32)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(seed)
            fh.flush()
            os.fsync(fh.fileno())
        return cls(seed, name, port, host)

    def certificate(self) -> tuple[bytes, bytes]:
        """A certificate for this pool's own key, and the key, both PEM (4.15).

        Signed by nobody but itself, because nothing has to vouch for it: a
        machine that joined holds the pool's id, which is the hash of this
        key, and checks the certificate against that. No authority, no name
        to match, no date that matters - so it is made at every start and
        the dates are only what the format insists on.
        """
        import datetime

        from cryptography import x509
        from cryptography.hazmat.primitives import serialization
        from cryptography.x509.oid import NameOID

        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"dscp-pool-{self.pool_id}")])
        made = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name).issuer_name(name)
            .public_key(self._key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(made)
            .not_valid_after(made + datetime.timedelta(days=3650))
            .sign(self._key, None)
        )
        return (
            cert.public_bytes(serialization.Encoding.PEM),
            self._key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ),
        )

    @classmethod
    def ephemeral(cls, name: str = "", port: int = 0, host: str = "") -> Pool:
        """A pool that lasts as long as the process, for a store that does too."""
        return cls(secrets.token_bytes(32), name, port, host)

    def addresses(self, first: str = "") -> list[str]:
        """Where a joining machine should try. A coordinator bound to one
        address answers on that one and no other, loopback included: that is a
        pool tried out on a single machine, and the link should say so."""
        if self.host:
            try:
                return [str(ipaddress.ip_address(self.host))]
            except ValueError:
                return []
        return dialable_addresses(first)

    def sign(self, message: bytes) -> bytes:
        """This key's signature over `message`. Only for messages whose
        prefix no other signature of this key shares (`election.py`)."""
        return self._key.sign(message)

    def prove(self, nonce: str) -> bytes:
        _check_nonce(nonce)
        return self._key.sign(proof_message(nonce))

    def may_coordinate(
        self, device_id: str, device_key: bytes, at: float | None = None,
        ttl_s: float = STATEMENT_TTL_S,
    ) -> dict[str, object]:
        """This pool's word that a device may coordinate it, for a while (D37).

        Authority moves by this and never by the pool's key: the key stays on
        the machine that made the pool, and a machine that takes over shows
        the statement it was given while the pool could still speak. A copied
        key would be good for ever, in the hands of every machine that ever
        held it; a statement runs out.
        """
        if identity.device_id(device_key) != device_id:
            raise PoolError("that key is not that device's")
        expires = int((time.time() if at is None else at) + ttl_s)
        message = statement_message(self.pool_id, device_id, device_key.hex(), expires)
        return {
            "pool_key": self.public_key.hex(),
            "device_id": device_id,
            "device_key": device_key.hex(),
            "expires": expires,
            "signature": self._key.sign(message).hex(),
        }

    def roster_word(self, ids: list[str], at: float | None = None) -> dict[str, object]:
        """This pool's word for who is in it at this moment (D37).

        An election is won by a majority, and a majority is of something. It
        is of this list, signed here because a machine that takes over cannot
        be the one that says how many it had to convince.
        """
        from daemon.models.election import roster_message

        made = int(time.time() if at is None else at)
        ids = sorted(ids)
        return {
            "pool_key": self.public_key.hex(),
            "made": made,
            "ids": ids,
            "signature": self._key.sign(roster_message(self.pool_id, made, ids)).hex(),
        }

    # ───────────────────────── invitations ─────────────────────────

    def _mac(self, expires: int, tier: int) -> str:
        return hmac.new(
            self._invite_key, f"{expires}:{tier}".encode(), sha256
        ).hexdigest()[:32]

    def mint_invite(self, tier: int = 2, ttl_s: float = INVITE_TTL_S,
                    at: float | None = None) -> tuple[str, int]:
        """An invitation for one tier, and when it stops working."""
        if tier not in (1, 2):
            raise PoolError("a tier is 1 or 2")
        if not 60 <= ttl_s <= INVITE_MAX_TTL_S:
            raise PoolError("an invitation lasts between a minute and a week")
        now = time.time() if at is None else at
        expires = int(now + ttl_s)
        return f"{INVITE_PREFIX}.{expires}.{tier}.{self._mac(expires, tier)}", expires

    def invite_tier(self, token: str, at: float | None = None) -> int | None:
        """The tier a presented invitation grants, or None if it grants nothing.

        One answer for expired, forged and malformed, as everywhere else here.
        """
        parts = token.split(".")
        if len(parts) != 4 or parts[0] != INVITE_PREFIX:
            return None
        _, expires_s, tier_s, mac = parts
        # As bytes, and the expiry ASCII digits: a header is whatever the caller
        # sent, and either way a stray character raised instead of refusing (D10).
        if not (expires_s.isascii() and expires_s.isdigit()) or tier_s not in ("1", "2"):
            return None
        if not hmac.compare_digest(mac.encode(), self._mac(int(expires_s), int(tier_s)).encode()):
            return None
        now = time.time() if at is None else at
        if now >= int(expires_s):
            return None
        return int(tier_s)

    def put_code(self, token: str, expires: float) -> str:
        """A code a person can read off a screen, standing for `token`."""
        self._sweep(time.time())
        code = invite_code()
        self._codes[code] = (token, expires)
        return code

    def claim_code(self, raw: str, at: float | None = None) -> str | None:
        """The invitation behind a code. Usable until it expires: one code on a
        projector is how a room joins."""
        now = time.time() if at is None else at
        self._sweep(now)
        got = self._codes.get(normalise_invite_code(raw))
        return got[0] if got else None

    def _sweep(self, now: float) -> None:
        for code, (_, expires) in list(self._codes.items()):
            if now >= expires:
                del self._codes[code]

    # ───────────────────────── the link ─────────────────────────

    def link(self, token: str, addrs: list[str], port: int | None = None) -> str:
        """`http://<first address>:<port>/join#dscp1,p=...,o=...,a=...,t=...`.

        And `s=<port>` when the pool answers over TLS: a machine that reads it
        there never says a word to this pool in the clear.

        Opened in a browser it is the coordinator's own join page; given to
        `dscp join` it is everything a machine needs. Every address is in it,
        because the one this machine thinks is its own is not always the one a
        joining machine can reach.
        """
        port = port or self.port
        if not addrs or not port:
            raise PoolError("a link needs an address and a port")
        first = addrs[0]
        host = f"[{first}]" if ":" in first else first
        return (
            f"http://{host}:{port}/join#{LINK_PREFIX},p={self.pool_id},o={port},"
            f"a={'+'.join(addrs)},t={token}"
            + (f",s={self.sealed_port}" if self.sealed_port else "")
        )


def parse_link(link: str) -> dict[str, object]:
    """A link, or just its fragment, as `{pool_id, port, addrs, token}`."""
    at = link.find(f"{LINK_PREFIX},")
    if at < 0:
        raise PoolError("that is not a join link")
    fields = dict(
        part.split("=", 1) for part in link[at:].split(",")[1:] if "=" in part
    )
    try:
        port = int(fields["o"])
        addrs = [str(ipaddress.ip_address(a)) for a in fields["a"].split("+") if a]
        pool_id, token = fields["p"], fields["t"]
    except (KeyError, ValueError) as exc:
        raise PoolError("that join link is incomplete") from exc
    if not addrs or not 0 < port < 65536 or len(pool_id) != 32:
        raise PoolError("that join link is incomplete")
    return {"pool_id": pool_id, "port": port, "addrs": addrs, "token": token}


def invite_id(token: str) -> str:
    """What names an invitation in a list, and is no use to anyone holding it.

    A digest of the token, not a part of it: the token's own parts are its
    expiry, its tier and its MAC, and those three together are the token. The
    store keeps this and never the token, so a copy of the database (D37) lets
    nobody in (F6).
    """
    return sha256(token.encode()).hexdigest()[:16]


def invite_code() -> str:
    groups = [
        "".join(secrets.choice(identity.PAIRING_ALPHABET) for _ in range(4))
        for _ in range(CODE_GROUPS)
    ]
    return "GPU-" + "-".join(groups)


def normalise_invite_code(raw: str) -> str:
    """What a person typed, as the code they meant. Unusable input is returned
    as something no code equals, so the caller gives its one answer."""
    got = "".join(c for c in raw.upper() if c.isalnum())
    if got.startswith("GPU"):
        got = got[3:]
    return f"GPU-{got[:4]}-{got[4:]}"


def is_invite_code(raw: str) -> bool:
    body = normalise_invite_code(raw)[4:].replace("-", "")
    return len(body) == 4 * CODE_GROUPS and all(
        c in identity.PAIRING_ALPHABET for c in body
    )


def dialable_addresses(first: str = "") -> list[str]:
    """Every address another machine could reach this one on, best guess first.

    `first` is the address the owner's own browser used, when it is not
    loopback: it is known to work from at least one other place. Link-local
    addresses are left out - they need a zone that only the dialling machine
    knows, and the cable rung of the ladder finds those for itself.
    """
    import psutil

    out: list[str] = []

    def add(raw: str) -> None:
        try:
            ip = ipaddress.ip_address(raw.split("%", 1)[0])
        except ValueError:
            return
        if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            return
        if str(ip) not in out:
            out.append(str(ip))

    if first:
        add(first)
    v6: list[str] = []
    for nic, addrs in psutil.net_if_addrs().items():
        if nic.startswith(_LOCAL_ONLY):
            continue
        for a in addrs:
            if a.family.name == "AF_INET":
                add(a.address)
            elif a.family.name == "AF_INET6":
                v6.append(a.address)
    # IPv4 first: it is what a campus network routes between its own subnets.
    for a in v6:
        add(a)
    return out[:6]
