"""What a machine shows to be believed when it takes a pool over (D37, 4.12).

The machine that made the pool holds its key, and a machine that takes over
does not and never will. So it shows three things, and every other machine
checks them against the one fact it has held since it joined, the pool's id:

- **the pool's word that it may** (`pool.verify_statement`), signed while the
  pool could still speak;
- **the roster**, the list of machines that were in the pool, signed by the
  pool with the moment it was made;
- **ballots**, one a machine, each signed with that machine's own key, for
  this candidate at this term.

A majority of the roster makes it elected. Fewer is still a claim that
verifies, and is what a person's *Take over this pool* makes with one machine
left: `Tally.elected` says which, and only an elected one is followed by a
machine nobody is sitting at.

The same check is `worker/src/election.rs`. `daemon/election.json` is the
cases both are held to, made by `tests/unit/test_election.py`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, BinaryIO

from daemon.models import identity
from daemon.models.pool import Pool, PoolError, verify_statement

ROSTER_PREFIX = "DSCP-ROSTER-V1"
BALLOT_PREFIX = "DSCP-BALLOT-V1"


def roster_message(pool_id: str, made: int, ids: list[str]) -> bytes:
    """The bytes under a roster. The ids are hashed in sorted order, so the
    roster is the same roster in whatever order a machine read it."""
    digest = sha256(",".join(sorted(ids)).encode()).hexdigest()
    return f"{ROSTER_PREFIX}:{pool_id}:{made}:{digest}".encode()


def ballot_message(pool_id: str, term: int, candidate: str, voter: str) -> bytes:
    """The bytes under a ballot: one machine, for one candidate, at one term."""
    return f"{BALLOT_PREFIX}:{pool_id}:{term}:{candidate}:{voter}".encode()


def ballot(private_key: bytes, pool_id: str, term: int, candidate: str) -> dict[str, Any]:
    """A ballot signed with a device's key. The worker signs its own
    (`worker/src/election.rs`); this is the same thing for a coordinator that
    votes for itself and for the tests."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.from_private_bytes(private_key)
    public = key.public_key().public_bytes_raw()
    voter = identity.device_id(public)
    return {
        "term": term,
        "candidate": candidate,
        "voter": voter,
        "voter_key": public.hex(),
        "signature": key.sign(ballot_message(pool_id, term, candidate, voter)).hex(),
    }


@dataclass(frozen=True)
class Tally:
    """A claim that verified: who, at which term, and by how many."""

    term: int
    device_id: str
    device_key: str
    votes: int
    of: int

    @property
    def elected(self) -> bool:
        """More than half of the roster. Half is not: two halves of a
        partition would each have it."""
        return self.votes * 2 > self.of


def _whole(value: object, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{what} is not a whole number")
    return value


def verify_roster(pool_id: str, roster: dict[str, Any]) -> tuple[list[str], int]:
    """The ids in a roster the pool signed, and when it was made."""
    pool_key = bytes.fromhex(str(roster["pool_key"]))
    ids = roster["ids"]
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("the roster's ids are not a list of names")
    made = _whole(roster["made"], "made")
    if identity.device_id(pool_key) != pool_id:
        raise PoolError("the roster is another pool's")
    if len(set(ids)) != len(ids):
        raise PoolError("the roster names a machine twice")
    signature = bytes.fromhex(str(roster["signature"]))
    if not identity.verify(pool_key, signature, roster_message(pool_id, made, ids)):
        raise PoolError("the roster is not signed by the pool's key")
    return ids, made


def tally(pool_id: str, claim: dict[str, Any], at: float | None = None,
          not_before: int = 0) -> Tally:
    """Whether `claim` is a machine of this pool taking it over, and by how
    many votes. Raises `PoolError` saying which part is not.

    `not_before` is when the roster this machine holds was made. A claim
    counted against an older one is refused: a pool of one machine last week
    is not a majority of the pool today.

    One bad ballot refuses the whole claim. A candidate checks each as it
    arrives, so a bad one in what it shows was put there.
    """
    try:
        term = _whole(claim["term"], "term")
        statement = claim["statement"]
        verify_statement(pool_id, statement, at if at is not None else time.time())
        candidate = str(statement["device_id"])
        ids, made = verify_roster(pool_id, claim["roster"])
        if made < not_before:
            raise PoolError("the roster is older than the one held here")
        if candidate not in ids:
            raise PoolError("the candidate is not in the roster")
        voters: set[str] = set()
        for cast in claim["ballots"]:
            voter = str(cast["voter"])
            voter_key = bytes.fromhex(str(cast["voter_key"]))
            if cast["term"] != term:
                raise PoolError("a ballot is for another term")
            if cast["candidate"] != candidate:
                raise PoolError("a ballot is for another machine")
            if voter not in ids:
                raise PoolError("a ballot is from a machine not in the roster")
            if identity.device_id(voter_key) != voter:
                raise PoolError("a ballot names a key that is not its voter's")
            if not identity.verify(voter_key, bytes.fromhex(str(cast["signature"])),
                                   ballot_message(pool_id, term, candidate, voter)):
                raise PoolError("a ballot is not signed by its voter")
            if voter in voters:
                raise PoolError("a machine voted twice")
            voters.add(voter)
    except (KeyError, TypeError, ValueError, identity.IdentityError) as exc:
        if isinstance(exc, PoolError):
            raise
        raise PoolError(f"the claim is not one: {exc}") from exc
    return Tally(term, candidate, str(statement["device_key"]), len(voters), len(ids))


def _ask(base: str) -> dict[str, Any] | None:
    """What whoever is at `base` shows as its claim to the pool, if anything."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(f"{base}/api/v1/pool/claim", timeout=3) as resp:  # noqa: S310
            claim = json.loads(resp.read(1 << 20)).get("claim")
    except (OSError, ValueError, AttributeError):
        return None
    return claim if isinstance(claim, dict) else None


def moved_on(pool_id: str, roster: list[dict[str, Any]], port: int, term: int,
             ask: Any = _ask, elected_only: bool = True) -> tuple[Tally, str] | None:
    """Whether a machine of this pool coordinates it now, at a term after
    `term`, by a claim more than half the roster signed. Returns how that
    claim counts and where the machine answers.

    This is what the machine that made the pool asks before it serves, and
    while it does: it may have been away, or cut off with a minority, while
    the others chose one of themselves. Its key is still the pool's, and that
    is not a reason for two coordinators: the machines that followed the
    other will not come back to an earlier term.

    `roster` is the rows of the last copy (`Store.roster`). Every machine in
    it is asked, and not only the ones the pool had said may coordinate when
    that copy was made: a row written just after a machine's restart carries
    no word yet, and the word that counts is the one in the claim. They are
    asked at once, so a pool whose laptops are closed costs a few timeouts
    and not one a laptop.
    """
    from concurrent.futures import ThreadPoolExecutor

    bases = []
    for row in roster:
        for addr in dict.fromkeys([*row.get("addrs", []), row.get("host", "")]):
            if addr:
                bases.append((str(row["id"]), f"http://{f'[{addr}]' if ':' in addr else addr}:{port}"))
    if not bases:
        return None
    with ThreadPoolExecutor(max_workers=min(32, len(bases))) as pool:
        shown = list(pool.map(lambda b: ask(b[1]), bases))
    best: tuple[Tally, str] | None = None
    for (device_id, base), claim in zip(bases, shown, strict=True):
        if claim is None:
            continue
        try:
            counted = tally(pool_id, claim)
        except PoolError:
            continue
        if ((counted.elected or not elected_only) and counted.device_id == device_id and counted.term > term
                and (best is None or counted.term > best[0].term)):
            best = (counted, base)
    return best


HANDOVER_PREFIX = "DSCP-HANDOVER-V1"
HANDOVER_SKEW_S = 120


def handover_message(pool_id: str, at: int, ephemeral: str) -> bytes:
    """What the pool's key signs to ask a stand-in for the pool back."""
    return f"{HANDOVER_PREFIX}:{pool_id}:{at}:{ephemeral}".encode()


def handed_message(pool_id: str, term: int, ephemeral: str, theirs: str) -> bytes:
    """What the stand-in signs over its half of the key exchange."""
    return f"{HANDOVER_PREFIX}:{pool_id}:{term}:{theirs}:{ephemeral}".encode()


def ask_back(pool: Pool, at: float | None = None) -> tuple[dict[str, Any], Any]:
    """The request the machine that made the pool sends a stand-in, and the
    private half of its key exchange, kept to open the answer."""
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    mine = X25519PrivateKey.generate()
    ephemeral = mine.public_key().public_bytes_raw().hex()
    when = int(at if at is not None else time.time())
    signature = pool.sign(handover_message(pool.pool_id, when, ephemeral))
    return {"at": when, "ephemeral": ephemeral, "signature": signature.hex()}, mine


def _derive(key: bytes, info: str) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info.encode()).derive(key)


def _shared(mine: Any, theirs_hex: str, pool_id: str) -> bytes:
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey

    shared = mine.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(theirs_hex)))
    return _derive(shared, f"{HANDOVER_PREFIX}:{pool_id}")


def check_asked(regent: Regent, asked: dict[str, Any], at: float | None = None) -> str:
    """Whether the pool's key signed this request for the pool in the last
    two minutes. Returns the asker's half of the key exchange."""
    try:
        when, ephemeral = int(asked["at"]), str(asked["ephemeral"])
        signature = bytes.fromhex(str(asked["signature"]))
        bytes.fromhex(ephemeral)
    except (KeyError, TypeError, ValueError) as exc:
        raise PoolError(f"that is not a request for the pool: {exc}") from exc
    now = at if at is not None else time.time()
    if abs(now - when) > HANDOVER_SKEW_S:
        raise PoolError("that request for the pool is not from the last two minutes")
    pool_key = bytes.fromhex(str((regent.claim or {})["statement"]["pool_key"]))
    if not identity.verify(pool_key, signature, handover_message(regent.pool_id, when, ephemeral)):
        raise PoolError("that request is not signed by the pool's key")
    return ephemeral


def hand_over(regent: Regent, asked: dict[str, Any], state: bytes,
              at: float | None = None) -> tuple[dict[str, Any], bytes]:
    """The stand-in's answer: its state, sealed to the one machine that holds
    the pool's key, under a key exchange the stand-in signs with its own.
    And the key both ends now share, which the job files are sent under.

    Refused unless the pool's key signed the request in the last two
    minutes. Nobody else can ask, and nobody who reads the network can read
    the answer or put another database in its place.
    """
    import os

    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    ephemeral = check_asked(regent, asked, at)
    mine = X25519PrivateKey.generate()
    theirs = mine.public_key().public_bytes_raw().hex()
    key = _shared(mine, ephemeral, regent.pool_id)
    nonce = os.urandom(12)
    sealed = AESGCM(key).encrypt(nonce, state, None)
    return {
        "term": regent.term,
        "ephemeral": theirs,
        "signature": regent.sign(handed_message(regent.pool_id, regent.term, ephemeral, theirs)).hex(),
        "nonce": nonce.hex(),
        "state": sealed.hex(),
    }, key


def done_proof(key: bytes, token: str) -> str:
    """What the maker sends with `/pool/handover/done`: the handover's token
    under the key only the two ends share. The token alone travels over plain
    HTTP, and anybody who read it could tell the stand-in to stop before the
    maker had its files (review, 2026-11-08)."""
    import hmac

    return hmac.new(key, b"DSCP-HANDOVER-DONE-V1:" + token.encode(), sha256).hexdigest()


def taken_back(pool_id: str, counted: Tally, mine: Any, asked: dict[str, Any],
               answer: dict[str, Any]) -> tuple[bytes, bytes]:
    """The stand-in's state, opened by the machine that asked for it, after
    checking that the machine the claim names is the one that sealed it.
    And the key the job files come under."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    try:
        theirs, term = str(answer["ephemeral"]), int(answer["term"])
        said = handed_message(pool_id, term, str(asked["ephemeral"]), theirs)
        if term != counted.term or not identity.verify(
                bytes.fromhex(counted.device_key), bytes.fromhex(str(answer["signature"])), said):
            raise PoolError("the answer is not from the machine coordinating the pool")
        key = _shared(mine, theirs, pool_id)
        return bytes(AESGCM(key).decrypt(
            bytes.fromhex(str(answer["nonce"])), bytes.fromhex(str(answer["state"])), None)), key
    except (KeyError, TypeError, ValueError, InvalidTag) as exc:
        raise PoolError(f"the pool's state did not arrive whole: {exc}") from exc


# A job's file goes in pieces of this, each sealed on its own: a file is up to
# a model's weights, and neither end holds one whole in memory.
FILE_CHUNK = 1 << 22


def _file_sealer(key: bytes, job_id: str, name: str) -> Any:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    # A key of the file's own, so a piece of one file is no piece of another.
    return AESGCM(_derive(key, f"{HANDOVER_PREFIX}:file:{job_id}/{name}"))


def seal_file(key: bytes, job_id: str, name: str, path: Path) -> Iterator[bytes]:
    """One of the stand-in's job files, as the pieces it is sent in: the
    length of each, then the piece sealed under its number. What is missing
    or out of order at the end is caught by the digest the state carries."""
    aead = _file_sealer(key, job_id, name)
    with path.open("rb") as fh:
        n = 0
        while chunk := fh.read(FILE_CHUNK):
            sealed = aead.encrypt(n.to_bytes(12, "big"), chunk, None)
            yield len(sealed).to_bytes(4, "big") + sealed
            n += 1


def open_file(key: bytes, job_id: str, name: str, read: Callable[[int], bytes],
              out: BinaryIO) -> None:
    """The pieces `seal_file` sent, opened and written to `out` in order."""
    from cryptography.exceptions import InvalidTag

    def exactly(size: int) -> bytes:
        got = b""
        while len(got) < size:
            more = read(size - len(got))
            if not more:
                raise PoolError(f"{job_id}/{name} ended in the middle of a piece")
            got += more
        return got

    aead = _file_sealer(key, job_id, name)
    n = 0
    while head := read(4):
        size = int.from_bytes(head + exactly(4 - len(head)), "big")
        if size > FILE_CHUNK + 16:
            raise PoolError(f"{job_id}/{name}: a piece larger than any sent")
        try:
            out.write(aead.decrypt(n.to_bytes(12, "big"), exactly(size), None))
        except InvalidTag as exc:
            raise PoolError(f"{job_id}/{name} was changed on the way") from exc
        n += 1


class Regent(Pool):
    """A machine coordinating a pool it did not make (D37).

    It is a pool in every way a running job needs: it serves the same API,
    resumes every machine by that machine's key, plans, averages and serves.
    It is not the pool in the one way that matters for who may be in it: it
    holds its own key and not the pool's. So it answers TLS on its own key,
    which a machine accepts only with the claim; it repeats the words the pool
    signed and signs none; and it invites nobody. New machines join when the
    machine that made the pool is back, or the pool is moved on purpose.
    """

    CANNOT = ("this machine is coordinating the pool in place of the one that made it, "
              "and only that one can invite a machine or say who may coordinate")

    def __init__(self, device_key: bytes, claim: dict[str, Any],
                 roster: list[dict[str, Any]] | None = None, name: str = "",
                 port: int = 0, host: str = "") -> None:
        super().__init__(device_key, name, port, host)
        try:
            pool_key = bytes.fromhex(str(claim["statement"]["pool_key"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise PoolError(f"the claim is not one: {exc}") from exc
        # `public_key` stays this machine's: it is what its certificate is for
        # and what it proves with. The id is the pool's, as it always was.
        self.pool_id = identity.device_id(pool_key)
        counted = tally(self.pool_id, claim)
        if counted.device_key != self.public_key.hex():
            raise PoolError("that claim is another machine's, not this one's")
        self.claim = claim
        self.term = counted.term
        self._roster = dict(claim["roster"])
        # What the pool said of each machine while it could still speak.
        self._words = {
            str(row["id"]): row["may_coordinate"]
            for row in roster or [] if isinstance(row.get("may_coordinate"), dict)
        }

    def may_coordinate(self, device_id: str, device_key: bytes, at: float | None = None,
                       ttl_s: float = 0.0) -> dict[str, object]:
        """The pool's word about this device, as the pool gave it, while it
        is still good. Never a new one."""
        word = self._words.get(device_id)
        try:
            if word is None or word.get("device_key") != device_key.hex():
                raise PoolError(self.CANNOT)
            verify_statement(self.pool_id, word, at)
        except PoolError as exc:
            raise PoolError(self.CANNOT) from exc
        return dict(word)

    def roster_word(self, ids: list[str], at: float | None = None) -> dict[str, object]:
        """The last list the pool itself signed. A machine here now that is
        not in it is in the pool and has no vote."""
        return dict(self._roster)

    def mint_invite(self, tier: int = 2, ttl_s: float = 0.0,
                    at: float | None = None) -> tuple[str, int]:
        raise PoolError(self.CANNOT)

    def invite_tier(self, token: str, at: float | None = None) -> int | None:
        return None
