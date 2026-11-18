"""Who a machine is (D24) and how it joins a pool (D36): the pool's proofs,
invitations, enrolment by key, pairing a browser, and the device views.

Split out of `daemon/api/orchestrator.py` (W25); the coordinator's own state
(the store, the registry, the job queue, the pool) is read through that module
at call time.
"""

from __future__ import annotations

import time
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import AfterValidator, BaseModel, Field

from daemon.api import auth
from daemon.api import orchestrator as orch
from daemon.models import identity
from daemon.models import pool as pools
from daemon.scheduler.jobs import JobState
from daemon.utils.logging import audit, get_logger

log = get_logger(__name__)
router = APIRouter()


# ───────────────────────── devices, sessions, pairing (D24) ─────────────────────────
#
# `node_id` is `DSCP_NODE_ID`, an environment variable somebody typed, and until
# these routes it was the whole of identity: two machines can claim one, one
# machine can claim two, and every credit and every hour attached hangs off it.
#
# **The key is the identity and the fingerprint is metadata bound to it**, never
# the reverse. Everything below follows from that one ordering, and it is the
# thing to be strict about: a fingerprint is a claim a machine makes about
# itself, and anything a worker computes a worker can fabricate.
#
# Additive, all of it. `GET /workers` does not change shape - the operator view
# keeps working and the participant view is a second projection of the same
# facts.

_challenges = identity.Challenges()

# The two open routes, and the only two places a stranger can spend the
# orchestrator's time without a credential. `/pair/claim`'s limit is what stops
# a code being guessed: 32^4 is about a million, which is nothing to a machine,
# so the entropy is not what makes a four-character code safe - the rate limit,
# the five-minute TTL and single use are.
_challenge_limit = identity.RateLimit(limit=30, window_s=60.0)
_claim_limit = identity.RateLimit(limit=10, window_s=60.0)
# Its own, so a room typing invitation codes does not use up the attempts of
# somebody pairing a browser, and the other way round.
_invite_limit = identity.RateLimit(limit=10, window_s=60.0)
# Every agent asks for a proof at every start, and a room of laptops behind one
# address starts together. A signature costs microseconds and gives away
# nothing, so this bounds a flood and not a classroom.
_prove_limit = identity.RateLimit(limit=240, window_s=60.0)


class EnrolBody(BaseModel):
    public_key: str                     # hex, 32 bytes
    fingerprint: str = ""
    node_id: str = ""
    tier: int = 2
    gpu_name: Annotated[str, Field(max_length=128), AfterValidator(orch._said)] = ""
    vram_total_mb: int = 0


# `identity.device_id`: 16 bytes of blake2b, hex. Pinned, because the open
# challenge route stored whatever it was sent for a minute (input review,
# 2026-11-09).
DeviceId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class ChallengeBody(BaseModel):
    device_id: DeviceId


class ResumeBody(BaseModel):
    device_id: DeviceId
    nonce: Annotated[str, Field(max_length=64)]
    signature: Annotated[str, Field(max_length=128)]  # hex, 64 bytes


class ClaimBody(BaseModel):
    code: str


class RenameBody(BaseModel):
    display_name: str


class TierBody(BaseModel):
    tier: int = Field(ge=1, le=2)


class ProveBody(BaseModel):
    nonce: str


class InviteBody(BaseModel):
    tier: int = Field(2, ge=1, le=2)
    ttl_s: float = Field(pools.INVITE_TTL_S, ge=60, le=pools.INVITE_MAX_TTL_S)


class InviteClaimBody(BaseModel):
    code: str


def _hex(raw: str, want: int, what: str) -> bytes:
    try:
        got = bytes.fromhex(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"{what} is not hex") from exc
    if len(got) != want:
        raise HTTPException(
            status_code=422, detail=f"{what} is {len(got)} bytes, not {want}"
        )
    return got


# ───────────────────────── the pool, and joining it (D36) ─────────────────────────


def _link_addresses(request: Request) -> tuple[list[str], int]:
    """Where a joining machine should try, and on which port.

    The address this request arrived on goes first when it is not loopback: it
    is the one address known to work from somewhere other than this machine.
    """
    pool = orch.get_pool()
    host = request.url.hostname or ""
    return pool.addresses(first=host), pool.port or request.url.port or 80


@router.get("/pool")
def pool_info() -> dict[str, Any]:
    """Which pool this is. Open: it is what a machine reads before it has
    anything to present, and a public key is public."""
    pool = orch.get_pool()
    return {
        "pool_id": pool.pool_id,
        "name": pool.name,
        "words": pools.pool_words(pool.pool_id),
        "public_key": pool.public_key.hex(),
        "secured": auth.enabled(),
        # Where the same API answers over TLS on this pool's own key, or 0.
        "sealed_port": pool.sealed_port,
        # Whose turn at coordinating this is (D37). 1 is the machine that
        # made the pool; later is one that took over, which shows `/pool/claim`.
        "term": orch._store.replica_state()[0] if orch._store is not None else 1,
    }


@router.get("/pool/claim")
def pool_claim() -> dict[str, Any]:
    """What this machine shows to be believed, when it is not the one that
    made the pool (D37): the pool's word that it may coordinate, the roster
    the pool signed, and the ballots.

    Open, as the pool's key is: every part is a signature over public facts,
    checked by whoever reads it against the pool id it already holds. None
    from the machine that made the pool, which proves itself with the pool's
    key and needs nobody's word.
    """
    return {"claim": orch.get_pool().claim}


@router.post("/pool/prove")
def pool_prove(body: ProveBody, request: Request) -> dict[str, Any]:
    """Sign a caller's nonce, so it can check this is the pool its link named.

    Open and rate limited. The signed bytes carry a
    prefix nothing else this key signs has, and the nonce must be plain hex, so
    a caller cannot have this key sign a message of its choosing.
    """
    if not _prove_limit.allow(orch._caller(request)):
        raise HTTPException(status_code=429, detail="too many requests; slow down")
    pool = orch.get_pool()
    try:
        signature = pool.prove(body.nonce)
    except pools.PoolError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "pool_id": pool.pool_id,
        "public_key": pool.public_key.hex(),
        "signature": signature.hex(),
    }


def _invitation(token: str, request: Request) -> dict[str, Any]:
    addrs, port = _link_addresses(request)
    if not addrs:
        raise HTTPException(
            status_code=503,
            detail="this machine has no address another machine could reach",
        )
    return {"link": orch.get_pool().link(token, addrs, port), "addresses": addrs, "port": port}


@router.post("/invites")
def mint_invite(body: InviteBody, request: Request) -> dict[str, Any]:
    """A link, and a short code, that let a machine join at the tier chosen here.

    The operator token, because this is the pool's owner deciding who may join
    and as what. The tier is inside the invitation's MAC: a contributor's link
    cannot be edited into an anchor's.
    """
    auth.require_operator(request)
    pool = orch.get_pool()
    try:
        token, expires = pool.mint_invite(body.tier, body.ttl_s)
    except pools.PoolError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    code = pool.put_code(token, expires)
    if orch._store is not None:
        # The first group of the code, which tells two apart on a list and
        # leaves the rest to guess at ten tries a minute.
        orch._store.add_invite(
            pools.invite_id(token), body.tier, code.rsplit("-", 1)[0], time.time(), expires,
        )
    audit().info(
        "invitation minted", id=pools.invite_id(token), tier=body.tier, expires_at=expires,
    )
    return {
        **_invitation(token, request),
        "code": code,
        "words": pools.pool_words(pool.pool_id),
        "tier": body.tier,
        "expires_at": expires,
        "pool_id": pool.pool_id,
        "name": pool.name,
    }


@router.post("/invites/claim")
def claim_invite(body: InviteClaimBody, request: Request) -> dict[str, Any]:
    """The link a code stands for. Open, rate limited, one answer for every
    way a code can be wrong."""
    if not _invite_limit.allow(orch._caller(request)):
        raise HTTPException(status_code=429, detail="too many attempts; slow down")
    token = orch.get_pool().claim_code(body.code)
    if token is None or _revoked(token):
        raise HTTPException(status_code=404, detail="that code is not usable")
    return _invitation(token, request)


def _revoked(token: str) -> bool:
    """Whether the owner took this invitation back (F6). An invitation minted
    before they were recorded cannot have been."""
    if orch._store is None:
        return False
    row = orch._store.invite(pools.invite_id(token))
    return row is not None and row["revoked_at"] > 0


def _invite_state(row: dict[str, Any], now: float) -> str:
    if row["revoked_at"] > 0:
        return "revoked"
    return "expired" if now >= row["expires_at"] else "open"


@router.get("/invites")
def list_invites(request: Request) -> dict[str, Any]:
    """The invitations handed out, newest first (F6).

    `{invites: [{id, tier, code_hint, created_at, expires_at, uses,
    revoked_at, state}]}`, where `state` is `open`, `expired` or `revoked`
    and `uses` the machines that enrolled by it. Never the token or the whole
    code: `id` is a digest of the token and `code_hint` the code's first
    group. The operator token, as for making one.
    """
    auth.require_operator(request)
    if orch._store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    now = time.time()
    return {"invites": [
        {
            "id": r["id"], "tier": r["tier"], "code_hint": r["code_hint"],
            "created_at": r["created_at"], "expires_at": r["expires_at"],
            "uses": r["uses"], "revoked_at": r["revoked_at"], "state": _invite_state(r, now),
        }
        for r in orch._store.invites()
    ]}


@router.delete("/invites/{invite_id}")
def revoke_invite(invite_id: str, request: Request) -> dict[str, Any]:
    """Take an invitation back (F6): nobody new enrols by its link or its code.

    A machine already in by it stays in; `DELETE /workers/{id}` and
    `POST /devices/{id}/refuse` are for that. Idempotent: `revoked` is false
    when it already was. 404 for an id that names no invitation.
    """
    auth.require_operator(request)
    if orch._store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    if orch._store.invite(invite_id) is None:
        raise HTTPException(status_code=404, detail=f"no invitation {invite_id}")
    changed = orch._store.revoke_invite(invite_id, time.time())
    if changed:
        audit().info("invitation revoked", id=invite_id)
    return {"id": invite_id, "revoked": changed, "state": "revoked"}


@router.post("/devices/enrol")
def enrol_device(body: EnrolBody, request: Request) -> dict[str, Any]:
    """First contact: a public key, and what the machine says about itself.

    The enrolment secret, like `/workers/register`, and for the same reason: it
    buys the right to be known and nothing else.

    **`device_id` is derived, not chosen.** A caller cannot ask to be a
    particular device; it can only present a key, and the id is what that key
    hashes to. Enrolling twice with the same key is the ordinary case - a worker
    reinstalled, an orchestrator restarted - and updates what has changed rather
    than making a second machine.
    """
    if body.node_id:
        orch._named(request, body.node_id)
    presented = auth.presented(request)
    invited = orch.get_pool().invite_tier(presented)
    if invited is not None and _revoked(presented):
        invited = None      # the owner took it back: as if it were never valid
    if invited is None:
        try:
            auth.require_enrolment(request)
        except HTTPException:
            # Where a machine joining by link is stopped: before it registers.
            orch._turned_away(request, body.node_id, "joiner-refused")
            raise
    key = _hex(body.public_key, 32, "public_key")
    if orch._store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    device = identity.device_id(key)
    orch._not_refused(orch._store.device(device), body.node_id)
    tier = body.tier
    if invited is not None:
        # An invitation is handed to people the shared secret never was, so it
        # buys less: the tier its issuer chose, and a name nobody else holds.
        # The token below is bound to that name, and a name taken from another
        # machine would be that machine's `host` and `port` to overwrite.
        tier = invited
        if not body.node_id:
            raise HTTPException(status_code=422, detail="a joining machine needs a name")
        holder = orch._store.device_by_node(body.node_id)
        taken = (
            holder["device_id"] != device if holder is not None
            else orch._registry.report(body.node_id) is not None
        )
        if taken:
            raise HTTPException(
                status_code=409,
                detail=f"another machine in this pool is already called {body.node_id}",
            )
    fresh = orch._store.upsert_device(
        device, key, fingerprint=body.fingerprint, node_id=body.node_id,
        tier=tier, gpu_name=body.gpu_name, vram_total_mb=body.vram_total_mb,
        at=time.time(),
    )
    if invited is not None:
        orch._store.invite_used(pools.invite_id(presented), time.time())
    log.info(
        "device enrolled" if fresh else "device seen again",
        device_id=device, node_id=body.node_id, tier=tier,
        by="invitation" if invited is not None else "secret",
    )
    return {
        "device_id": device,
        "new": fresh,
        "tier": tier,
        # Bound to the `node_id`, because every existing worker route checks
        # that binding. The device is what is durable; the token is what the
        # rest of the surface already understands.
        "token": auth.mint(body.node_id) if body.node_id else "",
    }


@router.post("/devices/challenge")
def device_challenge(body: ChallengeBody, request: Request) -> dict[str, Any]:
    """A single-use nonce, for a device about to prove it still holds its key.

    Open, because a device that has moved to a different network has no token to
    present - being unable to present one is the situation this exists for. Rate
    limited instead, and it answers the same way for a device that exists and
    one that does not: whether a given `device_id` is enrolled is not something
    an unauthenticated caller gets to learn by asking.
    """
    if not _challenge_limit.allow(orch._caller(request)):
        raise HTTPException(status_code=429, detail="too many challenges; slow down")
    got = _challenges.issue(body.device_id)
    return {"nonce": got.nonce, "expires_in": int(identity.NONCE_TTL_S)}


@router.post("/devices/resume")
def device_resume(body: ResumeBody) -> dict[str, Any]:
    """Prove the key, get a token and whatever this machine was doing.

    This is what makes a laptop that wakes on a different subnet still itself.
    Before it, a worker that restarted re-registered with the enrolment secret
    and was issued a fresh token with nothing to tell it apart from a machine
    nobody had ever seen.

    **The nonce is spent whatever happens next.** A signature that does not
    verify must not leave the nonce usable for a second attempt, or the single
    use it is named for is only single-success.
    """
    if orch._store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    signature = _hex(body.signature, 64, "signature")
    spent = _challenges.take(body.nonce, body.device_id)
    row = orch._store.device(body.device_id)
    # One refusal for every way this can fail - an unknown device, a stale
    # nonce, a nonce issued to somebody else, a signature that does not verify.
    # Distinguishing them tells a caller which half of a guess was right.
    if not spent or row is None or not identity.verify(
        bytes(row["public_key"]), signature,
        identity.resume_message(body.nonce, body.device_id),
    ):
        log.warning("device resume refused", device_id=body.device_id)
        raise HTTPException(status_code=401, detail="that signature does not check out")

    node_id = str(row["node_id"] or "")
    # After the signature: only the machine itself is told it was refused.
    orch._not_refused(row, node_id)
    orch._store.upsert_device(
        body.device_id, bytes(row["public_key"]),
        fingerprint=str(row["fingerprint"] or ""), node_id=node_id,
        tier=int(row["tier"] or 2), gpu_name=str(row["gpu_name"] or ""),
        vram_total_mb=int(row["vram_total_mb"] or 0), at=time.time(),
    )
    live = orch._store.open_session_for(body.device_id)
    log.info("device resumed", device_id=body.device_id, node_id=node_id)
    return {
        "device_id": body.device_id,
        "node_id": node_id,
        "token": auth.mint(node_id) if node_id else "",
        "session_id": live["session_id"] if live else None,
    }


@router.post("/devices/{device_id}/pair")
def mint_pairing(device_id: str, request: Request) -> dict[str, Any]:
    """A code the holder of this machine can type into a browser.

    The worker token, because minting a code for a device is something only that
    device may do: an open route here would let anyone mint a code for a machine
    they do not hold and then claim it themselves.
    """
    # A token at all before anything is looked up, so that somebody with none
    # is told that and not whether the device exists; then that it is this
    # device's, once the record says which machine that is.
    auth.verify_worker(request)
    if orch._store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    row = orch._store.device(device_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    auth.verify_worker(request, str(row["node_id"] or ""))
    now = time.time()
    orch._store.sweep_pairings(now, identity.PAIRING_TTL_S)
    code = identity.pairing_code()
    orch._store.put_pairing(code, device_id, now)
    log.info("pairing code minted", device_id=device_id)
    return {"code": code, "expires_in": int(identity.PAIRING_TTL_S)}


@router.post("/pair/claim")
def claim_pairing(body: ClaimBody, request: Request) -> dict[str, Any]:
    """A browser redeems `GPU-7X2K`.

    Open, because the browser has no credential yet - that is what it is here to
    get. What bounds it is the rate limit, the five-minute TTL and single use,
    not the four characters: 32^4 is about a million and a machine does not find
    that difficult.

    The code carries no authority of its own. Claiming one associates a browser
    with a device that has **already enrolled**, and grants no ability to act as
    it - the worker token is still the only thing that can heartbeat or upload.
    """
    if not _claim_limit.allow(orch._caller(request)):
        raise HTTPException(status_code=429, detail="too many attempts; slow down")
    if orch._store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    try:
        code = identity.normalise_code(body.code)
    except identity.IdentityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    device = orch._store.claim_pairing(code, time.time(), identity.PAIRING_TTL_S)
    if device is None:
        # One answer for expired, already claimed and never existed.
        raise HTTPException(status_code=404, detail="that code is not usable")
    log.info("pairing claimed", device_id=device)
    return {"device_id": device}


@router.get("/devices")
def list_devices() -> dict[str, Any]:
    """The fleet, keyed by the thing that is durable rather than by a label."""
    if orch._store is None:
        return {"count": 0, "devices": []}
    rows = orch._store.devices()
    return {
        "count": len(rows),
        "devices": [
            identity.device_json(r, session=orch._store.open_session_for(r["device_id"]))
            for r in rows
        ],
    }


@router.get("/devices/{device_id}")
def get_device(device_id: str) -> dict[str, Any]:
    """One device: what it is, what it is doing, and what it has ever done."""
    if orch._store is None:
        raise HTTPException(status_code=503, detail="this orchestrator keeps no store")
    row = orch._store.device(device_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    sessions, attached = orch._store.session_totals(device_id, time.time())
    earned = [
        e for e in orch._store.credits_for_device(device_id) if e["kind"] == "earned"
    ]
    out = identity.device_json(
        row,
        session=orch._store.open_session_for(device_id),
        totals={
            "sessions": sessions,
            "attached_seconds": round(attached, 1),
            "credits": round(sum(e["credits"] for e in earned), 9),
            "verified_credits": round(
                sum(e["credits"] for e in earned if e["verified"]), 9
            ),
            # From the sessions, not the ledger: a run this machine joined and
            # was not paid for is still a run it joined, and counting credit
            # entries reports a smaller number under a label promising a larger.
            "jobs": len(orch._store.jobs_for_device(device_id)),
        },
    )
    # What it is doing now, which the store cannot say: attached is not working.
    # The portal's chip read an open session as "Working", so an idle machine
    # and one its owner had paused both said Working (found walking the portal
    # for Sprint G). Null when this orchestrator has not heard from it.
    node = str(row["node_id"] or "")
    live = None
    if node and orch._registry.report(node) is not None:
        holding = next((
            j for j in orch._jobs.all()
            if j.state in (JobState.RUNNING, JobState.DRAINING) and node in j.progress.stages
        ), None)
        health, why = orch._registry.health_of(node)
        live = {
            "health": health.value,
            "yield_reason": why,
            "job_id": holding.job_id if holding else None,
        }
    out["live"] = live
    return out


@router.post("/devices/{device_id}/name")
def rename_device(device_id: str, body: RenameBody, request: Request) -> dict[str, Any]:
    """"Alice's laptop". A label for a person, and not a credential.

    The operator token, because a display name is shown to everyone who can read
    the fleet and the browser that paired holds no credential of its own yet.
    """
    auth.require_operator(request)
    if orch._store is None or not orch._store.rename_device(device_id, body.display_name.strip()):
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    return {"device_id": device_id, "display_name": body.display_name.strip()}


@router.post("/devices/{device_id}/tier")
def set_device_tier(device_id: str, body: TierBody, request: Request) -> dict[str, Any]:
    """Make a machine an anchor, or stop it being one. The pool's decision
    (D16), so the operator token.

    Its token is revoked so that it registers again, and registration is where
    the record's tier is read: the change holds from that machine's next
    heartbeat rather than from its next restart.
    """
    auth.require_operator(request)
    row = orch._store.device(device_id) if orch._store is not None else None
    if orch._store is None or row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    orch._store.set_device_tier(device_id, body.tier)
    node = str(row["node_id"] or "")
    if node:
        orch._registry.set_tier(node, body.tier)
        auth.revoke(node)
    audit().info("device tier set", device_id=device_id, node_id=node, tier=body.tier)
    return {"device_id": device_id, "tier": body.tier}


class RefuseBody(BaseModel):
    reason: str = Field(default="", max_length=200)


@router.post("/devices/{device_id}/refuse")
def refuse_device(device_id: str, body: RefuseBody, request: Request) -> dict[str, Any]:
    """Put a machine out of the pool and keep it out (4.15).

    Evicting revokes a token, and the machine's key buys another at its next
    start. This is kept on the device: its key and its name are refused
    wherever either would buy a token, until `DELETE` on the same path.

    **What it holds against is the key.** A machine that makes a new key is a
    machine nobody has seen, and gets in if it still holds an invitation that
    has not run out or the shared secret - which is the reason to hand out
    invitations that expire, and to change a secret a refused person knew.
    """
    auth.require_operator(request)
    row = orch._store.device(device_id) if orch._store is not None else None
    if orch._store is None or row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    now = time.time()
    orch._store.refuse_device(device_id, now, body.reason.strip())
    node = str(row["node_id"] or "")
    if node:
        orch._registry.drop(node)
        orch._publish_cluster(f"{node} refused")
        orch._store.close_session(node, now, "refused")
        auth.revoke(node)
    audit().info("device refused", device_id=device_id, node_id=node, reason=body.reason.strip())
    return {"device_id": device_id, "node_id": node, "refused": True}


@router.delete("/devices/{device_id}/refuse")
def admit_device(device_id: str, request: Request) -> dict[str, Any]:
    """Let a refused machine back. It joins again at its next start."""
    auth.require_operator(request)
    row = orch._store.device(device_id) if orch._store is not None else None
    if orch._store is None or row is None:
        raise HTTPException(status_code=404, detail=f"no device {device_id}")
    orch._store.refuse_device(device_id, 0.0)
    node = str(row["node_id"] or "")
    audit().info("device admitted", device_id=device_id, node_id=node)
    return {"device_id": device_id, "node_id": node, "refused": False}


@router.get("/devices/{device_id}/sessions")
def device_sessions(device_id: str, limit: int = Query(200, ge=1, le=100_000)) -> dict[str, Any]:
    """Every time this machine was attached, and what it worked on.

    The unit the requirement actually names: "I was here from 10 to 3" is a
    session, and "I left on day 2 and came back on day 4" is two of them on one
    device across one job.
    """
    if orch._store is None:
        return {"device_id": device_id, "count": 0, "sessions": []}
    rows = orch._store.sessions_for_device(device_id, limit=limit)
    out = []
    for r in rows:
        jobs = orch._store.session_jobs(r["session_id"])
        out.append({
            **{k: r[k] for k in ("session_id", "node_id", "started_at",
                                 "ended_at", "end_reason", "tier", "gpu_name")},
            "seconds": round((r["ended_at"] or time.time()) - r["started_at"], 1),
            "jobs": [
                {"job_id": j["job_id"], "group_id": j["group_id"],
                 "joined_at": j["joined_at"], "left_at": j["left_at"]}
                for j in jobs
            ],
        })
    return {"device_id": device_id, "count": len(out), "sessions": out}


@router.get("/devices/{device_id}/credits")
def device_credits(device_id: str) -> dict[str, Any]:
    """Earned, verified and spent, by job."""
    if orch._store is None:
        return {"device_id": device_id, "count": 0, "entries": []}
    rows = orch._store.credits_for_device(device_id)
    earned = [e for e in rows if e["kind"] == "earned"]
    return {
        "device_id": device_id,
        "count": len(rows),
        "credits": round(sum(e["credits"] for e in earned), 9),
        "verified_credits": round(
            sum(e["credits"] for e in earned if e["verified"]), 9
        ),
        "microbatches": sum(e["microbatches"] for e in earned),
        "entries": [
            {k: e[k] for k in ("entry_id", "job_id", "kind", "credits",
                               "microbatches", "verified", "at")}
            for e in rows
        ],
    }


@router.get("/jobs/{job_id}/participants")
def job_participants(job_id: str) -> dict[str, Any]:
    """Which devices are in this job now, and which were.

    Both, in one answer, because "who is working on this" and "who has worked on
    this" are the same question asked at two moments, and a job under this
    requirement is mostly made of machines that have left.
    """
    if orch._store is None:
        return {"job_id": job_id, "count": 0, "participants": []}
    rows = orch._store.job_participants(job_id)
    out = []
    for r in rows:
        device = orch._store.device(r["device_id"]) if r["device_id"] else None
        out.append({
            "device_id": r["device_id"],
            "display_name": (device["display_name"] or device["node_id"])
            if device else r["node_id"],
            "node_id": r["node_id"],
            "group_id": r["group_id"],
            "joined_at": r["joined_at"],
            "left_at": r["left_at"],
            "here": r["left_at"] is None and r["ended_at"] is None,
        })
    return {
        "job_id": job_id,
        "count": len(out),
        "here": sum(1 for r in out if r["here"]),
        "participants": out,
    }


def reset() -> None:
    """Forget every caller's attempts: they were against the pool being replaced."""
    for limit in (_challenge_limit, _claim_limit, _invite_limit, _prove_limit):
        limit.reset()
