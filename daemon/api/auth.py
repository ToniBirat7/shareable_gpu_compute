"""Who may do what, on a pool of machines nobody administers.

Until now: nothing. Twenty-six `/api/v1` routes with no credentials, on a
network where `GET /workers` publishes every `node_id`, so none of the following
needed guessing. An untrusted host on the LAN could join as a Tier 1 anchor and
**receive other students' activations** - the split-learning reconstruction risk
D12 exists to bound; re-register a known `node_id` to overwrite its `host` and
`port`, which `_end_of_link` turns into the `dial` string peers are told to use,
so a full MITM on the activation stream; fabricate link throughput to steer the
solver; evict anyone; download any adapter; and forge `ready` events, whose
`tokens_per_step` multiplies straight into D14 credit.

Three roles, because there are three kinds of caller and they want different
things.

**Enrolment** is a shared secret, the one thing a person types when installing a
worker. It buys exactly one privilege: the right to register and be given a
token. Nothing else accepts it.

**A worker token** is minted at registration and bound to the `node_id` it was
minted for. Every worker route checks that binding, so a token stolen from one
machine cannot heartbeat, report progress or upload an adapter as another.

**An operator token** is the second shared secret, for the dashboard and the
CLI: submit, cancel, read the ledger, download the artefact.

Tokens are HMACs rather than rows in a table. A pool of laptops re-registers
constantly, and a table of live credentials is state to keep, restore and expire;
an HMAC needs none of that and is verified in constant time. The salt is random
per process, so an orchestrator restart invalidates every token - which sounds
harsh and is not: workers already re-register when told they are unknown, and it
means a restart is a full credential rotation for free.

Revocation is per node and immediate: `DELETE /workers/{id}` bumps that node's
epoch and every token it holds stops verifying.

**Off by default, and loudly.** A pool that has not been given a secret runs
open, because turning this on silently would lock every existing deployment out
of its own orchestrator on upgrade. `/health` reports which it is, and the
process says so at startup.
"""

from __future__ import annotations

import hmac
import re
import secrets
import threading
import time
from hashlib import sha256

from fastapi import HTTPException, Request

from daemon import problems
from daemon.utils.logging import get_logger

log = get_logger(__name__)

# Per process. An orchestrator restart therefore rotates every credential, and
# workers recover on their own: the poller re-registers when it is told it is
# unknown, which is exactly the state a rotated salt produces.
_SALT = secrets.token_bytes(32)

# Bumped per node on eviction, so a token can be revoked without a table.
_EPOCH: dict[str, int] = {}

_enrolment_secret = ""
_operator_token = ""

# What one machine may ask in a minute (`Settings.machine_rpm`), and what each
# has asked in the minute it is in: node_id -> (minute, requests).
_machine_rpm = 0
_ASKED: dict[str, tuple[int, int]] = {}
_ASKED_LOCK = threading.Lock()
_clock = time.monotonic


def configure(enrolment_secret: str = "", operator_token: str = "", machine_rpm: int = 0) -> None:
    """Set the pool's secrets. Empty leaves the surface open."""
    global _enrolment_secret, _operator_token, _machine_rpm
    _enrolment_secret = enrolment_secret
    _operator_token = operator_token
    _machine_rpm = machine_rpm
    if enrolment_secret:
        log.info("authentication on", operator_token=bool(operator_token))
    else:
        log.warning(
            "authentication OFF: every endpoint is open to anyone who can reach it. "
            "Set DSCP_ENROLMENT_SECRET before putting this on a shared network."
        )


def enabled() -> bool:
    return bool(_enrolment_secret)


def status() -> dict[str, object]:
    """What `/health` reports, so an operator can see which mode they are in."""
    return {
        "enforced": enabled(),
        "operator_token_set": bool(_operator_token),
        "detail": "" if enabled() else (
            "no enrolment secret; every endpoint is open to anyone who can reach it"
        ),
    }


def reset() -> None:
    """Forget every issued token. For tests, and for `reset_state`."""
    _EPOCH.clear()
    _ASKED.clear()


def _within_quota(node_id: str, path: str) -> None:
    """Count a request against the machine that made it, and stop at the limit.

    An enrolled machine is trusted to be in the pool, not to be well behaved:
    without this one of them, broken or not, can ask until nobody else is
    answered. By the minute on the clock and not a sliding window, because the
    point is a ceiling and a ceiling does not need to be exact.
    """
    if not _machine_rpm:
        return
    now = _clock()
    minute = int(now // 60)
    with _ASKED_LOCK:
        at, asked = _ASKED.get(node_id, (minute, 0))
        asked = asked + 1 if at == minute else 1
        _ASKED[node_id] = (minute, asked)
    if asked <= _machine_rpm:
        return
    if asked == _machine_rpm + 1:
        log.warning("machine over its request quota", node_id=node_id, path=path,
                    limit_per_minute=_machine_rpm)
    raise HTTPException(
        status_code=429,
        detail=f"{node_id} has made more than {_machine_rpm} requests this minute; wait",
        headers={"retry-after": str(60 - int(now % 60))},
    )


# A machine's name is part of file names (`sync-{node_id}.safetensors`), so it
# is one: no slash, no leading dot, and short enough that the longest file it
# names stays under the 255 bytes a file name can be. Dots stay, because they
# are in every FQDN and every Mac's `*.local` (D4).
NODE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")


def check_name(node_id: str) -> None:
    """Refuse a name that is not a machine's name, saying what to do about it."""
    if NODE_NAME.fullmatch(node_id):
        return
    shown = "".join(c for c in node_id[:64] if c.isprintable()) or "(no name)"
    said = problems.say("machine-name", name=shown)
    raise HTTPException(
        status_code=422, detail=f"{said['sentence']} On that machine: {said['remedy']}",
    )


def _parts(token: str) -> tuple[str, str, str] | None:
    """A worker token's `node.epoch.mac`, read from the right: a name may hold
    dots, and an epoch and a MAC never do."""
    parts = token.rsplit(".", 2)
    # `isdigit` alone takes a superscript two, which `int` then refuses (D10).
    if len(parts) != 3 or not parts[0] or not parts[2] or not (
        parts[1].isascii() and parts[1].isdigit()
    ):
        return None
    return parts[0], parts[1], parts[2]


def mint(node_id: str) -> str:
    """A worker token bound to this node and this registration."""
    epoch = _EPOCH.setdefault(node_id, 0)
    mac = hmac.new(_SALT, f"{node_id}:{epoch}".encode(), sha256).hexdigest()
    return f"{node_id}.{epoch}.{mac}"


def revoke(node_id: str) -> None:
    """Invalidate every token this node holds. Immediate, and needs no table."""
    _EPOCH[node_id] = _EPOCH.get(node_id, 0) + 1


def data_plane_secret() -> str:
    """What a stage derives its peer handshake from.

    Not the enrolment secret itself: that is the one credential a person types
    and reuses, and a worker only ever needs *a* shared value both ends of a
    boundary agree on. Deriving one keeps the typed secret off the data plane
    and out of every trainer's argv, where `ps` would show it to anyone on the
    machine.

    Empty on an open pool, which leaves the sockets as they were.
    """
    if not enabled():
        return ""
    return hmac.new(_SALT, b"data-plane", sha256).hexdigest()


def probe_secret() -> str:
    """What two workers prove to each other before a link probe.

    Separate from `data_plane_secret` so that the probe listener, which is open
    whenever a worker is, never holds the value a stage's handshake is derived
    from. Handed to a worker at registration, so both ends of a probe have it
    without a second request. Empty on an open pool, like the data plane.
    """
    if not enabled():
        return ""
    return hmac.new(_SALT, b"link-probe", sha256).hexdigest()


def same(given: str, kept: str) -> bool:
    """Compare a presented value with a kept one in constant time.

    As bytes: `hmac.compare_digest` raises on a str that is not ASCII, and a
    header is whatever the caller sent, so one odd byte answered 500 on every
    route that checks a token (D10)."""
    return hmac.compare_digest(given.encode(), kept.encode())


def presented(request: Request) -> str:
    """The bearer value a request carries, or the empty string."""
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    return value.strip() if scheme.lower() == "bearer" else ""


def _deny(detail: str) -> HTTPException:
    # 401 with the scheme named, so a client knows what it failed to send rather
    # than guessing from a bare rejection.
    return HTTPException(
        status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"}
    )


def require_enrolment(request: Request) -> None:
    """The shared secret. Buys the right to register, and nothing else."""
    if not enabled():
        return
    if not same(presented(request), _enrolment_secret):
        log.warning("enrolment refused", path=request.url.path)
        raise _deny(
            "joining needs an invitation that has not expired, or the pool's "
            "enrolment secret"
        )


# How long a ticket opens its file for. Long enough to click, short enough
# that one left in a browser's history is a dead link by the time anyone reads
# it. The check is at the request, so a download that outlasts it finishes.
TICKET_TTL_S = 300


def _ticket_mac(path: str, expires: int) -> str:
    return hmac.new(_SALT, f"ticket:{path}:{expires}".encode(), sha256).hexdigest()


def ticket(path: str, now: float | None = None) -> str:
    """A link's worth of the operator's say for one path, for a few minutes.

    A download fetched with the token in a header has to be read whole into
    the tab before the browser will save it, gigabytes for a pre-trained model
    (U39); a plain link is streamed to disk by the browser, and cannot carry a
    header. The ticket goes in its query instead. It names one path, is good
    only on a route that says it takes one, and dies with the process, like
    every MAC here.
    """
    expires = int((time.time() if now is None else now) + TICKET_TTL_S)
    return f"{expires}.{_ticket_mac(path, expires)}"


def _ticketed(request: Request) -> bool:
    expires, _, mac = request.query_params.get("ticket", "").partition(".")
    # Bounded before `int`, which refuses a string past 4,300 digits by raising.
    if request.method != "GET" or not mac or not (
        0 < len(expires) <= 12 and expires.isascii() and expires.isdigit()
    ) or int(expires) < time.time():
        return False
    return same(mac, _ticket_mac(request.url.path, int(expires)))


def require_operator(request: Request, *, ticket: bool = False) -> None:
    """Submitting, cancelling, and reading the ledger or the artefact.

    With `ticket`, a ticket minted for this very path will do instead: for a
    file a browser saves through a plain link.
    """
    if not enabled():
        return
    if ticket and _ticketed(request):
        return
    given = presented(request)
    if _operator_token and same(given, _operator_token):
        return
    # The enrolment secret is accepted here too. A pool that set one secret and
    # not the other should work rather than lock its owner out of their own
    # orchestrator, and whoever holds the enrolment secret can already enrol a
    # worker - so this grants nothing they could not take.
    if not _operator_token and same(given, _enrolment_secret):
        return
    log.warning("operator action refused", path=request.url.path)
    raise _deny("this needs the operator token")


def token_node(token: str) -> str | None:
    """The node a worker token was minted for, or None if it does not verify.

    Whatever mode the pool is in: this is for the one caller that has to know a
    token is real rather than merely not refused - registration by a machine
    that joined with an invitation and holds no shared secret (D36).
    """
    parts = _parts(token)
    if parts is None:
        return None
    claimed, epoch_s, mac = parts
    if not same(mac, hmac.new(
        _SALT, f"{claimed}:{epoch_s}".encode(), sha256
    ).hexdigest()):
        return None
    if int(epoch_s) != _EPOCH.get(claimed, 0):
        return None
    return claimed


def verify_worker(request: Request, node_id: str = "") -> str:
    """Check a worker token, and that it belongs to `node_id`. Returns the node.

    The binding is the point. Without it a token stolen from one laptop could
    heartbeat as an anchor, report progress on another machine's stages, or
    upload an adapter over somebody else's - all of which are the same request
    with a different name in it.
    """
    # In an open pool too: there every name is taken at its word, and routes
    # put it in file names before anything else is asked.
    if node_id:
        check_name(node_id)
    if not enabled():
        return node_id
    parts = _parts(presented(request))
    if parts is None:
        raise _deny("this needs a worker token from POST /workers/register")
    claimed, epoch_s, mac = parts
    if not same(mac, hmac.new(
        _SALT, f"{claimed}:{epoch_s}".encode(), sha256
    ).hexdigest()):
        log.warning("worker token rejected", node_id=claimed, path=request.url.path)
        raise _deny("worker token is not valid; register again")
    if int(epoch_s) != _EPOCH.get(claimed, 0):
        raise _deny("worker token has been revoked; register again")
    if node_id and claimed != node_id:
        log.warning(
            "worker token used for another node",
            token_for=claimed, acting_as=node_id, path=request.url.path,
        )
        raise HTTPException(
            status_code=403,
            detail=f"this token belongs to {claimed}, not {node_id}",
        )
    _within_quota(claimed, request.url.path)
    return claimed
