"""The campus model mirror's HTTP surface (#34).

Its own router, mounted at `/mirror` rather than at the root, and that is not
tidiness. The file route ends in `{filename:path}`, which is greedy; at the root
it would sit in front of every other route in the application and shadow
whichever ones happened to be registered after it. Under a prefix it can only
shadow itself.

The paths are the Hub's, deliberately, so `daemon/models/fetch.py` needs no new
code to use this and the mirror needs no protocol of its own:

    DSCP_MODEL_MIRROR=http://orchestrator:8000/mirror

is the whole client-side change.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from daemon.api import auth
from daemon.models import mirror
from daemon.models.fetch import FetchError

mirror_router = APIRouter()


@mirror_router.get("/api/models/{org}/{model}")
def mirror_manifest(org: str, model: str, request: Request) -> dict[str, Any]:
    """The Hub's model listing, shaped exactly as `fetch.manifest` expects.

    Answered from the cache when the model has been warmed, which is what makes
    the mirror usable on a network with no route to the Hub at all - a mirror
    that has every byte of a model and cannot describe it is a mirror nobody can
    fetch from.
    """
    # Any enrolled worker. The weights are public, so this is not about
    # disclosure: it is that an unauthenticated file server on the campus LAN is
    # a bandwidth amplifier pointed at the department's own uplink.
    auth.verify_worker(request)
    repo = f"{org}/{model}"
    try:
        return mirror.listing(repo)
    except mirror.MirrorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FetchError as exc:
        # 502 rather than 404: the mirror is fine, the thing behind it is not,
        # and those send an operator to different places.
        raise HTTPException(
            status_code=502,
            detail=f"{repo} is not in this mirror and could not be fetched: {exc}",
        ) from exc


@mirror_router.get("/{org}/{model}/resolve/main/{filename:path}")
def mirror_file(
    org: str, model: str, filename: str, request: Request
) -> Response:
    """One file of one model, with Range so a worker's resume still works.

    **503 while the mirror is still getting it.** Fetching inline would hold the
    connection open for the length of a multi-gigabyte transfer, once per
    waiting worker - which is thirty simultaneous downloads through the one
    uplink this exists to stop using.
    """
    auth.verify_worker(request)
    repo = f"{org}/{model}"
    try:
        path = mirror.local_file(repo, filename)
    except mirror.MirrorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not path.exists():
        started = mirror.warm_in_background(repo)
        raise HTTPException(
            status_code=503,
            detail=(
                f"{repo} is not in this mirror yet; "
                + ("fetching it now" if started else "a fetch is already running")
                + f". Retry in {mirror.RETRY_AFTER_S}s, or warm it deliberately "
                f"with `python -m daemon.models.mirror warm {repo}`."
            ),
            headers={"retry-after": str(mirror.RETRY_AFTER_S)},
        )

    size = path.stat().st_size
    try:
        wanted = mirror.parse_range(request.headers.get("range", ""), size)
    except mirror.MirrorError as exc:
        # 416 is the one the client is supposed to act on, and `fetch.py` treats
        # anything that is not a 206 as "start again", which is correct here.
        raise HTTPException(status_code=416, detail=str(exc)) from exc

    common = {
        "accept-ranges": "bytes",
        "content-type": "application/octet-stream",
        "x-dscp-mirror": "1",
    }
    if wanted is None:
        return StreamingResponse(
            mirror.read_range(path, 0, size - 1),
            headers={**common, "content-length": str(size)},
        )
    start, end = wanted
    return StreamingResponse(
        mirror.read_range(path, start, end),
        status_code=206,
        headers={
            **common,
            "content-length": str(end - start + 1),
            "content-range": f"bytes {start}-{end}/{size}",
        },
    )


@mirror_router.get("/status")
def mirror_status(request: Request) -> dict[str, Any]:
    """What this mirror holds, and what it is fetching."""
    auth.verify_worker(request)
    return mirror.status()
