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
        said = f"{repo} is not in this mirror and could not be fetched: {exc}"
        # With the catalogue's entry where there is one, so a worker behind
        # the mirror raises it where its owner looks (T13b).
        raise HTTPException(
            status_code=502,
            detail={"message": said, "problem": exc.problem} if exc.problem else said,
        ) from exc


def _a_job_trains(repo: str) -> bool:
    """Whether a job of this pool that has not ended names `repo`.

    By the repository, or by its basename: a job's `model_name` may be a
    folder under `models/`, and its workers then ask for the repository
    `DSCP_MODEL_REPO` names, whose basename is that folder's.
    """
    from daemon.api.orchestrator import get_queue
    from daemon.scheduler.jobs import TERMINAL

    names = {repo, repo.rsplit("/", 1)[-1]}
    return any(j.model_name in names and j.state not in TERMINAL for j in get_queue().all())


@mirror_router.get("/{org}/{model}/resolve/{revision}/{filename:path}")
def mirror_file(
    org: str, model: str, revision: str, filename: str, request: Request
) -> Response:
    """One file of one model, with Range so a worker's resume still works.

    **503 while the mirror is still getting it.** Fetching inline would hold the
    connection open for the length of a multi-gigabyte transfer, once per
    waiting worker - which is thirty simultaneous downloads through the one
    uplink this exists to stop using.
    """
    auth.verify_worker(request)
    repo = f"{org}/{model}"
    # First: it is what refuses a repository id or a name that is not one.
    try:
        path = mirror.local_file(repo, filename)
    except mirror.MirrorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # `main`, or the commit its listing named (T13b). The mirror holds one copy
    # of a model, so any other revision is one it cannot serve: refused rather
    # than answered with the bytes of another, which a config file, checked by
    # size alone, would take.
    held = mirror.cached_revision(repo)
    if revision != "main" and held and revision != held:
        raise HTTPException(
            status_code=404,
            detail=f"this mirror holds {repo} at {held[:12]}, not at {revision[:12]}",
        )

    if not path.exists():
        # D86: downloaded for the pool's own jobs only. Any enrolled worker
        # could otherwise have the mirror fetch any repository on the Hub,
        # evicting the pool's models to make room for it.
        if not _a_job_trains(repo):
            raise HTTPException(
                status_code=404,
                detail=(
                    f"{repo} is not in this mirror and no job in this pool uses it; "
                    f"the operator can add it with `python -m daemon.models.mirror warm {repo}`."
                ),
            )
        # The last attempt's failure, said as one: a 503 after it would have
        # a worker wait out a fetch that is not running (D112).
        failure = mirror.failed(repo)
        if failure is not None:
            why, problem, status = failure
            said = f"the mirror could not fetch {repo}: {why}"
            raise HTTPException(
                status_code=status,
                detail={"message": said, "problem": problem} if problem else said,
            )
        started = mirror.warm_in_background(repo)
        raise HTTPException(
            status_code=503,
            detail=(
                f"{repo} is not in this mirror yet; "
                + ("fetching it now" if started
                   else "a fetch is already running" if mirror.is_warming(repo)
                   else "it starts once the fetches running now end")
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
