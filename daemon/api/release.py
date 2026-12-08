"""The release a pool serves: a machine on another version aligns to the
coordinator's own signed release, and a new machine fetches its runtime, without
the internet (4.7, D40).

Split out of `daemon/api/orchestrator.py` (W25).
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse

from daemon.api import transfer
from daemon.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter()


# What a release is made of, beside the assets its SHA256SUMS names.
RELEASE_FILES = ("SHA256SUMS", "SHA256SUMS.sig")
# The largest asset fetched on a machine's behalf: a worker is about 20 MB.
RELEASE_ASSET_MAX = 200 * 1024 * 1024
_release_fetch = threading.Lock()


def _fetch_release_asset(folder: Path, name: str, want: str) -> bool:
    """Another platform's asset of this release, fetched once from where the
    release is published (`DSCP_RELEASE_UPSTREAM`) and kept beside the rest.

    The binary holds only its own build, so a Windows laptop or a Mac in a
    pool coordinated from Linux was told there was no release to align to
    (D40). Kept only when it hashes to what the signed list says, which the
    asking binary checks again against its own key.
    """
    upstream = os.environ.get("DSCP_RELEASE_UPSTREAM", "").strip().rstrip("/")
    if not upstream.startswith("https://"):
        return False
    path = folder / name
    with _release_fetch:
        if path.is_file() and transfer._file_digest(path) == want:
            return True
        part = folder / f".{name}.{os.getpid()}.part"
        try:
            import urllib.request

            req = urllib.request.Request(f"{upstream}/{name}",
                                         headers={"User-Agent": "dscp-coordinator"})
            digest, size = hashlib.sha256(), 0
            with urllib.request.urlopen(req, timeout=60) as r, part.open("wb") as out:  # noqa: S310
                while chunk := r.read(1 << 20):
                    size += len(chunk)
                    if size > RELEASE_ASSET_MAX:
                        raise ValueError(f"over {RELEASE_ASSET_MAX} bytes")
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != want:
                raise ValueError(f"hashes to {digest.hexdigest()}, not {want}")
            os.replace(part, path)
            return True
        except (OSError, ValueError) as exc:
            log.warning("release asset not fetched", asset=name, error=str(exc)[:200])
            part.unlink(missing_ok=True)
            return False


@router.get("/release/{name}")
def release_file(name: str) -> Response:
    """The pool's own release, for a machine on another version to align to.

    The binary's coordinator holds the signed release it is (`DSCP_RELEASE_DIR`,
    `worker/src/release.rs`, `mirror`), so a pool on a closed network needs no
    internet to keep one version (4.7). Open to anyone, as GitHub's copy is:
    the bytes are trusted for their signature, checked against the key the
    asking binary carries, and never for where they came from.
    """
    held = os.environ.get("DSCP_RELEASE_DIR", "").strip()
    folder = Path(held) if held else None
    sums = folder / "SHA256SUMS" if folder else None
    if folder is None or sums is None or not sums.is_file():
        raise HTTPException(status_code=404, detail="this coordinator holds no release")
    # Only what SHA256SUMS names, matched by name and never joined as a path.
    named = {parts[1]: parts[0] for line in sums.read_text().splitlines()
             if len(parts := line.split()) == 2}
    path = folder / name
    if name not in (*RELEASE_FILES, *named) or "/" in name or "\\" in name:
        raise HTTPException(status_code=404, detail=f"no {name} in this coordinator's release")
    if not path.is_file() and not (name in named and _fetch_release_asset(folder, name, named[name])):
        raise HTTPException(status_code=404, detail=f"no {name} in this coordinator's release")
    return FileResponse(path, media_type="application/octet-stream")


# The interpreter a runtime is built on (`worker/src/main.rs`, `CPYTHON`), as
# python-build-standalone names its builds.
STANDALONE = re.compile(r"cpython-[0-9.]+\+[0-9]+-[a-z0-9_]+(-[a-z0-9_]+)*-install_only\.tar\.gz")


@router.get("/runtime/{name}")
def runtime_file(name: str) -> Response:
    """The Python the coordinator's runtime was built on, for a machine to
    build its own from the room rather than the internet (4.4).

    Open to anyone: the asker checks it against the digest it carries, so it
    is trusted for that and never for where it came from. Only a file named as
    such a build is served from the folder (`DSCP_RUNTIME_DIR`, the
    coordinator's `pip-cache/`).
    """
    held = os.environ.get("DSCP_RUNTIME_DIR", "").strip()
    path = Path(held) / name if held else None
    if path is None or not STANDALONE.fullmatch(name) or not path.is_file():
        raise HTTPException(status_code=404, detail=f"this coordinator holds no {name}")
    return FileResponse(path, media_type="application/gzip")
