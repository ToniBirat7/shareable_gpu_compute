"""Fetching base weights: resumable, verified, and under a cap.

D17 admits a new data-parallel group by transferring the whole model to each of
its nodes. Qwen3-4B at bfloat16 is 8.05 GB, which is 146 s per node at the 55
MB/s the pool measured - and the three-GPU run recorded node-b's download
**stalling twice and stopping at 6.3 GB of 8.06** on the office uplink. There
was no resume, so that is 6.3 GB thrown away and started again.

**Resume, and what it costs to get wrong.** A partial file is written as
`<name>.part` and continued with a `Range` header. That is only safe if the
bytes already on disk are the *same* bytes the server would have sent, which is
why the hash is computed over the whole file at the end rather than only over
the new part: a resumed download that silently concatenated two different
revisions would produce a file of exactly the right length that loads and is
wrong, which is the failure this project cares about most.

**Where the hashes come from, since the obvious answer is wrong.**
`model.safetensors.index.json` has no hashes. It is a map from tensor name to
shard file plus a `total_size`, and nothing else. The real digests come from the
Hugging Face API, which reports `lfs.sha256` per file - weights are LFS objects
and small JSON files are not, so the weights are hashed and a tokenizer config
is checked by size. Both are written to `manifest.json` beside the weights, so a
machine that has already downloaded can verify itself offline afterwards.

The index is still used, as an independent second opinion: it says which shards
must exist and what they come to, so a download that satisfies the manifest but
not the index is missing a shard.

**Not peer to peer.** INTELLECT-2 hit this wall and deliberately rejected
peer-to-peer weight transfer, on the grounds that it exposes worker IPs and
invites denial of service, using trusted relays instead - which is D8, and is
unbuilt. This fetches from the Hub, which requires no peer to expose an address.
`DSCP_MODEL_MIRROR` points the same logic at an internal mirror for a department
that would rather not have thirty laptops pull the same 8 GB over its uplink.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daemon.models.cache import CacheError, index_shards, make_room, touch
from daemon.problems import say
from daemon.utils.logging import get_logger

log = get_logger(__name__)

HUB = "https://huggingface.co"

# How long to wait out a mirror that is still fetching a model, and how long a
# single wait may be (#34). The whole wait is generous because the alternative
# is failing a job over a model that is arriving; each individual wait is capped
# because a `Retry-After` of an hour is a mirror that has lost track of itself.
MIRROR_WAIT_S = 1800
MIRROR_RETRY_S = 30
MIRROR_RETRY_MAX_S = 120
MANIFEST = "manifest.json"

# What a worker actually needs to load a model: weights, the index that says how
# they fit together, the config the planner reads, and the tokeniser. Not the
# whole repository, which routinely carries a second copy in another format.
WANTED_SUFFIXES = (".safetensors", ".json", ".txt", ".model")
SKIP_PREFIXES = ("onnx/", "openvino/", "coreml/", ".git")

CHUNK = 1 << 20
TIMEOUT_S = 60
# How many times one file is resumed from its `.part` within a fetch, and the
# first pause between (doubled each time). A 12 GB model over Wi-Fi stalled
# once at 3.7 GB and the stage's job ended with the resume point on disk (D105).
STALL_RETRIES = 4
RETRY_PAUSE_S = 2.0


class FetchError(RuntimeError):
    """The weights could not be obtained, or could not be trusted.

    `status` is the HTTP answer that refused it, 0 when there was none.
    """

    def __init__(self, message: str, status: int = 0, problem: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status = status
        # The catalogue's entry, when a person can act on it (`model-gated`).
        self.problem = problem


@dataclass(frozen=True)
class File:
    name: str
    size: int
    sha256: str = ""

    @property
    def verifiable(self) -> bool:
        return bool(self.sha256)


def base_url() -> str:
    """The Hub, or a department mirror that speaks the same paths."""
    return os.environ.get("DSCP_MODEL_MIRROR", HUB).rstrip("/")


# `base` overrides it, and the mirror is why (#34). The mirror runs inside the
# orchestrator and fills its cache with this same `fetch()`, so if it read
# `DSCP_MODEL_MIRROR` it would ask *itself* for anything it did not have - and
# on a host where an operator set that variable once for everything, the first
# request for an uncached model hangs until it times out. Found exactly that
# way. An explicit argument beats swapping an environment variable around a
# call that runs on a background thread.


def _request(url: str) -> urllib.request.Request:
    """A request carrying the one token meant for where it goes (T13).

    The Hub gets `HF_TOKEN`, which a gated model needs and a public one does
    not. Anything else is a mirror and gets the pool's (#34): an
    unauthenticated file server on the campus LAN is a bandwidth amplifier
    pointed at the department's own uplink. The pool's went to the Hub when no
    mirror was set. Neither follows a redirect: the Hub sends a file's bytes
    from a CDN by a signed URL, and `urllib` carries an ordinary header there.
    """
    request = urllib.request.Request(url)  # noqa: S310
    if url.startswith(HUB + "/"):
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
    else:
        token = os.environ.get("DSCP_MIRROR_TOKEN", "")
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


def _said(exc: urllib.error.HTTPError) -> tuple[str, dict[str, Any] | None]:
    """What a refusal said about itself: a mirror relays why the Hub refused,
    and, where a person can act on it, the catalogue's entry (T13b)."""
    try:
        raw = exc.read(4096)
    except OSError:
        return "", None
    try:
        got = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return raw.decode("utf-8", "replace").strip()[:400], None
    if not isinstance(got, dict):
        return "", None
    detail = got.get("detail") or got.get("error") or ""
    if isinstance(detail, dict):
        problem = detail.get("problem")
        return str(detail.get("message", ""))[:400], problem if isinstance(problem, dict) else None
    return str(detail)[:400], None


def _wait_for(resp_headers: Any, default: int = MIRROR_RETRY_S) -> int:
    """`Retry-After`, bounded. A mirror asking us to wait an hour is a mirror
    that has lost track of itself, and honouring it would hang a job."""
    try:
        want = int(resp_headers.get("retry-after", default))
    except (TypeError, ValueError):
        return default
    return max(1, min(want, MIRROR_RETRY_MAX_S))


def _pool_of(der: bytes) -> str:
    """The id of the pool a certificate is for: the hash of its Ed25519 key,
    as `worker/src/pin.rs` names it. Empty for a certificate for any other
    kind of key, which no pool has."""
    from cryptography import x509
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from daemon.models.identity import device_id

    key = x509.load_der_x509_certificate(der).public_key()
    return device_id(key.public_bytes_raw()) if isinstance(key, Ed25519PublicKey) else ""


class _PoolHandler(urllib.request.HTTPSHandler):
    """HTTPS to the pool's mirror checked against the pool's own key (D106).

    A machine that joined holds the pool's id, not a certificate an authority
    signed, so the mirror's certificate is checked the way the supervisor
    checks the coordinator's (4.15): by the key it is for. After the handshake,
    which proves the far end holds that key, and before the request, which
    carries the pool's token. Any other host is verified as usual.
    """

    def __init__(self, netloc: str, pool_id: str) -> None:
        import http.client
        import ssl

        trusting = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        trusting.check_hostname = False
        trusting.verify_mode = ssl.CERT_NONE
        super().__init__(context=trusting)
        self.netloc = netloc

        class Pinned(http.client.HTTPSConnection):
            def connect(self) -> None:
                super().connect()
                der = self.sock.getpeercert(binary_form=True)
                if not der or _pool_of(der) != pool_id:
                    self.sock.close()
                    raise ssl.SSLError(
                        f"{self.host} is a different pool from the one this machine joined")

        self.pinned = Pinned

    def https_open(self, req: urllib.request.Request) -> Any:
        import http.client
        import ssl

        if req.host != self.netloc:
            return self.do_open(http.client.HTTPSConnection, req,
                                context=ssl.create_default_context())
        return self.do_open(self.pinned, req, context=self._context)  # type: ignore[attr-defined]


def _urlopen(request: urllib.request.Request, timeout: int) -> Any:
    """`urlopen`, pinned to the pool's key for the pool's mirror when this
    machine joined one (`DSCP_MIRROR_POOL`, set by the supervisor)."""
    pool_id = os.environ.get("DSCP_MIRROR_POOL", "")
    mirror = urllib.parse.urlsplit(os.environ.get("DSCP_MODEL_MIRROR", ""))
    if not pool_id or mirror.scheme != "https":
        return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310
    opener = urllib.request.build_opener(_PoolHandler(mirror.netloc, pool_id))
    return opener.open(request, timeout=timeout)


def _open(request: urllib.request.Request, timeout: int = TIMEOUT_S) -> Any:
    """Open a request, waiting out a mirror that is still fetching the file.

    503 from the mirror means "not here yet, I have started getting it" (#34).
    That is not a failure and must not be treated as one: without this, the
    first worker to ask for a cold model fails its job and the mirror finishes
    the download seconds later with nobody waiting for it.
    """
    deadline = time.monotonic() + MIRROR_WAIT_S
    while True:
        try:
            return _urlopen(request, timeout)
        except urllib.error.HTTPError as exc:
            if exc.code != 503 or time.monotonic() >= deadline:
                raise
            wait = _wait_for(exc.headers)
            log.info(
                "the mirror is still fetching this; waiting",
                url=request.full_url, seconds=wait,
            )
            time.sleep(wait)


def _get(url: str, timeout: int = TIMEOUT_S) -> bytes:
    try:
        with _open(_request(url), timeout) as resp:
            body: bytes = resp.read()
            return body
    except urllib.error.HTTPError as exc:
        why, problem = _said(exc)
        raise FetchError(f"{url} answered {exc.code}" + (f": {why}" if why else ""), exc.code, problem) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise FetchError(f"cannot reach {url}: {exc}") from exc


def manifest(repo: str, base: str = "") -> list[File]:
    """What this repository contains, with digests where the Hub has them."""
    return listing(repo, base)[1]


def listing(repo: str, base: str = "") -> tuple[str, list[File]]:
    """The commit `main` is at, and what it contains (T13b).

    `?blobs=true` is what makes the digests appear at all: without it the API
    lists filenames and nothing to check them against. The commit is what the
    files are then fetched at: fetched from `main`, a repository that moved
    between the listing and a file handed over a config or a tokeniser of
    another revision, checked by size alone. "" when the answer names none (an
    older mirror), and `main` is fetched as before.
    """
    url = f"{base or base_url()}/api/models/{repo}?blobs=true"
    try:
        raw = _get(url)
    except FetchError as exc:
        if exc.status in (401, 403) and url.startswith(HUB + "/"):
            gated = say("model-gated", repo=repo, status=exc.status)
            raise FetchError(f"{gated['sentence']} {gated['remedy']}", exc.status, gated) from exc
        raise
    try:
        got = json.loads(raw)
        siblings = got["siblings"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise FetchError(f"{repo}: the Hub's answer is not a model listing: {exc}") from exc
    sha = got.get("sha")
    revision = sha if isinstance(sha, str) and len(sha) == 40 and all(
        c in "0123456789abcdef" for c in sha) else ""

    out: list[File] = []
    for sib in siblings:
        name = str(sib.get("rfilename", ""))
        if not name.endswith(WANTED_SUFFIXES) or name.startswith(SKIP_PREFIXES):
            continue
        if not _inside(name):
            # The listing may be the coordinator's plain-http mirror: a name
            # like `../../pool.json` was written wherever it pointed.
            raise FetchError(f"{repo}: the listing names {name!r}, outside the model's folder")
        lfs = sib.get("lfs") or {}
        size = lfs.get("size", sib.get("size"))
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            # The size is what bounds the download: without it a server
            # decides how much of the disk a file takes.
            raise FetchError(f"{repo}: the listing gives {name} no size")
        out.append(File(name=name, size=size, sha256=str(lfs.get("sha256", ""))))
    if not any(f.name.endswith(".safetensors") for f in out):
        raise FetchError(
            f"{repo} publishes no safetensors weights. D1 chose safetensors over "
            f"pickle deliberately: peers are other people's laptops, and "
            f"`torch.save` invites a repository to influence deserialisation."
        )
    return revision, sorted(out, key=lambda f: f.name)


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _inside(name: str) -> bool:
    """A relative path of plain parts, the same on every platform: no root,
    no drive, no backslash, no empty, `.` or `..` part."""
    return "\\" not in name and ":" not in name and all(
        part not in ("", ".", "..") for part in name.split("/"))


def verify(model_dir: Path, files: list[File]) -> list[str]:
    """Which files are missing, short, or the wrong bytes. Empty means good.

    Size first and hash second, because a size mismatch is the common case - a
    truncated download - and hashing 8 GB to discover it is slow enough that
    nobody would run the check.
    """
    problems: list[str] = []
    for f in files:
        path = model_dir / f.name
        if not path.exists():
            problems.append(f"{f.name}: missing")
            continue
        actual = path.stat().st_size
        if f.size and actual != f.size:
            problems.append(f"{f.name}: {actual} bytes, expected {f.size}")
            continue
        if f.verifiable and _digest(path) != f.sha256:
            problems.append(f"{f.name}: contents do not match the published sha256")

    # The index's own opinion, which came from the repository rather than from
    # the API listing. A download that satisfies one and not the other is
    # missing a shard, and the two disagreeing is worth knowing about.
    shards, total = index_shards(model_dir)
    for shard in sorted(shards):
        if not (model_dir / shard).exists():
            problems.append(f"{shard}: named by the weight index and not present")
    if total:
        on_disk = sum(
            (model_dir / s).stat().st_size for s in shards if (model_dir / s).exists()
        )
        if on_disk != total:
            problems.append(
                f"shards total {on_disk} bytes, index says {total}"
            )
    return problems


def _download_resuming(url: str, target: Path, expect: int, sha256: str) -> int:
    """`_download`, resumed from its `.part` up to `STALL_RETRIES` times.

    Only a transfer that stopped is tried again: one whose bytes were wrong or
    too many has had its `.part` removed, and repeating it fetches the same
    wrong bytes. Returns what crossed the wire over every attempt.
    """
    part = target.with_suffix(target.suffix + ".part")
    had = part.stat().st_size if part.exists() else 0
    for attempt in range(STALL_RETRIES + 1):
        try:
            _download(url, target, expect, sha256)
            return expect - had if expect else target.stat().st_size - had
        except FetchError as exc:
            if attempt == STALL_RETRIES or not part.exists():
                raise
            pause = RETRY_PAUSE_S * 2 ** attempt
            log.warning("a download stopped; resuming it", file=target.name,
                        have_bytes=part.stat().st_size, attempt=attempt + 1,
                        pause_s=pause, error=str(exc))
            time.sleep(pause)
    raise AssertionError("unreachable")


def _download(url: str, target: Path, expect: int, sha256: str) -> int:
    """One file, resuming a `.part` if there is one. Returns bytes transferred.

    The digest is taken over the finished file rather than over what this call
    downloaded, because a resume is only correct if the bytes already there came
    from the same revision. Concatenating two revisions produces a file of
    exactly the right length that loads and is wrong.
    """
    part = target.with_suffix(target.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > expect:
        # Longer than the file is supposed to be: not a resume point.
        part.unlink()
        have = 0

    request = _request(url)
    if have:
        request.add_header("Range", f"bytes={have}-")
        log.info("resuming a download", file=target.name, have_bytes=have, want=expect)

    moved = 0
    try:
        with _open(request) as resp:
            # A server that ignores the Range gives 200 and the whole file;
            # appending it to what is already there would corrupt silently.
            mode = "ab" if (have and resp.status == 206) else "wb"
            if have and resp.status != 206:
                log.warning("server ignored the range request; starting again",
                            file=target.name, status=resp.status)
                have = 0
            part.parent.mkdir(parents=True, exist_ok=True)
            with part.open(mode) as out:
                for block in iter(lambda: resp.read(CHUNK), b""):
                    if have + moved + len(block) > expect:
                        # Past the listed size: stopped here rather than
                        # when the server stops, or the disk fills.
                        out.close()
                        part.unlink(missing_ok=True)
                        raise FetchError(f"{target.name}: more than the {expect} bytes expected")
                    out.write(block)
                    moved += len(block)
    except urllib.error.HTTPError as exc:
        # Refused, not cut: what the far end said, and its catalogue entry,
        # as `_get` reports them (D112).
        why, problem = _said(exc)
        raise FetchError(
            f"{target.name}: {url} answered {exc.code}" + (f": {why}" if why else ""),
            exc.code, problem,
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise FetchError(f"{target.name}: transfer failed after {moved} bytes: {exc}") from exc

    size = part.stat().st_size
    if size != expect:
        raise FetchError(f"{target.name}: got {size} bytes, expected {expect}")
    if sha256 and _digest(part) != sha256:
        # Deleted, because leaving it means the next resume continues from bytes
        # already known to be wrong.
        part.unlink(missing_ok=True)
        raise FetchError(
            f"{target.name}: contents do not match the published sha256. The "
            f"partial file has been removed so a retry starts clean."
        )
    part.replace(target)
    return moved


def fetch(
    repo: str, root: Path, *, cap_gb: float = 0.0, name: str = "",
    force: bool = False, base: str = "", total_file: Path | None = None,
) -> dict[str, Any]:
    """Ensure `repo` is present and correct under `root`. Returns what it did.

    Idempotent: a model already there and verifying is not downloaded again,
    which is what makes this safe to call before every job rather than once by
    hand.
    """
    name = name or repo.split("/")[-1]
    model_dir = root / name
    revision, files = listing(repo, base)
    needed = sum(f.size for f in files)
    if total_file is not None:
        # For a caller drawing the download (F22): it measures the folder,
        # which cannot say what it will come to, and this knows already.
        total_file.write_text(str(needed), encoding="utf-8")

    if not force:
        problems = verify(model_dir, files)
        if not problems:
            touch(model_dir)
            log.info("model already present and verified", model=name, files=len(files))
            return {"model": name, "path": str(model_dir), "downloaded": 0,
                    "files": len(files), "verified": True, "evicted": []}
        log.info("model needs fetching", model=name, reasons=problems[:4],
                 total=len(problems))

    # Room before bytes: discovering the disk is full at 6.3 GB of 8.06 is how
    # this issue was found in the first place.
    already = sum(
        (model_dir / f.name).stat().st_size
        for f in files if (model_dir / f.name).exists()
    )
    evicted = make_room(root, max(needed - already, 0), cap_gb, keep=name)

    moved = 0
    for f in files:
        target = model_dir / f.name
        # Already right: the right length, and the right bytes where the Hub
        # published a digest to check them against.
        right_size = target.exists() and (not f.size or target.stat().st_size == f.size)
        if right_size and (not f.verifiable or _digest(target) == f.sha256):
            continue
        url = f"{base or base_url()}/{repo}/resolve/{revision or 'main'}/{f.name}"
        moved += _download_resuming(url, target, f.size, f.sha256)

    (model_dir / MANIFEST).write_text(
        json.dumps({"repo": repo, "revision": revision, "files": [f.__dict__ for f in files]}, indent=2),
        encoding="utf-8",
    )
    remaining = verify(model_dir, files)
    if remaining:
        raise FetchError(
            f"{name} is still not right after fetching: {'; '.join(remaining[:4])}"
        )
    touch(model_dir)
    log.info("model fetched", model=name, downloaded_gb=round(moved / 1e9, 2),
             files=len(files), evicted=evicted)
    return {"model": name, "path": str(model_dir), "downloaded": moved,
            "files": len(files), "verified": True, "evicted": evicted}


def stored_manifest(model_dir: Path) -> list[File]:
    """The manifest written at fetch time, for verifying offline afterwards."""
    path = model_dir / MANIFEST
    if not path.exists():
        return []
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
        return [File(**f) for f in got["files"]]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise FetchError(f"{path} is not a usable manifest: {exc}") from exc


def main() -> int:
    """`python -m daemon.models.fetch <repo> <root> [--cap-gb N]`.

    A module entry point rather than a subcommand of the daemon, because the
    caller is the Rust supervisor: it owns provisioning and the lifecycle, and
    this is the heavy lifting it hands to the embedded runtime - the same split
    as the trainer.
    """
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", help="Hugging Face repo id, e.g. Qwen/Qwen3-4B")
    ap.add_argument("root", help="the model cache directory")
    ap.add_argument("--name", default="", help="directory name; defaults to the repo's")
    ap.add_argument("--cap-gb", type=float,
                    default=float(os.environ.get("DSCP_MAX_CACHE_GB", "0") or 0))
    ap.add_argument("--force", action="store_true", help="fetch even if it verifies")
    ap.add_argument("--total-file", default="",
                    help="write the model's size in bytes here before downloading")
    ap.add_argument("--problem-file", default="",
                    help="write the catalogue's entry here when a person can act on the failure")
    ap.add_argument("--verify-only", action="store_true",
                    help="check what is on disk against its stored manifest and exit")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    try:
        if args.verify_only:
            name = args.name or args.repo.split("/")[-1]
            files = stored_manifest(root / name) or manifest(args.repo)
            problems = verify(root / name, files)
            print(json.dumps({"model": name, "ok": not problems, "problems": problems}))
            return 0 if not problems else 1
        print(json.dumps(fetch(
            args.repo, root, cap_gb=args.cap_gb, name=args.name, force=args.force,
            total_file=Path(args.total_file) if args.total_file else None,
        )))
    except (FetchError, CacheError) as exc:
        print(json.dumps({"error": str(exc)}))
        # For the agent, whose status is where a person looks (T13b): this
        # output is a terminal's, and the agent's is a service log.
        problem = getattr(exc, "problem", None)
        if args.problem_file and problem:
            Path(args.problem_file).write_text(json.dumps(problem), encoding="utf-8")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
