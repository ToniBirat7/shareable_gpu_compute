"""The data-plane wire format: framed tensors between peers.

D7 splits the two planes. Control goes over HTTP/QUIC as JSON; **tensors do
not**. A JSON body cannot carry raw bytes, so `daemon/execution/runner.py`
base64-encodes them and pays 33% on every activation. That is not a bug to fix
in place, it is the reason the data plane is a socket rather than an endpoint.
Spike 1 measured 9.8 to 26.6 MB/s between two laptops in the same building, and
a third of that is not affordable.

Three spikes each grew their own copy of this framing. Only the last one bounded
the length field, which means the other two would allocate whatever size a peer
claimed. That is the bug this module exists to stop having.

The format is deliberately dull:

    [8 bytes: payload length, big-endian][1 byte: kind][4 bytes: CRC-32][payload]

`kind` lets one connection carry tensors and small control messages without a
second socket. Payloads are safetensors rather than `torch.save`, because
`torch.save` is pickle: `weights_only=True` narrows it but the format still
invites a peer to influence deserialisation. Peers are other people's laptops.

The CRC is there because truncation was caught and corruption was not. A
payload with intact safetensors framing and a few flipped bytes deserialises
perfectly cleanly and produces silently wrong gradients, and nothing downstream
would notice: D14 corroborates **step counts** across a group, not arithmetic,
and `accounting/tolerance.py` has no production caller. A checksum closes the
accidental case - a bad cable, a flaky NIC, a switch dropping bits - which is
the case that actually happens on a departmental LAN. It closes nothing at all
against a peer that means it, because a peer that means it recomputes the CRC.
That needs authentication and is a separate problem.

It is close to free, which matters because it is on the hot path of every
micro-batch. Measured on this machine: 0.86 ms to checksum a real 4.19 MB
activation (batch 2 x seq 256 x hidden 4096, bf16) against 158 ms to put the
same bytes on a 26.6 MB/s link, the fastest Spike 1 measured. Half a percent.

Checking for NaN or Inf after decoding is **not** this check and does not
replace it. A flipped mantissa bit yields a perfectly finite wrong number, so
the overwhelming majority of corruption passes a NaN test untouched; and a real
run can legitimately produce an Inf while diverging, so refusing one would kill
jobs for training badly. The CRC answers "are these the bytes that were sent",
which is the actual question.

Torch is imported inside the tensor functions on purpose. The framing half has
to stay importable, and testable, on a machine with no torch, which is what the
test image is.
"""

from __future__ import annotations

import json
import socket
import struct
import zlib
from typing import Any

# 8-byte length, 1-byte kind, 4-byte CRC-32 over the kind and the payload.
_HEADER = struct.Struct("!QBI")
HEADER_BYTES = _HEADER.size

KIND_TENSORS = 1
KIND_JSON = 2

# An activation is seq x batch x hidden x 4 bytes; even 8192 x 8 x 8192 fp32 is
# 2 GB, far past anything a stage should send in one frame. The bound exists to
# make a malformed or hostile length fail immediately rather than become an
# allocation.
MAX_FRAME = 256 * 1024 * 1024

# Reading a whole frame in one syscall is not possible over TCP; this caps how
# much is asked for at a time so a large frame streams instead of spiking.
_CHUNK = 1 << 20


def _checksum(kind: int, payload: bytes) -> int:
    """Over the kind byte as well as the payload, deliberately.

    A flipped kind byte is not a harmless corruption: it decides which decoder
    the payload is handed to, so it turns an activation into "malformed JSON" -
    or, worse, would let a JSON frame be read as tensors. Covering only the
    payload leaves the one header field whose meaning is interpretive
    unprotected, for no saving at all.

    The length cannot be covered the same way: it has to be trusted to know how
    much to read in the first place. A corrupt length desynchronises the stream,
    which the *next* frame's checksum catches - or `MAX_FRAME` does, immediately,
    if the corruption made it large.
    """
    return zlib.crc32(payload, zlib.crc32(bytes([kind])))


class WireError(Exception):
    """Any framing failure. Never let a peer's bytes raise something vaguer."""


class FrameTooLarge(WireError):
    def __init__(self, size: int, limit: int):
        super().__init__(f"peer announced a {size} byte frame, over the {limit} byte limit")
        self.size = size
        self.limit = limit


class FrameCorrupt(WireError):
    """The bytes that arrived are not the bytes that were sent."""

    def __init__(self, expected: int, got: int, size: int):
        super().__init__(
            f"checksum mismatch on a {size} byte frame: header says {expected:#010x}, "
            f"payload is {got:#010x}. The frame was corrupted in transit; it is not "
            "being decoded, because a corrupt activation trains as silently wrong "
            "gradients rather than as an error."
        )
        self.expected = expected
        self.got = got
        self.size = size


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly `n` bytes, or raise.

    `recv` returning fewer bytes than asked is normal TCP behaviour, not an
    error, so every read has to loop. Getting this wrong produces corruption
    that only appears under load, when segments actually split.
    """
    if n == 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(_CHUNK, n - len(buf)))
        if not chunk:
            raise WireError(f"peer closed after {len(buf)} of {n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock: socket.socket, kind: int, payload: bytes) -> int:
    """Send one framed message. Returns the bytes put on the wire.

    `sendall` blocks once the socket buffer fills, so a payload larger than that
    buffer only completes if the peer is reading. The stage protocol guarantees
    that, because the two ends are separate processes taking turns. A single
    process talking to itself over a socketpair does not, and will deadlock on
    the first activation-sized frame.
    """
    if len(payload) > MAX_FRAME:
        raise FrameTooLarge(len(payload), MAX_FRAME)
    sock.sendall(_HEADER.pack(len(payload), kind, _checksum(kind, payload)) + payload)
    return HEADER_BYTES + len(payload)


def recv_frame(sock: socket.socket, max_frame: int = MAX_FRAME) -> tuple[int, bytes]:
    """Receive one framed message as `(kind, payload)`.

    The length is checked before anything is allocated, which is the whole point
    of the header being fixed width. The checksum is verified before the payload
    is returned, so nothing that failed it reaches a decoder.
    """
    size, kind, crc = _HEADER.unpack(recv_exact(sock, HEADER_BYTES))
    if size > max_frame:
        raise FrameTooLarge(size, max_frame)
    payload = recv_exact(sock, size)
    got = _checksum(kind, payload)
    if got != crc:
        raise FrameCorrupt(crc, got, size)
    return kind, payload


# ─────────────────────────── payload codecs ───────────────────────────


def encode_tensors(tensors: dict[str, Any]) -> bytes:
    """Serialise named tensors to safetensors bytes."""
    import safetensors.torch as st

    return st.save({k: v.detach().contiguous().cpu() for k, v in tensors.items()})


def decode_tensors(payload: bytes) -> dict[str, Any]:
    import safetensors.torch as st

    return st.load(payload)


def send_tensors(sock: socket.socket, tensors: dict[str, Any]) -> int:
    return send_frame(sock, KIND_TENSORS, encode_tensors(tensors))


def send_tensor(sock: socket.socket, tensor: Any, name: str = "t") -> int:
    return send_tensors(sock, {name: tensor})


def send_json(sock: socket.socket, obj: Any) -> int:
    return send_frame(sock, KIND_JSON, json.dumps(obj).encode())


def recv_message(sock: socket.socket, max_frame: int = MAX_FRAME) -> tuple[int, Any, int]:
    """Receive and decode one message as `(kind, value, wire_bytes)`.

    `wire_bytes` is returned because bandwidth is a measured quantity in this
    project, not an incidental one, and callers should not have to re-derive it.
    """
    kind, payload = recv_frame(sock, max_frame)
    if kind == KIND_TENSORS:
        value: Any = decode_tensors(payload)
    elif kind == KIND_JSON:
        value = json.loads(payload.decode())
    else:
        raise WireError(f"unknown frame kind {kind}")
    return kind, value, HEADER_BYTES + len(payload)


def recv_tensor(sock: socket.socket, name: str = "t",
                max_frame: int = MAX_FRAME) -> tuple[Any, int]:
    """Receive a single-tensor frame. Returns `(tensor, wire_bytes)`."""
    kind, value, nbytes = recv_message(sock, max_frame)
    if kind != KIND_TENSORS:
        raise WireError(f"expected a tensor frame, got kind {kind}")
    if name not in value:
        raise WireError(f"frame has {sorted(value)}, not {name!r}")
    return value[name], nbytes


# ─────────────────────────── keeping a link honest ───────────────────────────

# How long a link may be silent before the kernel starts probing it, then how
# often, and how many unanswered probes end it. Roughly a minute to notice a
# peer that has gone, which is far inside the two-minute stall clock the
# dispatcher uses and far outside any Wi-Fi hiccup.
KEEPALIVE_IDLE_S = 30
KEEPALIVE_INTERVAL_S = 10
KEEPALIVE_PROBES = 3

# How long data may stay unacknowledged before the connection is failed. This is
# the one that matters for a partition: without it Linux retries on `tcp_retries2`,
# about fifteen minutes, and a route that stays up while the host does not gives
# no error at all. Milliseconds, because that is the option's unit.
USER_TIMEOUT_MS = 60_000


KIND_HELLO = 3

# How long a peer has to prove itself once the socket is up. Short: this is one
# small frame over a connection that has already completed a TCP handshake, and
# a stage that has not spoken by now is not a stage.
HANDSHAKE_TIMEOUT_S = 30.0


class NotOurPeer(WireError):
    """Whoever connected is not the stage the plan said would."""


def job_token(secret: str, job_id: str, group_id: int) -> str:
    """A per-job, per-group secret both ends of a link already share.

    Derived rather than distributed: every stage of a group is handed the same
    `job_id` and `group_id` in its assignment, and both ends of a boundary are
    in the same group, so this needs no extra field on the wire and no second
    channel to leak.

    It authenticates *the connection*, not the tensors on it - a peer that
    passes this can still send whatever it likes, which is what the frame
    checksum and safetensors-over-pickle are for. What it stops is the thing
    that was actually open: `srv.bind(("0.0.0.0", port))` with no check at all,
    so whoever reached 47600 first became the upstream stage.
    """
    import hmac
    from hashlib import sha256

    return hmac.new(secret.encode(), f"{job_id}:{group_id}".encode(), sha256).hexdigest()


def send_hello(sock: socket.socket, token: str, who: str) -> None:
    """Prove which job and group this connection belongs to."""
    send_frame(sock, KIND_HELLO, json.dumps({"token": token, "node_id": who}).encode())


def recv_hello(
    sock: socket.socket, token: str, max_frame: int = MAX_FRAME,
    timeout: float | None = None,
) -> str:
    """Check the peer's proof before anything else is read. Returns its node id.

    A deadline, because an unauthenticated socket that never speaks is a stage
    held open by anyone who can reach the port - which is the same denial the
    check exists to prevent, arrived at more slowly.
    """
    import hmac

    previous = sock.gettimeout()
    # `None` rather than the constant as the default: a default is evaluated
    # once, at import, and would sever this from the module attribute.
    sock.settimeout(HANDSHAKE_TIMEOUT_S if timeout is None else timeout)
    try:
        kind, payload = recv_frame(sock, max_frame)
    except (WireError, OSError) as exc:
        # `OSError` covers the case this deadline exists for: a socket timeout
        # is not a `WireError`, and catching only those left a silent peer
        # raising something no caller was looking for.
        raise NotOurPeer(f"peer did not complete the handshake: {exc}") from exc
    finally:
        sock.settimeout(previous)

    if kind != KIND_HELLO:
        raise NotOurPeer(f"expected a handshake, got frame kind {kind}")
    try:
        got = json.loads(payload.decode())
        presented = str(got["token"])
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise NotOurPeer(f"handshake is not a token: {exc}") from exc
    if not hmac.compare_digest(presented, token):
        raise NotOurPeer(
            "peer presented the wrong job token; it is not a stage of this job"
        )
    return str(got.get("node_id", "unknown"))


def harden(sock: socket.socket) -> socket.socket:
    """Make a blackholed peer fail in about a minute instead of never.

    A socket timeout is the wrong tool here and was tried: the first step on a
    cold machine can outlast any sane data deadline, so a timeout that is short
    enough to catch a partition is short enough to kill a working run, and did.
    The distinction the application cannot make - silent because busy, versus
    silent because gone - is one the kernel can, because a peer's TCP stack
    answers keepalive probes while its Python is still importing torch.

    So liveness is TCP's problem and correctness is ours. Every option is set
    individually and every failure is ignored: these are Linux names, this runs
    on whatever a student has, and a missing `TCP_KEEPIDLE` must not take the
    link down with it. Returns the same socket, for chaining.
    """
    opts: list[tuple[int, str, int]] = [
        (socket.SOL_SOCKET, "SO_KEEPALIVE", 1),
        (socket.IPPROTO_TCP, "TCP_KEEPIDLE", KEEPALIVE_IDLE_S),
        (socket.IPPROTO_TCP, "TCP_KEEPINTVL", KEEPALIVE_INTERVAL_S),
        (socket.IPPROTO_TCP, "TCP_KEEPCNT", KEEPALIVE_PROBES),
        (socket.IPPROTO_TCP, "TCP_USER_TIMEOUT", USER_TIMEOUT_MS),
        # Latency, not liveness, but this is where every socket in the data
        # plane passes and the pipeline sends small control frames between
        # large ones. Nagle would sit on them for 40 ms apiece.
        (socket.IPPROTO_TCP, "TCP_NODELAY", 1),
    ]
    for level, name, value in opts:
        opt = getattr(socket, name, None)
        if opt is None:
            continue
        try:
            sock.setsockopt(level, opt, value)
        except OSError:
            continue
    return sock
