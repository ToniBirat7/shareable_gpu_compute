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

Tensors go as **kind 4, raw** (D30), not as safetensors. Safetensors was the
cost of a hop, measured: 175 us to move one inference token's activation
between two threads on loopback, against 16 us for the same bytes on a bare
socket, and 2.5 ms to encode a 4 MB training activation - as long as the bytes
take on 10 GbE. Raw is a fixed binary manifest (names, dtypes, shapes) and then
the tensors' own bytes, each 64-byte aligned, so the sender makes the one host
copy it has to make anyway and the receiver makes none: the payload is read
into one buffer with `recv_into` and every tensor is a view of it. Kind 1 is
still decoded, so a frame from an older stage reads; it is no longer sent.
"""

from __future__ import annotations

import json
import socket
import struct
import zlib
from collections.abc import Callable
from typing import Any

# 8-byte length, 1-byte kind, 4-byte CRC-32 over the kind and the payload.
_HEADER = struct.Struct("!QBI")
HEADER_BYTES = _HEADER.size

KIND_TENSORS = 1
KIND_JSON = 2
KIND_RAW = 4

# An activation is seq x batch x hidden x 4 bytes; even 8192 x 8 x 8192 fp32 is
# 2 GB, far past anything a stage should send in one frame. The bound exists to
# make a malformed or hostile length fail immediately rather than become an
# allocation.
MAX_FRAME = 256 * 1024 * 1024

# Reading a whole frame in one syscall is not possible over TCP; this caps how
# much is asked for at a time so a large frame streams instead of spiking.
_CHUNK = 1 << 20


def _checksum(kind: int, payload: bytes | bytearray) -> int:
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


def recv_buffer(sock: socket.socket, n: int) -> bytearray:
    """Read exactly `n` bytes into one buffer, without the copies `recv_exact` makes.

    `recv_exact` grows a bytearray and then copies it into `bytes`: two copies
    of every payload, which for a 4 MB activation is most of what a hop costs
    once the codec is out of the way. This reads straight into the buffer the
    decoder will hand out views of.
    """
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], min(_CHUNK * 8, n - got))
        if not k:
            raise WireError(f"peer closed after {got} of {n} bytes")
        got += k
    return buf


# Below this, the parts of a frame are joined and sent in one call: one syscall
# and one TCP segment is what a latency-bound hop wants, and copying a few
# kilobytes is cheaper than a second trip into the kernel. Above it, each part
# goes as it is, because copying megabytes to save a syscall is the wrong trade.
# (`sendmsg` would do both, and does not exist on Windows.)
_JOIN_BELOW = 64 * 1024


def send_parts(sock: socket.socket, kind: int, parts: list[Any]) -> int:
    """Send one frame whose payload is `parts` back to back. Returns wire bytes.

    The parts are any buffers - bytes, memoryviews of tensors - so a payload is
    never assembled in memory just to be sent.

    `sendall` blocks once the socket buffer fills, so a payload larger than that
    buffer only completes if the peer is reading. The stage protocol guarantees
    that, because the two ends are separate processes taking turns. A single
    process talking to itself over a socketpair does not, and will deadlock on
    the first activation-sized frame.
    """
    views = [memoryview(p).cast("B") for p in parts]
    size = sum(v.nbytes for v in views)
    if size > MAX_FRAME:
        raise FrameTooLarge(size, MAX_FRAME)
    crc = zlib.crc32(bytes([kind]))
    for v in views:
        crc = zlib.crc32(v, crc)
    header = _HEADER.pack(size, kind, crc)
    if size < _JOIN_BELOW:
        sock.sendall(b"".join([header, *views]))
    else:
        sock.sendall(header)
        for v in views:
            sock.sendall(v)
    return HEADER_BYTES + size


def send_frame(sock: socket.socket, kind: int, payload: bytes) -> int:
    """Send one framed message. Returns the bytes put on the wire."""
    return send_parts(sock, kind, [payload])


def recv_frame(
    sock: socket.socket, max_frame: int = MAX_FRAME,
    on_header: Callable[[], None] | None = None,
) -> tuple[int, bytearray]:
    """Receive one framed message as `(kind, payload)`.

    The length is checked before anything is allocated, which is the whole point
    of the header being fixed width. The checksum is verified before the payload
    is returned, so nothing that failed it reaches a decoder.

    `on_header` is called once the header has arrived, which is when a frame
    starts arriving: the time account tells waiting for a peer from waiting for
    its bytes by it (`daemon/utils/account.py`).
    """
    size, kind, crc = _HEADER.unpack(recv_exact(sock, HEADER_BYTES))
    if on_header is not None:
        on_header()
    if size > max_frame:
        raise FrameTooLarge(size, max_frame)
    payload = recv_buffer(sock, size)
    got = _checksum(kind, payload)
    if got != crc:
        raise FrameCorrupt(crc, got, size)
    return kind, payload


# ─────────────────────────── payload codecs ───────────────────────────


def encode_tensors(tensors: dict[str, Any]) -> bytes:
    """Serialise named tensors to safetensors bytes (kind 1, no longer sent)."""
    import safetensors.torch as st

    return st.save({k: v.detach().contiguous().cpu() for k, v in tensors.items()})


def decode_tensors(payload: bytes | bytearray) -> dict[str, Any]:
    import safetensors.torch as st

    try:
        return st.load(bytes(payload))
    except Exception as exc:  # noqa: BLE001 - the library's own error types
        # Bytes from a peer that do not parse are a refusal like any other
        # frame's, not an error type nothing on a data link catches.
        raise WireError(f"kind 1 frame is not safetensors: {type(exc).__name__}") from exc


# Kind 4. Little-endian throughout, because every machine DSCP runs on is.
#
#   u16 count
#   count x { u8 name_len, u8 dtype, u8 ndim, name, ndim x u64 dim }
#   then each tensor's bytes, in manifest order, each starting on a multiple of
#   RAW_ALIGN from the start of the payload
#
# Aligned so a received tensor can be a *view* of the payload: reinterpreting
# bytes as bf16 or int64 needs the offset to be a multiple of the element size,
# and 64 is also a cache line. The dtype codes are this format's, not torch's
# enum, so a torch upgrade cannot renumber the wire.
RAW_ALIGN = 64
RAW_MAX_TENSORS = 64
RAW_MAX_NDIM = 8
_RAW_COUNT = struct.Struct("<H")
_RAW_ENTRY = struct.Struct("<BBB")
_RAW_DTYPES = {
    1: "float32", 2: "float16", 3: "bfloat16", 4: "float64",
    5: "int64", 6: "int32", 7: "int16", 8: "int8", 9: "uint8", 10: "bool",
}


def encode_raw(tensors: dict[str, Any]) -> list[Any]:
    """Named tensors as the parts of a kind-4 payload, for `send_parts`.

    Exactly one host copy per tensor, and it is not optional: the frame has to
    own its bytes before this returns, because the caller's tensor may be on the
    GPU, may be freed by the next step, or may be written in place - and the
    writer thread sends later. A CUDA tensor's copy is the device-to-host copy
    itself; a CPU tensor is cloned. Nothing else is copied until the kernel.
    """
    import torch

    if len(tensors) > RAW_MAX_TENSORS:
        raise WireError(f"{len(tensors)} tensors in one frame, over {RAW_MAX_TENSORS}")
    codes = {getattr(torch, name): code for code, name in _RAW_DTYPES.items()}
    head = bytearray(_RAW_COUNT.pack(len(tensors)))
    bodies = []
    for name, t in tensors.items():
        code = codes.get(t.dtype)
        if code is None:
            raise WireError(f"tensor {name!r} is {t.dtype}, which the wire has no code for")
        if t.dim() > RAW_MAX_NDIM:
            raise WireError(f"tensor {name!r} has {t.dim()} dimensions, over {RAW_MAX_NDIM}")
        label = name.encode()
        if len(label) > 255:
            raise WireError(f"tensor name {name[:40]!r}... is over 255 bytes")
        owned = t.detach().contiguous().to("cpu", copy=True)
        head += _RAW_ENTRY.pack(len(label), code, owned.dim()) + label
        head += struct.pack(f"<{owned.dim()}Q", *owned.shape)
        bodies.append(owned.reshape(-1).view(torch.uint8).numpy())
    parts: list[Any] = [bytes(head)]
    offset = len(head)
    for body in bodies:
        pad = -offset % RAW_ALIGN
        if pad:
            parts.append(bytes(pad))
            offset += pad
        parts.append(memoryview(body))
        offset += body.nbytes
    return parts


def decode_raw(payload: bytearray) -> dict[str, Any]:
    """A kind-4 payload as named tensors, each a view of `payload`. No copies.

    Every length is checked against the payload before it is used, because the
    manifest is a peer's claim: a shape whose bytes run past the end is refused
    here rather than read as whatever memory follows, and a payload with bytes
    left over is refused too, because that is a manifest that does not describe
    what was sent.
    """
    import torch

    buf = payload if isinstance(payload, bytearray) else bytearray(payload)
    try:
        (count,) = _RAW_COUNT.unpack_from(buf, 0)
        if count > RAW_MAX_TENSORS:
            raise WireError(f"frame claims {count} tensors, over {RAW_MAX_TENSORS}")
        off = _RAW_COUNT.size
        specs = []
        for _ in range(count):
            n, code, ndim = _RAW_ENTRY.unpack_from(buf, off)
            off += _RAW_ENTRY.size
            if code not in _RAW_DTYPES or ndim > RAW_MAX_NDIM:
                raise WireError(f"bad tensor entry: dtype code {code}, {ndim} dimensions")
            name = bytes(buf[off:off + n]).decode()
            off += n
            dims = struct.unpack_from(f"<{ndim}Q", buf, off)
            off += 8 * ndim
            specs.append((name, getattr(torch, _RAW_DTYPES[code]), dims))
    except (struct.error, UnicodeDecodeError) as exc:
        raise WireError(f"malformed tensor manifest: {exc}") from exc

    whole = torch.frombuffer(buf, dtype=torch.uint8) if buf else torch.empty(0, dtype=torch.uint8)
    out: dict[str, Any] = {}
    for name, dtype, dims in specs:
        if name in out:
            raise WireError(f"tensor {name!r} appears twice in one frame")
        off += -off % RAW_ALIGN
        count_elems = 1
        for d in dims:
            # No dimension of a tensor that fits is larger than the frame, and
            # one that is (beside a zero) is a shape torch refuses in its own
            # words rather than ours.
            if d > len(buf):
                raise WireError(f"tensor {name!r} claims a dimension of {d} in a {len(buf)} byte frame")
            count_elems *= d
        size = count_elems * dtype.itemsize
        if off + size > len(buf):
            raise WireError(
                f"tensor {name!r} {list(dims)} needs {size} bytes at {off}, "
                f"and the frame is {len(buf)}"
            )
        out[name] = whole[off:off + size].view(dtype).view(dims)
        off += size
    if off != len(buf):
        raise WireError(f"{len(buf) - off} bytes after the last tensor")
    return out


def send_tensors(sock: socket.socket, tensors: dict[str, Any]) -> int:
    return send_parts(sock, KIND_RAW, encode_raw(tensors))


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
    return kind, decode_payload(kind, payload), HEADER_BYTES + len(payload)


def decode_payload(kind: int, payload: bytearray) -> Any:
    """Whatever a frame of `kind` carries. Tensor frames of either kind give a dict."""
    if kind == KIND_RAW:
        return decode_raw(payload)
    if kind == KIND_TENSORS:
        return decode_tensors(payload)
    if kind == KIND_JSON:
        try:
            return json.loads(payload.decode())
        except (ValueError, RecursionError) as exc:
            # `ValueError` is both a bad encoding and bad JSON; the other is a
            # frame of nothing but opening brackets.
            raise WireError(f"malformed JSON frame: {type(exc).__name__}") from exc
    raise WireError(f"unknown frame kind {kind}")


def is_tensors(kind: int) -> bool:
    return kind in (KIND_RAW, KIND_TENSORS)


def recv_tensor(sock: socket.socket, name: str = "t",
                max_frame: int = MAX_FRAME) -> tuple[Any, int]:
    """Receive a single-tensor frame. Returns `(tensor, wire_bytes)`."""
    kind, value, nbytes = recv_message(sock, max_frame)
    if not is_tensors(kind):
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


def link_key(pool_key: str, job_id: str, group_id: int, boundary: int,
             upstream: str, downstream: str) -> str:
    """The token one boundary's two ends handshake with, made by the coordinator.

    `job_token` is derived from a key every stage holds, so any enrolled
    machine holding a stage of any job could derive every other job's tokens
    and be a private job's peer (D79, wire review, 2026-11-08). This one names
    the boundary and the two machines at its ends, and the coordinator sends it
    to those two only: a stage restarted on the same machines gets the same
    key, and nobody else gets it at all.
    """
    import hmac
    from hashlib import sha256

    said = f"dscp-link:{job_id}:{group_id}:{boundary}:{upstream}:{downstream}".encode()
    return hmac.new(pool_key.encode(), said, sha256).hexdigest()


def _proof(token: str, role: str, dialler: str, listener: str) -> str:
    """`dialler` and `listener` are each end's nonce and, after a colon, the
    key it offered or nothing. The offer is under the MAC so that nobody in
    the path can take it out and leave both ends agreeing to talk in the clear."""
    import hmac
    from hashlib import sha256

    said = f"dscp-hello:{role}:{dialler}:{listener}".encode()
    return hmac.new(token.encode(), said, sha256).hexdigest()


# ─────────────────────────── sealing a link ───────────────────────────

# Set on a frame's kind when its payload is sealed. Not a kind of its own: the
# kind underneath still says which decoder the opened payload is for, and it
# is under the seal with the payload because it is the associated data.
SEALED = 0x80
TAG_BYTES = 16


def can_seal() -> bool:
    """Whether this end has an AEAD to seal with.

    The trainer's runtime did not carry one before 2026-10-05, and a runtime
    built earlier is topped up by the worker, not rebuilt. `DSCP_SEAL=0` is
    for measuring what the seal costs, never for running without it.
    """
    import os

    if os.environ.get("DSCP_SEAL", "1") == "0":
        return False
    try:
        import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401
    except ImportError:
        return False
    return True


class Seal:
    """Both directions of one sealed link: ChaCha20-Poly1305, a key each way.

    The nonce is the count of frames sent in that direction, so a frame that
    is replayed, dropped or moved fails to open exactly as a changed one does.
    A key each way, so the two ends' counters never meet under one key.

    The cipher was chosen by measurement (`reference/INCIDENTS.md`, 2026-10-05):
    fourteen times a gigabit cable on one core, and no slower on a processor
    without AES instructions.
    """

    def __init__(self, send_key: bytes, recv_key: bytes) -> None:
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

        self._out = ChaCha20Poly1305(send_key)
        self._in = ChaCha20Poly1305(recv_key)
        self._sent = 0
        self._received = 0

    def send(self, sock: socket.socket, kind: int, parts: list[Any]) -> int:
        """`send_parts`, sealed. Returns wire bytes."""
        data = b"".join(memoryview(p).cast("B") for p in parts)
        if len(data) > MAX_FRAME:
            raise FrameTooLarge(len(data), MAX_FRAME)
        outer = kind | SEALED
        sealed = self._out.encrypt(self._sent.to_bytes(12, "big"), data, bytes([outer]))
        self._sent += 1
        header = _HEADER.pack(len(sealed), outer, _checksum(outer, sealed))
        if len(sealed) < _JOIN_BELOW:
            sock.sendall(header + sealed)
        else:
            sock.sendall(header)
            sock.sendall(sealed)
        return HEADER_BYTES + len(sealed)

    def open(self, kind: int, payload: bytes | bytearray) -> tuple[int, bytearray]:
        """What a received frame carries, or `WireError`: never bytes that
        did not come from the other end of this link, in this order."""
        from cryptography.exceptions import InvalidTag

        if not kind & SEALED:
            raise WireError(f"a frame of kind {kind} arrived in the clear on a sealed link")
        try:
            plain = self._in.decrypt(self._received.to_bytes(12, "big"), payload, bytes([kind]))
        except InvalidTag as exc:
            raise WireError(
                f"frame {self._received} on a sealed link does not open: it was changed, "
                "replayed or moved in transit, or it is not from the peer"
            ) from exc
        self._received += 1
        return kind & ~SEALED, bytearray(plain)


def _offer() -> tuple[Any, str]:
    """A key for this connection only, and its public half to send."""
    if not can_seal():
        return None, ""
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    private = X25519PrivateKey.generate()
    return private, private.public_key().public_bytes_raw().hex()


def _offered(got: dict[str, Any]) -> str:
    key = got.get("key", "")
    if key == "":
        return ""
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise NotOurPeer("handshake carries a key that is not one")
    return key


def _sealed(token: str, private: Any, theirs: str, dialler: str, listener: str,
            dialling: bool) -> Seal | None:
    """The link's seal if both ends offered a key, or `None`: in the clear.

    The keys come from a Diffie-Hellman exchange made for this connection and
    thrown away with it, so a recording is not opened by learning the token
    later. They are bound to the token and to both nonces, so they are this
    job's and this connection's.
    """
    import hmac
    from hashlib import sha256

    if private is None or not theirs:
        return None
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey

    try:
        shared = private.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(theirs)))
    except ValueError as exc:
        # A point of small order: the peer chose a key that makes the secret known.
        raise NotOurPeer(f"handshake carries a key that cannot be used: {exc}") from exc

    def key(role: str) -> bytes:
        said = f"dscp-seal:{role}:{dialler}:{listener}:".encode() + shared
        return hmac.new(token.encode(), said, sha256).digest()

    mine, other = ("dial", "listen") if dialling else ("listen", "dial")
    return Seal(key(mine), key(other))


# A greeting is about 200 bytes of JSON. Bounded on its own, before the peer
# has proved anything: the data plane's bound let thirteen bytes from anyone
# make a stage zero-fill 256 MB and wait for them (wire review, 2026-11-08).
HELLO_MAX_BYTES = 4096


def _recv_by(sock: socket.socket, n: int, until: float) -> bytes:
    """Exactly `n` bytes, all of them before `until` (monotonic)."""
    import time

    buf = bytearray()
    while len(buf) < n:
        left = until - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"handshake deadline passed after {len(buf)} of {n} bytes")
        sock.settimeout(left)
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise WireError(f"peer closed after {len(buf)} of {n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _said(sock: socket.socket, until: float) -> dict[str, Any]:
    """One frame of a handshake, as what it says, read whole before `until`.

    The deadline is the handshake's, not each read's: a socket timeout bounds
    one `recv`, and a stranger sending a byte every few seconds held a
    listener in its handshake for as long as it liked (wire review, 2026-11-08).
    """
    try:
        size, kind, crc = _HEADER.unpack(_recv_by(sock, HEADER_BYTES, until))
        if size > HELLO_MAX_BYTES:
            raise FrameTooLarge(size, HELLO_MAX_BYTES)
        payload = _recv_by(sock, size, until)
        if _checksum(kind, payload) != crc:
            raise FrameCorrupt(crc, _checksum(kind, payload), size)
    except (WireError, OSError) as exc:
        # `OSError` covers the case the deadline exists for: a socket timeout
        # is not a `WireError`, and catching only those left a silent peer
        # raising something no caller was looking for.
        raise NotOurPeer(f"peer did not complete the handshake: {exc}") from exc
    if kind != KIND_HELLO:
        raise NotOurPeer(f"expected a handshake, got frame kind {kind}")
    try:
        got = json.loads(payload.decode())
    except (ValueError, RecursionError) as exc:
        # `[[[[...` is valid JSON too deep to read, and `RecursionError` is not
        # a `ValueError`: it went past `accept_peer`, closed the listening
        # socket and ended the stage (wire review, 2026-11-08).
        raise NotOurPeer(f"handshake is not JSON: {type(exc).__name__}") from exc
    if not isinstance(got, dict):
        raise NotOurPeer("handshake is not an object")
    return got


def _nonce(got: dict[str, Any]) -> str:
    nonce = got.get("nonce")
    if not isinstance(nonce, str) or len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce):
        raise NotOurPeer("handshake carries no nonce; the peer is not a stage of this version")
    return nonce


def _proved(got: dict[str, Any], want: str) -> None:
    import hmac

    # As bytes: on a str that is not ASCII `compare_digest` raises (D10).
    if not hmac.compare_digest(str(got.get("proof", "")).encode(), want.encode()):
        raise NotOurPeer(
            "peer could not prove it holds the job token; it is not a stage of this job"
        )


class _Deadline:
    """A deadline for the handshake only, and what was there put back after.

    A deadline, because an unauthenticated socket that never speaks is a stage
    held open by anyone who can reach the port - which is the same denial the
    check exists to prevent, arrived at more slowly. Put back, because the
    socket has no data deadline by design.
    """

    def __init__(self, sock: socket.socket, timeout: float | None) -> None:
        self._sock = sock
        # `None` rather than the constant as a default: a default is evaluated
        # once, at import, and would sever this from the module attribute.
        self._timeout = HANDSHAKE_TIMEOUT_S if timeout is None else timeout

    def __enter__(self) -> float:
        import time

        self._previous = self._sock.gettimeout()
        self._sock.settimeout(self._timeout)
        return time.monotonic() + self._timeout

    def __exit__(self, *exc: object) -> None:
        self._sock.settimeout(self._previous)


def hello_dial(
    sock: socket.socket, token: str, who: str, timeout: float | None = None,
) -> tuple[str, Seal | None]:
    """The dialling end's half of the handshake. Returns the listener's node id
    and what seals the link, which is `None` when either end cannot.

    **The token is never sent.** It was, until 2026-10-05: each end showed the
    other the token itself, so anyone who could watch one connection held what
    it takes to be a stage of that job. Each end now sends a nonce and proves
    it can key a MAC over both with the token, under its own role's name, so
    what crosses the wire is good for this connection and no other.

    Somebody in the path can still pass both halves along. What they cannot do
    is read or rewrite what follows: each end offers a key in its greeting,
    the offers are under the proofs, and the frames are sealed with what the
    two keys make (`Seal`).
    """
    import secrets

    private, offer = _offer()
    mine = f"{secrets.token_hex(16)}:{offer}"
    with _Deadline(sock, timeout) as until:
        send_frame(sock, KIND_HELLO, json.dumps(
            {"node_id": who, "nonce": mine.split(":")[0], "key": offer}).encode())
        got = _said(sock, until)
        theirs = f"{_nonce(got)}:{_offered(got)}"
        _proved(got, _proof(token, "listen", mine, theirs))
        send_frame(sock, KIND_HELLO,
                   json.dumps({"proof": _proof(token, "dial", mine, theirs)}).encode())
    seal = _sealed(token, private, theirs.split(":")[1], mine, theirs, dialling=True)
    return str(got.get("node_id", "unknown")), seal


def hello_listen(
    sock: socket.socket, token: str, who: str, timeout: float | None = None,
) -> tuple[str, Seal | None]:
    """The listening end's half. Returns the dialler's node id once it proved
    itself, and what seals the link.

    The listener proves itself first, to a peer that has proved nothing. That
    costs a stranger nothing useful: the proof is over the stranger's own nonce
    and this end's, under the listener's role, and is not the one a dialler
    has to present.
    """
    import secrets

    with _Deadline(sock, timeout) as until:
        first = _said(sock, until)
        theirs = f"{_nonce(first)}:{_offered(first)}"
        private, offer = _offer()
        mine = f"{secrets.token_hex(16)}:{offer}"
        try:
            send_frame(sock, KIND_HELLO, json.dumps({
                "node_id": who, "nonce": mine.split(":")[0], "key": offer,
                "proof": _proof(token, "listen", theirs, mine),
            }).encode())
        except OSError as exc:
            raise NotOurPeer(f"peer did not complete the handshake: {exc}") from exc
        _proved(_said(sock, until), _proof(token, "dial", theirs, mine))
    seal = _sealed(token, private, theirs.split(":")[1], theirs, mine, dialling=False)
    return str(first.get("node_id", "unknown")), seal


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


# DSCP AF41. RFC 8325 maps it to 802.11 user priority 4, the video access
# category, which contends for the air with a shorter wait than best effort.
AF41 = 34 << 2


def mark_interactive(sock: socket.socket) -> bool:
    """Ask a Wi-Fi hop to queue this link's packets ahead of bulk traffic.

    For inference only (D30). A generated token is one small round trip per
    stage, so on Wi-Fi its cost is queueing, not bandwidth, and WMM is the one
    lever an unprivileged process has over queueing. Training links are left
    alone on purpose: megabytes of activations marked as video would push every
    other user of the access point behind them, which is the opposite of
    borrowing a machine politely.

    Best effort, and the result is only what the socket accepted: an access
    point may re-mark or ignore it, a cable ignores it, and Windows drops it
    without a QoS policy. Both options are set because a dual-stack socket can
    carry either family.
    """
    ok = False
    for level, name in ((socket.IPPROTO_IP, "IP_TOS"), (socket.IPPROTO_IPV6, "IPV6_TCLASS")):
        opt = getattr(socket, name, None)
        if opt is None:
            continue
        try:
            sock.setsockopt(level, opt, AF41)
            ok = True
        except OSError:
            continue
    return ok
