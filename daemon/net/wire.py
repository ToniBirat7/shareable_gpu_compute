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

    [8 bytes: payload length, big-endian][1 byte: kind][payload]

`kind` lets one connection carry tensors and small control messages without a
second socket. Payloads are safetensors rather than `torch.save`, because
`torch.save` is pickle: `weights_only=True` narrows it but the format still
invites a peer to influence deserialisation. Peers are other people's laptops.

Torch is imported inside the tensor functions on purpose. The framing half has
to stay importable, and testable, on a machine with no torch, which is what the
test image is.
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any

# 8-byte length plus a 1-byte kind.
_HEADER = struct.Struct("!QB")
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


class WireError(Exception):
    """Any framing failure. Never let a peer's bytes raise something vaguer."""


class FrameTooLarge(WireError):
    def __init__(self, size: int, limit: int):
        super().__init__(f"peer announced a {size} byte frame, over the {limit} byte limit")
        self.size = size
        self.limit = limit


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
    sock.sendall(_HEADER.pack(len(payload), kind) + payload)
    return HEADER_BYTES + len(payload)


def recv_frame(sock: socket.socket, max_frame: int = MAX_FRAME) -> tuple[int, bytes]:
    """Receive one framed message as `(kind, payload)`.

    The length is checked before anything is allocated, which is the whole point
    of the header being fixed width.
    """
    size, kind = _HEADER.unpack(recv_exact(sock, HEADER_BYTES))
    if size > max_frame:
        raise FrameTooLarge(size, max_frame)
    return kind, recv_exact(sock, size)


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
