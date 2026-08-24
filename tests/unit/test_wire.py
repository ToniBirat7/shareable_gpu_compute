"""Tests for the data-plane wire format.

These run without torch, which is deliberate: the test image does not install
the `gpu` extra, and the framing layer is exactly where the dangerous bugs are.
A tensor codec that mangles a dtype fails loudly on the first step. A framing
bug corrupts silently, and only once TCP actually splits a segment under load.
"""

from __future__ import annotations

import socket
import struct
import threading

import pytest

from daemon.net.wire import (
    HEADER_BYTES,
    KIND_JSON,
    KIND_TENSORS,
    MAX_FRAME,
    FrameTooLarge,
    WireError,
    recv_exact,
    recv_frame,
    recv_message,
    recv_tensor,
    send_frame,
    send_json,
)


@pytest.fixture
def pair():
    a, b = socket.socketpair()
    yield a, b
    a.close()
    b.close()


class DribbleSocket:
    """Hands back `n` bytes at a time, as a loaded TCP connection would."""

    def __init__(self, data: bytes, n: int = 1):
        self.data = data
        self.n = n
        self.pos = 0
        self.calls = 0

    def recv(self, want: int) -> bytes:
        self.calls += 1
        chunk = self.data[self.pos : self.pos + min(want, self.n)]
        self.pos += len(chunk)
        return chunk


# ───────────────────────── recv_exact ─────────────────────────


def test_recv_exact_reassembles_a_dribbled_stream():
    """recv returning short is normal TCP, not an error. It must loop."""
    sock = DribbleSocket(b"abcdefghij", n=1)
    assert recv_exact(sock, 10) == b"abcdefghij"
    assert sock.calls >= 10, "a single recv call cannot have produced this"


def test_recv_exact_raises_when_the_peer_closes_early():
    sock = DribbleSocket(b"abc", n=1)
    with pytest.raises(WireError, match="closed after 3 of 10"):
        recv_exact(sock, 10)


def test_recv_exact_of_zero_bytes_does_not_touch_the_socket():
    sock = DribbleSocket(b"", n=1)
    assert recv_exact(sock, 0) == b""
    assert sock.calls == 0


# ───────────────────────── framing ─────────────────────────


def test_json_round_trip(pair):
    a, b = pair
    payload = {"losses": [1.5, 0.25], "done": True, "note": "unicode ok: λ"}
    sent = send_json(a, payload)
    kind, value, nbytes = recv_message(b)
    assert kind == KIND_JSON
    assert value == payload
    assert nbytes == sent


def test_two_frames_do_not_bleed_into_each_other(pair):
    """The bug a length prefix exists to prevent.

    Written back to back, these may well arrive in one segment. Reading
    'whatever is available' would merge them.
    """
    a, b = pair
    send_json(a, {"n": 1})
    send_json(a, {"n": 2})
    assert recv_message(b)[1] == {"n": 1}
    assert recv_message(b)[1] == {"n": 2}


def test_empty_payload_round_trips(pair):
    a, b = pair
    send_frame(a, KIND_JSON, b"")
    kind, payload = recv_frame(b)
    assert (kind, payload) == (KIND_JSON, b"")


def test_wire_bytes_account_for_the_header(pair):
    """Bandwidth is measured in this project, so the count must include framing."""
    a, b = pair
    sent = send_frame(a, KIND_TENSORS, b"x" * 100)  # opaque payload, read raw
    assert sent == HEADER_BYTES + 100
    kind, payload = recv_frame(b)
    assert (kind, len(payload)) == (KIND_TENSORS, 100)


def test_decoded_messages_report_the_same_byte_count(pair):
    a, b = pair
    sent = send_json(a, {"step": 7})
    assert recv_message(b)[2] == sent


def test_a_payload_larger_than_the_socket_buffer_needs_a_reader(pair):
    """Backpressure is real, and it is why the two stages are separate processes.

    A megabyte-scale frame is bigger than a socket buffer, so `sendall` cannot
    complete until the peer drains it. Sending without a reader deadlocks. This
    is the size an actual activation is, so it is not a hypothetical.
    """
    a, b = pair
    payload = b"z" * (4 << 20)
    received: list[bytes] = []
    reader = threading.Thread(target=lambda: received.append(recv_frame(b)[1]))
    reader.start()
    send_frame(a, KIND_TENSORS, payload)
    reader.join(timeout=30)
    assert not reader.is_alive(), "reader never finished; the frame did not arrive"
    assert received[0] == payload


# ───────────────────── bounds, which is the point ─────────────────────


def test_an_oversized_announced_length_is_refused_before_any_allocation(pair):
    """A peer claiming a huge frame must fail on the header alone.

    Only the header is written here. If the size check happened after reading
    the body this would block forever instead of raising, so the test also
    proves the ordering.
    """
    a, b = pair
    a.sendall(struct.pack("!QB", MAX_FRAME + 1, KIND_TENSORS))
    with pytest.raises(FrameTooLarge) as exc:
        recv_frame(b)
    assert exc.value.size == MAX_FRAME + 1
    assert exc.value.limit == MAX_FRAME


def test_a_caller_supplied_bound_is_honoured(pair):
    """A stage that knows its activation size can bound far tighter."""
    a, b = pair
    send_frame(a, KIND_JSON, b"x" * 4096)
    with pytest.raises(FrameTooLarge):
        recv_frame(b, max_frame=1024)


def test_sending_an_oversized_payload_is_refused_locally(pair):
    a, _ = pair
    with pytest.raises(FrameTooLarge):
        send_frame(a, KIND_JSON, b"x" * (MAX_FRAME + 1))


def test_unknown_frame_kind_is_refused(pair):
    a, b = pair
    send_frame(a, 99, b"whatever")
    with pytest.raises(WireError, match="unknown frame kind 99"):
        recv_message(b)


def test_recv_tensor_refuses_a_json_frame(pair):
    """Type confusion across the wire should be an error, not a surprise later."""
    a, b = pair
    send_json(a, {"not": "a tensor"})
    with pytest.raises(WireError, match="expected a tensor frame"):
        recv_tensor(b)


def test_truncated_header_is_an_error_not_a_hang(pair):
    a, b = pair
    a.sendall(b"\x00\x00")  # 2 of the 9 header bytes
    a.close()
    with pytest.raises(WireError, match="closed after 2 of 9"):
        recv_frame(b)


# ───────────────────── tensors, when torch exists ─────────────────────

# A module-level importorskip would skip this whole file, taking the framing
# tests with it. Only the two tests below actually need torch.
try:
    import torch
except ImportError:  # the test image does not install the gpu extra
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch is not installed")


@needs_torch
def test_tensor_round_trip_preserves_dtype_and_shape(pair):
    from daemon.net.wire import send_tensor

    a, b = pair
    t = torch.randn(2, 8, 16, dtype=torch.float32)
    sent = send_tensor(a, t)
    got, nbytes = recv_tensor(b)
    assert torch.equal(got, t)
    assert got.dtype == t.dtype and got.shape == t.shape
    assert nbytes == sent


@needs_torch
def test_a_tensor_needing_grad_is_detached_before_it_is_sent(pair):
    from daemon.net.wire import send_tensor

    a, b = pair
    t = torch.randn(4, 4, requires_grad=True)
    send_tensor(a, t)
    got, _ = recv_tensor(b)
    assert not got.requires_grad
    assert torch.equal(got, t.detach())
