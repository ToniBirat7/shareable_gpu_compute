"""Tests for the data-plane wire format.

These run without torch, which is deliberate: the test image does not install
the `gpu` extra, and the framing layer is exactly where the dangerous bugs are.
A tensor codec that mangles a dtype fails loudly on the first step. A framing
bug corrupts silently, and only once TCP actually splits a segment under load.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import zlib

import pytest

from daemon.net.wire import (
    HEADER_BYTES,
    KIND_JSON,
    KIND_TENSORS,
    MAX_FRAME,
    FrameCorrupt,
    FrameTooLarge,
    WireError,
    harden,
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
    a.sendall(struct.pack("!QBI", MAX_FRAME + 1, KIND_TENSORS, 0))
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
    with pytest.raises(WireError, match=f"closed after 2 of {HEADER_BYTES}"):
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


# ───────────────── corruption, which is the point the bounds miss ─────────────


def framed(kind: int, payload: bytes, crc: int | None = None) -> bytes:
    """A frame built by hand, so a test can lie about the checksum."""
    real = zlib.crc32(payload, zlib.crc32(bytes([kind])))
    return struct.pack("!QBI", len(payload), kind, real if crc is None else crc) + payload


def test_a_flipped_payload_byte_is_refused_rather_than_decoded(pair):
    """The failure this whole checksum exists for.

    The frame is intact: the length is right, the kind is right, nothing is
    truncated and the JSON still parses. Only the bytes are wrong. Before the
    CRC this arrived as a perfectly ordinary message.
    """
    a, b = pair
    payload = json.dumps({"step": 12, "loss": 1.91}).encode()
    good = framed(KIND_JSON, payload)
    bad = bytearray(good)
    bad[-3] ^= 0x01                          # one bit, inside the payload
    a.sendall(bytes(bad))

    with pytest.raises(FrameCorrupt) as exc:
        recv_frame(b)
    assert exc.value.size == len(payload)
    assert exc.value.expected != exc.value.got


def test_a_corrupt_frame_never_reaches_a_decoder(pair):
    """`recv_message` must not try to parse what failed the checksum: a corrupt
    activation trains as silently wrong gradients rather than as an error."""
    a, b = pair
    a.sendall(framed(KIND_JSON, b'{"loss": 1.9}', crc=0xDEADBEEF))
    with pytest.raises(FrameCorrupt):
        recv_message(b)


def test_a_zero_length_frame_still_carries_a_valid_checksum(pair):
    """crc32(b"") is 0, so an empty frame must not look like an unset field."""
    a, b = pair
    send_frame(a, KIND_JSON, b"")
    assert recv_frame(b) == (KIND_JSON, b"")

    a.sendall(framed(KIND_JSON, b"", crc=1))
    with pytest.raises(FrameCorrupt):
        recv_frame(b)


def test_a_flipped_kind_byte_is_caught(pair):
    """Not a harmless corruption: the kind decides which decoder gets the
    payload. Covering only the payload would leave it unprotected, which is why
    the checksum is over the kind byte as well."""
    a, b = pair
    frame = bytearray(framed(KIND_TENSORS, b"activation bytes"))
    frame[8] = KIND_JSON                     # the kind byte, payload untouched
    a.sendall(bytes(frame))
    with pytest.raises(FrameCorrupt):
        recv_frame(b)


def test_a_corrupt_length_desynchronises_and_the_next_frame_catches_it(pair):
    """The length is the one field a checksum cannot protect - it has to be
    trusted to know how much to read. It is still not silent."""
    a, b = pair
    frame = bytearray(framed(KIND_JSON, b'{"loss": 1.9}'))
    frame[7] -= 4                            # claim four fewer payload bytes
    a.sendall(bytes(frame))
    send_frame(a, KIND_JSON, b'{"loss": 1.8}')

    with pytest.raises(FrameCorrupt):
        recv_frame(b)                        # short read: the checksum fails
    with pytest.raises(WireError):
        recv_frame(b)                        # and the stream never recovers


def test_every_frame_this_module_sends_verifies(pair):
    a, b = pair
    for payload in (b"", b"x", b"x" * 4096, json.dumps({"a": [1, 2, 3]}).encode()):
        send_frame(a, KIND_JSON, payload)
        assert recv_frame(b) == (KIND_JSON, payload)


# ───────────────────── noticing a peer that has gone ─────────────────────


def test_harden_sets_keepalive_and_leaves_the_socket_blocking(pair):
    """A data deadline is the wrong tool: a cold first step outlasts any sane
    one, and setting it killed a working run. Liveness is the kernel's job."""
    a, _ = pair
    assert harden(a) is a
    assert a.gettimeout() is None            # still blocking, deliberately
    assert a.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1


@pytest.mark.skipif(
    not hasattr(socket, "TCP_USER_TIMEOUT"), reason="Linux-only socket option"
)
def test_harden_caps_how_long_data_may_stay_unacknowledged():
    """Without this a blackholed link gives `tcp_retries2` - about fifteen
    minutes - or nothing at all if the route stays up."""
    from daemon.net.wire import USER_TIMEOUT_MS

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        harden(s)
        assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == USER_TIMEOUT_MS
    finally:
        s.close()


def test_harden_survives_a_platform_that_refuses_every_option(monkeypatch):
    """These are Linux names and this runs on whatever a student has. A missing
    TCP_KEEPIDLE must not take the link down with it."""
    monkeypatch.delattr(socket, "TCP_KEEPIDLE", raising=False)

    class Refuses:
        def setsockopt(self, *_args: object) -> None:
            raise OSError("unsupported")

    sock = Refuses()
    assert harden(sock) is sock              # no exception; the link still works


# ───────────── the data plane was equally open (#27) ─────────────


def _both(a, b, dial_token, listen_token, timeout=5.0):
    """Run both halves of a handshake. What each end got, or raised."""
    import threading

    from daemon.net import wire

    out: dict = {}

    def listen() -> None:
        try:
            out["listener"], out["listener_seal"] = wire.hello_listen(
                b, listen_token, "stage1", timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - the test reads it
            out["listener"] = exc
            b.close()

    t = threading.Thread(target=listen, daemon=True)
    t.start()
    try:
        out["dialler"], out["dialler_seal"] = wire.hello_dial(
            a, dial_token, "stage0", timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - the test reads it
        out["dialler"] = exc
        a.close()
    t.join(timeout + 5)
    return out


def test_a_stranger_that_reaches_the_port_is_refused(pair):
    """`srv.bind(("0.0.0.0", port))` with no check meant whoever connected first
    became the upstream stage, on a network of student laptops."""
    from daemon.net.wire import NotOurPeer, job_token

    ours = job_token("pool-secret", "job1", 0)
    theirs = job_token("pool-secret", "some-other-job", 0)

    a, b = pair
    out = _both(a, b, theirs, ours)
    # Each end finds the other out: the dialler on the listener's proof, and
    # the listener because the dialler then never sends its own.
    assert isinstance(out["dialler"], NotOurPeer) and "not a stage of this job" in str(out["dialler"])
    assert isinstance(out["listener"], NotOurPeer)


def test_the_right_peer_is_admitted_and_names_itself(pair):
    from daemon.net.wire import job_token

    token = job_token("pool-secret", "job1", 0)
    a, b = pair
    out = _both(a, b, token, token)
    assert (out["dialler"], out["listener"]) == ("stage1", "stage0")


def test_the_token_never_crosses_the_wire_and_a_recording_is_no_use(pair):
    """Each end used to show the other the token itself, so watching one
    connection was enough to be a stage of that job from then on."""
    import json
    import threading

    from daemon.net import wire

    token = wire.job_token("pool-secret", "job1", 0)
    a, b = pair
    # A tap between the two ends, keeping what the dialler said.
    c, d = socket.socketpair()
    heard = bytearray()

    def carry(src, dst, keep) -> None:
        try:
            while chunk := src.recv(65536):
                if keep:
                    heard.extend(chunk)
                dst.sendall(chunk)
        except OSError:
            pass

    for src, dst, keep in ((b, c, True), (c, b, False)):
        threading.Thread(target=carry, args=(src, dst, keep), daemon=True).start()
    out = _both(a, d, token, token)
    assert (out["dialler"], out["listener"]) == ("stage1", "stage0")
    assert token.encode() not in heard

    # Said again to a fresh listener, word for word, it proves nothing: the
    # listener's nonce is new, and the proof was over the old one.
    e, f = socket.socketpair()
    out: dict = {}

    def listen() -> None:
        try:
            out["got"] = wire.hello_listen(f, token, "stage1", timeout=2.0)
        except wire.NotOurPeer as exc:
            out["got"] = exc

    t = threading.Thread(target=listen, daemon=True)
    t.start()
    e.sendall(bytes(heard))
    t.join(10)
    assert isinstance(out["got"], wire.NotOurPeer), out
    # And a peer from before this, which sends the token, is told it is one.
    g, h = socket.socketpair()
    wire.send_frame(g, wire.KIND_HELLO, json.dumps({"token": token, "node_id": "old"}).encode())
    with pytest.raises(wire.NotOurPeer, match="not a stage of this version"):
        wire.hello_listen(h, token, "stage1", timeout=2.0)
    for sock in (c, d, e, f, g, h):
        sock.close()


def test_stages_of_one_group_agree_without_exchanging_anything(pair):
    """Derived rather than distributed: both ends are handed the same `job_id`
    and `group_id` in their assignments, so this needs no extra field on the
    wire and no second channel to leak."""
    from daemon.net.wire import job_token

    assert job_token("s", "job1", 0) == job_token("s", "job1", 0)
    # And a different group, or a different job, is a different token.
    assert job_token("s", "job1", 0) != job_token("s", "job1", 1)
    assert job_token("s", "job1", 0) != job_token("s", "job2", 0)
    assert job_token("s", "job1", 0) != job_token("other", "job1", 0)


def test_a_peer_that_says_nothing_does_not_hold_the_stage_open(pair):
    """An unauthenticated socket that never speaks is the same denial the check
    exists to prevent, arrived at more slowly."""
    import daemon.net.wire as wire

    assert wire.HANDSHAKE_TIMEOUT_S <= 60
    a, b = pair
    was, wire.HANDSHAKE_TIMEOUT_S = wire.HANDSHAKE_TIMEOUT_S, 0.2
    try:
        with pytest.raises(wire.NotOurPeer, match="did not complete the handshake"):
            # Nothing is ever sent on `a`; the deadline is what returns control.
            wire.hello_listen(b, "whatever", "stage1")
    finally:
        wire.HANDSHAKE_TIMEOUT_S = was
    assert a


def test_a_handshake_that_is_not_a_handshake_is_refused(pair):
    from daemon.net.wire import KIND_JSON, NotOurPeer, hello_listen, send_frame

    a, b = pair
    send_frame(a, KIND_JSON, b'{"not": "a token"}')
    with pytest.raises(NotOurPeer, match="expected a handshake"):
        hello_listen(b, "token", "stage1")


def test_the_deadline_is_restored_so_a_cold_step_is_not_killed(pair):
    """The socket has no data deadline by design - a first step on a cold
    machine outlasts any sane one - so the handshake must put back what it
    borrowed."""
    from daemon.net.wire import job_token

    token = job_token("s", "j", 0)
    a, b = pair
    assert a.gettimeout() is None and b.gettimeout() is None
    _both(a, b, token, token)
    assert a.gettimeout() is None and b.gettimeout() is None


def test_a_proof_that_is_not_ascii_is_not_our_peer():
    """Anyone who reaches a stage's port writes the proof. `compare_digest`
    raised TypeError on a str that is not ASCII, past every handler that
    expects `NotOurPeer` (D10)."""
    from daemon.net.wire import NotOurPeer, _proved

    with pytest.raises(NotOurPeer):
        _proved({"proof": "\xe9" * 64}, "ab" * 32)


def _hello_from_stranger(raw: bytes, timeout: float = 5.0) -> tuple[object, float]:
    """What `hello_listen` raises when a stranger's first bytes are `raw`, and how soon."""
    import threading
    import time

    from daemon.net import wire

    a, b = socket.socketpair()
    a.sendall(raw)
    t0 = time.monotonic()
    try:
        wire.hello_listen(b, wire.job_token("pool-secret", "job1", 0), "stage1", timeout=timeout)
        got: object = None
    except BaseException as exc:  # noqa: BLE001 - what it raises is the point
        got = exc
    took = time.monotonic() - t0
    threading.Thread(target=a.close, daemon=True).start()
    b.close()
    return got, took


def test_a_strangers_deeply_nested_handshake_is_refused_not_raised():
    """`json.loads` of `[[[[...` raises `RecursionError`, which is not a
    `ValueError`: it went past `accept_peer`, closed the listening socket and
    ended the stage (wire review, 2026-11-08)."""
    from daemon.net import wire

    body = b"[" * 100_000
    frame = wire._HEADER.pack(len(body), wire.KIND_HELLO, wire._checksum(wire.KIND_HELLO, body)) + body
    got, _ = _hello_from_stranger(frame)
    assert isinstance(got, wire.NotOurPeer), repr(got)


def test_a_handshake_claiming_a_huge_frame_is_refused_before_anything_is_allocated():
    """Thirteen bytes from anyone made the stage zero-fill 256 MB and then
    wait for them (wire review, 2026-11-08). A greeting is about 200 bytes."""
    from daemon.net import wire

    got, took = _hello_from_stranger(wire._HEADER.pack(wire.MAX_FRAME, wire.KIND_HELLO, 0))
    assert isinstance(got, wire.NotOurPeer), repr(got)
    assert took < 1.0, f"waited {took:.1f} s for bytes it should never have asked for"


def test_a_handshake_trickled_a_byte_at_a_time_ends_at_its_deadline():
    """The deadline was per read: a byte every few seconds kept a listener in
    one stranger's handshake for as long as the stranger liked (wire review,
    2026-11-08)."""
    import threading
    import time

    from daemon.net import wire

    a, b = socket.socketpair()
    a.sendall(wire._HEADER.pack(300, wire.KIND_HELLO, 0))
    stop = threading.Event()

    def trickle() -> None:
        while not stop.wait(0.1):
            try:
                a.send(b"x")
            except OSError:
                return

    threading.Thread(target=trickle, daemon=True).start()
    t0 = time.monotonic()
    with pytest.raises(wire.NotOurPeer):
        wire.hello_listen(b, wire.job_token("pool-secret", "job1", 0), "stage1", timeout=1.0)
    took = time.monotonic() - t0
    stop.set()
    a.close()
    b.close()
    assert took < 2.0, f"a 1 s handshake lasted {took:.1f} s"


def test_a_link_key_names_its_boundary_and_both_its_ends():
    """One pool-wide key was sent to every stage of every job, and each derived
    its group's token from it: any enrolled machine could be any boundary's
    peer, a private job's included (D79). A boundary's key is the coordinator's
    to make, for the two machines at its ends."""
    from daemon.net.wire import link_key

    k = link_key("pool", "job1", 0, 1, "lab0", "lab1")
    assert k == link_key("pool", "job1", 0, 1, "lab0", "lab1")
    for other in (link_key("pool", "job1", 0, 2, "lab0", "lab1"),
                  link_key("pool", "job1", 1, 1, "lab0", "lab1"),
                  link_key("pool", "job2", 0, 1, "lab0", "lab1"),
                  link_key("pool", "job1", 0, 1, "laptop", "lab1"),
                  link_key("other", "job1", 0, 1, "lab0", "lab1")):
        assert other != k
