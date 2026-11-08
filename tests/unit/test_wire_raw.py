"""Kind 4: tensors as their own bytes behind a fixed manifest (D30).

The framing half (`send_parts`, `recv_buffer`, marking) runs without torch, as
the rest of `test_wire.py` does. The codec half skips without it; the torch
image runs it.
"""

from __future__ import annotations

import socket
import struct
import threading
import zlib

import pytest

from daemon.net import wire


@pytest.fixture
def pair():
    a, b = socket.socketpair()
    yield a, b
    a.close()
    b.close()


# ───────────────────────── framing, no torch ─────────────────────────


@pytest.mark.parametrize("sizes", [[3, 0, 5], [40_000, 40_000, 1]])
def test_a_frame_sent_in_parts_is_one_frame_with_one_checksum(pair, sizes):
    """Both sides of `_JOIN_BELOW`: joined into one send, or sent part by part.
    The receiver cannot tell, and the checksum is over the payload as a whole."""
    a, b = pair
    parts = [bytes([i + 1]) * n for i, n in enumerate(sizes)]
    got: list = []
    reader = threading.Thread(target=lambda: got.append(wire.recv_frame(b)))
    reader.start()
    sent = wire.send_parts(a, wire.KIND_RAW, [memoryview(p) for p in parts])
    reader.join(10)
    kind, payload = got[0]
    assert kind == wire.KIND_RAW
    assert payload == b"".join(parts)
    assert sent == wire.HEADER_BYTES + sum(sizes)


def test_the_checksum_of_parts_is_the_checksum_of_the_whole(pair):
    a, b = pair
    wire.send_parts(a, wire.KIND_RAW, [b"abc", b"", b"defg"])
    size, kind, crc = struct.unpack("!QBI", b.recv(wire.HEADER_BYTES))
    assert (size, crc) == (7, zlib.crc32(b"abcdefg", zlib.crc32(bytes([kind]))))


def test_recv_buffer_reads_straight_into_one_writable_buffer(pair):
    a, b = pair
    a.sendall(b"x" * 100_000)
    buf = wire.recv_buffer(b, 100_000)
    assert isinstance(buf, bytearray) and len(buf) == 100_000


def test_recv_buffer_raises_when_the_peer_closes_early(pair):
    a, b = pair
    a.sendall(b"abc")
    a.close()
    with pytest.raises(wire.WireError, match="3 of 10"):
        wire.recv_buffer(b, 10)


def test_parts_over_the_limit_are_refused_before_anything_is_sent(pair):
    a, _ = pair
    big = memoryview(bytearray(wire.MAX_FRAME // 2 + 1))
    with pytest.raises(wire.FrameTooLarge):
        wire.send_parts(a, wire.KIND_RAW, [big, big])


def test_an_inference_link_is_marked_for_the_video_queue():
    for family, level, name in (
        (socket.AF_INET, socket.IPPROTO_IP, "IP_TOS"),
        (socket.AF_INET6, socket.IPPROTO_IPV6, "IPV6_TCLASS"),
    ):
        opt = getattr(socket, name, None)
        if opt is None:
            continue
        try:
            s = socket.socket(family, socket.SOCK_STREAM)
        except OSError:
            continue
        with s:
            assert wire.mark_interactive(s)
            assert s.getsockopt(level, opt) == wire.AF41 == 0x88


# ───────────────────────────── codec ─────────────────────────────

torch = pytest.importorskip("torch")


def _payload(tensors) -> bytearray:
    return bytearray(b"".join(bytes(memoryview(p).cast("B")) for p in wire.encode_raw(tensors)))


@pytest.mark.parametrize("dtype", [
    torch.float32, torch.float16, torch.bfloat16, torch.float64,
    torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool,
])
def test_every_dtype_round_trips_bit_for_bit(dtype):
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(3, 5, 7, generator=g) * 100).to(dtype)
    got = wire.decode_raw(_payload({"x": x}))["x"]
    assert got.dtype == dtype and got.shape == x.shape
    assert got.view(torch.uint8).equal(x.view(torch.uint8))


def test_shapes_that_are_easy_to_get_wrong():
    cases = {
        "scalar": torch.tensor(3.5),
        "empty": torch.empty(0, 4, dtype=torch.bfloat16),
        "strided": torch.arange(24, dtype=torch.int64).reshape(4, 6).t(),
        "one": torch.tensor([7]),
    }
    got = wire.decode_raw(_payload(cases))
    assert list(got) == list(cases)
    for k, v in cases.items():
        assert got[k].shape == v.shape and got[k].equal(v), k


def test_decoded_tensors_are_views_of_the_payload_not_copies():
    payload = _payload({"h": torch.randn(2, 8, 16, dtype=torch.bfloat16), "pos": torch.tensor([3])})
    got = wire.decode_raw(payload)
    base = torch.frombuffer(payload, dtype=torch.uint8).data_ptr()
    for t in got.values():
        assert base <= t.data_ptr() < base + len(payload)
        assert (t.data_ptr() - base) % wire.RAW_ALIGN == 0


def test_the_frame_owns_its_bytes_before_encode_returns():
    """The writer thread sends later. A tensor written in place after it was
    handed over must not change what goes on the wire."""
    x = torch.zeros(1000)
    parts = wire.encode_raw({"x": x})
    x.fill_(9.0)
    got = wire.decode_raw(bytearray(b"".join(bytes(memoryview(p).cast("B")) for p in parts)))
    assert got["x"].sum().item() == 0.0


def test_a_tensor_frame_crosses_a_socket_as_kind_4(pair):
    a, b = pair
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    wire.send_tensors(a, {"h": x, "labels": torch.arange(4)})
    kind, value, nbytes = wire.recv_message(b)
    assert kind == wire.KIND_RAW
    assert value["h"].equal(x) and value["labels"].equal(torch.arange(4))
    assert nbytes > x.numel() * 2


def test_a_frame_from_an_older_stage_still_reads(pair):
    """Kind 1 is not sent any more, and still decoded."""
    a, b = pair
    wire.send_frame(a, wire.KIND_TENSORS, wire.encode_tensors({"t": torch.ones(3)}))
    t, _ = wire.recv_tensor(b)
    assert t.equal(torch.ones(3))


def test_the_channel_speaks_kind_4_and_reads_kind_1():
    from daemon.net.channel import Channel

    a, b = socket.socketpair()
    with Channel(a) as ca, Channel(b) as cb:
        x = torch.randn(256, 256)
        ca.send_tensors({"h": x})
        assert cb.recv_tensors("h")["h"].equal(x)
        wire.send_frame(a, wire.KIND_TENSORS, wire.encode_tensors({"g": torch.ones(2)}))
        assert cb.recv_tensor("g").equal(torch.ones(2))


def test_a_dtype_the_wire_has_no_code_for_is_refused_at_the_sender():
    with pytest.raises(wire.WireError, match="no code"):
        wire.encode_raw({"z": torch.zeros(2, dtype=torch.complex64)})


def _manifest(entries, tail=b"") -> bytearray:
    head = bytearray(struct.pack("<H", len(entries)))
    for name, code, dims in entries:
        head += struct.pack("<BBB", len(name), code, len(dims)) + name
        head += struct.pack(f"<{len(dims)}Q", *dims)
    head += bytes(-len(head) % wire.RAW_ALIGN)
    return head + tail


@pytest.mark.parametrize("payload,match", [
    (bytearray(b"\x01"), "malformed"),
    (_manifest([(b"h", 1, (4,))])[:5], "malformed"),
    (_manifest([(b"h", 1, (1 << 40,))], b"\0" * 16), "claims a dimension"),
    (_manifest([(b"h", 1, (0, 1 << 63))]), "claims a dimension"),
    (_manifest([(b"h", 1, (64,))], b"\0" * 16), "needs"),
    (_manifest([(b"h", 1, (2,))], b"\0" * 12), "after the last"),
    (_manifest([(b"h", 99, (2,))], b"\0" * 8), "dtype code"),
    (_manifest([(b"h", 1, (1,)), (b"h", 1, (1,))], b"\0" * 72), "twice"),
    (bytearray(struct.pack("<H", 65)), "over"),
])
def test_a_manifest_that_lies_is_refused(payload, match):
    """The manifest is a peer's claim. Nothing it says is used unchecked."""
    with pytest.raises(wire.WireError, match=match):
        wire.decode_raw(payload)


def test_a_kind_1_frame_that_is_not_safetensors_is_a_wire_error():
    """Kind 1 is still read from an older stage, and a payload that does not
    parse raised the safetensors library's own error, which nothing on a data
    link catches as a refusal (wire review, 2026-11-08)."""
    with pytest.raises(wire.WireError):
        wire.decode_payload(wire.KIND_TENSORS, bytearray(b"\xff" * 64))
