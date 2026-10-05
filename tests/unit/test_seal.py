"""The data plane sealed: what crosses a stage boundary cannot be read or changed (4.15).

The greeting proves each end holds the job's token. That stops a stranger
being a stage; it does nothing about somebody on the same network reading the
activations that follow, or passing the greeting along and rewriting them.
Each end therefore offers a key in its greeting, under the proof, and every
frame after it is sealed with what the two keys make.

No torch here except where a tensor is the point: the seal is over bytes.
"""

from __future__ import annotations

import contextlib
import json
import socket
import struct
import threading

import pytest

from daemon.net import wire
from daemon.net.channel import Channel, ChannelClosed

TOKEN = wire.job_token("pool-secret", "job1", 0)


@pytest.fixture
def pair():
    a, b = socket.socketpair()
    yield a, b
    for s in (a, b):
        with contextlib.suppress(OSError):
            s.close()


def greet(a: socket.socket, b: socket.socket, token: str = TOKEN) -> tuple:
    """Both halves of the greeting. The dialler's seal and the listener's, or what was raised."""
    out: dict = {}

    def listen() -> None:
        try:
            out["listen"] = wire.hello_listen(b, token, "stage1", timeout=5)[1]
        except wire.WireError as exc:
            out["listen"] = exc

    t = threading.Thread(target=listen, daemon=True)
    t.start()
    try:
        out["dial"] = wire.hello_dial(a, token, "stage0", timeout=5)[1]
    except wire.WireError as exc:
        out["dial"] = exc
        a.close()
    t.join(10)
    return out["dial"], out["listen"]


class Tap:
    """Somebody between two ends: keeps what passes, and may change it."""

    def __init__(self, change=lambda way, data: data):
        self.left, self._l = socket.socketpair()
        self._r, self.right = socket.socketpair()
        self.heard = bytearray()
        for way, src, dst in (("out", self._l, self._r), ("back", self._r, self._l)):
            threading.Thread(target=self._carry, args=(way, src, dst, change), daemon=True).start()

    def _carry(self, way, src, dst, change) -> None:
        try:
            while chunk := src.recv(1 << 16):
                self.heard.extend(chunk)
                dst.sendall(change(way, chunk))
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def close(self) -> None:
        for s in (self.left, self._l, self._r, self.right):
            with contextlib.suppress(OSError):
                s.close()


def test_both_ends_seal_and_what_a_tap_hears_is_not_what_was_said():
    tap = Tap()
    dial, listen = greet(tap.left, tap.right)
    assert isinstance(dial, wire.Seal) and isinstance(listen, wire.Seal)
    said = {"prompt": "the examination paper, before it is sat", "n": 7}
    with Channel(tap.left, seal=dial) as ca, Channel(tap.right, seal=listen) as cb:
        ca.send_json(said)
        assert cb.recv() == (wire.KIND_JSON, said)
        cb.send_json({"answer": said["prompt"][::-1]})
        assert ca.recv()[1] == {"answer": said["prompt"][::-1]}
    assert b"examination" not in tap.heard and b"noitanimaxe" not in tap.heard
    assert TOKEN.encode() not in tap.heard
    tap.close()


def test_a_tensor_crosses_a_sealed_link_as_itself(pair):
    torch = pytest.importorskip("torch")
    dial, listen = greet(*pair)
    h = torch.randn(2, 64, 96, dtype=torch.bfloat16)
    labels = torch.arange(128).reshape(2, 64)
    with Channel(pair[0], seal=dial) as ca, Channel(pair[1], seal=listen) as cb:
        for _ in range(3):
            ca.send_tensors({"h": h, "labels": labels})
            got = cb.recv_tensors("h", "labels")
            assert torch.equal(got["h"], h) and torch.equal(got["labels"], labels)
            # Opened into a buffer of its own, so the decoder's views can be written to.
            got["h"].add_(1)


def frames(data: bytes) -> list[bytes]:
    out, at = [], 0
    while at < len(data):
        size = struct.unpack_from("!QBI", data, at)[0]
        out.append(data[at:at + wire.HEADER_BYTES + size])
        at += wire.HEADER_BYTES + size
    return out


def sealed_frames(seal: wire.Seal, said: list) -> list[bytes]:
    """What `seal` puts on the wire for each of `said`."""
    a, b = socket.socketpair()
    for obj in said:
        seal.send(a, wire.KIND_JSON, [json.dumps(obj).encode()])
    a.close()
    data = bytearray()
    while chunk := b.recv(1 << 16):
        data.extend(chunk)
    b.close()
    return frames(bytes(data))


def reframed(body: bytes, kind: int) -> bytes:
    """A frame somebody rewrote properly: the checksum is right for what it now says."""
    return struct.pack("!QBI", len(body), kind, wire._checksum(kind, body)) + body


@pytest.mark.parametrize("how", ["changed", "replayed", "out of order", "another kind", "cut short"])
def test_a_frame_that_is_not_the_next_one_sent_does_not_open(pair, how):
    """The checksum is no help here: whoever changes a frame on purpose
    recomputes it. Every case below arrives with a correct CRC."""
    dial, listen = greet(*pair)
    first, second = sealed_frames(dial, [{"step": 1}, {"step": 2}])
    body = first[wire.HEADER_BYTES:]
    kind = first[8]
    sent = {
        "changed": [reframed(bytes([body[0] ^ 1]) + body[1:], kind)],
        "replayed": [first, first],
        "out of order": [second],
        "another kind": [reframed(body, wire.KIND_RAW | wire.SEALED)],
        "cut short": [reframed(body[:-1], kind)],
    }[how]
    a, b = socket.socketpair()
    with Channel(b, seal=listen) as cb:
        a.sendall(b"".join(sent))
        if how == "replayed":
            assert cb.recv()[1] == {"step": 1}
        with pytest.raises(ChannelClosed) as failed:
            cb.recv()
        assert "does not open" in str(failed.value.__cause__)
    a.close()


def test_a_frame_in_the_clear_is_refused_on_a_sealed_link(pair):
    _, listen = greet(*pair)
    a, b = socket.socketpair()
    with Channel(b, seal=listen) as cb:
        wire.send_frame(a, wire.KIND_JSON, b'{"op": "end"}')
        with pytest.raises(ChannelClosed) as failed:
            cb.recv()
        assert "in the clear on a sealed link" in str(failed.value.__cause__)
    a.close()


def test_each_connection_has_keys_of_its_own_and_each_direction_its_own():
    one, _ = greet(*socket.socketpair())
    _, other = greet(*socket.socketpair())
    frame = sealed_frames(one, [{"step": 1}])[0]
    with pytest.raises(wire.WireError, match="does not open"):
        other.open(frame[8], frame[wire.HEADER_BYTES:])
    # What an end sends, it cannot itself open: the other direction is another key.
    with pytest.raises(wire.WireError, match="does not open"):
        one.open(frame[8], frame[wire.HEADER_BYTES:])


def test_taking_the_offer_out_of_a_greeting_fails_it_and_does_not_leave_it_in_the_clear():
    """The downgrade: somebody in the path removes one end's key so that both
    agree to talk unsealed. The offers are under the proofs, so neither does."""

    def strip(way: str, data: bytes) -> bytes:
        if way != "out" or b'"key"' not in data:
            return data
        said = json.loads(data[wire.HEADER_BYTES:])
        said["key"] = ""
        body = json.dumps(said).encode()
        return reframed(body, wire.KIND_HELLO)

    tap = Tap(strip)
    dial, listen = greet(tap.left, tap.right)
    assert isinstance(dial, wire.NotOurPeer) and isinstance(listen, wire.NotOurPeer)
    tap.close()


def test_an_end_with_no_cipher_is_still_a_stage_and_the_link_says_it_is_in_the_clear(pair, monkeypatch):
    """A runtime from before the cipher was in it. The worker tops it up; until
    it has, the job runs as it did, and the `path` event says `sealed: false`."""
    answers = iter([True, False])
    monkeypatch.setattr(wire, "can_seal", lambda: next(answers))
    assert greet(*pair) == (None, None)


def test_the_measuring_switch_turns_the_offer_off(pair, monkeypatch):
    monkeypatch.setenv("DSCP_SEAL", "0")
    assert not wire.can_seal()
    assert greet(*pair) == (None, None)


def test_a_key_that_is_not_one_is_not_a_stage(pair):
    a, b = pair
    wire.send_frame(a, wire.KIND_HELLO, json.dumps(
        {"node_id": "x", "nonce": "0" * 32, "key": "zz"}).encode())
    with pytest.raises(wire.NotOurPeer, match="a key that is not one"):
        wire.hello_listen(b, TOKEN, "stage1", timeout=2)


def test_a_sealed_frame_is_the_payload_and_sixteen_bytes(pair):
    """What the seal costs the wire, which `bytes_sent` has to count."""
    dial, _ = greet(*pair)
    body = json.dumps({"step": 1}).encode()
    frame = sealed_frames(dial, [{"step": 1}])[0]
    assert len(frame) == wire.HEADER_BYTES + len(body) + wire.TAG_BYTES
    assert frame[8] == wire.KIND_JSON | wire.SEALED
