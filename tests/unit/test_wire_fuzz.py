"""Bytes from another person's machine, thrown at everything that reads them (4.15).

A frame and a tensor manifest are a peer's claims. The property is one, and it
is the one `WireError` was written to promise: whatever arrives, the reader
either hands back a value or raises `WireError`. Anything vaguer - a
`struct.error`, an `OverflowError`, a `RuntimeError` out of torch - is a stage
that dies with a traceback because of what somebody else sent, and a reader
that allocates what a header claims is one that a single frame can take down.

Seeded, so a failure is a case and not a rumour: the seed and the bytes are in
the assertion. Not coverage-guided; mutation of valid frames is what gets past
the first check and into the code behind it.
"""

from __future__ import annotations

import json
import random
import struct

import pytest

from daemon.net import wire

ROUNDS = 4000
LIMIT = 1 << 16


class Peer:
    """A socket that says `data`, in pieces, and then hangs up."""

    def __init__(self, data: bytes, rng: random.Random):
        self.data = memoryview(data)
        self.at = 0
        self.rng = rng

    def _take(self, n: int) -> memoryview:
        k = min(n, self.rng.randint(1, 4096), len(self.data) - self.at)
        out = self.data[self.at:self.at + k]
        self.at += k
        return out

    def recv(self, n: int) -> bytes:
        return bytes(self._take(n))

    def recv_into(self, buf, n: int = 0) -> int:
        out = self._take(n or len(buf))
        buf[:len(out)] = out
        return len(out)


def frame(kind: int, payload: bytes) -> bytes:
    return struct.pack("!QBI", len(payload), kind, wire._checksum(kind, payload)) + payload


def mutated(data: bytes, rng: random.Random) -> bytes:
    out = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        how = rng.randrange(5)
        at = rng.randrange(len(out)) if out else 0
        if how == 0 and out:
            out[at] ^= 1 << rng.randrange(8)
        elif how == 1 and out:
            out[at] = rng.choice((0, 1, 0x7F, 0x80, 0xFF))
        elif how == 2:
            del out[at:at + rng.randint(1, 16)]
        elif how == 3:
            out[at:at] = rng.randbytes(rng.randint(1, 16))
        else:
            # A length field is eight bytes; these are the values that overflow one.
            out[at:at + 8] = struct.pack("<Q", rng.choice((0, 1, 1 << 31, 1 << 62, (1 << 64) - 1)))
    return bytes(out)


def manifest(rng: random.Random) -> bytes:
    """A tensor payload that is right, for a mutation to make wrong."""
    head = bytearray(struct.pack("<H", rng.randint(0, 3)))
    sizes = []
    for i in range(head[0]):
        code = rng.choice(list(wire._RAW_DTYPES))
        dims = tuple(rng.randint(0, 5) for _ in range(rng.randint(0, 3)))
        name = f"t{i}".encode()
        head += struct.pack("<BBB", len(name), code, len(dims)) + name
        head += struct.pack(f"<{len(dims)}Q", *dims)
        count = 1
        for d in dims:
            count *= d
        sizes.append(count * {4: 8, 5: 8, 1: 4, 6: 4, 2: 2, 3: 2, 7: 2}.get(code, 1))
    out = bytearray(head)
    for size in sizes:
        out += bytes(-len(out) % wire.RAW_ALIGN)
        out += rng.randbytes(size)
    return bytes(out)


def test_no_frame_makes_the_reader_raise_anything_but_a_wire_error():
    rng = random.Random(0xD5C9)
    read = refused = 0
    for i in range(ROUNDS):
        valid = frame(rng.choice((1, 2, 4, 9)), rng.randbytes(rng.randint(0, 300)))
        sent = valid if i % 4 == 0 else mutated(valid, rng)
        if i % 7 == 0:
            sent = rng.randbytes(rng.randint(0, 40))
        try:
            kind, payload = wire.recv_frame(Peer(sent, rng), max_frame=LIMIT)
        except wire.WireError:
            refused += 1
            continue
        except Exception as exc:
            raise AssertionError(f"round {i}: {exc!r} from {sent.hex()}") from exc
        read += 1
        # Only what was sealed is ever handed on, and never more than the bound.
        assert len(payload) <= LIMIT
        assert wire._checksum(kind, payload) == struct.unpack_from("!QBI", sent)[2]
    assert read > ROUNDS // 8 and refused > ROUNDS // 4, (read, refused)


def test_a_length_is_refused_before_it_is_an_allocation():
    """Sixteen exabytes announced, thirteen bytes sent: refused on the header."""
    for size in (LIMIT + 1, 1 << 40, (1 << 64) - 1):
        with pytest.raises(wire.FrameTooLarge):
            wire.recv_frame(Peer(struct.pack("!QBI", size, 4, 0), random.Random(1)), max_frame=LIMIT)


def test_no_json_frame_makes_the_decoder_raise_anything_but_a_wire_error():
    rng = random.Random(0x150B)
    valid = json.dumps({"event": "ready", "step": 12, "names": ["a", "b"], "x": 1.5}).encode()
    for i in range(ROUNDS):
        sent = bytearray(mutated(valid, rng))
        try:
            wire.decode_payload(wire.KIND_JSON, sent)
        except wire.WireError:
            pass
        except Exception as exc:
            raise AssertionError(f"round {i}: {exc!r} from {bytes(sent)!r}") from exc


def test_no_manifest_makes_the_decoder_raise_anything_but_a_wire_error():
    pytest.importorskip("torch")
    rng = random.Random(0x4A77)
    read = 0
    for i in range(ROUNDS):
        valid = manifest(rng)
        sent = valid if i % 5 == 0 else mutated(valid, rng)
        try:
            out = wire.decode_raw(bytearray(sent))
        except wire.WireError:
            continue
        except Exception as exc:
            raise AssertionError(f"round {i}: {exc!r} from {sent.hex()}") from exc
        read += 1
        # Every tensor handed back lies inside the bytes that arrived.
        assert sum(t.numel() * t.element_size() for t in out.values()) <= len(sent)
    assert read > ROUNDS // 8, read
