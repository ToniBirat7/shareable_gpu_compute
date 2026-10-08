#!/usr/bin/env python3
"""Coverage-guided fuzzing of what reads a stranger's bytes (4.15, Sprint T).

    uv run --with atheris scripts/ops/fuzz.py              # every target, 15 s each
    uv run --with atheris scripts/ops/fuzz.py frame 300    # one target, five minutes

`tests/unit/test_wire_fuzz.py` mutates valid inputs from a seed, which gets past
the first check; this follows coverage, which gets into the branches behind the
second and third. The property is the same one: whatever arrives, the reader
hands back a value or raises its own error (`WireError`, `PoolError`), never a
`struct.error`, an `IndexError` or a `KeyError` that takes a stage down
because of what somebody else sent.

A finding is written to `fuzz-findings/<target>-crash-<hash>` with the input
that caused it, and the run exits 1. Each target runs in a process of its own,
because libFuzzer owns the process it runs in.
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SECONDS = 15
LIMIT = 1 << 16
FINDINGS = REPO / "fuzz-findings"


class Peer:
    """A socket that says `data` in one piece, then hangs up."""

    def __init__(self, data: bytes) -> None:
        self.data = memoryview(data)
        self.at = 0

    def _take(self, n: int) -> memoryview:
        out = self.data[self.at:self.at + n]
        self.at += len(out)
        return out

    def recv(self, n: int) -> bytes:
        return bytes(self._take(n))

    def recv_into(self, buf, n: int = 0) -> int:  # noqa: ANN001 - a socket's signature
        out = self._take(n or len(buf))
        buf[:len(out)] = out
        return len(out)

    def settimeout(self, _: object) -> None:
        pass

    def gettimeout(self) -> None:
        return None


def frame(wire, kind: int, payload: bytes) -> bytes:  # noqa: ANN001
    return struct.pack("!QBI", len(payload), kind, wire._checksum(kind, payload)) + payload


def seeds(name: str) -> list[bytes]:
    """Valid inputs for each target, for coverage to start from."""
    from daemon.net import wire

    hello = json.dumps({"nonce": "0" * 32, "proof": "ab", "role": "dialler", "x25519": "00" * 32}).encode()
    return {
        "frame": [frame(wire, k, os.urandom(n)) for k, n in ((1, 0), (2, 40), (4, 300), (9, 7))],
        "json": [json.dumps({"event": "step", "step": 12, "names": ["a"], "x": 1.5}).encode()],
        "hello": [frame(wire, wire.KIND_HELLO, hello)],
        "sealed": [bytes([wire.SEALED | 4]) + os.urandom(48)],
        "link": [b"http://10.0.0.5:47615/join#dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,o=47615,"
                 b"a=10.0.0.5+2001:db8::7,t=inv1.4600.2.89913c18,s=47616"],
    }[name]


def target(name: str):  # noqa: ANN201 - a callable of bytes, per target
    """The reader under test, and the only error it may raise."""
    import atheris

    with atheris.instrument_imports():
        from daemon.models import pool
        from daemon.net import wire

    if name == "frame":
        def one(data: bytes) -> None:
            try:
                kind, payload = wire.recv_frame(Peer(data), max_frame=LIMIT)
            except wire.WireError:
                return
            assert len(payload) <= LIMIT
        return one
    if name == "json":
        def one(data: bytes) -> None:
            with contextlib.suppress(wire.WireError):
                wire.decode_payload(wire.KIND_JSON, bytearray(data))
        return one
    if name == "hello":
        def one(data: bytes) -> None:
            with contextlib.suppress(wire.WireError):
                got = wire._said(Peer(data), LIMIT)
                wire._nonce(got)
                wire._offered(got)
        return one
    if name == "sealed":
        seal = wire.Seal(bytes(32), bytes(range(32)))

        def one(data: bytes) -> None:
            if not data:
                return
            with contextlib.suppress(wire.WireError):
                seal.open(data[0], data[1:])
        return one
    if name == "link":
        def one(data: bytes) -> None:
            with contextlib.suppress(pool.PoolError):
                pool.parse_link(data.decode("utf-8", errors="replace"))
        return one
    raise SystemExit(f"no target {name}; the targets are {', '.join(TARGETS)}")


TARGETS = ("frame", "json", "hello", "sealed", "link")


def run_one(name: str, argv: list[str]) -> None:
    """Inside the child: libFuzzer on one target."""
    import atheris

    sys.path.insert(0, str(REPO))
    one = target(name)
    atheris.Setup([sys.argv[0], *argv], one)
    atheris.Fuzz()


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        run_one(sys.argv[2], sys.argv[3:])
        return 0
    names = [sys.argv[1]] if len(sys.argv) > 1 else list(TARGETS)
    seconds = int(sys.argv[2]) if len(sys.argv) > 2 else SECONDS
    sys.path.insert(0, str(REPO))
    FINDINGS.mkdir(exist_ok=True)
    failed = []
    for name in names:
        with tempfile.TemporaryDirectory(prefix=f"fuzz-{name}-") as corpus:
            for i, seed in enumerate(seeds(name)):
                Path(corpus, f"seed-{i}").write_bytes(seed)
            done = subprocess.run(
                [sys.executable, __file__, "--one", name, corpus,
                 f"-max_total_time={seconds}", f"-artifact_prefix={FINDINGS}/{name}-",
                 "-print_final_stats=1"],
                cwd=REPO, capture_output=True, text=True,
            )
        runs = next((line.split()[-1] for line in done.stderr.splitlines()
                     if line.startswith("stat::number_of_executed_units")), "?")
        print(f"  {name:<7} {runs} inputs in {seconds} s: {'ok' if done.returncode == 0 else 'FOUND'}")
        if done.returncode != 0:
            failed.append(name)
            print("\n".join(done.stderr.splitlines()[-30:]))
    if failed:
        print(f"\n  findings in {FINDINGS}: {', '.join(failed)}")
        return 1
    if not any(FINDINGS.iterdir()):
        FINDINGS.rmdir()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
