#!/usr/bin/env python3
"""What sealing the data plane would cost, measured before it is built (4.15).

    uv run scripts/ops/bench_seal.py [--mb 64] [--seconds 2]

The data plane carries activations between stages in the clear. Sealing each
frame with an AEAD closes that, and costs a pass over every byte at both ends.
Whether that is the default or an option is decided the way int8 boundaries
were (D32): by what it costs against the link it rides on. A gigabit cable
moves 125 MB/s, so a cipher far above that is free and one near it is not.

Measures, on one core of this machine, with the `cryptography` library:

- **seal** and **open** throughput of ChaCha20-Poly1305 and AES-256-GCM over
  frames of the sizes the wire sends: a 4 KiB hop (one position's activation
  at inference), a 4 MiB training activation, a 64 MiB adapter.
- the per-frame overhead on the small frame, which is what a decoded token
  pays twice a hop.
- CRC-32 over the same bytes, which the frame already pays, as the scale.

It measures the cipher, not a link: nothing here touches a socket.
"""

from __future__ import annotations

import argparse
import os
import platform
import time
import zlib

SIZES = (("4 KiB hop", 4 << 10), ("4 MiB activation", 4 << 20), ("64 MiB adapter", 64 << 20))
GIGABIT_MB_S = 125.0


def rate(fn, size: int, seconds: float) -> tuple[float, float]:
    """MB/s and microseconds per call, over at least `seconds`."""
    calls = 0
    start = time.perf_counter()
    while True:
        fn()
        calls += 1
        spent = time.perf_counter() - start
        if spent >= seconds:
            return calls * size / 1e6 / spent, spent / calls * 1e6


def main() -> None:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mb", type=int, default=64, help="largest frame, in MiB")
    ap.add_argument("--seconds", type=float, default=2.0)
    args = ap.parse_args()

    flags = ""
    try:
        with open("/proc/cpuinfo") as fh:
            flags = next((line for line in fh if line.startswith("flags")), "")
    except OSError:
        pass
    print(f"machine : {platform.processor() or platform.machine()}, "
          f"AES-NI {'yes' if ' aes ' in flags + ' ' else 'not reported'}")
    print(f"scale   : a gigabit link carries {GIGABIT_MB_S:.0f} MB/s\n")
    print(f"{'frame':<18}{'what':<28}{'MB/s':>10}{'us/frame':>12}{'x gigabit':>11}")

    ciphers = (("ChaCha20-Poly1305", ChaCha20Poly1305(os.urandom(32))),
               ("AES-256-GCM", AESGCM(os.urandom(32))))
    nonce = os.urandom(12)
    for label, size in SIZES:
        size = min(size, args.mb << 20)
        data = os.urandom(size)
        mb, us = rate(lambda d=data: zlib.crc32(d), size, args.seconds / 2)
        print(f"{label:<18}{'CRC-32 (paid today)':<28}{mb:>10.0f}{us:>12.1f}{mb / GIGABIT_MB_S:>11.1f}")
        for name, aead in ciphers:
            sealed = aead.encrypt(nonce, data, None)
            mb, us = rate(lambda a=aead, d=data: a.encrypt(nonce, d, None), size, args.seconds)
            print(f"{'':<18}{name + ' seal':<28}{mb:>10.0f}{us:>12.1f}{mb / GIGABIT_MB_S:>11.1f}")
            mb, us = rate(lambda a=aead, s=sealed: a.decrypt(nonce, s, None), size, args.seconds)
            print(f"{'':<18}{name + ' open':<28}{mb:>10.0f}{us:>12.1f}{mb / GIGABIT_MB_S:>11.1f}")
        print()


if __name__ == "__main__":
    main()
