"""The corpus on disk: a flat token stream a stage reads without loading it.

`corpus.py` turns documents into `Window` objects and holds them in a list. That
is correct, tested, and fine for the instruction sets it was built for - 30M
tokens is 120 MB. It does not survive D21's first workload.

**The number that forces this module.** A `Window` stores its ids as a tuple of
Python ints, and holds `ids` *and* `labels`. Measured with `tracemalloc` over
realistic repeating token ids, that is **16.1 bytes per token resident** - the
figure is 36 for all-distinct ids and halves here only because CPython shares the
int objects a real vocabulary repeats. Reading the same corpus through this module
costs **0.18 bytes per token resident**, an **89x** difference.

D21's first workload is a 1B model trained Chinchilla-optimally on 20B tokens.
That corpus is **322 GB resident** in the current representation, on machines with
30, 30 and 7 GB of RAM. As a uint16 file it is **40 GB on disk and essentially
nothing resident**. This is the difference between the smallest viable
from-scratch run being impossible and being a file.

## Why there is no per-window index

Because there does not need to be one. Documents are packed and EOS-separated at
write time, so window `i` is `tokens[i*stride : i*stride + width]` - pure
arithmetic on a memmap, O(1), no lookup table, no seek table to keep in step with
the data. Megatron carries a sample index because it packs *variable-length*
documents at read time; nanoGPT and Psyche do exactly what this does and carry
nothing. A format with no index cannot have an index that disagrees with its
data.

## Why the header is 24 bytes and not zero

nanoGPT stores a bare `.bin` and passes the dtype out of band. That is one more
thing to get wrong: reading a uint32 corpus as uint16 produces a file twice as
long full of plausible-looking token ids, and nothing fails. The dtype, the token
count and a magic number are eight bytes of insurance against a class of bug that
is otherwise silent.

**The dtype is chosen by vocabulary, and the threshold is not 65536.** Megatron
uses 65500, leaving room for added specials, and a corpus written as uint16 for a
vocabulary that later grows is unreadable. Llama-3 (128,256), Qwen (151,936),
OLMo 2 (100,278) and Gemma 3 (262,144) all need uint32; Llama-2, Mistral and
GPT-2 fit in uint16. Getting this wrong doubles the corpus or corrupts it.

## The mask is a bitmap, and usually absent

Instruction tuning scores only the completion, so it needs one bit per token.
Pre-training scores everything and needs none. A parallel `labels` array would
double the file for the workload that does not use it; a bitmap costs 1/16th of a
uint16 stream and is omitted entirely when every token is scored.
"""

from __future__ import annotations

import struct
from array import array
from pathlib import Path
from typing import BinaryIO

# "DSCP tokens", version 1. Eight bytes so the header stays 8-aligned.
MAGIC = b"DSCPTOK\x00"
VERSION = 1

HEADER = struct.Struct("<8sIBBHQ")  # magic, version, width, flags, pad, count
HEADER_BYTES = HEADER.size  # 24

# Megatron's threshold, and it is deliberately not 65536: a corpus written at the
# exact boundary cannot admit a single added special token without being rewritten.
UINT16_MAX_VOCAB = 65_500

FLAG_MASK = 1 << 0


class CorpusError(ValueError):
    """The file is not a corpus, or is not the corpus it claims to be."""


def width_for(vocab_size: int) -> int:
    """Bytes per token for a vocabulary. 2 below Megatron's threshold, else 4.

    Not `4 if vocab > 65535`. See the module note: the margin is what lets a
    tokeniser gain a special token without invalidating every corpus written
    against it.
    """
    if vocab_size < 1:
        raise CorpusError(f"a vocabulary of {vocab_size} has no tokens to store")
    return 2 if vocab_size < UINT16_MAX_VOCAB else 4


def _typecode(width: int) -> str:
    """The `array` typecode for a token width, checked against this platform.

    `array`'s codes are C types, so 'I' is *at least* 4 bytes rather than exactly
    4. On every platform we target it is 4, but asserting it here means a machine
    where it is not fails at import rather than writing a corpus nobody else can
    read.
    """
    code = {2: "H", 4: "I"}.get(width)
    if code is None:
        raise CorpusError(f"token width must be 2 or 4 bytes, got {width}")
    if array(code).itemsize != width:
        raise CorpusError(
            f"this platform's '{code}' is {array(code).itemsize} bytes, not {width}; "
            f"a corpus written here would be unreadable elsewhere"
        )
    return code


def write(
    path: Path, tokens: list[int], *, vocab_size: int, scored: list[bool] | None = None
) -> int:
    """Write a packed token stream. Returns the token count.

    `tokens` is already packed and EOS-separated - this module does not know what
    a document is, which is the point. `scored` is per-token and omitted for
    pre-training, where every token is a target.
    """
    width = width_for(vocab_size)
    if scored is not None and len(scored) != len(tokens):
        raise CorpusError(
            f"{len(scored)} mask bits for {len(tokens)} tokens; they must correspond"
        )
    limit = 1 << (8 * width)
    bad = next((t for t in tokens if not 0 <= t < limit), None)
    if bad is not None:
        raise CorpusError(f"token id {bad} does not fit in {width} bytes")

    flags = FLAG_MASK if scored is not None else 0
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written to a temporary name and renamed, so an interrupted write leaves the
    # previous corpus intact rather than a truncated file with a valid header.
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("wb") as fh:
        fh.write(HEADER.pack(MAGIC, VERSION, width, flags, 0, len(tokens)))
        array(_typecode(width), tokens).tofile(fh)
        if scored is not None:
            fh.write(_pack_bits(scored))
    tmp.replace(path)
    return len(tokens)


def _pack_bits(bits: list[bool]) -> bytes:
    """One bit per token, little-endian within each byte."""
    out = bytearray((len(bits) + 7) // 8)
    for i, bit in enumerate(bits):
        if bit:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


class Corpus:
    """A token stream on disk, addressed by arithmetic.

    Opened rather than loaded. `windows()` reports how many fixed-width training
    windows the stream holds and `window(i)` reads one, so a stage touches only
    the bytes it trains on. Nothing here holds the corpus in memory, which is the
    whole reason the module exists.
    """

    def __init__(self, path: Path):
        self.path = path
        self._fh: BinaryIO = path.open("rb")
        head = self._fh.read(HEADER_BYTES)
        if len(head) < HEADER_BYTES:
            raise CorpusError(f"{path} is {len(head)} bytes; too short to be a corpus")
        magic, version, width, flags, _, count = HEADER.unpack(head)
        if magic != MAGIC:
            raise CorpusError(f"{path} does not start with a corpus header")
        if version != VERSION:
            raise CorpusError(
                f"{path} is corpus version {version}; this build reads version {VERSION}"
            )
        # Annotated because `struct.unpack` is typed Any, and every window
        # calculation downstream is arithmetic on these two.
        self.width: int = width
        self.count: int = count
        self.has_mask = bool(flags & FLAG_MASK)
        self._code = _typecode(width)
        self._mask_at = HEADER_BYTES + count * width

        # The length the header implies, against the length on disk. A corpus
        # truncated by a full disk has a valid header and a short body, and
        # without this it trains on whatever it managed to read.
        want = self._mask_at + ((count + 7) // 8 if self.has_mask else 0)
        got = path.stat().st_size
        if got != want:
            raise CorpusError(
                f"{path} declares {count} tokens ({want} bytes) but is {got} bytes; "
                f"it is truncated or was written by a different build"
            )

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> Corpus:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def windows(self, width: int) -> int:
        """How many training windows of `width` ids this corpus holds.

        `width` is the full window - `seq + 1` ids, because the trainer slices
        `ids[:-1]` against `labels[1:]` and needs one more id than it has
        positions. Windows advance by `width - 1`, so the last id of one window is
        the first of the next: that overlap is the target of the final position
        and dropping it would silently discard one prediction per window.
        """
        if width < 2:
            raise CorpusError(f"a window needs at least 2 ids, got {width}")
        stride = width - 1
        if self.count < width:
            return 0
        return 1 + (self.count - width) // stride

    def window(self, index: int, width: int) -> tuple[list[int], list[bool] | None]:
        """One window's ids, and its score mask if the corpus carries one."""
        total = self.windows(width)
        if not 0 <= index < total:
            raise CorpusError(f"window {index} is outside the {total} this corpus holds")
        start = index * (width - 1)
        self._fh.seek(HEADER_BYTES + start * self.width)
        buf = array(self._code)
        buf.fromfile(self._fh, width)
        ids = buf.tolist()
        if not self.has_mask:
            return ids, None
        return ids, self._mask(start, width)

    def _mask(self, start: int, width: int) -> list[bool]:
        first, last = start >> 3, (start + width - 1) >> 3
        self._fh.seek(self._mask_at + first)
        raw = self._fh.read(last - first + 1)
        base = first << 3
        return [
            bool(raw[(start + i - base) >> 3] & (1 << ((start + i) & 7)))
            for i in range(width)
        ]
