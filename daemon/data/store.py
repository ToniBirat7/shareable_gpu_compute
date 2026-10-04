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

## Written as it is produced, not after it is assembled

The read path was the point of this module and the write path was not: `write`
takes the finished stream as a `list[int]`, which is the representation the file
exists to replace. `Writer` streams, and the difference is 33.9 bytes per token
against a few megabytes flat.

## The mask is a bitmap, and usually absent

Instruction tuning scores only the completion, so it needs one bit per token.
Pre-training scores everything and needs none. A parallel `labels` array would
double the file for the workload that does not use it; a bitmap costs 1/16th of a
uint16 stream and is omitted entirely when every token is scored.
"""

from __future__ import annotations

import os
import struct
from array import array
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

# "DSCP tokens", version 1. Eight bytes so the header stays 8-aligned.
MAGIC = b"DSCPTOK\x00"
VERSION = 1

HEADER = struct.Struct("<8sIBBHQ")  # magic, version, width, flags, pad, count
HEADER_BYTES = HEADER.size  # 24

# "DSCP span": some of a corpus's windows, each stored whole. Not a corpus under
# another name: a corpus's windows share an id with their neighbour, and the
# windows of a span are not neighbours.
SPAN_MAGIC = b"DSCPSPN\x00"
# magic, version, token width, flags, pad, then: windows, ids per window, the
# windows of the corpus it was cut from, the position of its first window, the
# epoch that position is in, and how many windows at the end are the same
# positions an epoch later.
SPAN_HEADER = struct.Struct("<8sIBBHQQQQQQ")
# A span of windows that are not a run of positions: the held-out set.
NO_POSITION = (1 << 64) - 1

# Megatron's threshold, and it is deliberately not 65536: a corpus written at the
# exact boundary cannot admit a single added special token without being rewritten.
UINT16_MAX_VOCAB = 65_500

FLAG_MASK = 1 << 0

# Tokens buffered before a write. This, and not the corpus size, is what a
# streamed build costs in memory.
_FLUSH_TOKENS = 1 << 20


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


class Writer:
    """A corpus written as it is produced, rather than after it is assembled.

    `write` below needs the finished stream as a `list[int]`, which is the
    representation this module exists to avoid. Measured on realistic ids, the
    old build path peaked at **33.9 bytes per token** for the packing and
    flattening - the `Window` objects, then the flat stream, then its mask - on
    top of the 8.7 the tokenised documents cost the caller. That is **4.3 GB to
    write** a 100M-token corpus and 0.18 bytes per token to read it back. The
    orchestrator has 7 GB. The asymmetry, not the disk, was the ceiling on how
    much data a run could have.

    Here the ceiling is the flush buffer: `_FLUSH_TOKENS` ids, a few megabytes,
    whatever the corpus size. Measured end to end through `prepare`, a 4M-token
    corpus peaks at **2.4 MB**, and a 100M-token one peaks at the same 2.4 MB.

    **The header is written twice.** It carries the token count, and a stream
    does not know its count until it ends, so the file opens with a placeholder
    and closes by seeking back and writing the truth. That is why this writes to
    `.partial` and renames, exactly as `write` does: a file that fails between
    the two headers claims zero tokens, and a reader would believe it.

    **Whether there is a mask is decided before the first token**, not inferred
    from whether one turned up. Inferring it would mean an instruction corpus
    whose records all happen to have empty prompts silently loses its mask
    column, and it would make the flag depend on data the writer has not seen
    yet - which a streaming writer cannot do.
    """

    def __init__(self, path: Path, *, vocab_size: int, mask: bool = False):
        self.path = path
        self.width = width_for(vocab_size)
        self.count = 0
        self._code = _typecode(self.width)
        self._buf = array(self._code)
        self._bits = bytearray() if mask else None
        path.parent.mkdir(parents=True, exist_ok=True)
        # `.partial-<pid>`, not `.partial`. Two trainers on one machine building
        # the same corpus is not hypothetical - it is how a machine with several
        # `DSCP_HOME`s runs, and it is how this pool is tested. They agree on the
        # cache key, because agreeing on it is the point, so they agreed on the
        # temporary name too: the first to finish renamed it out from under the
        # others, which died on `os.replace` with `FileNotFoundError` naming a
        # file they had been writing a moment earlier. The pid suffix is the same
        # answer `provision` already uses for `.staging-<pid>`.
        self._tmp = path.with_suffix(path.suffix + f".partial-{os.getpid()}")
        self._fh: BinaryIO | None = self._tmp.open("wb")
        self._fh.write(HEADER.pack(MAGIC, VERSION, self.width, 0, 0, 0))

    def add(self, tokens: Sequence[int], scored: Sequence[bool] | None = None) -> None:
        """Append tokens, and their score bits if this corpus carries a mask."""
        if self._fh is None:
            raise CorpusError(f"{self.path} is already closed")
        if scored is not None and len(scored) != len(tokens):
            raise CorpusError(
                f"{len(scored)} mask bits for {len(tokens)} tokens; "
                f"they must correspond"
            )
        try:
            # `array` range-checks at C speed. The alternative is a Python loop
            # over every token in the corpus, which at 100M tokens is minutes.
            self._buf.extend(array(self._code, tokens))
        except (OverflowError, ValueError, TypeError) as exc:
            limit = 1 << (8 * self.width)
            bad = next((t for t in tokens if not 0 <= t < limit), None)
            raise CorpusError(
                f"token id {bad} does not fit in {self.width} bytes"
            ) from exc
        if self._bits is not None:
            self._extend_bits(scored, len(tokens))
        self.count += len(tokens)
        if len(self._buf) >= _FLUSH_TOKENS:
            self._flush()

    def _extend_bits(self, scored: Sequence[bool] | None, n: int) -> None:
        assert self._bits is not None
        base = self.count
        self._bits.extend(bytes((base + n + 7) // 8 - len(self._bits)))
        if scored is None:
            scored = [True] * n
        for i, bit in enumerate(scored):
            if bit:
                at = base + i
                self._bits[at >> 3] |= 1 << (at & 7)

    def _flush(self) -> None:
        assert self._fh is not None
        if self._buf:
            self._buf.tofile(self._fh)
            del self._buf[:]

    def close(self, *, align: int = 0) -> int:
        """Finish the file and return the token count it holds.

        `align` is a window width: the stream is truncated to the largest whole
        number of windows, which is `pack`'s rule that a trailing partial window
        is dropped rather than padded. Done here because the writer is the only
        thing that knows the final count, and doing it afterwards would mean
        rewriting the file.
        """
        if self._fh is None:
            return self.count
        self._flush()
        keep = self.count
        if align:
            if align < 2:
                raise CorpusError(f"a window needs at least 2 ids, got {align}")
            stride = align - 1
            keep = 0 if self.count < align else (self.count - align) // stride * stride + align
        body = HEADER_BYTES + keep * self.width
        self._fh.truncate(body)
        self._fh.seek(body)
        if self._bits is not None:
            self._fh.write(bytes(self._bits[: (keep + 7) // 8]))
        self._fh.seek(0)
        flags = FLAG_MASK if self._bits is not None else 0
        self._fh.write(HEADER.pack(MAGIC, VERSION, self.width, flags, 0, keep))
        self._fh.close()
        self._fh = None
        self._tmp.replace(self.path)
        self.count = keep
        return keep

    def abort(self) -> None:
        """Drop the partial file. Any previous corpus at `path` is untouched."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._tmp.unlink(missing_ok=True)

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, exc: object, *rest: object) -> None:
        if exc is not None:
            self.abort()


def write(
    path: Path, tokens: list[int], *, vocab_size: int, scored: list[bool] | None = None
) -> int:
    """Write a packed token stream. Returns the token count.

    `tokens` is already packed and EOS-separated - this module does not know what
    a document is, which is the point. `scored` is per-token and omitted for
    pre-training, where every token is a target.

    Kept for callers that already hold the whole stream - tests, and a corpus
    small enough that it does not matter. `Writer` is the path a real corpus
    takes.
    """
    writer = Writer(path, vocab_size=vocab_size, mask=scored is not None)
    try:
        writer.add(tokens, scored)
        return writer.close()
    except BaseException:
        writer.abort()
        raise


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

    def raw(self, index: int, width: int) -> bytes:
        """One window's ids as they are on disk, for a span cut from this corpus."""
        total = self.windows(width)
        if not 0 <= index < total:
            raise CorpusError(f"window {index} is outside the {total} this corpus holds")
        self._fh.seek(HEADER_BYTES + index * (width - 1) * self.width)
        return self._fh.read(width * self.width)

    def scored(self, index: int, width: int) -> list[bool] | None:
        """One window's score mask, or None when every token is scored."""
        return self._mask(index * (width - 1), width) if self.has_mask else None

    def _mask(self, start: int, width: int) -> list[bool]:
        first, last = start >> 3, (start + width - 1) >> 3
        self._fh.seek(self._mask_at + first)
        raw = self._fh.read(last - first + 1)
        base = first << 3
        return [
            bool(raw[(start + i - base) >> 3] & (1 << ((start + i) & 7)))
            for i in range(width)
        ]


def cut(
    corpus: Corpus, windows: Sequence[int], width: int, *,
    start: int = NO_POSITION, epoch: int = 0, wrap: int = 0,
) -> bytes:
    """A span: these windows of a corpus, whole, in the order given.

    Built in memory because a span is what one machine trains on between two
    syncs - hundreds of windows - and the caller refuses one that is not.
    """
    flags = FLAG_MASK if corpus.has_mask else 0
    out = bytearray(SPAN_HEADER.pack(
        SPAN_MAGIC, VERSION, corpus.width, flags, 0,
        len(windows), width, corpus.windows(width), start, epoch, wrap,
    ))
    for wid in windows:
        out += corpus.raw(wid, width)
    if corpus.has_mask:
        bits = bytearray((len(windows) * width + 7) // 8)
        at = 0
        for wid in windows:
            for scored in corpus.scored(wid, width) or ():
                if scored:
                    bits[at >> 3] |= 1 << (at & 7)
                at += 1
        out += bits
    return bytes(out)


class Span:
    """Some of a corpus's windows on disk, read as `Corpus` reads all of them."""

    def __init__(self, path: Path):
        self.path = path
        self._fh: BinaryIO = path.open("rb")
        head = self._fh.read(SPAN_HEADER.size)
        if len(head) < SPAN_HEADER.size:
            raise CorpusError(f"{path} is {len(head)} bytes; too short to be a span")
        (magic, version, token, flags, _, count, width, total, start, epoch,
         wrap) = SPAN_HEADER.unpack(head)
        if magic != SPAN_MAGIC or version != VERSION:
            raise CorpusError(f"{path} is not a span this build reads")
        self.windows: int = count
        self.width: int = width
        self.total: int = total
        self.start: int = start
        self.epoch: int = epoch
        self.wrap: int = wrap
        self.has_mask = bool(flags & FLAG_MASK)
        self._token: int = token
        self._code = _typecode(token)
        self._mask_at = SPAN_HEADER.size + count * width * token
        want = self._mask_at + ((count * width + 7) // 8 if self.has_mask else 0)
        got = path.stat().st_size
        if wrap > count or got != want:
            raise CorpusError(
                f"{path} declares {count} windows of {width} ({want} bytes) but is "
                f"{got} bytes; it is truncated or was written by a different build"
            )

    def close(self) -> None:
        self._fh.close()

    def holds(self, position: int, epoch: int) -> int | None:
        """Which of its windows is this position of this epoch, if any."""
        if self.start == NO_POSITION:
            return None
        at = position - self.start
        own = self.windows - self.wrap
        if epoch == self.epoch and 0 <= at < own:
            return at
        if epoch == self.epoch + 1 and 0 <= at < self.wrap:
            return own + at
        return None

    def window(self, index: int) -> tuple[list[int], list[bool] | None]:
        if not 0 <= index < self.windows:
            raise CorpusError(f"window {index} is outside the {self.windows} this span holds")
        self._fh.seek(SPAN_HEADER.size + index * self.width * self._token)
        buf = array(self._code)
        buf.fromfile(self._fh, self.width)
        if not self.has_mask:
            return buf.tolist(), None
        first = index * self.width
        self._fh.seek(self._mask_at + (first >> 3))
        raw = self._fh.read(((first + self.width - 1) >> 3) - (first >> 3) + 1)
        base = (first >> 3) << 3
        return buf.tolist(), [
            bool(raw[(first + i - base) >> 3] & (1 << ((first + i) & 7)))
            for i in range(self.width)
        ]
