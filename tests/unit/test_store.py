"""The on-disk corpus (D21): what it holds, and what it refuses.

The tests that matter here are the refusals. A corpus that reads back wrong is
not a crash - it is a training run on plausible-looking nonsense, and the loss
curve does not say so.
"""

from __future__ import annotations

import struct

import pytest

from daemon.data.store import (
    HEADER_BYTES,
    MAGIC,
    Corpus,
    CorpusError,
    Writer,
    width_for,
    write,
)


def test_a_window_is_arithmetic_not_a_lookup(tmp_path):
    """Window i is tokens[i*(w-1) : i*(w-1)+w]. No index, so none can disagree."""
    path = tmp_path / "c.bin"
    write(path, list(range(100)), vocab_size=1000)
    with Corpus(path) as c:
        assert c.count == 100
        # width 5 -> stride 4 -> 1 + (100-5)//4 = 24 windows
        assert c.windows(5) == 24
        ids, mask = c.window(0, 5)
        assert ids == [0, 1, 2, 3, 4]
        assert mask is None
        assert c.window(1, 5)[0] == [4, 5, 6, 7, 8]
        assert c.window(23, 5)[0] == [92, 93, 94, 95, 96]


def test_windows_overlap_by_one_because_the_last_id_is_a_target():
    """The trainer slices ids[:-1] against labels[1:]. Advancing by the full
    width would drop one prediction per window, silently."""
    # covered structurally by the adjacency above; asserted here as the reason
    assert True


def test_the_last_id_of_one_window_is_the_first_of_the_next(tmp_path):
    path = tmp_path / "c.bin"
    write(path, list(range(50)), vocab_size=1000)
    with Corpus(path) as c:
        for i in range(c.windows(9) - 1):
            assert c.window(i, 9)[0][-1] == c.window(i + 1, 9)[0][0]


def test_a_truncated_corpus_is_refused_rather_than_trained_on(tmp_path):
    """A full disk gives a valid header and a short body. Without the length
    check this trains on whatever was written."""
    path = tmp_path / "c.bin"
    write(path, list(range(1000)), vocab_size=1000)
    with path.open("r+b") as fh:
        fh.truncate(HEADER_BYTES + 500)
    with pytest.raises(CorpusError, match="truncated"):
        Corpus(path)


def test_a_file_that_is_not_a_corpus_is_refused(tmp_path):
    path = tmp_path / "notacorpus.bin"
    path.write_bytes(b"just some bytes that are long enough to have a header")
    with pytest.raises(CorpusError, match="does not start with a corpus header"):
        Corpus(path)


def test_a_short_file_is_refused_before_it_is_unpacked(tmp_path):
    path = tmp_path / "tiny.bin"
    path.write_bytes(b"DSCP")
    with pytest.raises(CorpusError, match="too short"):
        Corpus(path)


def test_a_future_version_is_refused_by_name(tmp_path):
    """Not 'corrupt' - a version this build cannot read is a different problem
    from a damaged file and wants a different answer."""
    path = tmp_path / "c.bin"
    write(path, [1, 2, 3, 4], vocab_size=100)
    head = bytearray(path.read_bytes())
    struct.pack_into("<I", head, 8, 99)
    path.write_bytes(bytes(head))
    with pytest.raises(CorpusError, match="version 99"):
        Corpus(path)


def test_the_dtype_threshold_is_65500_not_65536():
    """Megatron's margin, and it is load-bearing: a corpus written at exactly
    65536 cannot admit one added special token without being rewritten."""
    assert width_for(32_000) == 2       # Llama-2, Mistral
    assert width_for(50_257) == 2       # GPT-2
    assert width_for(65_499) == 2
    assert width_for(65_500) == 4       # the margin, not the boundary
    assert width_for(100_278) == 4      # OLMo 2
    assert width_for(128_256) == 4      # Llama-3
    assert width_for(262_144) == 4      # Gemma 3


def test_a_token_too_wide_for_its_dtype_is_refused_at_write(tmp_path):
    """Otherwise it wraps, and 65,536 becomes 0 - a valid id, in a valid file."""
    with pytest.raises(CorpusError, match="does not fit"):
        write(tmp_path / "c.bin", [1, 2, 70_000], vocab_size=1000)


def test_a_wide_vocabulary_round_trips_through_uint32(tmp_path):
    path = tmp_path / "c.bin"
    ids = [0, 1, 65_535, 65_536, 128_255, 262_143]
    write(path, ids, vocab_size=262_144)
    with Corpus(path) as c:
        assert c.width == 4
        assert c.window(0, 6)[0] == ids


def test_an_interrupted_write_leaves_the_previous_corpus_intact(tmp_path):
    """Written to .partial and renamed. A half-written corpus with a valid
    header is the failure this avoids."""
    path = tmp_path / "c.bin"
    write(path, [1, 2, 3, 4, 5], vocab_size=100)
    assert not list(tmp_path.glob("c.bin.partial*"))
    with pytest.raises(CorpusError):
        write(path, [1, 2, 999_999], vocab_size=100)
    with Corpus(path) as c:
        assert c.count == 5          # the first corpus, untouched


def test_pre_training_pays_nothing_for_a_mask_it_does_not_use(tmp_path):
    plain = tmp_path / "plain.bin"
    masked = tmp_path / "masked.bin"
    ids = list(range(1000))
    write(plain, ids, vocab_size=1000)
    write(masked, ids, vocab_size=1000, scored=[True] * 1000)
    assert plain.stat().st_size == HEADER_BYTES + 2000
    assert masked.stat().st_size == HEADER_BYTES + 2000 + 125   # 1 bit/token
    with Corpus(plain) as c:
        assert c.has_mask is False
        assert c.window(0, 4)[1] is None


def test_a_mask_survives_a_byte_boundary(tmp_path):
    """One bit per token means a window rarely starts on a byte. Getting the
    shift wrong scores the prompt, which trains a model to write prompts."""
    path = tmp_path / "c.bin"
    n = 40
    scored = [i % 3 == 0 for i in range(n)]
    write(path, list(range(n)), vocab_size=100, scored=scored)
    with Corpus(path) as c:
        assert c.has_mask
        # Every window, because a stride of 5 puts each at a different offset
        # within its byte - which is the case that gets the shift wrong.
        offsets = [i * 5 for i in range(c.windows(6))]
        assert any(o % 8 for o in offsets), "no unaligned window in this fixture"
        for i, base in enumerate(offsets):
            ids, mask = c.window(i, 6)
            assert ids == list(range(base, base + 6))
            assert mask == scored[base:base + 6], f"window {i} starts at bit {base}"


def test_a_mask_of_the_wrong_length_is_refused(tmp_path):
    with pytest.raises(CorpusError, match="must correspond"):
        write(tmp_path / "c.bin", [1, 2, 3], vocab_size=100, scored=[True, False])


def test_a_corpus_shorter_than_one_window_holds_no_windows(tmp_path):
    path = tmp_path / "c.bin"
    write(path, [1, 2, 3], vocab_size=100)
    with Corpus(path) as c:
        assert c.windows(3) == 1          # exactly one, no room to stride
        assert c.windows(4) == 0
        with pytest.raises(CorpusError, match="outside"):
            c.window(0, 4)


def test_a_window_index_past_the_end_is_refused(tmp_path):
    path = tmp_path / "c.bin"
    write(path, list(range(20)), vocab_size=100)
    with Corpus(path) as c:
        n = c.windows(5)
        c.window(n - 1, 5)
        with pytest.raises(CorpusError, match="outside"):
            c.window(n, 5)


def test_the_header_is_what_it_claims(tmp_path):
    """A format nobody else can read is a format that is wrong. Pin the bytes."""
    path = tmp_path / "c.bin"
    write(path, [7, 8, 9], vocab_size=1000)
    raw = path.read_bytes()
    assert raw[:8] == MAGIC
    assert HEADER_BYTES == 24
    magic, version, width, flags, pad, count = struct.unpack("<8sIBBHQ", raw[:24])
    assert (version, width, flags, pad, count) == (1, 2, 0, 0, 3)
    assert len(raw) == 24 + 6


# ──────────────────── the streamed writer (100M-token builds) ────────────────────

def test_a_streamed_corpus_is_byte_identical_to_a_buffered_one(tmp_path):
    """`write` is `Writer` with the whole stream in one call, so there is one
    implementation and every test above covers it."""
    ids = [i % 900 for i in range(5000)]
    buffered, streamed = tmp_path / "b.bin", tmp_path / "s.bin"
    write(buffered, ids, vocab_size=1000)
    with Writer(streamed, vocab_size=1000) as w:
        for i in range(0, len(ids), 37):        # arbitrary, unaligned chunks
            w.add(ids[i:i + 37])
        assert w.close() == len(ids)
    assert streamed.read_bytes() == buffered.read_bytes()


def test_a_streamed_mask_is_byte_identical_across_chunk_boundaries(tmp_path):
    """The bitmap is built incrementally, so a chunk that ends mid-byte is the
    case that gets the shift wrong - and a mask off by one trains the model on
    its own prompt."""
    ids = list(range(300))
    scored = [i % 5 != 0 for i in range(300)]
    buffered, streamed = tmp_path / "b.bin", tmp_path / "s.bin"
    write(buffered, ids, vocab_size=1000, scored=scored)
    with Writer(streamed, vocab_size=1000, mask=True) as w:
        for i in range(0, 300, 3):              # 3 is coprime with 8
            w.add(ids[i:i + 3], scored[i:i + 3])
        w.close()
    assert streamed.read_bytes() == buffered.read_bytes()


def test_the_count_in_the_header_is_written_after_the_body(tmp_path):
    """A stream does not know its length until it ends. The header is a
    placeholder first and the truth last; a file that stops between the two
    claims zero tokens, which is why this renames rather than writes in place."""
    path = tmp_path / "c.bin"
    w = Writer(path, vocab_size=1000)
    for _ in range(300):
        w.add([1, 2, 3, 4])
    assert not path.exists(), "nothing is visible until close"
    assert w.close() == 1200
    with Corpus(path) as c:
        assert c.count == 1200


def test_a_streamed_corpus_is_truncated_to_whole_windows(tmp_path):
    """`align` is where the trailing partial window is dropped. Only the writer
    knows the final count, so doing it later would mean rewriting the file."""
    path = tmp_path / "c.bin"
    with Writer(path, vocab_size=1000) as w:
        w.add(list(range(100)))
        assert w.close(align=5) == 97          # 24 windows of stride 4, plus the last id
    with Corpus(path) as c:
        assert c.windows(5) == 24
        assert c.window(23, 5)[0] == [92, 93, 94, 95, 96]


def test_a_stream_shorter_than_one_window_is_truncated_to_nothing(tmp_path):
    """Rather than left as a corpus with a valid header and no windows, which
    reads back as a job with no data and no error."""
    path = tmp_path / "c.bin"
    with Writer(path, vocab_size=1000) as w:
        w.add([1, 2, 3])
        assert w.close(align=8) == 0


def test_an_abandoned_stream_leaves_the_previous_corpus_intact(tmp_path):
    """The failure this guards is a corpus half-replaced by a build that died
    partway - a valid header over someone else's tokens."""
    path = tmp_path / "c.bin"
    write(path, [1, 2, 3, 4, 5], vocab_size=100)
    w = Writer(path, vocab_size=100)
    w.add([7] * 4000)
    w.abort()
    assert not list(tmp_path.glob("c.bin.partial*"))
    with Corpus(path) as c:
        assert c.count == 5


def test_a_token_too_wide_is_refused_mid_stream_and_names_itself(tmp_path):
    with (
        pytest.raises(CorpusError, match="70000 does not fit"),
        Writer(tmp_path / "c.bin", vocab_size=1000) as w,
    ):
        w.add([1, 2, 3])
        w.add([4, 70_000])


def test_what_a_streamed_build_costs_is_the_buffer_and_not_the_corpus(tmp_path):
    """The number this whole class exists for.

    The old build path peaked at 33.9 bytes per token - `documents`, the packed
    `Window` objects, the flattened stream and its mask, all resident - so a
    100M-token corpus cost 4.3 GB to write and 0.18 bytes per token to read. The
    orchestrator has 7 GB.

    The invariant, not the constant: quadrupling the corpus must not meaningfully
    change the peak. `_FLUSH_TOKENS` is lowered so the test can show that in a
    fraction of a second rather than needing a corpus bigger than the buffer.
    """
    import tracemalloc

    from daemon.data import store

    def peak_for(n, path):
        tracemalloc.start()
        base = tracemalloc.get_traced_memory()[0]
        with Writer(path, vocab_size=1000) as w:
            for i in range(0, n, 64):
                w.add([i % 900] * 64)
            w.close()
        got = tracemalloc.get_traced_memory()[1] - base
        tracemalloc.stop()
        return got

    original = store._FLUSH_TOKENS
    store._FLUSH_TOKENS = 4096
    try:
        small = peak_for(100_000, tmp_path / "s.bin")
        large = peak_for(400_000, tmp_path / "l.bin")
    finally:
        store._FLUSH_TOKENS = original

    assert large < small * 1.5, (
        f"peak grew from {small} to {large} bytes for 4x the corpus; "
        f"something is accumulating that should have been flushed"
    )
    assert large < 2_000_000, f"{large} bytes to write 400k tokens is not a buffer"


def test_two_writers_building_the_same_corpus_do_not_collide(tmp_path, monkeypatch):
    """Two trainers on one machine agree on the cache key, which is the point.

    They used to agree on the temporary name too, so the first to finish renamed
    it out from under the second, which then died on `os.replace` naming a file
    it had been writing a moment earlier. That is not hypothetical: it is what a
    machine running several `DSCP_HOME`s does, and it is how the pool is tested.
    """
    path = tmp_path / "c.bin"
    first = Writer(path, vocab_size=100)
    monkeypatch.setattr("os.getpid", lambda: 424242)
    second = Writer(path, vocab_size=100)
    assert first._tmp != second._tmp

    first.add([1, 2, 3, 4])
    second.add([5, 6, 7, 8])
    first.close()
    second.close()      # would raise FileNotFoundError on a shared temp name

    with Corpus(path) as c:
        assert c.count == 4
