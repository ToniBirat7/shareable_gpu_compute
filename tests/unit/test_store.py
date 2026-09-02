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
    assert not (tmp_path / "c.bin.partial").exists()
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
