"""Building a corpus once, and finding it again (D21, step 1 wiring)."""

from __future__ import annotations

import json
import zlib
from types import SimpleNamespace

import pytest

from daemon.data.prepare import cache_key, held_out, prepare
from daemon.data.schedule import permute
from daemon.data.source import DatasetError, DatasetSpec
from daemon.data.store import Corpus


class FakeTokenizer:
    """Enough of a tokeniser to build a corpus. Whitespace, ids by hash."""

    name_or_path = "fake/tok"
    vocab_size = 1000
    eos_token_id = 999

    def __call__(self, text, **kw):
        # `tokenise` reads `.input_ids`, as a real tokeniser's BatchEncoding does.
        ids = [(zlib.crc32(w.encode()) % 998) + 1 for w in text.split()]
        return SimpleNamespace(input_ids=ids)


def _corpus_file(tmp_path, lines):
    uploads = tmp_path / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    (uploads / "c.jsonl").write_text(
        "\n".join(json.dumps({"text": t}) for t in lines) + "\n"
    )
    return uploads


def _spec(**kw):
    return DatasetSpec(source="file:c.jsonl", **kw)


# ───────────────────────── the cache key ─────────────────────────

def test_the_key_changes_when_anything_that_changes_the_bytes_changes():
    tok = FakeTokenizer()
    base = cache_key(_spec(), tok, 65)
    assert cache_key(_spec(), tok, 65) == base            # stable
    assert cache_key(_spec(), tok, 129) != base           # width
    assert cache_key(_spec(seed=7), tok, 65) != base      # spec

    class Renamed(FakeTokenizer):
        name_or_path = "other/tok"

    assert cache_key(_spec(), Renamed(), 65) != base      # tokeniser identity


def test_a_tokeniser_that_gains_a_token_gets_a_different_corpus():
    """It keeps its name and changes its ids. Keying on the name alone would
    reuse a corpus whose ids now mean different words."""
    tok = FakeTokenizer()
    before = cache_key(_spec(), tok, 65)

    class Grown(FakeTokenizer):
        vocab_size = 1001

    assert cache_key(_spec(), Grown(), 65) != before


# ───────────────────────── building ─────────────────────────

def test_a_corpus_is_built_once_and_reused(tmp_path):
    uploads = _corpus_file(tmp_path, [f"document number {i} " + "word " * 40
                                      for i in range(50)])
    cache = tmp_path / "corpora"
    path, stats = prepare(_spec(), FakeTokenizer(), uploads, cache, 65)
    assert path.exists()
    assert stats["windows"] > 0
    stamp = path.stat().st_mtime_ns

    again, stats2 = prepare(_spec(), FakeTokenizer(), uploads, cache, 65)
    assert again == path
    assert again.stat().st_mtime_ns == stamp, "rebuilt instead of reused"
    assert stats2["windows"] == stats["windows"]


def test_a_damaged_cached_corpus_is_rebuilt_rather_than_trusted(tmp_path):
    """The failure modes Corpus refuses are exactly what a cache accumulates."""
    uploads = _corpus_file(tmp_path, ["hello world " * 60 for _ in range(30)])
    cache = tmp_path / "corpora"
    path, first = prepare(_spec(), FakeTokenizer(), uploads, cache, 65)
    with path.open("r+b") as fh:
        fh.truncate(40)
    path2, again = prepare(_spec(), FakeTokenizer(), uploads, cache, 65)
    assert path2 == path
    assert again["windows"] == first["windows"]
    with Corpus(path) as c:
        assert c.windows(65) == first["windows"]


def test_a_corpus_smaller_than_one_window_is_refused_by_name(tmp_path):
    uploads = _corpus_file(tmp_path, ["tiny"])
    with pytest.raises(DatasetError, match="smaller than one window"):
        prepare(_spec(), FakeTokenizer(), uploads, tmp_path / "c", 4096)


def test_a_tokeniser_with_no_eos_is_refused(tmp_path):
    """Packing without a separator teaches the model documents run together."""
    uploads = _corpus_file(tmp_path, ["a b c " * 100])

    class NoEos(FakeTokenizer):
        eos_token_id = None

    with pytest.raises(DatasetError, match="eos_token_id"):
        prepare(_spec(), NoEos(), uploads, tmp_path / "c", 65)


def test_plain_text_pays_nothing_for_a_mask(tmp_path):
    """Pre-training scores every token, so the bitmap is omitted rather than
    written as all-ones."""
    uploads = _corpus_file(tmp_path, ["word " * 200 for _ in range(20)])
    path, _ = prepare(_spec(), FakeTokenizer(), uploads, tmp_path / "c", 65)
    with Corpus(path) as c:
        assert c.has_mask is False


# ───────────────────────── the holdout ─────────────────────────

def test_holdout_is_a_property_of_the_window_id_not_its_contents():
    """So the same window is held out in every group and at every epoch, which
    is the only thing that makes two runs comparable."""
    assert held_out(41, 0.5, seed=1) == held_out(41, 0.5, seed=1)
    ids = range(4000)
    got = sum(held_out(i, 0.05, seed=1234) for i in ids)
    assert 0.03 < got / len(ids) < 0.07, f"{got} of {len(ids)} held out"


def test_a_zero_holdout_holds_nothing_out():
    assert not any(held_out(i, 0.0, seed=1) for i in range(500))


def test_holdout_is_refused_outside_its_range():
    with pytest.raises(DatasetError, match="holdout"):
        held_out(1, 1.0, seed=1)


def test_two_seeds_disagree_deliberately():
    a = [held_out(i, 0.5, seed=1) for i in range(200)]
    b = [held_out(i, 0.5, seed=2) for i in range(200)]
    assert a != b


# ───────── the property the whole step exists for ─────────

def test_a_position_means_the_same_window_whatever_G_is(tmp_path):
    """Contiguous spans over one global order. Changing G re-slices that order
    instead of producing a different one, so the union is always the whole
    corpus and no window is in two spans."""
    uploads = _corpus_file(tmp_path, ["word " * 200 for _ in range(60)])
    path, stats = prepare(_spec(), FakeTokenizer(), uploads, tmp_path / "c", 65)
    total, seed = stats["windows"], 1234

    def spans(G):
        return [(total * g // G, total * (g + 1) // G) for g in range(G)]

    for G in (1, 2, 3, 5, 7):
        seen: list[int] = []
        for lo, hi in spans(G):
            seen += [permute(p, total, seed) for p in range(lo, hi)]
        assert sorted(seen) == list(range(total)), f"G={G} does not cover the corpus"
        assert len(seen) == len(set(seen)), f"G={G} trains a window twice"

    # And the window at a given position does not move when G does. There is no
    # G to pass to `permute` - which is the strongest form this can take.
    probe = total // 2
    fixed = permute(probe, total, seed)
    for G in (1, 2, 3, 5, 7):
        owner = next(g for g, (lo, hi) in enumerate(spans(G)) if lo <= probe < hi)
        assert permute(probe, total, seed) == fixed, f"position moved at G={G}"
        assert 0 <= owner < G          # it changes owner, never contents
