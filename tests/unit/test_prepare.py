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


# ───────────── the corpus is the packed stream, and is built streaming ─────────────

def test_the_corpus_is_exactly_the_documents_with_a_separator_between_them(tmp_path):
    """The property the old build path claimed and did not have.

    It packed into `Window` objects, which *tile* - `ids[:width]`, `ids[width:]` -
    and then flattened them by taking `w.ids[:stride]` from each, which assumes
    they *abut*. The mismatch discarded the last token of every window but the
    last: one token in every `width`, silently, in every corpus ever built.
    Windows overlap by one on read, which is where the stride belongs.
    """
    lines = [f"doc {i} alpha beta gamma delta epsilon zeta" for i in range(60)]
    uploads = _corpus_file(tmp_path, lines)
    tok = FakeTokenizer()
    width = 9
    path, stats = prepare(_spec(), tok, uploads, tmp_path / "cache", width)

    expected: list[int] = []
    for line in lines:
        expected.extend(tok(line).input_ids)
        expected.append(tok.eos_token_id)

    with Corpus(path) as c:
        assert c.count == len(expected) - (len(expected) - 1) % (width - 1)
        for i in range(c.windows(width)):
            base = i * (width - 1)
            assert c.window(i, width)[0] == expected[base:base + width], f"window {i}"
        assert stats["tokens"] == c.count


def test_the_oldest_corpora_go_when_the_cache_is_over_its_cap(tmp_path, monkeypatch):
    """A disk that fills is how a machine leaves a pool. What goes is what was
    used longest ago, with its digest, and never the one a job is about to read."""
    import os

    from daemon.data.prepare import cap_bytes, trim, used

    cache = tmp_path / "corpora"
    cache.mkdir()
    for age, name in enumerate(["old", "mid", "new", "mine"]):
        (cache / f"{name}.bin").write_bytes(b"x" * 1000)
        (cache / f"{name}.sha256").write_text("d")
        os.utime(cache / f"{name}.bin", (1_000 + age, 1_000 + age))
    os.utime(cache / "mine.bin", (1, 1))
    (cache / "half.part").write_bytes(b"x" * 5000)

    assert trim(cache, keep=cache / "mine.bin", cap=4000) == []
    # Using one moves it to the back of the queue.
    used(cache / "old.bin")
    assert trim(cache, keep=cache / "mine.bin", cap=2500) == ["mid.bin", "new.bin"]
    assert sorted(f.name for f in cache.iterdir()) == [
        "half.part", "mine.bin", "mine.sha256", "old.bin", "old.sha256",
    ]
    # A corpus larger than the cap is still the corpus the job needs.
    assert trim(cache, keep=cache / "mine.bin", cap=10) == ["old.bin"]
    assert (cache / "mine.bin").exists()
    # No cap, no directory: nothing to do, and nothing raised.
    assert trim(cache, keep=cache / "mine.bin", cap=0) == []
    assert trim(tmp_path / "absent", keep=cache / "mine.bin", cap=1) == []

    monkeypatch.setenv("DSCP_MAX_DATASETS_GB", "1.5")
    assert cap_bytes() == 1_500_000_000
    monkeypatch.setenv("DSCP_MAX_DATASETS_GB", "nonsense")
    assert cap_bytes() == 20_000_000_000


def test_building_a_corpus_makes_room_for_it(tmp_path, monkeypatch):
    uploads = _corpus_file(tmp_path, ["one two three four five six seven eight"] * 40)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "stale.bin").write_bytes(b"x" * 4096)
    monkeypatch.setenv("DSCP_MAX_DATASETS_GB", "0.000001")

    path, _ = prepare(_spec(), FakeTokenizer(), uploads, cache, 9)
    assert path.exists() and not (cache / "stale.bin").exists()


def test_a_corpus_built_by_an_older_build_is_rebuilt_not_reused(tmp_path):
    """The cache is named by everything that changes the bytes, and the rule for
    turning documents into a stream is one of those things. Without this, two
    nodes on either side of a change agree on the name and disagree on the
    contents - and a job's groups then train on data they each believe is the
    same."""
    from daemon.data import prepare as module

    tok = FakeTokenizer()
    before = cache_key(_spec(), tok, 65)
    original = module.BUILD
    module.BUILD = original + 1
    try:
        assert cache_key(_spec(), tok, 65) != before
    finally:
        module.BUILD = original


def test_an_instruction_corpus_keeps_its_mask_and_a_text_corpus_pays_nothing(tmp_path):
    """Decided from the spec before a byte is read, because a streamed writer
    cannot infer it from data it has not seen. `text` scores everything by
    construction - `parts` puts the whole record in the completion."""
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "i.jsonl").write_text(
        "\n".join(
            json.dumps({"prompt": f"ask {i} one two", "completion": f"say {i} three four"})
            for i in range(40)
        )
    )
    instruct, _ = prepare(
        DatasetSpec(source="file:i.jsonl", fmt="instruction"),
        FakeTokenizer(), uploads, tmp_path / "c1", 9,
    )
    with Corpus(instruct) as c:
        assert c.has_mask
        assert not all(c.window(0, 9)[1]), "the prompt must not be scored"

    plain, _ = prepare(
        _spec(), FakeTokenizer(), _corpus_file(tmp_path, ["a b c d e f g h i j"] * 40),
        tmp_path / "c2", 9,
    )
    with Corpus(plain) as c:
        assert c.has_mask is False


def test_a_corpus_that_matches_nothing_leaves_no_file_behind(tmp_path):
    """It is refused by name, and the half-built file goes with it - otherwise
    the next run finds a cache hit on an empty corpus."""
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "c.jsonl").write_text(json.dumps({"headline": "no text field here"}))
    cache = tmp_path / "cache"
    with pytest.raises(DatasetError, match="no usable documents"):
        prepare(_spec(), FakeTokenizer(), uploads, cache, 9)
    assert list(cache.glob("*")) == []


def test_one_corpus_has_one_name_on_every_machine(tmp_path):
    """The key used to hash `name_or_path`, which for a locally loaded tokeniser
    is the directory it came from - a different string on every node. Three
    machines therefore computed three names for one corpus, each built it, and
    the name could not be used to check they had built the same thing. The
    vocabulary is what decides which ids a document becomes; where it sits is
    not."""

    class Real(FakeTokenizer):
        def __init__(self, where):
            self.name_or_path = where

        def get_vocab(self):
            return {f"t{i}": i for i in range(1000)}

    node_a = cache_key(_spec(), Real("/run/media/ext/dscp/models/smol"), 1025)
    node_c = cache_key(_spec(), Real("/home/nworks/.dscp/models/smol"), 1025)
    assert node_a == node_c

    class Different(Real):
        def get_vocab(self):
            return {f"t{i}": i for i in range(999)} | {"surprise": 999}

    assert cache_key(_spec(), Different("/anywhere"), 1025) != node_a


def test_a_tokeniser_that_cannot_report_a_vocabulary_falls_back_to_its_name():
    """Which in practice is a test double: a tokeniser with no vocabulary did not
    tokenise anything, so there is no corpus for the key to name. The fallback
    has to be stable, or every run rebuilds."""
    from daemon.data.prepare import _identity

    assert _identity(FakeTokenizer()) == "name:fake/tok"
    assert _identity(FakeTokenizer()).startswith("name:")

    class Vocab(FakeTokenizer):
        def get_vocab(self):
            return {"a": 0, "b": 1}

    assert _identity(Vocab()).startswith("vocab:")


# ───────────── the coordinator's builder process (N5) ─────────────


def test_the_builder_names_the_corpus_before_it_builds_it(tmp_path):
    """The name is what lets the coordinator tell a machine that asks to wait,
    so it is said first, and it is the name every other machine computes."""
    from daemon.data.build import run

    uploads = _corpus_file(tmp_path, [f"document number {i} " + "word " * 40
                                      for i in range(50)])
    said: list[dict] = []

    def say(what):
        # Nothing is built when the name is said.
        said.append({**what, "files": sorted(p.name for p in (tmp_path / "out").glob("*.bin"))})

    path = run(_spec(), FakeTokenizer(), uploads, tmp_path / "out", 65, say)
    key = cache_key(_spec(), FakeTokenizer(), 65)
    assert said[0] == {"key": key, "files": []}
    assert said[1]["built"] == f"{key}.bin" == path.name
    assert said[1]["windows"] > 0
