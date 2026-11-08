"""The windows a machine is leased, cut out of a corpus it does not hold (D25).

The property that matters is one: a stage reading spans trains on exactly the
windows it would have read out of the corpus. Anything else is a different run
under the same seed, and nothing would say so.
"""

from __future__ import annotations

import pytest

from daemon.data import spans
from daemon.data.prepare import held_ids, held_out
from daemon.data.schedule import permute
from daemon.data.store import Corpus, CorpusError, Span, cut, write

WIDTH = 9
SEED = 7


def corpus_at(tmp_path, *, tokens: int = 4000, mask: bool = False, vocab: int = 50_000) -> Corpus:
    ids = [(i * 37) % vocab for i in range(tokens)]
    scored = [i % 3 != 0 for i in range(tokens)] if mask else None
    path = tmp_path / "corpus.bin"
    write(path, ids, vocab_size=vocab, scored=scored)
    return Corpus(path)


def span_at(tmp_path, blob: bytes, name: str = "a.span") -> Span:
    path = tmp_path / name
    path.write_bytes(blob)
    return Span(path)


@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("vocab", [50_000, 200_000])
def test_a_span_holds_the_windows_it_was_cut_from(tmp_path, mask, vocab):
    corpus = corpus_at(tmp_path, mask=mask, vocab=vocab)
    wanted = [5, 0, 311, 42]
    span = span_at(tmp_path, cut(corpus, wanted, WIDTH))
    assert span.windows == len(wanted) and span.total == corpus.windows(WIDTH)
    for i, wid in enumerate(wanted):
        assert span.window(i) == corpus.window(wid, WIDTH)


def test_a_span_cut_short_is_refused(tmp_path):
    corpus = corpus_at(tmp_path)
    blob = cut(corpus, [1, 2, 3], WIDTH)
    with pytest.raises(CorpusError, match="truncated"):
        span_at(tmp_path, blob[:-4])
    with pytest.raises(CorpusError, match="not a span"):
        span_at(tmp_path, b"DSCPTOK\x00" + blob[8:])


def test_a_stage_reading_spans_reads_what_it_would_have_read_from_the_corpus(tmp_path):
    """Through its lease, past it into the next pass, and further than anybody
    sized for: every position is the window the corpus has there."""
    corpus = corpus_at(tmp_path)
    total = corpus.windows(WIDTH)
    asked: list[tuple[int, int, int, int]] = []

    def fetch(start, end, epoch, wrap):
        asked.append((start, end, epoch, wrap))
        path = tmp_path / f"{epoch}.{start}-{end}.span"
        path.write_bytes(spans.leased(corpus, WIDTH, SEED, start, end, epoch, wrap))
        return path

    lo, hi, epoch, wrap = 100, 160, 2, 12
    stage = spans.Leased(fetch, Span(fetch(lo, hi, epoch, wrap)))
    assert stage.total == total

    for p in range(lo, hi):
        assert stage.at(p, epoch) == corpus.window(permute(p, total, SEED, epoch), WIDTH)
    for p in range(lo, lo + wrap):
        assert stage.at(p, epoch + 1) == corpus.window(permute(p, total, SEED, epoch + 1), WIDTH)
    assert len(asked) == 1, "an interval and its wrap are one fetch"

    # Past the wrap: asked for when read, and still the right window.
    p = lo + wrap + 3
    assert stage.at(p, epoch + 1) == corpus.window(permute(p, total, SEED, epoch + 1), WIDTH)
    assert asked[-1][:3] == (p, p + 64, epoch + 1)

    # A renewed lease replaces what was held, and the old files go.
    stage.lease(160, 220, epoch, 5)
    assert stage.at(200, epoch) == corpus.window(permute(200, total, SEED, epoch), WIDTH)
    assert sorted(f.name for f in tmp_path.glob("*.span")) == ["2.160-220.span"]


def test_the_held_out_set_is_the_one_held_ids_names(tmp_path):
    corpus = corpus_at(tmp_path, mask=True)
    total = corpus.windows(WIDTH)
    want = held_ids(total, 0.1, SEED, 20)
    assert all(held_out(w, 0.1, SEED) for w in want)
    span = span_at(tmp_path, spans.held(corpus, WIDTH, SEED, 0.1, 20))
    assert span.windows == len(want) == 20
    assert [span.window(i) for i in range(20)] == [corpus.window(w, WIDTH) for w in want]
    assert span.holds(0, 0) is None, "held-out windows are not a run of positions"


def test_a_lease_too_large_to_be_a_span_is_said_to_be(tmp_path, monkeypatch):
    corpus = corpus_at(tmp_path)
    monkeypatch.setattr(spans, "MAX_WINDOWS", 10)
    with pytest.raises(spans.TooLarge):
        spans.leased(corpus, WIDTH, SEED, 0, 11, 0)
    with pytest.raises(ValueError, match="not in a corpus"):
        spans.leased(corpus, WIDTH, SEED, corpus.windows(WIDTH), corpus.windows(WIDTH) + 5, 0)


def test_the_wrap_covers_what_a_stage_steps_over():
    assert spans.wrap_for(200, 0.0, 48) == 48
    assert spans.wrap_for(200, 0.1, 48) == 23 + 48
    # Never more than the lease itself: a wrap is the same positions again.
    assert spans.wrap_for(10, 0.5, 48) == 10


def test_the_held_out_set_is_spread_over_the_corpus_not_its_first_documents():
    """Scanned from id 0, the 256 held out were the first few thousand windows
    of a corpus in document order, so a dataset sorted by source or by date was
    scored on one slice of itself (T16)."""
    total = 200_000
    ids = held_ids(total, 0.05, SEED, 256)
    assert len(ids) == 256 == len(set(ids)) and ids == sorted(ids)
    assert all(held_out(w, 0.05, SEED) for w in ids)
    tenths = {w * 10 // total for w in ids}
    assert tenths == set(range(10)), f"every tenth of the corpus is scored, got {sorted(tenths)}"
    assert held_ids(total, 0.05, SEED, 256) == ids, "the same windows every time"
    assert held_ids(total, 0.0, SEED, 256) == [] and held_ids(0, 0.05, SEED, 256) == []



def test_a_held_out_set_that_would_scan_the_corpus_is_not_a_span(tmp_path):
    """`holdout=1e-12` held nothing out, so the coordinator scanned every
    window on a request thread, about 1.5 hours on a 2 GB corpus (input
    review, 2026-11-09). Too much scanning is the corpus whole: the asker
    scans its own copy."""
    corpus = corpus_at(tmp_path)
    with pytest.raises(spans.TooLarge):
        spans.held(corpus, WIDTH, SEED, 1e-12, 1)
    assert spans.held(corpus, WIDTH, SEED, 0.1, 20)


def test_named_windows_are_bounded_as_a_lease_is(tmp_path, monkeypatch):
    """The verifier's `windows=` ask had no bound: 1024 ids at `width=2^20`
    is gigabytes from one request (input review, 2026-11-09)."""
    corpus = corpus_at(tmp_path)
    monkeypatch.setattr(spans, "MAX_BYTES", 16 * WIDTH * corpus.width)
    assert span_at(tmp_path, spans.chosen(corpus, [3, 1, 3], WIDTH)).windows == 3
    with pytest.raises(spans.TooLarge):
        spans.chosen(corpus, [0] * 17, WIDTH)
