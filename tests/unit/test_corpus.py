"""Tests for packing, sharding, splitting and loss masking.

No torch and no tokeniser: these are arithmetic over lists of integers, which is
why they live where the suite actually runs. What they guard is a class of bug
with no symptom - a window whose labels are off by one, a shard two groups both
receive, a held-out set that moves between runs - each of which produces a
perfectly plausible loss curve while meaning something other than it says.
"""

from __future__ import annotations

import pytest

from daemon.data.corpus import (
    IGNORE_INDEX,
    Window,
    batches,
    order,
    pack,
    shard,
    split_holdout,
)

EOS = 99


def docs(*lengths: int) -> list[list[int]]:
    """Documents whose tokens say which document they came from."""
    out, base = [], 0
    for n in lengths:
        out.append(list(range(base, base + n)))
        base += 1000
    return out


# ───────────────────────── packing ─────────────────────────


def test_documents_are_separated_so_the_model_sees_a_boundary():
    """Without this the model learns that documents run into each other."""
    got = list(pack(docs(3, 3), width=4, eos=EOS))
    assert [w.ids for w in got] == [(0, 1, 2, EOS), (1000, 1001, 1002, EOS)]


def test_a_document_longer_than_the_window_spans_several():
    packed = list(pack(docs(9), width=4, eos=EOS))
    assert [w.ids for w in packed] == [(0, 1, 2, 3), (4, 5, 6, 7), (8, EOS, 0, 1)][:2]


def test_documents_are_concatenated_rather_than_padded():
    """Packing wastes nothing: the tail of one document shares a window with the
    head of the next."""
    packed = list(pack(docs(2, 5), width=4, eos=EOS))
    assert packed[0].ids == (0, 1, EOS, 1000)
    assert packed[1].ids == (1001, 1002, 1003, 1004)


def test_a_trailing_partial_window_is_dropped_not_padded():
    """Padding would need an attention mask through every stage boundary to stop
    the model attending to it. Dropping at most width-1 tokens is cheaper."""
    packed = list(pack(docs(5), width=4, eos=EOS))
    assert len(packed) == 1
    assert all(len(w.ids) == 4 for w in packed)


def test_every_token_is_scored_when_no_mask_is_given():
    packed = list(pack(docs(3), width=4, eos=EOS))
    assert packed[0].labels == packed[0].ids
    assert packed[0].scored == 4


def test_a_width_below_two_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        list(pack(docs(4), width=1, eos=EOS))


# ───────────────────── loss masking, which is the point ─────────────────────


def test_prompt_positions_are_excluded_from_the_loss():
    """Training a model to predict its own prompt teaches it to write prompts.
    This is what makes instruction tuning work at all."""
    document = [10, 11, 12, 13, 14, 15, 16]         # 10-12 prompt, 13-16 answer
    mask = [False, False, False, True, True, True, True]
    packed = list(pack([document], width=8, eos=EOS, masks=[mask]))

    assert packed[0].ids == (10, 11, 12, 13, 14, 15, 16, EOS)
    assert packed[0].labels == (
        IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 13, 14, 15, 16, EOS
    )
    assert packed[0].scored == 5                    # the answer, and the EOS


def test_the_separator_is_always_scored():
    """Predicting where a document ends is part of what is being taught."""
    packed = list(pack([[1, 2, 3]], width=4, eos=EOS, masks=[[False, False, False]]))
    assert packed[0].labels == (IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, EOS)


def test_a_mask_of_the_wrong_length_is_refused_rather_than_zipped_short():
    with pytest.raises(ValueError, match="per token"):
        list(pack([[1, 2, 3]], width=4, eos=EOS, masks=[[True, True]]))


def test_ids_and_labels_are_the_same_positions():
    with pytest.raises(ValueError, match="same length"):
        Window(ids=(1, 2, 3), labels=(1, 2))


# ───────────────────── sharding, so groups differ ─────────────────────


def test_each_group_gets_a_disjoint_slice():
    """Nothing all-reduces yet, so two groups on the same windows is waste
    rather than data parallelism."""
    windows = list(pack(docs(*([3] * 12)), width=4, eos=EOS))
    shards = [shard(windows, g, 3) for g in range(3)]

    assert sum(len(s) for s in shards) == len(windows)
    seen = [w.ids for s in shards for w in s]
    assert len(seen) == len(set(seen)), "a window landed in two groups"


def test_one_group_gets_everything():
    windows = list(pack(docs(*([3] * 5)), width=4, eos=EOS))
    assert shard(windows, 0, 1) == windows


def test_a_group_outside_the_range_is_refused():
    with pytest.raises(ValueError, match="not in range"):
        shard([], 3, 3)


# ───────────────────── held-out, so overfitting is visible ─────────────────


def test_the_holdout_is_stable_when_the_corpus_grows():
    """By hash, not by position. Taking the last N% would move every example's
    assignment when a document is added, and a held-out set that changes between
    runs cannot say whether the second run was better."""
    small = list(pack(docs(*([3] * 20)), width=4, eos=EOS))
    grown = small + list(pack(docs(*([3] * 5)), width=4, eos=EOS))

    _, held_small = split_holdout(small, 0.2, seed=7)
    _, held_grown = split_holdout(grown, 0.2, seed=7)

    before = {w.ids for w in held_small}
    after = {w.ids for w in held_grown}
    assert before <= after, "a window changed sides when the corpus grew"


def test_the_two_sides_are_disjoint_and_complete():
    windows = list(pack(docs(*([3] * 40)), width=4, eos=EOS))
    train, held = split_holdout(windows, 0.25, seed=1)

    assert len(train) + len(held) == len(windows)
    assert not ({w.ids for w in train} & {w.ids for w in held})


def test_a_zero_fraction_holds_nothing_back():
    windows = list(pack(docs(*([3] * 6)), width=4, eos=EOS))
    train, held = split_holdout(windows, 0.0, seed=1)
    assert train == windows and held == []


def test_a_fraction_of_one_is_refused():
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        split_holdout([], 1.0, seed=1)


# ───────────────────── ordering, so a resume matches ─────────────────────


def test_the_order_is_a_function_of_the_seed_and_nothing_else():
    """A resumed run, or one taken over by a replacement machine, has to produce
    the order the original had. `random.shuffle` reads global state."""
    import random

    random.seed(0)
    first = order(50, seed=1234)
    random.seed(999)
    [random.random() for _ in range(100)]           # disturb the global stream
    assert order(50, seed=1234) == first


def test_different_epochs_order_differently():
    assert order(50, seed=1234, epoch=0) != order(50, seed=1234, epoch=1)


def test_the_order_is_a_permutation():
    assert sorted(order(37, seed=5)) == list(range(37))


# ───────────────────── batching ─────────────────────


def test_a_short_corpus_repeats_rather_than_failing():
    """A small dataset and a long run is the ordinary case, and it is an epoch
    boundary rather than an error."""
    windows = list(pack(docs(*([3] * 3)), width=4, eos=EOS))
    got = batches(windows, batch=2, count=4)
    assert len(got) == 4 and all(len(b) == 2 for b in got)


def test_an_empty_corpus_is_refused_rather_than_trained_on():
    """A run over nothing computes gradients from nothing and reports a loss
    curve for it."""
    with pytest.raises(ValueError, match="empty after packing"):
        batches([], batch=2, count=4)


def test_repeat_can_be_refused_when_a_single_pass_is_wanted():
    windows = list(pack(docs(*([3] * 3)), width=4, eos=EOS))
    with pytest.raises(ValueError, match="corpus has"):
        batches(windows, batch=2, count=10, repeat=False)


# ───────────────── resuming at the position it stopped (#23) ─────────────────


def test_an_offset_continues_the_corpus_rather_than_restarting_it():
    """The loop that consumes these indexes by its own step, which is 0 on a
    replacement machine however far the job had got. Without the offset a job
    recovered at step 400 retrains the first 400 steps' data."""
    windows = list(pack(docs(*([3] * 40)), width=4, eos=EOS))

    first = batches(windows, batch=2, count=5)
    resumed = batches(windows, batch=2, count=5, offset=10)

    assert first[0] != resumed[0]
    # Position 10 is where the first run's five batches of two ended.
    assert resumed[0] == first[0][:0] + [windows[10], windows[11]]


def test_the_offset_wraps_with_the_corpus():
    """An epoch boundary, not an error: a resume past the end of a small corpus
    continues into the next pass rather than refusing."""
    windows = list(pack(docs(*([3] * 6)), width=4, eos=EOS))
    got = batches(windows, batch=2, count=1, offset=len(windows) + 1)
    assert got[0][0] == windows[1]


def test_a_negative_offset_is_refused():
    windows = list(pack(docs(*([3] * 6)), width=4, eos=EOS))
    with pytest.raises(ValueError, match="cannot be negative"):
        batches(windows, batch=2, count=1, offset=-1)


def test_a_single_pass_accounts_for_where_it_started():
    windows = list(pack(docs(*([3] * 10)), width=4, eos=EOS))
    with pytest.raises(ValueError, match="from offset"):
        batches(windows, batch=2, count=4, repeat=False, offset=len(windows) - 2)
