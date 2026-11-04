"""Tests for the outer sync that makes a second group worth having (#31).

Three things are being defended here, in descending order of how badly they fail
when wrong and how invisibly.

**Averaging by name rather than by stage.** `topology._assign_layers` runs per
group against each machine's own free VRAM, so two groups on unlike hardware
split the model in different places. Averaging what "stage 1" sent would average
layer 9 against layer 12 and produce a file that loads, trains onward, and is not
the model anyone asked for. `groups_that_split_the_model_differently_still_average`
is the test that pins this, and it is the reason this module keys on names.

**bfloat16 arithmetic without numpy.** The orchestrator has no tensor library by
design. bf16 is float32 with the low mantissa dropped, so this is byte work - and
byte work that rounds the wrong way biases every value toward zero on every outer
step, in the same direction each time.

**Refusing rather than averaging something that is not an average.** A group
missing a parameter, or one that diverged to NaN, must stop the step. Both would
otherwise be fed back into the global weights and from there into every group.

No torch. These run in an image that has never installed it.
"""

from __future__ import annotations

import math
import struct
from array import array

import pytest

from daemon.models import diloco
from daemon.models.adapter import Tensor, read, write
from daemon.models.diloco import (
    OUTER_GRADIENT,
    OUTER_MOMENTUM,
    OUTER_NESTEROV,
    SyncError,
    _read_momentum,
    _write_momentum,
    apply,
    average,
    for_layers,
    from_floats,
    outer_step,
    seed,
    to_floats,
)

TARGETS = ("q_proj", "v_proj")


def key(layer: int, target: str = "q_proj", ab: str = "A") -> str:
    return f"base_model.model.model.layers.{layer}.self_attn.{target}.lora_{ab}.weight"


def f32(values: list[float]) -> bytes:
    return array("f", values).tobytes()


def shard(layers, value: float = 1.0, dtype: str = "F32") -> bytes:
    """One stage's adapter, every parameter filled with the same value."""
    tensors = []
    for i in layers:
        for t in TARGETS:
            for ab in ("A", "B"):
                data = from_floats(array("f", [value, value]), dtype)
                tensors.append(
                    Tensor(name=key(i, t, ab), dtype=dtype, shape=(1, 2), data=data)
                )
    return write(tensors)


def values_of(blob: bytes) -> dict[str, list[float]]:
    tensors, _ = read(blob)
    return {t.name: list(to_floats(t.data, t.dtype)) for t in tensors}


# ───────────────────── float bytes, without numpy ─────────────────────


def test_float32_survives_a_round_trip():
    vals = array("f", [0.0, 1.5, -2.25, 1e-8, 3.4e38])
    assert list(to_floats(from_floats(vals, "F32"), "F32")) == list(vals)


@pytest.mark.parametrize("v", [0.0, 1.0, -1.0, 0.5, 256.0, -3.75, 2.0**-30, 2.0**30])
def test_bfloat16_round_trips_values_it_can_represent(v):
    """bf16 has 8 mantissa bits. These all fit exactly - their float32 low 16
    bits are zero - so the round trip is lossless and any error here is byte
    handling rather than precision.

    Powers of two rather than 1e-8 and 1e8, which look like the same test and
    are not: neither is representable, so they would be asserting that lossy
    rounding is lossless.
    """
    assert struct.unpack("<I", struct.pack("<f", v))[0] & 0xFFFF == 0, "not exact in bf16"
    got = list(to_floats(from_floats(array("f", [v]), "BF16"), "BF16"))
    assert got == [v]


def test_bfloat16_is_the_top_half_of_float32():
    """Not a related format - the same bits, truncated. If this stops being true
    the widening in `to_floats` is wrong, and it would be wrong quietly."""
    for v in (1.0, -2.5, 1234.5):
        whole = struct.unpack("<I", struct.pack("<f", v))[0]
        half = struct.unpack("<H", from_floats(array("f", [v]), "BF16"))[0]
        assert half == whole >> 16


def test_narrowing_rounds_to_nearest_even_rather_than_truncating():
    """The claim the module makes about itself, and the reason it costs a few
    lines instead of one.

    Truncation always moves a value toward zero. Applied at every outer step, in
    the same direction each time, that is drift rather than noise - so a value
    just above a representable bf16 must round *up*, not down.
    """
    # Halfway between two bf16 values, biased upward by one ulp of float32.
    low = struct.unpack("<f", struct.pack("<I", 0x3F800000))[0]   # 1.0
    nxt = struct.unpack("<f", struct.pack("<I", 0x3F810000))[0]   # next bf16 up
    just_above = struct.unpack("<f", struct.pack("<I", 0x3F808001))[0]

    got = to_floats(from_floats(array("f", [just_above]), "BF16"), "BF16")[0]
    assert got == nxt, "a value above the midpoint must round up, not truncate to 1.0"

    # And a value just below the midpoint still rounds down, so this is rounding
    # and not simply "always up".
    just_below = struct.unpack("<f", struct.pack("<I", 0x3F807FFF))[0]
    assert to_floats(from_floats(array("f", [just_below]), "BF16"), "BF16")[0] == low


def test_infinities_and_nan_are_not_turned_into_each_other_by_rounding():
    """Adding the rounding constant to a saturated exponent would carry into it.
    An Inf that becomes a NaN is a different failure from the one that produced
    the Inf, and it would be diagnosed as a different bug."""
    for v in (float("inf"), float("-inf")):
        assert to_floats(from_floats(array("f", [v]), "BF16"), "BF16")[0] == v
    got = to_floats(from_floats(array("f", [float("nan")]), "BF16"), "BF16")[0]
    assert math.isnan(got)


def test_an_unsupported_dtype_is_refused_rather_than_guessed():
    with pytest.raises(SyncError, match="cannot average"):
        to_floats(b"\x00" * 8, "F16")


def test_a_truncated_tensor_is_refused():
    with pytest.raises(SyncError, match="not a whole number"):
        to_floats(b"\x00" * 3, "F32")


# ───────────────────────────── averaging ─────────────────────────────


def test_two_groups_average_to_the_midpoint():
    got = average({0: [shard(range(2), 1.0)], 1: [shard(range(2), 3.0)]})
    assert set(got) == {key(i, t, ab) for i in range(2) for t in TARGETS for ab in "AB"}
    for name, t in got.items():
        assert list(to_floats(t.data, t.dtype)) == [2.0, 2.0], name


def test_one_group_averages_to_itself():
    """G=1 is the common case and must be a no-op rather than a special case."""
    got = average({0: [shard(range(2), 1.5)]})
    for t in got.values():
        assert list(to_floats(t.data, t.dtype)) == [1.5, 1.5]


def test_groups_that_split_the_model_differently_still_average():
    """The finding this module exists around.

    `_assign_layers` runs per group against each machine's own free VRAM, so
    group 0 may hold layers [0,1) and [1,4) where group 1 holds [0,3) and [3,4).
    Averaging by stage index would pair layer 1 with layer 3. Averaging by name
    cannot, whatever the split.
    """
    group0 = [shard(range(0, 1), 1.0), shard(range(1, 4), 1.0)]
    group1 = [shard(range(0, 3), 3.0), shard(range(3, 4), 3.0)]
    got = average({0: group0, 1: group1})

    assert len(got) == 4 * len(TARGETS) * 2, "every layer of the model, once"
    for layer in range(4):
        for t in TARGETS:
            for ab in ("A", "B"):
                name = key(layer, t, ab)
                assert list(to_floats(got[name].data, got[name].dtype)) == [2.0, 2.0], name


def test_a_group_that_sent_a_layer_twice_is_refused():
    """Two stages of one group claiming the same layer is the overlap `merge()`
    also refuses: one set of weights would silently win."""
    with pytest.raises(SyncError, match="from two stages"):
        average({0: [shard(range(0, 2)), shard(range(1, 3))]})


def test_a_group_missing_a_parameter_is_refused():
    """Averaging it anyway would scale that layer by (G-1)/G toward the other
    groups - not an average of anything, and invisible in the output."""
    with pytest.raises(SyncError, match="does not hold the same parameters"):
        average({0: [shard(range(3))], 1: [shard(range(2))]})


def test_groups_disagreeing_on_shape_or_dtype_are_refused():
    a = write([Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([1.0, 1.0]))])
    b = write([Tensor(name=key(0), dtype="F32", shape=(1, 3), data=f32([1.0, 1.0, 1.0]))])
    with pytest.raises(SyncError, match="group 1 has"):
        average({0: [a], 1: [b]})


def test_averaging_nothing_is_refused():
    with pytest.raises(SyncError, match="no groups"):
        average({})
    with pytest.raises(SyncError, match="sent no weights"):
        average({0: []})


# ──────────────────────────── the outer step ────────────────────────────


def test_the_first_outer_step_is_the_paper_formula(with_momentum):
    """Hand-computed against the algorithm in the docstring, because a plausible
    but wrong update converges anyway - just worse - and nothing downstream
    would ever say so.

        D = theta - mean;  m = 0.9*m + D;  theta' = theta - (0.7*m + 0.3*D)
    """
    outer = {key(0): Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([1.0, 1.0]))}
    # Both groups at 0.5, so the mean is 0.5 and the pseudo-gradient is 0.5.
    shards = {
        0: [write([Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([0.5, 0.5]))])],
        1: [write([Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([0.5, 0.5]))])],
    }
    new, momentum, drift = outer_step(outer, {}, shards)

    pseudo = 0.5
    m = OUTER_MOMENTUM * 0.0 + pseudo
    expected = 1.0 - (OUTER_NESTEROV * m + OUTER_GRADIENT * pseudo)
    assert list(to_floats(new[key(0)].data, "F32")) == pytest.approx([expected, expected])
    assert list(momentum[key(0)]) == pytest.approx([m, m])
    assert drift == pytest.approx(pseudo)


@pytest.fixture
def with_momentum(monkeypatch):
    """The outer momentum, turned on for the tests that are about it.

    The shipped default is 0 because that is what measured better here (Spike
    10), which makes plain averaging the default outer step. The Nesterov
    machinery is still there and still has to be correct for the day a longer
    run wants it back, so these tests set it rather than reading it.
    """
    monkeypatch.setattr("daemon.models.diloco.OUTER_MOMENTUM", 0.9)
    return 0.9


def test_the_default_outer_step_is_plain_averaging():
    """With momentum 0, `m = D` and `0.7 D + 0.3 D` is `D`, so the update lands
    exactly on the groups' mean. Worth pinning: it is the behaviour every job
    gets today, and it arrives through the Nesterov code path rather than
    through a branch that says so."""
    assert diloco.OUTER_MOMENTUM == 0.0
    theta = {key(0): Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([4.0, 4.0]))}
    shards = {
        0: [write([Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([0.0, 0.0]))])],
        1: [write([Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([2.0, 2.0]))])],
    }
    new, _, _ = outer_step(theta, {}, shards)
    assert list(to_floats(new[key(0)].data, "F32")) == pytest.approx([1.0, 1.0])


def test_momentum_builds_under_a_sustained_pseudo_gradient(with_momentum):
    """The whole point of carrying it: a persistent disagreement should push
    harder each step, which is what lets DiLoCo cover ground between syncs.

    The groups are placed a *constant distance* below the global weights each
    step. Holding them at a fixed value instead would be a different test: the
    global weights catch up, the pseudo-gradient goes to zero, and the momentum
    correctly decays - which looks like a failure and is the algorithm working.
    """
    gap = 1.0
    theta = {key(0): Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([10.0, 10.0]))}
    momentum: dict = {}
    magnitudes = []

    for _ in range(3):
        here = list(to_floats(theta[key(0)].data, "F32"))[0]
        local = write([
            Tensor(name=key(0), dtype="F32", shape=(1, 2),
                   data=f32([here - gap, here - gap]))
        ])
        theta, momentum, drift = outer_step(theta, momentum, {0: [local]})
        assert drift == pytest.approx(gap)
        magnitudes.append(list(momentum[key(0)])[0])

    # 1.0, then 0.9*1+1 = 1.9, then 0.9*1.9+1 = 2.71.
    assert magnitudes == pytest.approx([1.0, 1.9, 2.71])


def test_momentum_decays_once_the_groups_are_caught_up(with_momentum):
    """The other half, and the one that looks like a bug at first glance. When
    the outer weights reach where the groups are, the pseudo-gradient is zero,
    so momentum decays by 0.9 per step rather than accumulating - the buffer
    coasting to a stop rather than driving past."""
    theta = {key(0): Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([1.0, 1.0]))}
    still = write([Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([0.0, 0.0]))])

    theta, m1, _ = outer_step(theta, {}, {0: [still]})
    # theta has now landed exactly on 0.0, where the group is.
    assert list(to_floats(theta[key(0)].data, "F32"))[0] == pytest.approx(0.0)
    _, m2, drift = outer_step(theta, m1, {0: [still]})
    assert drift == 0.0
    # `with_momentum`, not the module-level import: that one is bound to the
    # value at import time, which is the shipped 0.0, and would quietly assert
    # the buffer decays to nothing.
    assert list(m2[key(0)])[0] == pytest.approx(with_momentum * list(m1[key(0)])[0])


def test_an_outer_step_does_not_mutate_the_momentum_it_was_given():
    """Found by `momentum_decays_once_the_groups_are_caught_up`, which compared
    the buffer before and after and got the same object twice.

    Two things depend on this. A step that raises part-way through - the
    non-finite check fires after some parameters have been updated - must not
    leave the caller holding a half-advanced buffer to retry with. And a caller
    comparing old against new has to be given two different things.
    """
    theta = {key(0): Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([1.0, 1.0]))}
    local = write([Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([0.0, 0.0]))])

    before = {key(0): array("f", [0.25, 0.25])}
    snapshot = {k: list(v) for k, v in before.items()}
    _, after, _ = outer_step(theta, before, {0: [local]})

    assert {k: list(v) for k, v in before.items()} == snapshot, "the input was written to"
    assert list(after[key(0)]) != snapshot[key(0)], "and the output really is new"


def test_identical_groups_produce_no_drift_and_no_movement():
    """If every group already agrees with the global weights the pseudo-gradient
    is zero, so the outer step must be a no-op. A sync that moves the weights
    when nothing disagreed is adding noise to a converged run."""
    t = Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([2.0, 2.0]))
    shards = {
        g: [write([Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([2.0, 2.0]))])]
        for g in (0, 1)
    }
    new, _, drift = outer_step({key(0): t}, {}, shards)
    assert drift == 0.0
    assert list(to_floats(new[key(0)].data, "F32")) == [2.0, 2.0]


def test_a_group_that_diverged_to_nan_stops_the_step():
    """Fed back into the global weights it would reach every group at the next
    sync, so one dead group would take the whole job with it - and only at the
    step after the one that caused it."""
    t = Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([1.0, 1.0]))
    bad = write([
        Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([float("nan"), 0.0]))
    ])
    with pytest.raises(SyncError, match="non-finite"):
        outer_step({key(0): t}, {}, {0: [bad]})


def test_parameters_that_do_not_match_the_global_weights_are_refused():
    t = Tensor(name=key(0), dtype="F32", shape=(1, 2), data=f32([1.0, 1.0]))
    other = write([Tensor(name=key(9), dtype="F32", shape=(1, 2), data=f32([0.0, 0.0]))])
    with pytest.raises(SyncError, match="do not match the global weights"):
        outer_step({key(0): t}, {}, {0: [other]})


# ─────────────────────── serialised state ───────────────────────


def test_apply_round_trips_through_stored_state(with_momentum):
    """The orchestrator restarts mid-job - that was v0.2.0's theme - and losing
    the momentum buffer silently downgrades the outer optimiser to plain SGD for
    the rest of the run."""
    start = seed({0: [shard(range(2), 1.0)], 1: [shard(range(2), 1.0)]})
    shards = {0: [shard(range(2), 0.0)], 1: [shard(range(2), 0.0)]}

    first, mom1 = apply(start, b"", shards)
    assert first.groups == (0, 1)
    assert first.tensors == 2 * len(TARGETS) * 2
    assert first.drift > 0

    # The point of storing it: a second step that remembers must not land in the
    # same place as one that forgot. If these agreed, the momentum buffer could
    # be dropped on restart and nothing would ever say so.
    remembered, _ = apply(first.blob, bytes(mom1), shards)
    forgotten, _ = apply(first.blob, b"", shards)
    assert values_of(remembered.blob) != values_of(forgotten.blob)


def test_momentum_serialisation_round_trips_exactly():
    m = {key(0): array("f", [1.5, -2.25]), key(1): array("f", [0.0])}
    got = _read_momentum(_write_momentum(m))
    assert {k: list(v) for k, v in got.items()} == {k: list(v) for k, v in m.items()}


def test_momentum_with_the_wrong_magic_is_refused():
    with pytest.raises(SyncError, match="wrong magic"):
        _read_momentum(b"not ours at all")


def test_truncated_momentum_is_refused_rather_than_silently_short():
    blob = _write_momentum({key(0): array("f", [1.0, 2.0, 3.0])})
    with pytest.raises(SyncError, match="truncated"):
        _read_momentum(blob[:-4])


def test_seed_is_the_mean_and_not_one_arbitrary_group():
    """Groups have already trained H steps by the first sync, so taking group 0
    would make an arbitrary choice load-bearing on every run's first step."""
    start = seed({0: [shard(range(1), 0.0)], 1: [shard(range(1), 4.0)]})
    for vals in values_of(start).values():
        assert vals == [2.0, 2.0]


# ─────────────────────── slicing for one stage ───────────────────────


def test_a_stage_is_sent_only_its_own_layers():
    """Handing every stage the whole adapter multiplies return traffic by P for
    no gain, and it is the direction that scales with G x P."""
    blob = seed({0: [shard(range(4), 1.0)]})
    mine = for_layers(blob, 1, 3)
    layers = {t.layer for t in read(mine)[0]}
    assert layers == {1, 2}


def weight_shard(layers, value: float = 1.0) -> bytes:
    """One stage's *full weights*, the shape `--mode pretrain` writes.

    The module paths the model itself reports: no `lora_` anywhere, and an
    embedding and a head that belong to no block.
    """
    tensors = []
    for i in layers:
        for t in ("q_proj", "up_proj"):
            data = from_floats(array("f", [value, value]), "F32")
            tensors.append(Tensor(
                name=f"model.layers.{i}.{t}.weight",
                dtype="F32", shape=(1, 2), data=data))
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        data = from_floats(array("f", [value, value]), "F32")
        tensors.append(Tensor(name=name, dtype="F32", shape=(1, 2), data=data))
    return write(tensors)


def test_a_full_weight_stage_is_sent_its_layers():
    """These keys used to carry no layer index at all, so every range matched
    nothing and the fetch was refused - after the upload and the averaging had
    both succeeded, which is what made it look like a network fault."""
    blob = seed({0: [weight_shard(range(4), 1.0)]})
    layers = {t.layer for t in read(for_layers(blob, 1, 3))[0]}
    assert layers == {1, 2}


def test_the_owning_stage_gets_the_averaged_embedding_back():
    """A full-weight run trains the embedding on exactly one stage. Handing that
    stage its blocks without it leaves every group carrying its own embedding
    against averaged blocks - two halves of a model drawn from different
    trajectories, which is worse than not syncing."""
    blob = seed({0: [weight_shard(range(4), 1.0)]})

    first = {t.name for t in read(for_layers(blob, 0, 2, embedding=True))[0]}
    assert any("embed" in n for n in first)
    assert not any("lm_head" in n for n in first)

    last = {t.name for t in read(for_layers(blob, 2, 4, head=True))[0]}
    assert any("lm_head" in n for n in last)
    assert not any("embed" in n for n in last)

    # A middle stage owns neither, and a LoRA run owns neither on any stage:
    # D2 freezes the base, so the embedding is never trained and never averaged.
    middle = {t.name for t in read(for_layers(blob, 1, 3))[0]}
    assert not any("embed" in n or "lm_head" in n for n in middle)


def test_asking_for_layers_that_are_not_there_is_refused():
    """Silently returning an empty adapter would let a stage carry on with its
    own diverged weights while believing it had synced."""
    blob = seed({0: [shard(range(2), 1.0)]})
    with pytest.raises(SyncError, match="hold nothing for layers"):
        for_layers(blob, 8, 12)


# ─────────────────────── the property that matters ───────────────────────


def test_bfloat16_groups_average_the_same_as_float32_ones():
    """The precision the pool actually trains in is bfloat16 (float32 only when
    a job asks for it), so the bf16 path is the real one and must not be the
    lightly-tested one."""
    lo, hi = 1.0, 3.0
    got_bf = average({0: [shard(range(1), lo, "BF16")], 1: [shard(range(1), hi, "BF16")]})
    got_f32 = average({0: [shard(range(1), lo, "F32")], 1: [shard(range(1), hi, "F32")]})
    for name in got_f32:
        assert list(to_floats(got_bf[name].data, "BF16")) == pytest.approx(
            list(to_floats(got_f32[name].data, "F32"))
        )


def test_averaging_moves_every_group_toward_the_others():
    """The one behavioural claim the whole feature rests on: after a sync, each
    group is closer to every other group than it was. Without this a second
    group is redundancy, which is what #12 currently reports and #31 exists to
    stop being true."""
    a, b = 0.0, 8.0
    start = seed({0: [shard(range(1), a)], 1: [shard(range(1), b)]})
    globally = next(iter(values_of(start).values()))[0]
    assert abs(globally - a) < abs(b - a)
    assert abs(globally - b) < abs(b - a)



# ───────────── what the redundancy note claims ─────────────


def test_a_synced_job_is_not_told_its_groups_diverged():
    """The note asserted "outer sync was off for this job, so the groups never
    averaged" unconditionally. A live run that had completed nine outer steps
    was handed exactly that with its artefact. A warning that contradicts the
    thing it warns about teaches an operator to stop reading warnings."""
    from daemon.scheduler.jobs import JobQueue

    synced = type("J", (), {"sync_every": 20})()
    note = JobQueue.redundancy_note(synced, 0, [1, 2])
    assert "never averaged" not in note, note
    assert "averaged every 20 steps" in note
    assert "group 0 was assembled" in note

    alone = type("J", (), {"sync_every": 0})()
    unsynced = JobQueue.redundancy_note(alone, 0, [1, 2])
    assert "never averaged" in unsynced
    assert "Set sync_every" in unsynced

    # Nothing to say when nothing was redundant.
    assert JobQueue.redundancy_note(synced, 0, []) == ""


# ───────────── the streamed outer step ─────────────


def _write(path, blob):
    path.write_bytes(blob)
    return path


def test_the_streamed_outer_step_is_the_in_memory_one(tmp_path):
    """Two implementations of this arithmetic would differ subtly, and the
    symptom would be a run converging slightly worse - which nobody would
    attribute to a serialisation change. Both call `_advance`, and this asserts
    the I/O around it agrees to the byte.

    Run over three outer steps, because the momentum buffer is the part that
    carries state between them and a per-chunk index is exactly what could get
    it wrong.
    """
    from daemon.models.diloco import apply, apply_to

    groups = {g: [shard(range(4), 1.0 + g)] for g in range(3)}
    outer = seed({g: [b] for g, b in ((g, v[0]) for g, v in groups.items())})

    mem_weights, mem_momentum = outer, b""
    disk_weights = _write(tmp_path / "global.safetensors", outer)
    disk_momentum = None

    for step in range(3):
        moved = {g: [shard(range(4), 1.0 + g + step * 0.1)] for g in range(3)}
        update, mem_momentum = apply(mem_weights, mem_momentum, moved)
        mem_weights = update.blob

        paths = {
            g: [_write(tmp_path / f"g{g}-s{step}.safetensors", b[0])]
            for g, b in moved.items()
        }
        out_w = tmp_path / f"out-{step}.safetensors"
        out_m = tmp_path / f"out-{step}.mom"
        tensors, drift = apply_to(
            disk_weights, disk_momentum, paths, out_w, out_m)

        assert tensors == update.tensors
        assert drift == pytest.approx(update.drift, rel=1e-12, abs=1e-12)
        assert values_of(out_w.read_bytes()) == values_of(mem_weights), step
        assert out_m.read_bytes() == mem_momentum, f"momentum diverged at {step}"
        disk_weights, disk_momentum = out_w, out_m


def test_the_streamed_seed_is_the_in_memory_one(tmp_path):
    """The first outer step of a run. `seed` builds every group's model as
    float32 arrays and the mean besides - on the live 135M run it took node-c
    from 1.1 GB to 4.0 GB of resident memory, and that is the *cheap* half of an
    outer step. It was the last path still doing so."""
    from daemon.models.diloco import seed_to

    groups = {g: [shard(range(4), 1.0 + g)] for g in range(3)}
    want = seed(groups)

    paths = {
        g: [_write(tmp_path / f"g{g}.safetensors", b[0])] for g, b in groups.items()
    }
    out = tmp_path / "seeded.safetensors"
    tensors = seed_to(paths, out)

    assert tensors == len(values_of(want))
    assert values_of(out.read_bytes()) == values_of(want)


def test_every_average_names_the_group_whose_weights_are_not_finite(tmp_path):
    """The first close (`seed`, `seed_to`) averaged a NaN group into the global
    weights, and every group loaded NaN at the next step (T2). Each average now
    names the groups that are not finite, so the step can close over the rest,
    and leaves no half-written file behind."""
    from daemon.models.diloco import Diverged, apply_to, seed_to

    groups = {0: [shard(range(4), 1.0)], 1: [shard(range(4), math.nan)], 2: [shard(range(4), math.inf)]}
    with pytest.raises(Diverged) as got:
        seed(groups)
    assert got.value.groups == [1, 2]

    paths = {g: [_write(tmp_path / f"g{g}.safetensors", b[0])] for g, b in groups.items()}
    out = tmp_path / "seeded.safetensors"
    with pytest.raises(Diverged) as got:
        seed_to(paths, out)
    assert got.value.groups == [1, 2]
    assert not out.exists() and not list(tmp_path.glob("*.partial"))

    outer = _write(tmp_path / "global.safetensors", seed({0: [shard(range(4), 1.0)]}))
    with pytest.raises(Diverged) as got:
        apply_to(outer, None, paths, tmp_path / "next.safetensors", tmp_path / "next.mom")
    assert got.value.groups == [1, 2]
    assert not list(tmp_path.glob("next*"))


def test_a_chunk_boundary_inside_a_tensor_changes_nothing(tmp_path, monkeypatch):
    """The chunk is taken *inside* a tensor, which is what bounds memory by
    something other than the largest parameter - a 135M embedding is 56.6 MB and
    its working copies come to 679 MB at three groups. So the boundary has to
    fall in arbitrary places and mean nothing."""
    from daemon.models import diloco as d

    groups = {g: [shard(range(4), 1.0 + g)] for g in range(3)}
    outer = _write(tmp_path / "g.safetensors", seed(groups))
    paths = {
        g: [_write(tmp_path / f"g{g}.safetensors", b[0])] for g, b in groups.items()
    }

    monkeypatch.setattr(d, "CHUNK_ELEMS", 1 << 20)
    whole = tmp_path / "whole.safetensors"
    d.apply_to(outer, None, paths, whole, tmp_path / "whole.mom")

    # One value at a time: every tensor here is two values, so this splits
    # every one of them.
    monkeypatch.setattr(d, "CHUNK_ELEMS", 1)
    split = tmp_path / "split.safetensors"
    d.apply_to(outer, None, paths, split, tmp_path / "split.mom")

    assert split.read_bytes() == whole.read_bytes()
    assert (tmp_path / "split.mom").read_bytes() == (tmp_path / "whole.mom").read_bytes()


def test_the_streamed_slice_is_the_in_memory_one(tmp_path):
    """The last path on the orchestrator that held a whole model. `for_layers`
    parses the global weights to slice them, so serving one stage its share read
    every parameter into memory - 269 MB per fetch at 135M, three stages
    fetching at once, on a machine with 7 GB."""
    from daemon.models.diloco import for_layers_to

    blob = seed({g: [shard(range(4), 1.0 + g)] for g in range(3)})
    src = _write(tmp_path / "global.safetensors", blob)

    for lo, hi in ((0, 2), (1, 3), (2, 4)):
        out = tmp_path / f"slice-{lo}-{hi}.safetensors"
        n = for_layers_to(src, out, lo, hi)
        want = for_layers(blob, lo, hi)
        assert n == len(values_of(want))
        assert values_of(out.read_bytes()) == values_of(want), (lo, hi)

    # And the refusal is the same: silently returning an empty file would let a
    # stage carry on with its own diverged weights believing it had synced.
    with pytest.raises(SyncError, match="hold nothing for layers"):
        for_layers_to(src, tmp_path / "none.safetensors", 8, 12)


def test_a_resume_part_keeps_everything_a_stage_could_hold(tmp_path):
    """T12. A trainer takes what a resume file has of its stage and a key it
    lacks is not an error, so the part cut for it keeps every tensor of no
    block, and the metadata, where a moments file keeps Adam's step counts."""
    import json

    from daemon.models.diloco import stage_part_to

    f32 = lambda name: Tensor(name=name, dtype="F32", shape=(2,), data=struct.pack("<2f", 1.0, 2.0))  # noqa: E731
    names = [f"model.layers.{i}.mlp.up_proj.weight|exp_avg" for i in range(4)]
    names += ["model.embed_tokens.weight|exp_avg", "model.norm.weight|exp_avg", "lm_head.weight|exp_avg"]
    scalars = json.dumps({"model.layers.1.mlp.up_proj.weight|step": [40, True]})
    src = _write(tmp_path / "moments.safetensors",
                 write([f32(n) for n in names], metadata={"format": "pt", "scalars": scalars}))

    out = tmp_path / "part.safetensors"
    assert stage_part_to(src, out, 1, 3) == 5
    kept = {t.name for t in read(out.read_bytes())[0]}
    assert kept == set(names) - {names[0], names[3]}
    assert read(out.read_bytes())[1]["scalars"] == scalars
    # Every block is the stage's: nothing to cut, and the file is the answer.
    assert stage_part_to(src, tmp_path / "all.safetensors", 0, 4) is None
    assert not (tmp_path / "all.safetensors").exists()


def test_the_streamed_slice_carries_the_ends_to_their_owner(tmp_path):
    """A full-weight run trains the embedding on exactly one stage, and that
    stage has to get the averaged copy back or it drifts from the blocks around
    it."""
    from daemon.models.diloco import for_layers_to

    blob = seed({0: [weight_shard(range(4), 1.0)]})
    src = _write(tmp_path / "g.safetensors", blob)

    first = tmp_path / "first.safetensors"
    for_layers_to(src, first, 0, 2, embedding=True)
    names = set(values_of(first.read_bytes()))
    assert any("embed" in n for n in names)
    assert not any("lm_head" in n for n in names)

    last = tmp_path / "last.safetensors"
    for_layers_to(src, last, 2, 4, head=True)
    names = set(values_of(last.read_bytes()))
    assert any("lm_head" in n for n in names)
    assert not any("embed" in n for n in names)


# ───────────────────────── momentum, per job (O1) ─────────────────────────


def test_the_outer_momentum_is_a_parameter_and_not_only_a_constant():
    """O1 cannot run against a constant.

    D6 sets plain averaging from Spike 10, which measured the degradation
    monotonic in the momentum - on a rank-4 linear map. The experiment that
    settles it on a language model needs three runs at three values, so the
    value has to travel with the job.
    """
    outer = {"w": Tensor(name="w", dtype="F32", shape=(3,),
                         data=from_floats(array("f", [1.0, 1.0, 1.0]), "F32"))}
    shards = {0: [write([Tensor(name="w", dtype="F32", shape=(3,),
                                data=from_floats(array("f", [0.0, 0.0, 0.0]), "F32"))])]}

    # Plain averaging: the update is the groups' mean, whatever the buffer held.
    _, plain, _ = diloco.outer_step(outer, {"w": array("f", [1.0, 1.0, 1.0])}, shards, 0.0)
    assert list(plain["w"]) == pytest.approx([1.0, 1.0, 1.0])

    # With momentum the prior buffer is carried in.
    _, carried, _ = diloco.outer_step(outer, {"w": array("f", [1.0, 1.0, 1.0])}, shards, 0.9)
    assert list(carried["w"]) == pytest.approx([1.9, 1.9, 1.9])


def test_the_module_constant_stays_live_rather_than_frozen_at_import():
    """A default argument is evaluated when the function is defined.

    Writing `mu: float = OUTER_MOMENTUM` freezes the value at import and quietly
    severs it from the attribute everything else reads. The symptom is a run
    that ignores its own configuration and converges slightly differently, which
    nothing would attribute to a signature change.
    """
    outer = {"w": Tensor(name="w", dtype="F32", shape=(1,),
                         data=from_floats(array("f", [1.0]), "F32"))}
    shards = {0: [write([Tensor(name="w", dtype="F32", shape=(1,),
                                data=from_floats(array("f", [0.0]), "F32"))])]}
    import daemon.models.diloco as mod

    was = mod.OUTER_MOMENTUM
    try:
        mod.OUTER_MOMENTUM = 0.9
        _, m, _ = diloco.outer_step(outer, {"w": array("f", [1.0])}, shards)
        assert list(m["w"]) == pytest.approx([1.9]), (
            "the module constant was captured at import and is no longer read"
        )
    finally:
        mod.OUTER_MOMENTUM = was


# ─────────────────────────── late groups (D33) ───────────────────────────


def test_the_damping_is_polynomial_in_the_staleness():
    from daemon.models.diloco import staleness_weight

    assert staleness_weight(0) == 1.0
    assert staleness_weight(1) == pytest.approx(2 ** -0.8)
    assert staleness_weight(4) == pytest.approx(5 ** -0.8)
    assert staleness_weight(4) < staleness_weight(2) < staleness_weight(1)


def _late(tmp_path, base: float, own: float, staleness: int = 1):
    from daemon.models.diloco import Late

    return Late(
        staleness=staleness,
        base=_write(tmp_path / f"base-{base}.safetensors", shard(range(4), base)),
        shards=[_write(tmp_path / f"late-{own}.safetensors", shard(range(4), own))],
    )


def test_the_direction_test_compares_against_where_the_others_went(tmp_path):
    """`base - late` against `base - current`. The others moved 1.0 -> 0.9; a
    group that also went down agrees, one that went up does not."""
    from daemon.models.diloco import late_alignment

    current = _write(tmp_path / "current.safetensors", shard(range(4), 0.9))
    assert late_alignment(current, _late(tmp_path, 1.0, 0.7)) == pytest.approx(1.0)
    assert late_alignment(current, _late(tmp_path, 1.0, 1.5)) == pytest.approx(-1.0)
    # Nobody moved: nothing to disagree with.
    still = _write(tmp_path / "still.safetensors", shard(range(4), 1.0))
    assert late_alignment(still, _late(tmp_path, 1.0, 1.5)) == 1.0


def test_a_late_group_adds_its_pseudo_gradient_at_a_damped_share(tmp_path):
    """At mu = 0 the step lands on the groups' mean minus `w(s)/G` of the late
    group's `base - weights`: never more than an on-time group moves it."""
    from daemon.models.diloco import apply_to, staleness_weight

    outer = _write(tmp_path / "outer.safetensors", shard(range(4), 0.9))
    groups = {g: [_write(tmp_path / f"g{g}.safetensors", shard(range(4), 0.8))]
              for g in range(2)}
    out = tmp_path / "out.safetensors"
    apply_to(outer, None, groups, out, tmp_path / "out.mom",
             late=[_late(tmp_path, 1.0, 0.7)])

    want = 0.8 - staleness_weight(1) / 2 * (1.0 - 0.7)
    for got in values_of(out.read_bytes()).values():
        assert got == pytest.approx([want, want], abs=1e-6)


def test_no_late_group_leaves_the_step_byte_identical(tmp_path):
    from daemon.models.diloco import apply_to

    outer = _write(tmp_path / "outer.safetensors", shard(range(4), 0.9))
    groups = {g: [_write(tmp_path / f"g{g}.safetensors", shard(range(4), 0.8 + g / 10))]
              for g in range(2)}
    apply_to(outer, None, groups, tmp_path / "a.safetensors", tmp_path / "a.mom")
    apply_to(outer, None, groups, tmp_path / "b.safetensors", tmp_path / "b.mom", late=[])
    assert (tmp_path / "a.safetensors").read_bytes() == (tmp_path / "b.safetensors").read_bytes()


def test_a_chunk_boundary_changes_nothing_for_a_late_group(tmp_path, monkeypatch):
    from daemon.models import diloco as d

    outer = _write(tmp_path / "outer.safetensors", shard(range(4), 0.9))
    groups = {0: [_write(tmp_path / "g0.safetensors", shard(range(4), 0.8))]}
    late = _late(tmp_path, 1.0, 0.7)
    d.apply_to(outer, None, groups, tmp_path / "whole.st", tmp_path / "w.mom", late=[late])
    monkeypatch.setattr(d, "CHUNK_ELEMS", 1)
    d.apply_to(outer, None, groups, tmp_path / "split.st", tmp_path / "s.mom", late=[late])
    assert (tmp_path / "split.st").read_bytes() == (tmp_path / "whole.st").read_bytes()
    assert d.late_alignment(outer, late) == pytest.approx(1.0)


def test_a_late_group_with_other_parameters_is_refused(tmp_path):
    from daemon.models.diloco import Late, SyncError, late_alignment

    current = _write(tmp_path / "current.safetensors", shard(range(4), 0.9))
    odd = Late(
        staleness=1,
        base=_write(tmp_path / "base.safetensors", shard(range(4), 1.0)),
        shards=[_write(tmp_path / "odd.safetensors", shard(range(3), 0.7))],
    )
    with pytest.raises(SyncError):
        late_alignment(current, odd)


# ─────────────────────── int8 outer sync (D34) ───────────────────────


def _varied(path, rows: int = 3, cols: int = 64, seed: int = 0, dtype: str = "F32"):
    """Layer tensors with values that differ within a block, and one row length
    that is not a multiple of 32 (so the codec falls back to a block per row)."""
    import random

    rnd = random.Random(seed)
    tensors = []
    for i in range(2):
        for name, shape in ((f"model.layers.{i}.mlp.w.weight", (rows, cols)),
                            (f"model.layers.{i}.norm.weight", (cols + 3,))):
            n = math.prod(shape)
            vals = array("f", [rnd.uniform(-2, 2) for _ in range(n)])
            tensors.append(Tensor(name=name, dtype=dtype, shape=shape,
                                  data=from_floats(vals, dtype)))
    return _write(path, write(tensors))


def test_an_int8_slice_is_the_codec_layout_and_close_to_the_weights(tmp_path):
    from daemon.models.diloco import _index_shards, _read_chunk, for_layers_int8_to
    from daemon.models.merger import read_header

    src = _varied(tmp_path / "global.safetensors")
    out = tmp_path / "slice.safetensors"
    assert for_layers_int8_to(src, out, 0, 2) == 4
    kinds = {e.name: (e.dtype, e.shape) for e in read_header(out)[0]}
    assert kinds["model.layers.0.mlp.w.weight"] == ("I8", (3, 64))
    assert kinds["model.layers.0.mlp.w.weight~scale"] == ("F32", (3, 2))
    assert kinds["model.layers.0.norm.weight~scale"] == ("F32", (1,))
    data = sum(e.nbytes for e in read_header(out)[0])
    assert data < sum(e.nbytes for e in read_header(src)[0]) * 0.3  # float32 source

    exact, coded = _index_shards([src]), _index_shards([out])
    for name, w in exact.items():
        a = _read_chunk(w, 0, w.count)
        b = _read_chunk(coded[name], 0, w.count)
        assert abs(a - b).max() <= abs(a).max() / 254 + 1e-6, name


def test_an_int8_upload_averages_as_its_dequantised_values(tmp_path, monkeypatch):
    """The step reads int8 a chunk at a time; a chunk boundary inside a block
    must change nothing."""
    from daemon.models import diloco as d

    outer = _varied(tmp_path / "outer.safetensors", seed=1)
    plain = {g: [_varied(tmp_path / f"g{g}.safetensors", seed=10 + g)] for g in range(2)}
    coded = {}
    for g, (p,) in plain.items():
        q = tmp_path / f"g{g}.int8.safetensors"
        d.for_layers_int8_to(p, q, 0, 2)
        coded[g] = [q]
    dequant = {}
    for g, (q,) in coded.items():
        idx = d._index_shards([q])
        tensors = [
            Tensor(name=n, dtype="F32", shape=w.shape,
                   data=d._read_chunk(w, 0, w.count).astype("<f4").tobytes())
            for n, w in sorted(idx.items())
        ]
        dequant[g] = [_write(tmp_path / f"g{g}.deq.safetensors", write(tensors))]

    d.apply_to(outer, None, dequant, tmp_path / "a.st", tmp_path / "a.mom")
    monkeypatch.setattr(d, "CHUNK_ELEMS", 7)
    d.apply_to(outer, None, coded, tmp_path / "b.st", tmp_path / "b.mom")
    assert (tmp_path / "a.st").read_bytes() == (tmp_path / "b.st").read_bytes()


def test_an_int8_tensor_without_a_matching_scale_is_refused(tmp_path):
    from daemon.models.diloco import SyncError, _index_shards

    bad = write([
        Tensor(name="model.layers.0.w", dtype="I8", shape=(2, 64), data=bytes(128)),
        Tensor(name="model.layers.0.w~scale", dtype="F32", shape=(2, 3),
               data=bytes(24)),
    ])
    with pytest.raises(SyncError):
        _index_shards([_write(tmp_path / "bad.safetensors", bad)])


# ─────────────────── a peer sync's shares (docs/design/PEER_SYNC.md) ───────────────────


def test_owners_split_every_name_once_in_order_by_bytes():
    from daemon.models.diloco import owners

    sizes = {f"model.layers.{i:02d}.w": 100 + 10 * i for i in range(20)}
    for members in (1, 2, 3, 7, 20):
        runs = owners(sizes, members)
        assert len(runs) == members
        assert [n for run in runs for n in run] == sorted(sizes)
        assert all(runs), f"an owner with nothing at {members} members"
        heaviest = max(sum(sizes[n] for n in run) for run in runs)
        assert heaviest <= sum(sizes.values()) / members + max(sizes.values())
    # The same manifest gives the same answer on every member.
    assert owners(dict(reversed(sizes.items())), 3) == owners(sizes, 3)


@pytest.mark.parametrize("coded", [False, True])
@pytest.mark.parametrize("members", [2, 3])
def test_stitched_shares_are_the_outer_step_to_the_byte(tmp_path, monkeypatch, coded, members):
    """Owners that each average their own tensors, stitched, write the file the
    orchestrator writes at `mu = 0` - with or without int8 parts, and with a
    chunk boundary inside a block."""
    from daemon.models import diloco as d

    outer = _varied(tmp_path / "outer.safetensors", seed=1, dtype="BF16")
    parts = []
    for g in range(3):
        p = _varied(tmp_path / f"g{g}.safetensors", seed=10 + g, dtype="BF16")
        if coded:
            q = tmp_path / f"g{g}.int8.safetensors"
            d.for_layers_int8_to(p, q, 0, 2)
            p = q
        parts.append(p)
    monkeypatch.setattr(d, "CHUNK_ELEMS", 7)
    whole = tmp_path / "whole.safetensors"
    d.apply_to(outer, None, {g: [p] for g, p in enumerate(parts)}, whole,
               tmp_path / "w.mom", mu=0.0)

    sizes = {n: w.count for n, w in d._index_shards([parts[0]]).items()}
    shares = []
    for k, names in enumerate(d.owners(sizes, members)):
        share = tmp_path / f"share{k}.safetensors"
        assert d.mean_share_to(parts, names, share) == len(names)
        shares.append(share)
    stitched = tmp_path / "stitched.safetensors"
    assert d.stitch_to(shares, stitched) == len(sizes)
    assert stitched.read_bytes() == whole.read_bytes()


def test_the_mean_at_zero_momentum_is_the_general_step():
    """The shortcut changes nothing the general arithmetic would have written."""
    import numpy as np

    from daemon.models import diloco as d

    rng = np.random.default_rng(7)
    for drift in (1e-3, 1e-1, 1.0):
        theta = (0.05 * rng.standard_normal(1 << 16)).astype(np.float32)
        local = (theta + drift * 0.05 * rng.standard_normal(1 << 16)).astype(np.float32)
        t, lo = theta.astype(np.float64), local.astype(np.float64)
        pseudo = t - lo
        general = (t - (d.OUTER_NESTEROV * pseudo + d.OUTER_GRADIENT * pseudo)).astype(np.float32)
        m = np.zeros_like(theta)
        got, squares = d._advance(theta, local, m, 0.0)
        assert got.tobytes() == general.tobytes()
        assert m.tobytes() == pseudo.astype(np.float32).tobytes()
        assert squares == pytest.approx(float(np.dot(pseudo, pseudo)))


def test_a_share_refuses_parts_that_disagree(tmp_path):
    from daemon.models import diloco as d

    a = _varied(tmp_path / "a.safetensors", rows=3)
    b = _varied(tmp_path / "b.safetensors", rows=4)
    with pytest.raises(d.SyncError):
        d.mean_share_to([a, b], ["model.layers.0.mlp.w.weight"], tmp_path / "s.safetensors")
    with pytest.raises(d.SyncError):
        d.mean_share_to([a], ["model.layers.9.missing"], tmp_path / "s.safetensors")
    with pytest.raises(d.SyncError):
        d.stitch_to([a, a], tmp_path / "t.safetensors")


def test_a_stage_holding_the_embedding_and_the_head_is_served_both(tmp_path):
    """A single-stage group holds everything, and was served only the embedding:
    `is_embed if embedding else ...` never reached the head when both were set,
    so the final norm (and an untied `lm_head`) trained on in each group and was
    never averaged. Found 2026-09-30 when a peer sync loaded 74 tensors where
    the hub had served 73."""
    from daemon.models import diloco as d
    from daemon.models.merger import read_header

    names = ["model.embed_tokens.weight", "model.layers.0.mlp.w.weight",
             "model.norm.weight", "lm_head.weight"]
    blob = write([Tensor(name=n, dtype="F32", shape=(2,),
                         data=from_floats(array("f", [1.0, 2.0]), "F32")) for n in names])
    src = _write(tmp_path / "global.safetensors", blob)
    for slicer in (d.for_layers_to, d.for_layers_int8_to):
        out = tmp_path / f"{slicer.__name__}.safetensors"
        slicer(src, out, 0, 1, embedding=True, head=True)
        got = {e.name for e in read_header(out)[0] if not e.name.endswith(d.SCALE)}
        assert got == set(names), slicer.__name__
    tensors, _ = read(d.for_layers(blob, 0, 1, embedding=True, head=True))
    assert {t.name for t in tensors} == set(names)
    # And each end alone still gets only its own.
    d.for_layers_to(src, tmp_path / "first.st", 0, 1, embedding=True)
    d.for_layers_to(src, tmp_path / "last.st", 0, 1, head=True)
    assert {e.name for e in read_header(tmp_path / "first.st")[0]} == set(names[:2])
    assert {e.name for e in read_header(tmp_path / "last.st")[0]} == set(names[1:])
