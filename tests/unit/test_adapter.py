"""Tests for collecting the artefact a fine-tuning job exists to produce.

Every check here is about the same failure: a merged adapter that loads
perfectly and is not the model that was trained. A missing layer is not a
partial result, it is a wrong one, and nothing downstream would ever notice.

No torch. That is the point of parsing the format directly, and it is why these
run in an image that has never installed it.
"""

from __future__ import annotations

import json

import pytest

from daemon.models.adapter import (
    AdapterError,
    Tensor,
    _summarise,
    merge,
    peft_config,
    read,
    write,
)

TARGETS = ("q_proj", "v_proj")


def key(layer: int, target: str, ab: str) -> str:
    return f"base_model.model.model.layers.{layer}.self_attn.{target}.lora_{ab}.weight"


def shard(layers: range, fill: bytes = b"\x01") -> bytes:
    """One stage's worth of adapter weights, in PEFT's key convention."""
    tensors = [
        Tensor(name=key(i, t, ab), dtype="F32", shape=(2, 4), data=fill * 32)
        for i in layers
        for t in TARGETS
        for ab in ("A", "B")
    ]
    return write(tensors)


# ───────────────────────── the format ─────────────────────────


def test_a_file_survives_a_round_trip():
    t = [
        Tensor(name="a", dtype="F32", shape=(2, 2), data=b"\x00" * 16),
        Tensor(name="b", dtype="BF16", shape=(4,), data=b"\x01" * 8),
    ]
    back, meta = read(write(t, {"format": "pt"}))
    assert [(x.name, x.dtype, x.shape, x.data) for x in back] == [
        (x.name, x.dtype, x.shape, x.data) for x in t
    ]
    assert meta == {"format": "pt"}


def test_the_data_section_is_eight_byte_aligned():
    """Nothing here reads tensors in place, but a consumer memory-mapping them
    will, and the specification asks for it."""
    blob = write([Tensor(name="x", dtype="F32", shape=(1,), data=b"\x00" * 4)])
    n = int.from_bytes(blob[:8], "little")
    assert (8 + n) % 8 == 0


def test_a_truncated_file_is_refused_not_read_as_empty():
    with pytest.raises(AdapterError):
        read(b"\x00" * 4)


def test_a_header_longer_than_the_file_is_refused():
    """Checked before slicing. Otherwise a corrupt length reads as an empty
    header and the file looks like a valid adapter with no weights in it."""
    with pytest.raises(AdapterError, match="does not fit"):
        read((9999).to_bytes(8, "little") + b"{}")


def test_offsets_outside_the_data_are_refused():
    header = json.dumps({"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 999]}})
    raw = header.encode()
    with pytest.raises(AdapterError, match="outside the data"):
        read(len(raw).to_bytes(8, "little") + raw + b"\x00" * 8)


def test_a_header_that_is_not_json_is_refused():
    with pytest.raises(AdapterError, match="not JSON"):
        read((4).to_bytes(8, "little") + b"nope")


# ───────────────────────── the merge ─────────────────────────


def test_disjoint_shards_become_one_adapter():
    merged, warnings = merge({"lab0": shard(range(0, 4)), "lab1": shard(range(4, 8))}, 8)
    tensors, _ = read(merged)
    assert warnings == []
    assert {t.layer for t in tensors} == set(range(8))
    assert len(tensors) == 8 * len(TARGETS) * 2


def test_the_merge_is_ordered_by_layer_whatever_order_the_shards_arrived():
    """A reproducible artefact is worth a sort: the same run must not produce
    two different files depending on which laptop uploaded first."""
    a, b = shard(range(0, 4)), shard(range(4, 8))
    first, _ = merge({"lab0": a, "lab1": b}, 8)
    second, _ = merge({"lab1": b, "lab0": a}, 8)
    assert first == second
    layers = [t.layer for t in read(first)[0]]
    assert layers == sorted(layers)


def test_a_missing_layer_is_refused():
    """The dangerous case. A gap loads as the untouched base for those layers,
    so the file works, produces different output, and says nothing."""
    with pytest.raises(AdapterError, match="layer"):
        merge({"lab0": shard(range(0, 4))}, 8)


def test_a_layer_claimed_by_two_stages_is_refused():
    """The plan overlapped. One set of weights would silently win."""
    with pytest.raises(AdapterError, match="both"):
        merge({"lab0": shard(range(0, 5)), "lab1": shard(range(4, 8))}, 8)


def test_the_gap_is_reported_as_ranges_not_as_a_list_of_numbers():
    with pytest.raises(AdapterError) as e:
        merge({"lab0": shard(range(0, 2))}, 36)
    assert "2-35" in str(e.value)


def test_a_tensor_with_no_layer_index_is_kept_and_mentioned():
    """An embedding or head adapter has no layer number. Dropping it silently
    would lose real weights; keeping it quietly would hide a key this does not
    understand."""
    extra = write([Tensor(name="base_model.model.lm_head.lora_A.weight",
                          dtype="F32", shape=(2, 2), data=b"\x02" * 16)])
    merged, warnings = merge({"lab0": shard(range(0, 2)), "lab1": extra}, 2)
    assert any("lm_head" in w for w in warnings)
    assert any(t.name.endswith("lm_head.lora_A.weight") for t in read(merged)[0])


def test_summarise_collapses_runs():
    assert _summarise([0, 1, 2, 7]) == "0-2, 7"
    assert _summarise([5]) == "5"
    assert _summarise([]) == ""


# ───────────────────────── the config ─────────────────────────


def test_the_config_is_peft_s_schema():
    """An adapter only this project can load is not something a student can take
    anywhere, which is the entire reason for handing it back."""
    c = peft_config("HuggingFaceTB/SmolLM2-1.7B", 8, 16, TARGETS)
    assert c["peft_type"] == "LORA"
    assert c["task_type"] == "CAUSAL_LM"
    assert c["r"] == 8 and c["lora_alpha"] == 16
    assert c["target_modules"] == ["q_proj", "v_proj"]
    assert c["base_model_name_or_path"] == "HuggingFaceTB/SmolLM2-1.7B"


def test_optimiser_moment_keys_carry_a_layer_index():
    """Adam's moments are keyed off the same tensors as the adapter, so letting
    them carry a layer index means `merge()` assembles an optimiser checkpoint
    with the overlap and completeness guarantees it gives an adapter - rather
    than needing a second implementation of both."""
    from daemon.models.adapter import Tensor

    weight = Tensor(
        name="base_model.model.layers.7.self_attn.q_proj.lora_A.weight",
        dtype="F32", shape=(4, 8), data=b"",
    )
    moment = Tensor(name=weight.name + ".exp_avg", dtype="F32", shape=(4, 8), data=b"")
    sq = Tensor(name=weight.name + ".exp_avg_sq", dtype="F32", shape=(4, 8), data=b"")

    assert weight.layer == 7
    assert moment.layer == 7
    assert sq.layer == 7


def test_a_key_outside_any_block_has_no_layer():
    """The pattern must not start matching things that are not per-layer.

    The embedding and the output head are the whole point: they belong to the
    ends of the model rather than to a block, `for_layers` must not hand them to
    a stage by layer range, and `merge` must not count them toward completeness.
    """
    from daemon.models.adapter import Tensor

    for name in (
        "base_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm.weight",
    ):
        assert Tensor(name=name, dtype="F32", shape=(1,), data=b"").layer is None, name


def test_a_full_weight_key_carries_its_layer():
    """D21's `--mode pretrain` writes the module paths the model itself reports,
    with no `lora_` anywhere in them. These used to answer `None`, so
    `for_layers` found nothing for any range and every DiLoCo fetch of a
    pre-training run got a 409 - after the upload and the averaging had both
    already succeeded."""
    from daemon.models.adapter import Tensor

    for name, want in (
        ("model.layers.7.self_attn.q_proj.weight", 7),
        ("layers.0.mlp.up_proj.weight", 0),
        ("model.layers.15.input_layernorm.weight", 15),
        # The LoRA convention still wins where it applies: an adapter key
        # matches both patterns and must keep answering the same as before.
        ("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight", 3),
    ):
        got = Tensor(name=name, dtype="F32", shape=(1,), data=b"").layer
        assert got == want, f"{name} -> {got}"


def test_a_merge_carries_the_optimiser_scalars_and_nothing_else():
    """Found on hardware, as a crash. The merged resume copy had no
    `__metadata__` at all, so a recovery restored Adam's moments and corrected
    them for a history of zero steps - the moments without the step count, which
    is most of the point thrown away silently.

    The union is right only because the scalars are keyed by parameter and the
    shards hold disjoint parameters. An adapter's own metadata is not merged:
    `base_model` from two shards is one value or a contradiction.
    """
    import json

    from daemon.models.adapter import Tensor, merge, read, write

    def shard(layer: int, scalars: dict) -> bytes:
        return write(
            [Tensor(
                name=f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_A.weight",
                dtype="F32", shape=(2, 2), data=b"\x01" * 16,
            )],
            {"format": "pt", "base_model": f"whoever-{layer}",
             "scalars": json.dumps(scalars)},
        )

    blob, warnings = merge(
        {
            "a": shard(0, {"model.layers.0.q|step": [7.0, False]}),
            "b": shard(1, {"model.layers.1.q|step": [9.0, False]}),
        },
        num_layers=2,
    )
    _, metadata = read(blob)
    assert json.loads(metadata["scalars"]) == {
        "model.layers.0.q|step": [7.0, False],
        "model.layers.1.q|step": [9.0, False],
    }
    assert "base_model" not in metadata, "a contradiction was merged into a value"
    assert not warnings


def test_a_merge_of_shards_with_no_metadata_writes_none():
    """The ordinary adapter case. A `__metadata__` of empty objects would be
    noise in every artefact a student downloads."""
    from daemon.models.adapter import Tensor, merge, read, write

    def shard(layer: int) -> bytes:
        return write([Tensor(
            name=f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_A.weight",
            dtype="F32", shape=(2, 2), data=b"\x01" * 16,
        )])

    blob, _ = merge({"a": shard(0)}, num_layers=1)
    assert read(blob)[1] == {}
