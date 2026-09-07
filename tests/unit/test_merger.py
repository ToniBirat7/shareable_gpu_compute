"""Merging full-weight stage shards (D21, step 2).

Every test here is a failure that otherwise produces a file that *loads*. A
merged model is loaded, not inspected, so "it opened" is not evidence.
"""

from __future__ import annotations

import json
import struct

import pytest

from daemon.models.merger import (
    COPY_CHUNK,
    MergeError,
    merge_to,
    plan,
    read_header,
)


def _shard(path, tensors, metadata=None):
    """Write a safetensors file. `tensors` is {name: (dtype, shape, bytes)}."""
    header = {}
    if metadata:
        header["__metadata__"] = metadata
    off = 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [off, off + len(data)]}
        off += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((-len(raw)) % 8)
    path.write_bytes(
        len(raw).to_bytes(8, "little") + raw
        + b"".join(d for _, _, d in tensors.values())
    )
    return path


def _block(i, fill=b"\x01\x02"):
    return {
        f"model.layers.{i}.self_attn.q_proj.weight": ("BF16", (4, 4), fill * 16),
        f"model.layers.{i}.mlp.down_proj.weight": ("BF16", (4, 4), fill * 16),
    }


def _two_stages(tmp_path, layers=4, ends=True):
    a = dict(_block(0)) | dict(_block(1))
    b = dict(_block(2)) | dict(_block(3))
    if ends:
        a["model.embed_tokens.weight"] = ("BF16", (8, 4), b"\xaa" * 64)
        b["lm_head.weight"] = ("BF16", (8, 4), b"\xbb" * 64)
    return {
        "node-a": _shard(tmp_path / "a.safetensors", a),
        "node-b": _shard(tmp_path / "b.safetensors", b),
    }


# ───────────────────────── the happy path ─────────────────────────

def test_shards_merge_in_model_order(tmp_path):
    shards = _two_stages(tmp_path)
    entries, warnings = merge_to(shards, tmp_path / "m.safetensors", 4)
    assert not warnings
    names = [e.name for e in entries]
    # Non-layer tensors first, then layers ascending.
    assert names[:2] == ["lm_head.weight", "model.embed_tokens.weight"]
    assert [e.layer for e in entries[2:]] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_the_merged_file_reads_back_with_every_tensor(tmp_path):
    shards = _two_stages(tmp_path)
    out = tmp_path / "m.safetensors"
    entries, _ = merge_to(shards, out, 4)
    back, _ = read_header(out)
    assert {e.name for e in back} == {e.name for e in entries}
    assert sum(e.nbytes for e in back) == sum(e.nbytes for e in entries)


def test_the_bytes_survive_the_merge(tmp_path):
    """Byte-slicing, so the tensor that comes out is the one that went in."""
    a = {"model.layers.0.w": ("BF16", (2, 2), b"\x11" * 8)}
    b = {"model.layers.1.w": ("BF16", (2, 2), b"\x22" * 8),
         "model.embed_tokens.weight": ("BF16", (2, 2), b"\x33" * 8)}
    shards = {"a": _shard(tmp_path / "a.st", a), "b": _shard(tmp_path / "b.st", b)}
    out = tmp_path / "m.st"
    entries, _ = merge_to(shards, out, 2)
    raw = out.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    body = raw[8 + n:]
    by_name = {e.name: e for e in entries}
    hdr = json.loads(raw[8:8 + n].decode())
    for name, want in (("model.layers.0.w", b"\x11"), ("model.layers.1.w", b"\x22"),
                       ("model.embed_tokens.weight", b"\x33")):
        lo, hi = hdr[name]["data_offsets"]
        assert body[lo:hi] == want * 8, name
        assert by_name[name].nbytes == 8


def test_a_merge_is_reproducible(tmp_path):
    """Two runs over the same shards produce identical bytes, so a merged model
    can be checksummed and compared."""
    shards = _two_stages(tmp_path)
    one = merge_to(shards, tmp_path / "one.st", 4)[0]
    two = merge_to(shards, tmp_path / "two.st", 4)[0]
    assert (tmp_path / "one.st").read_bytes() == (tmp_path / "two.st").read_bytes()
    assert [e.name for e in one] == [e.name for e in two]


# ───────────── the refusals, each one otherwise silent ─────────────

def test_a_missing_layer_is_refused_rather_than_left_at_its_init(tmp_path):
    """The one that matters most. A hole loads, and the model is quietly much
    worse rather than broken."""
    shards = {"a": _shard(tmp_path / "a.st", dict(_block(0)) | dict(_block(3)))}
    with pytest.raises(MergeError, match=r"layer\(s\) 1-2"):
        plan(shards, 4)


def test_the_missing_layer_message_stays_readable_at_scale(tmp_path):
    """A 1B model is 24 layers and a merge can miss most of them."""
    shards = {"a": _shard(tmp_path / "a.st", dict(_block(0)) | dict(_block(5)))}
    with pytest.raises(MergeError, match=r"1-4, 6-23"):
        plan(shards, 24)


def test_two_stages_claiming_one_tensor_are_refused(tmp_path):
    """Overlapping ranges mean one silently wins, and which depends on
    iteration order."""
    shards = {
        "a": _shard(tmp_path / "a.st", dict(_block(0)) | dict(_block(1))),
        "b": _shard(tmp_path / "b.st", dict(_block(1))),
    }
    with pytest.raises(MergeError, match="stage layer ranges overlap"):
        plan(shards, 2)


def test_layers_beyond_the_model_are_refused(tmp_path):
    """Every layer the model has, plus one it does not - so the missing-layer
    check passes and this one is what fires."""
    shards = {"a": _shard(
        tmp_path / "a.st", dict(_block(0)) | dict(_block(1)) | dict(_block(9))
    )}
    with pytest.raises(MergeError, match="but the model has 2"):
        plan(shards, 2)


def test_disagreeing_precision_warns_without_blocking(tmp_path):
    """A stage that ran at a different dtype is worth saying out loud, but
    refusing would strand a run that is otherwise complete."""
    a = dict(_block(0))
    b = {"model.layers.1.mlp.down_proj.weight": ("F32", (4, 4), b"\x00" * 64)}
    b["model.embed_tokens.weight"] = ("BF16", (2, 2), b"\x01" * 8)
    shards = {"a": _shard(tmp_path / "a.st", a), "b": _shard(tmp_path / "b.st", b)}
    _, warnings = plan(shards, 2)
    assert any("precision" in w for w in warnings)


def test_blocks_with_no_embedding_or_head_warn(tmp_path):
    shards = _two_stages(tmp_path, ends=False)
    _, warnings = plan(shards, 4)
    assert any("not loadable on its own" in w for w in warnings)


def test_a_truncated_shard_is_refused_at_its_header(tmp_path):
    path = _shard(tmp_path / "a.st", dict(_block(0)))
    with path.open("r+b") as fh:
        fh.truncate(path.stat().st_size - 8)
    with pytest.raises(MergeError, match="truncated"):
        read_header(path)


def test_a_truncated_body_is_caught_at_the_header_not_at_the_copy(tmp_path):
    """Worth pinning which check fires. `read_header` validates that every
    tensor's offsets fall inside the file, so a shard truncated on disk is
    refused before a single byte is moved - the copy loop's own guard is for the
    narrower case in the next test."""
    a = dict(_block(0))
    a["model.embed_tokens.weight"] = ("BF16", (2, 2), b"\x01" * 8)
    path = _shard(tmp_path / "a.st", a)
    raw = bytearray(path.read_bytes())
    del raw[-4:]                       # body short, header unchanged
    path.write_bytes(bytes(raw))
    with pytest.raises(MergeError, match="the shard is truncated"):
        merge_to({"a": path}, tmp_path / "m.st", 1)


def test_the_copy_loop_refuses_a_source_that_shrinks_under_it(tmp_path):
    """Defence against the race `read_header` cannot cover: a shard replaced or
    truncated between being planned and being copied. Without the guard the
    merged file is short and its header still claims the full length."""
    import io

    from daemon.models.merger import Entry, _copy

    e = Entry(name="w", dtype="BF16", shape=(4,), begin=0, end=64, source="a.st")
    with pytest.raises(MergeError, match="truncated after its header"):
        _copy(io.BytesIO(b"\x00" * 10), io.BytesIO(), 64, e)


def test_an_interrupted_merge_leaves_no_file(tmp_path):
    """Rather than a short one with a valid header, which the next attempt would
    refuse - having already replaced the last good merge."""
    a = dict(_block(0))
    a["model.embed_tokens.weight"] = ("BF16", (2, 2), b"\x01" * 8)
    path = _shard(tmp_path / "a.st", a)
    raw = bytearray(path.read_bytes())
    del raw[-4:]
    path.write_bytes(bytes(raw))
    out = tmp_path / "m.st"
    with pytest.raises(MergeError):
        merge_to({"a": path}, out, 1)
    assert not out.exists()
    assert not out.with_suffix(out.suffix + ".partial").exists()


def test_a_file_that_is_not_safetensors_is_refused(tmp_path):
    p = tmp_path / "junk.st"
    p.write_bytes(b"not a safetensors file at all, but long enough")
    with pytest.raises(MergeError, match="header length"):
        read_header(p)


def test_a_header_that_is_not_json_is_refused(tmp_path):
    p = tmp_path / "bad.st"
    body = b"{{{ not json"
    p.write_bytes(struct.pack("<Q", len(body)) + body + b"\x00" * 8)
    with pytest.raises(MergeError, match="not JSON"):
        read_header(p)


def test_no_shards_is_refused(tmp_path):
    with pytest.raises(MergeError, match="no shards"):
        plan({}, 4)


# ───────────────────────── the streaming claim ─────────────────────────

def test_a_shard_larger_than_the_copy_buffer_merges_intact(tmp_path):
    """Peak memory is one COPY_CHUNK, not one model. A tensor spanning several
    chunks is where an off-by-one in the copy loop would show."""
    size = COPY_CHUNK * 2 + 12345
    big = {"model.layers.0.w": ("U8", (size,), bytes(range(256)) * (size // 256) + b"\x00" * (size % 256)),
           "model.embed_tokens.weight": ("U8", (4,), b"\xff\xfe\xfd\xfc")}
    path = _shard(tmp_path / "big.st", big)
    out = tmp_path / "m.st"
    merge_to({"a": path}, out, 1)
    raw = out.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    hdr = json.loads(raw[8:8 + n].decode())
    lo, hi = hdr["model.layers.0.w"]["data_offsets"]
    assert hi - lo == size
    assert raw[8 + n + lo : 8 + n + hi] == big["model.layers.0.w"][2]


def test_an_adapter_is_not_warned_for_having_no_embedding(tmp_path):
    """A LoRA adapter has no embedding or head by definition: it is the low-rank
    matrices and nothing else, and it loads onto a base rather than alone.

    The warning is about a *full-weight* merge missing its ends. Emitting it for
    an adapter told a student their perfectly good 504-tensor QLoRA artefact was
    "not loadable on its own" - true of every adapter ever made, and not a
    problem. Seen on the live Qwen3-4B run.
    """
    shard = _shard(tmp_path / "a.safetensors", {
        f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight":
            ("BF16", (4, 4), b"\x01\x02" * 16)
        for i in range(2) for ab in ("A", "B")
    })
    _, warnings = plan({"node-a": shard}, 2)
    assert not any("no embedding" in w for w in warnings), warnings


def test_a_full_weight_merge_still_says_when_its_ends_are_missing(tmp_path):
    """The case the warning exists for: block weights with no embedding is a
    file that loads and is a different model."""
    shard = _shard(tmp_path / "w.safetensors", {
        **_block(0), **_block(1),
    })
    _, warnings = plan({"node-a": shard}, 2)
    assert any("no embedding" in w for w in warnings), warnings


def test_the_streaming_merge_carries_the_optimiser_scalars_too(tmp_path):
    """Which merge runs is decided by size: a 360M checkpoint takes the
    streaming path and a 135M one does not. Fixing only the in-memory merge left
    the optimiser's step counts surviving on small models and vanishing on large
    ones, which is worse than losing them everywhere - it fails where nothing is
    watching.

    Found on hardware. The resumed trainer loaded every moment and then died in
    bitsandbytes on `state["step"] += 1`.
    """
    import json

    from daemon.models.adapter import Tensor, write
    from daemon.models.merger import merge_to, read_header

    def shard(path, layer, scalars):
        path.write_bytes(write(
            [Tensor(name=f"model.layers.{layer}.self_attn.q_proj.weight",
                    dtype="F32", shape=(2, 2), data=b"\x02" * 16)],
            {"format": "pt", "scalars": json.dumps(scalars)},
        ))
        return path

    shards = {
        "a": shard(tmp_path / "a.safetensors", 0, {"model.layers.0.q|step": [3.0, False]}),
        "b": shard(tmp_path / "b.safetensors", 1, {"model.layers.1.q|step": [4.0, False]}),
    }
    out = tmp_path / "merged.safetensors"
    merge_to(shards, out, num_layers=2)

    _, metadata = read_header(out)
    assert json.loads(metadata["scalars"]) == {
        "model.layers.0.q|step": [3.0, False],
        "model.layers.1.q|step": [4.0, False],
    }


def test_a_caller_that_names_its_own_metadata_still_wins(tmp_path):
    """The artefact path sets PEFT's keys and those are what make an adapter
    loadable by anyone who was not us."""
    import json

    from daemon.models.adapter import Tensor, write
    from daemon.models.merger import merge_to, read_header

    src = tmp_path / "a.safetensors"
    src.write_bytes(write(
        [Tensor(name="model.layers.0.self_attn.q_proj.weight",
                dtype="F32", shape=(2, 2), data=b"\x02" * 16)],
        {"scalars": json.dumps({"x|step": [1.0, False]})},
    ))
    out = tmp_path / "m.safetensors"
    merge_to({"a": src}, out, num_layers=1, metadata={"format": "pt", "scalars": "{}"})

    _, metadata = read_header(out)
    assert metadata["scalars"] == "{}", "the caller's own value was overwritten"
    assert metadata["format"] == "pt"
