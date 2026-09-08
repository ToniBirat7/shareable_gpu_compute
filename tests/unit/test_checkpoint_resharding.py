"""Sprint E's acceptance: a checkpoint outlives the topology that wrote it.

> A shard set written at `G=3, P=1` loads at `G=2, P=2`, and a resume writes
> back every tensor it read.

**Not** bit-exactness against an uninterrupted run. Spike 8 measured CPU against
CUDA diverging 144x more than CPU against CPU, and a resumed run lands on
different hardware by design. What has to be exact is *state completeness*: every
tensor that was written is read by exactly one stage of the new arrangement, and
every tensor read is written back.

The whole of the resharding rule is `manifest.owns`, and these tests are mostly
about the ways a split can be wrong that still produce a model:

- a tensor no stage reads is lost at the next writeback, silently, because the
  merged file that results is complete for the layers it does have
- a tensor two stages read ends up in two shards, which `merger.plan` refuses -
  loudly, which is the better of the two failures and still a stopped job

Torch is not needed for any of it. The manifest is pure Python for exactly this
reason: deciding what to load is not a tensor operation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daemon.models import manifest
from daemon.models.merger import MergeError, merge_to, plan, read_header

# A four-layer model with both ends, which is the smallest thing that can be
# split two ways and still have somewhere for `model.norm` to go wrong.
LAYERS = 4


def tensor(name: str, size: int = 8) -> tuple[str, dict, bytes]:
    return name, {"dtype": "F32", "shape": [2, 1], "data_offsets": None}, b"\x02" * size


def shard(path: Path, names: list[str]) -> Path:
    """A safetensors file holding exactly these tensors, written by hand.

    By hand rather than through torch: the merge and the manifest both read
    headers, and a test that needed a tensor library to produce one would not
    run in the image the rest of the suite runs in.
    """
    body = b""
    header: dict = {}
    for name in names:
        header[name] = {
            "dtype": "F32", "shape": [2, 1],
            "data_offsets": [len(body), len(body) + 8],
        }
        body += b"\x02" * 8
    blob = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(len(blob).to_bytes(8, "little"))
        fh.write(blob)
        fh.write(body)
    return path


def whole_model() -> list[str]:
    """Every tensor a four-layer model has, both ends included."""
    names = ["model.embed_tokens.weight"]
    for i in range(LAYERS):
        names += [
            f"model.layers.{i}.self_attn.q_proj.weight",
            f"model.layers.{i}.mlp.up_proj.weight",
        ]
    # The one that was lost once: outside a block, named like neither end.
    names += ["model.norm.weight", "lm_head.weight"]
    return names


def split(layer_start: int, layer_end: int, *, embed: bool, head: bool) -> dict:
    return {
        "layer_start": layer_start, "layer_end": layer_end,
        "holds_embedding": embed, "holds_head": head,
    }


@pytest.fixture
def day_one(tmp_path):
    """`G=3, P=1`: three groups, one stage each, every stage the whole model."""
    paths = {
        f"lab{g}": shard(tmp_path / f"g{g}.safetensors", whole_model())
        for g in range(3)
    }
    out = tmp_path / "resume.safetensors"
    # One group's, because the groups diverge - the same rule `freeze_checkpoint`
    # applies. Merging all three would be refused for overlapping.
    entries, _ = merge_to({"lab0": paths["lab0"]}, out, LAYERS)
    got = manifest.build(
        job_id="j", step=400, mode="pretrain", num_layers=LAYERS,
        entries=entries,
        groups={0: ["lab0"], 1: ["lab1"], 2: ["lab2"]},
        stages=[split(0, LAYERS, embed=True, head=True) | {"node_id": "lab0"}],
        optimizer="adamw8bit", optimizer_tensors=len(entries),
        sources={paths["lab0"].name: "lab0"},
    )
    return tmp_path, out, got


# ───────────────────────── the acceptance ─────────────────────────


def test_a_g3_p1_checkpoint_loads_at_g2_p2_and_every_tensor_is_read_once(day_one):
    """The acceptance, stated as the two things that can go wrong.

    Day 1 is three machines each holding all four layers. Day 2 is a room of
    smaller cards the planner splits into two-stage pipelines. Nothing about the
    checkpoint knows that, and nothing has to.
    """
    _, _, got = day_one
    day_two = [
        split(0, 2, embed=True, head=False),
        split(2, 4, embed=False, head=True),
    ]
    assert manifest.covers(got, day_two) == []

    first = manifest.wanted_by(got, day_two[0])
    second = manifest.wanted_by(got, day_two[1])
    assert set(first) & set(second) == set(), "two stages hold one tensor"
    assert set(first) | set(second) == set(got["tensors"]), "a tensor nobody holds"

    # And each half is what it should be, not merely disjoint.
    assert "model.embed_tokens.weight" in first
    assert "model.layers.1.mlp.up_proj.weight" in first
    assert "model.layers.2.self_attn.q_proj.weight" in second
    assert "lm_head.weight" in second
    assert "model.norm.weight" in second, (
        "the final norm belongs to an end, and belonged to neither once"
    )


def test_the_resharded_stages_write_back_a_complete_model(day_one, tmp_path):
    """Every tensor read at step 400 is written back at the next checkpoint.

    This is the half that a `covers` check alone does not prove: the new stages
    have to produce shards that merge into a whole model again, or the run has
    resharded once and can never be resharded back.
    """
    _, _, got = day_one
    day_two = [
        split(0, 2, embed=True, head=False),
        split(2, 4, embed=False, head=True),
    ]
    written = {
        f"node-a{i}": shard(
            tmp_path / f"day2-stage{i}.safetensors", manifest.wanted_by(got, st)
        )
        for i, st in enumerate(day_two)
    }
    out = tmp_path / "resume-day2.safetensors"
    entries, warnings = merge_to(written, out, LAYERS)
    assert [e.name for e in entries] and not [w for w in warnings if "layer" in w]

    back, _ = read_header(out)
    assert {e.name for e in back} == set(got["tensors"]), (
        "the day-two writeback is not the model day one wrote"
    )


def test_a_split_that_reads_a_tensor_twice_is_named_before_the_merge_refuses_it(
    day_one, tmp_path
):
    """Two stages claiming one layer is caught by `merger.plan` - loudly, which
    is the better failure. `covers` says so before anybody has written a shard."""
    _, _, got = day_one
    overlapping = [
        split(0, 3, embed=True, head=False),
        split(2, 4, embed=False, head=True),
    ]
    complaints = manifest.covers(got, overlapping)
    assert complaints and "more than one stage" in complaints[0]

    written = {
        f"node-a{i}": shard(
            tmp_path / f"bad{i}.safetensors", manifest.wanted_by(got, st)
        )
        for i, st in enumerate(overlapping)
    }
    with pytest.raises(MergeError, match="overlap"):
        plan(written, LAYERS)


def test_a_split_that_leaves_a_tensor_unread_is_the_dangerous_one(day_one):
    """A gap does not raise anywhere. The stages that do exist write a set that
    merges into a model missing a layer, and a model with a hole in it loads."""
    _, _, got = day_one
    gapped = [
        split(0, 2, embed=True, head=False),
        split(3, 4, embed=False, head=True),      # layer 2 belongs to nobody
    ]
    complaints = manifest.covers(got, gapped)
    assert complaints and "no stage reads" in complaints[0]
    seen = set(manifest.wanted_by(got, gapped[0])) | set(manifest.wanted_by(got, gapped[1]))
    assert "model.layers.2.self_attn.q_proj.weight" not in seen


def test_dropping_a_group_does_not_change_what_a_checkpoint_holds(day_one):
    """Sprint D shrinks `G`, and `G` is not in the tensor table at all.

    A checkpoint is one group's weights: the groups are copies of one model that
    have diverged, so two of three going away costs nothing a resume needs. That
    is why shrink and resharding compose rather than interacting.
    """
    _, _, got = day_one
    assert set(got["plan"]["groups"]) == {"0", "1", "2"}
    assert set(got["tensors"]) == set(whole_model())
    only = [split(0, LAYERS, embed=True, head=True)]
    assert manifest.covers(got, only) == []


# ───────────────────────── the manifest itself ─────────────────────────


def test_a_manifest_round_trips_and_a_future_version_is_refused(day_one, tmp_path):
    """Refused rather than read optimistically. A manifest is an index into
    somebody else's bytes, and reading a layout it does not describe is the one
    failure that produces a model rather than an error."""
    _, _, got = day_one
    path = manifest.write(tmp_path / "resume.manifest.json", got)
    assert manifest.read(path)["step"] == 400

    ahead = dict(got, version=manifest.VERSION + 1)
    manifest.write(path, ahead)
    with pytest.raises(manifest.ManifestError, match="manifest version"):
        manifest.read(path)


def test_the_manifest_is_checked_against_the_file_it_describes(day_one):
    """The tensor table duplicates the safetensors header so a reader need not
    open a multi-gigabyte file to answer questions about it. Duplication nothing
    checks is how two sources for one fact drift."""
    _, out, got = day_one
    entries, _ = read_header(out)
    assert manifest.disagreements(got, entries) == []

    lying = json.loads(json.dumps(got))
    lying["tensors"]["model.norm.weight"]["shape"] = [99]
    lying["tensors"]["model.invented.weight"] = {"dtype": "F32", "shape": [1]}
    said = manifest.disagreements(lying, entries)
    assert any("model.norm.weight: shape" in s for s in said)
    assert any("model.invented.weight" in s for s in said)


def test_the_manifest_records_which_machine_each_tensor_came_from(day_one):
    """The merged file cannot say, and after a re-plan it is the only record of
    who trained what."""
    _, _, got = day_one
    assert {t["from"] for t in got["tensors"].values()} == {"lab0"}
    assert got["optimizer"] == {
        "kind": "adamw8bit", "tensors": len(got["tensors"]), "present": True,
    }


def test_a_partial_manifest_write_never_replaces_a_good_one(tmp_path):
    """Renamed into place, for the reason the corpus and every merge are: a
    manifest truncated by a crash is valid-looking JSON right up to the point it
    is not, and the reader that finds it has no way to tell."""
    path = tmp_path / "m.json"
    manifest.write(path, {"version": manifest.VERSION, "tensors": {}, "step": 1})
    assert not list(tmp_path.glob("m.json.partial*"))
    assert manifest.read(path)["step"] == 1


def test_every_tensor_outside_a_block_belongs_to_exactly_one_end():
    """`positional` is exhaustive by construction, and `model.norm` is why.

    It used to match `lm_head`/`output` positively and return "neither" for
    anything else, so the final RMSNorm was never unfrozen, never written, and
    loaded from the artefact at its untouched `1.0` initialisation - a model
    that loads perfectly and generates.
    """
    for name in ("model.norm.weight", "lm_head.weight", "model.embed_tokens.weight",
                 "transformer.wte.weight", "something.an.architecture.adds"):
        embed, head = manifest.positional(name)
        assert embed != head, f"{name} belongs to neither end or to both"
    assert manifest.positional("model.layers.3.mlp.up_proj.weight") == (False, False)


def test_the_trainer_and_the_manifest_share_one_rule():
    """Two copies of `positional` that drifted would put a tensor in a shard
    nobody reads. The trainer imports it rather than keeping its own."""
    trainer = pytest.importorskip(
        "trainer", reason="run with ./scripts/ops/test.sh --torch"
    )
    assert trainer._positional("model.norm.weight") == manifest.positional(
        "model.norm.weight"
    )
    assert trainer._positional.__module__ == "trainer"
    for name in whole_model():
        assert trainer._positional(name) == manifest.positional(name)
