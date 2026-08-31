"""Tests for the stage-boundary call contract.

The parts of `boundary.py` that decide *what to pass a decoder block* are plain
Python, so they can be tested here even though the test image installs no torch.
That is the half worth pinning: a transformers release that adds or drops a
keyword argument breaks a run at the boundary, and the failure surfaces deep
inside a distributed job where it is expensive to diagnose.
"""

from __future__ import annotations

from typing import Any

import pytest

from daemon.models.boundary import call_layer, run_epilogue, run_layers

FULL_KWARGS: dict[str, Any] = {
    "attention_mask": "MASK",
    "position_ids": "POS",
    "position_embeddings": "ROT",
    "cache_position": "CACHE",
    "past_key_value": None,
    "past_key_values": None,
    "use_cache": False,
}


class FakeLayer:
    """A stand-in decoder block that records what it was called with."""

    def __init__(self, *, accepts: tuple[str, ...], returns_tuple: bool = True):
        self.accepts = accepts
        self.returns_tuple = returns_tuple
        self.seen: dict[str, Any] | None = None
        # `call_layer` reads the signature of `forward`, so build one that takes
        # exactly the named arguments.
        params = ", ".join(f"{a}=None" for a in accepts)
        ns: dict[str, Any] = {}
        exec(  # noqa: S102 - constructing a signature is the point of the fake
            f"def forward(self, hidden_states, {params}):\n"
            f"    self.seen = dict({', '.join(f'{a}={a}' for a in accepts)})\n"
            f"    out = hidden_states + '|' + (self.name or '')\n"
            f"    return (out,) if self.returns_tuple else out\n",
            ns,
        )
        self.forward = ns["forward"].__get__(self)
        self.name = ""

    def __call__(self, hidden_states, **kw):
        return self.forward(hidden_states, **kw)


def test_only_arguments_the_block_accepts_are_passed():
    """A block from an older version must not be handed newer keywords."""
    layer = FakeLayer(accepts=("position_embeddings",))
    call_layer(layer, "h", FULL_KWARGS)
    assert layer.seen == {"position_embeddings": "ROT"}


def test_a_block_accepting_everything_receives_everything():
    layer = FakeLayer(accepts=tuple(FULL_KWARGS))
    call_layer(layer, "h", FULL_KWARGS)
    assert layer.seen == FULL_KWARGS


def test_arguments_outside_the_contract_are_never_passed():
    """The kwargs dict is not forwarded wholesale.

    A block whose signature happens to accept an unrelated name must not have it
    filled in from our dict; only the boundary contract crosses.
    """
    layer = FakeLayer(accepts=("position_embeddings", "adapter_state"))
    call_layer(layer, "h", {**FULL_KWARGS, "adapter_state": "LEAK"})
    assert layer.seen == {"position_embeddings": "ROT", "adapter_state": None}


def test_tuple_and_bare_tensor_returns_are_both_unwrapped():
    """Blocks have returned both shapes across versions."""
    as_tuple = FakeLayer(accepts=("position_embeddings",), returns_tuple=True)
    as_bare = FakeLayer(accepts=("position_embeddings",), returns_tuple=False)
    assert call_layer(as_tuple, "h", FULL_KWARGS) == call_layer(as_bare, "h", FULL_KWARGS)


def test_run_layers_covers_the_half_open_range_in_order():
    layers = []
    for i in range(6):
        lyr = FakeLayer(accepts=("position_embeddings",))
        lyr.name = str(i)
        layers.append(lyr)
    out = run_layers(layers, "h", FULL_KWARGS, 2, 5)
    assert out == "h|2|3|4", "layers [2, 5) run once each, in order"
    assert layers[1].seen is None and layers[5].seen is None


def test_run_layers_on_an_empty_range_is_a_pass_through():
    """A stage can legitimately own no layers while holding the head."""
    layers = [FakeLayer(accepts=("position_embeddings",))]
    assert run_layers(layers, "h", FULL_KWARGS, 0, 0) == "h"


class RMSNorm:
    """Matched by class name, which is how `find_final_norm` discovers it."""

    def __call__(self, h: str) -> str:
        return h + "|norm"


class Inner:
    def __init__(self, with_norm: bool):
        self.norm = RMSNorm() if with_norm else None

    def named_children(self):
        if self.norm is not None:
            yield "norm", self.norm


class FakeModel:
    base_model_prefix = "model"

    def __init__(self, with_norm: bool = True):
        self.model = Inner(with_norm)
        self.lm_head = lambda h: h + "|head"
        self.config = None


def test_epilogue_applies_the_final_norm_before_the_head():
    assert run_epilogue(FakeModel(), "h") == "h|norm|head"


def test_epilogue_refuses_an_architecture_whose_final_norm_it_cannot_find():
    """It used to tolerate this, and the toleration was the bug.

    `getattr(model.model, "norm", None)` turned "nests its norm elsewhere" into
    "train without one". A model missing only its final norm still produces a
    plausible loss curve, so nothing downstream would ever have noticed - which
    is exactly what D19 forbids.
    """
    from daemon.models.boundary import EpilogueError

    with pytest.raises(EpilogueError, match="exactly one final norm"):
        run_epilogue(FakeModel(with_norm=False), "h")
