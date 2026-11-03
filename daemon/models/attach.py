"""Adapters attached to a served model at request time, one per conversation (Q5).

A pool trains adapters over a frozen base (D2) and serves the base to many
people at once (Q3). Putting those together the usual way - merge the adapter
into the weights - would mean one loaded model per adapter, on cards that hold
one. So the base stays as it is and the adapter is an addition made **per row**:
in a batch of eight conversations, three may be answered by one adapter, two by
another and three by the base alone, in the same pass.

A projection an adapter touches is wrapped once, the first time any adapter
names it, and holds the low-rank pair of every adapter loaded since. Which
adapter each row of the pass belongs to is said in one place (`Routing`) by the
stage before the pass, the way it says each row's position.

The arithmetic is the trainer's own (`LoRALinear.forward`): the update is
computed in the adapter's precision and cast to whatever the base returned.

Torch is imported at the top: this is only ever imported where a model is.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from daemon.models.boundary import find_decoder_layers

# PEFT's naming, which is what the pool's artefact is written in.
PREFIX = "base_model.model."
A, B = ".lora_A.weight", ".lora_B.weight"
# Adapters a stage keeps loaded. An adapter is megabytes; the limit is there so
# a pool that has trained hundreds does not grow a serving stage without end.
KEPT = 16


class AttachError(ValueError):
    """This adapter cannot be attached to this model."""


class Routing:
    """Which adapter each row of the next pass belongs to; None is the base."""

    def __init__(self) -> None:
        self.rows: list[str | None] = []


# torch is not in the image mypy runs in, so `nn.Module` is `Any` to it.
class AttachedLinear(nn.Module):  # type: ignore[misc]
    """A frozen projection, plus whichever adapter each row asked for."""

    def __init__(self, base: nn.Module, routing: Routing) -> None:
        super().__init__()
        self.base = base
        self.routing = routing
        self.pairs: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.base(x)
        rows = self.routing.rows
        for name in {r for r in rows if r is not None and r in self.pairs}:
            a, b, scale = self.pairs[name]
            if all(r == name for r in rows):
                return out + ((x.to(a.dtype) @ a.T @ b.T) * scale).to(out.dtype)
            idx = torch.tensor([i for i, r in enumerate(rows) if r == name], device=x.device)
            delta = (x[idx].to(a.dtype) @ a.T @ b.T) * scale
            out = out.index_add(0, idx, delta.to(out.dtype))
        return out


class Attached:
    """The adapters one stage holds, over the layers `[start, end)` it owns."""

    def __init__(self, model: Any, start: int, end: int, device: Any, dtype: Any) -> None:
        self.routing = Routing()
        self.device, self.dtype = device, dtype
        _, layers = find_decoder_layers(model)
        mine = {id(layers[i]) for i in range(start, end)}
        # The path of each block this stage owns, as the model itself names it:
        # the keys in an adapter file are those paths, whatever the architecture
        # calls its decoder.
        self._blocks = {
            name: mod for name, mod in model.named_modules() if id(mod) in mine
        }
        self._wrapped: dict[str, AttachedLinear] = {}
        self._names: OrderedDict[str, None] = OrderedDict()

    def has(self, name: str) -> bool:
        if name in self._names:
            self._names.move_to_end(name)
            return True
        return False

    def _wrap(self, path: str) -> AttachedLinear | None:
        """The projection at `path`, wrapped, or None when another stage owns it."""
        got = self._wrapped.get(path)
        if got is not None:
            return got
        for prefix, block in self._blocks.items():
            if not path.startswith(prefix + "."):
                continue
            parent_path, _, leaf = path[len(prefix) + 1:].rpartition(".")
            try:
                parent = block.get_submodule(parent_path) if parent_path else block
                base = getattr(parent, leaf)
            except AttributeError as exc:
                raise AttachError(f"this model has no projection at {path}") from exc
            if not (hasattr(base, "in_features") and hasattr(base, "out_features")):
                raise AttachError(f"{path} is not a projection an adapter can be added to")
            wrapped = AttachedLinear(base, self.routing)
            setattr(parent, leaf, wrapped)
            self._wrapped[path] = wrapped
            return wrapped
        return None

    def load(self, name: str, path: Path, alpha: float, in_use: set[str] | None = None) -> int:
        """Attach the adapter in `path` as `name`. Returns the pairs this stage took.

        The file is the whole model's adapter; a stage takes the keys for its
        own layers and ignores the rest, as a resuming stage does. Zero is a
        valid answer: an adapter may touch no layer this stage holds.
        """
        from safetensors.torch import load_file

        saved = load_file(str(path))
        taken = 0
        for key, a in saved.items():
            if not (key.startswith(PREFIX) and key.endswith(A)):
                continue
            mod_path = key[len(PREFIX):-len(A)]
            b = saved.get(PREFIX + mod_path + B)
            if b is None:
                raise AttachError(f"{mod_path} has a lora_A and no lora_B")
            wrapped = self._wrap(mod_path)
            if wrapped is None:
                continue
            # The shape the projection was built with, not its weight's: an
            # nf4 base packs its weight into one column (I6), and the trainer
            # sizes an adapter by these two as well.
            shape = (wrapped.base.out_features, wrapped.base.in_features)
            if a.shape[1] != shape[1] or b.shape[0] != shape[0]:
                raise AttachError(
                    f"{mod_path}: the adapter is {tuple(b.shape)} x {tuple(a.shape)} and the "
                    f"projection is {shape}; it was trained on another model")
            # scale = alpha / rank, and the rank is the file's to say.
            wrapped.pairs[name] = (
                a.to(self.device, self.dtype), b.to(self.device, self.dtype),
                alpha / a.shape[0],
            )
            taken += 1
        self._names[name] = None
        self._names.move_to_end(name)
        for old in list(self._names):
            if len(self._names) <= KEPT:
                break
            if old != name and old not in (in_use or set()):
                self.drop(old)
        return taken

    def drop(self, name: str) -> None:
        self._names.pop(name, None)
        for wrapped in self._wrapped.values():
            wrapped.pairs.pop(name, None)
