#!/usr/bin/env python3
"""The trainer: one pipeline stage of a LoRA fine-tuning job.

Launched by `dscp-worker` against an assignment from the orchestrator. It owns
exactly one thing, the layers it was given, and knows nothing about scheduling,
discovery or who else is in the job. That is the D4 split: the supervisor faces
the network and the lifecycle, this faces the GPU.

Everything here is production code that the spikes validated:

    daemon/models/profiler.py   plan the model from config.json, no weights
    daemon/models/boundary.py   what a decoder block actually needs (Spike 5)
    daemon/net/wire.py          framed safetensors, bounded (Spike 6)
    daemon/net/channel.py       duplex I/O, so 1F1B cannot deadlock
    daemon/pipeline/schedule.py 1F1B ordering and its memory bound

Progress goes to stdout as one JSON object per line, so the supervisor can
follow it without parsing prose and report status onward. Human-readable notes
go to stderr, so the two never interleave.

With `--adapter-out` the stage writes its trained LoRA weights when the run
ends, in PEFT's key convention. That file is the point of the job; the loss
curve is telemetry about producing it.

Usage, as the supervisor invokes it:

    trainer.py --job-id J --stage-idx 0 --total-stages 2 \
        --model-dir DIR --layer-start 0 --layer-end 15 \
        --downstream-listen 47600
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import random
import re
import signal
import sys
import time
from dataclasses import dataclass
from dataclasses import field as dc_field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from daemon.models.boundary import (  # noqa: E402
    boundary_kwargs,
    embed,
    find_decoder_layers,
    recompute_mlp,
    run_epilogue,
    run_layers,
)
from daemon.models.generate import PREFILL_CHUNK  # noqa: E402
from daemon.models.manifest import positional  # noqa: E402
from daemon.net import codec, paths  # noqa: E402
from daemon.net.channel import Channel, ChannelClosed  # noqa: E402
from daemon.net.wire import mark_interactive  # noqa: E402
from daemon.pipeline.schedule import OpKind, stage_schedule  # noqa: E402
from daemon.scheduler import rates  # noqa: E402
from daemon.scheduler.spike import (  # noqa: E402
    THRESHOLD as SPIKE_THRESHOLD,
)
from daemon.scheduler.spike import (  # noqa: E402
    WARMUP as SPIKE_WARMUP,
)
from daemon.scheduler.spike import (  # noqa: E402
    SpikeDetector,
)
from daemon.utils import stop  # noqa: E402
from daemon.utils.account import Account  # noqa: E402

SEED = 1234
# Attention-only, which is what this trained until 2026-08-30 and what most
# tutorials still show. Kept as a mode rather than deleted: it is the cheap
# option, and a job that only has memory for it should be able to say so.
ATTENTION_TARGETS = ("q_proj", "v_proj")
# QLoRA's own conclusion is that adapter *count* matters more than rank, and
# that "LoRA on all linear transformer block layers is required to match full
# finetuning performance". Doubling rank on attention alone is worth less than
# keeping r=16 and adding the MLP projections, so this is the default.
DEFAULT_LORA_MODE = "all-linear"
# How long to keep trying to reach a peer that has not finished loading. A cold
# start pages cuBLAS and cuDNN in from disk, which Spike 6 measured at ~55 s.
DIAL_TIMEOUT_S = 180.0


def emit(**fields: Any) -> None:
    """One JSON object per line on stdout. The supervisor's only input."""
    print(json.dumps(fields), flush=True)


def note(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ──────────────────────────── LoRA ────────────────────────────


class LoRALinear(nn.Module):
    """A frozen base projection plus a trainable low-rank update.

    Hand-rolled rather than peft for one reason that matters here: the seed is
    derived from the **layer index**, so a stage holding layers 20 to 30 builds
    exactly the adapters it would have built as part of a single process. A
    global RNG stream cannot do that, because its state depends on how many
    layers came before, which this stage never saw.
    """

    def __init__(
        self, base: nn.Linear, layer_idx: int, name: str, rank: int, alpha: int,
        compute_dtype: torch.dtype = torch.float32, slot: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        # Regularises the update without touching the frozen base. Applied to
        # the input of the low-rank path only, which is where peft puts it.
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # `slot` is the target's index in the block's own sorted target list,
        # computed by the caller. Not hash(name): PYTHONHASHSEED is randomised
        # per process, so two nodes would seed the same adapter differently and
        # no distributed run could ever reproduce a single-process baseline.
        g = torch.Generator(device="cpu").manual_seed(SEED + 1000 * layer_idx + slot)
        a = torch.empty(rank, base.in_features, dtype=compute_dtype)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
        self.lora_a = nn.Parameter(a)
        # B starts at zero, so the adapted model begins identical to the base.
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=compute_dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The base may be quantised while the adapter is not, so the update is
        # computed in the adapter's dtype and cast back to whatever the base
        # returned rather than assuming they agree.
        base = self.base(x)
        dropped = self.dropout(x.to(self.lora_a.dtype))
        delta = (dropped @ self.lora_a.T @ self.lora_b.T) * self.scale
        return base + delta.to(base.dtype)


def find_lora_targets(block: Any, mode: str = DEFAULT_LORA_MODE) -> list[str]:
    """The projections in one decoder block to adapt, discovered by type.

    Reaching them by literal attribute name off `self_attn` is what limited this
    to `q_proj, v_proj`, and it is also what breaks two architectures outright:
    **Phi-3** fuses attention into a single `qkv_proj`, so the names are not
    there, and **DeepSeek**'s MLA has no `v_proj` at all. Discovering `nn.Linear`
    children by type finds the right modules in all three cases and needs to know
    nothing about any of them.

    Returns dotted paths relative to the block, sorted, so two stages holding the
    same block class agree on the order without exchanging anything. That
    ordering is what seeds each adapter: it replaces `LORA_TARGETS.index(name)`,
    which could only ever index a fixed pair.

    The head is excluded even under `all-linear`. It is not in a block, and
    `find_decoder_layers` never returns it - but saying so is cheaper than
    discovering it in a loss curve.
    """
    import torch

    out: list[str] = []
    for path, mod in block.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        leaf = path.rsplit(".", 1)[-1]
        if mode == "attention" and leaf not in ATTENTION_TARGETS:
            continue
        # A router picks which experts run. Adapting it changes routing rather
        # than representation, and D2 freezes the experts it would be routing
        # to, so the gradient has nowhere useful to go. `gate_proj` is a Llama
        # MLP projection and not a router, which is why this matches the whole
        # leaf name rather than a prefix.
        if leaf in ("gate", "router"):
            continue
        out.append(path)
    return sorted(out)


def _get_module(root: Any, path: str) -> Any:
    return root.get_submodule(path) if path else root


def apply_lora(
    layers: Any, indices: range, rank: int, alpha: int,
    compute_dtype: torch.dtype = torch.float32,
    mode: str = DEFAULT_LORA_MODE, dropout: float = 0.0,
) -> list[nn.Parameter]:
    trainable: list[nn.Parameter] = []
    for idx in indices:
        block = layers[idx]
        targets = find_lora_targets(block, mode)
        if not targets:
            raise SystemExit(
                f"layer {idx} ({type(block).__name__}) has no linear projection to "
                f"adapt in mode {mode!r}. Training it would update nothing."
            )
        for slot, path in enumerate(targets):
            parent_path, _, leaf = path.rpartition(".")
            parent = _get_module(block, parent_path)
            base = getattr(parent, leaf)
            wrapped = LoRALinear(
                base, idx, leaf, rank, alpha, compute_dtype, slot=slot, dropout=dropout
            ).to(base.weight.device)
            setattr(parent, leaf, wrapped)
            trainable.extend([wrapped.lora_a, wrapped.lora_b])
    return trainable


class OptimizerStateError(RuntimeError):
    """The optimiser had state and none of it could be written down."""


def _optimizer_entries(model: Any, opt: Any) -> list[tuple[str, dict]]:
    """This stage's optimiser state, keyed by canonical parameter path.

    By **parameter name**, not by module type and not by index. Three things
    follow from that and each of them was a defect:

    - It covers `--mode pretrain`. The previous version walked
      `named_modules()` and skipped anything that was not a `LoRALinear`, and a
      pre-training stage has none: `unfreeze_stage` unfreezes raw block,
      embedding and head parameters. So it matched nothing, wrote nothing, and
      reported `optimizer_tensors=0` with no error. **The 1000-step run this
      project recorded as a successful recovery from a hardware death resumed
      with a fresh optimiser.**
    - An index into *this* process's parameter list means nothing after a
      re-plan, because the machine holding layer 20 is a different one. A path
      is the same everywhere, which is also what lets a checkpoint written at
      one stage split be read at another.
    - It is optimiser-agnostic. See `save_optimizer`.

    **Read from `opt.state`, never from `opt.state_dict()`.** They are not the
    same thing for the optimiser this project actually uses. Measured on node-a
    with bitsandbytes 0.50.1: `opt.state[p]` holds `state1` and `state2` as
    uint8 tensors with their `qmap` codebooks and `absmax` blocks, while
    `state_dict()["state"][i]` holds `{"step": 3,
    "__bnb_optimizer_quant_state__": {...}}` - the buffers packed into one
    opaque dict that means nothing to anything but bitsandbytes' own loader. A
    saver reading the state dict therefore captured the step and nothing else,
    wrote a 17 KB file for a 135M stage, and reported success.
    """
    out: list[tuple[str, dict]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # `.get`, because `opt.state` is a defaultdict: indexing a parameter
        # that has never stepped would create an empty entry for it.
        entry = opt.state.get(param)
        if entry:
            out.append((name, entry))
    return out


@contextlib.contextmanager
def whole(out: Path) -> Any:
    """A path beside `out` to write to, renamed onto it once the write is done.

    The supervisor sends these files from disk while the trainer carries on, so
    a file written in place could be sent half rewritten. A rename swaps the
    name and leaves the old bytes with whoever already has them open.
    """
    tmp = out.with_name(f"{out.name}.tmp.{os.getpid()}")
    try:
        yield tmp
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def sweep_unfinished(out: Path) -> int:
    """Remove what a trainer killed mid-write left beside `out`.

    `whole` cleans up after an error or a SIGTERM. Nothing cleans up after a
    SIGKILL or a power cut, and at 1.7B each one would leave a gigabyte behind.
    Only this job and stage's own files: the directory is shared between jobs.
    """
    stale = list(out.parent.glob(f"{glob.escape(out.stem)}.*.tmp.*"))
    for path in stale:
        path.unlink(missing_ok=True)
    return len(stale)


def save_optimizer(model: Any, opt: Any, out: Path) -> tuple[int, int]:
    """Whatever this optimiser keeps per parameter, written down as it is.

    A **separate file**, never mixed into the adapter. The adapter is the
    artefact - PEFT's key convention is what makes it loadable by anyone who was
    not us - and a file carrying optimiser tensors under keys `merge()` does not
    recognise would either be rejected or, worse, carried into what a student
    downloads.

    **Nothing here knows what an optimiser state looks like**, and that is the
    point. The previous version looked for exactly `exp_avg` and `exp_avg_sq`,
    which is `torch.optim.AdamW` and nothing else; bitsandbytes keeps quantised
    `state1`/`state2` with a per-block `absmax` and a `qmap` codebook, so
    `--optimizer adamw8bit` - D21's default for anything large, and refused
    rather than downgraded - wrote **nothing**, in either mode, silently. Every
    tensor in the entry is saved at its own dtype, so an 8-bit buffer stays 8
    bits rather than being widened on the way out and requantised on the way
    back in, which accumulates drift across a week of nightly resumes.

    Scalars - Adam's `step`, which its bias correction depends on - go in the
    metadata, with a note of whether they were tensors, because restoring the
    moments without the step corrects by the wrong amount and undoes most of the
    point. They keep their own Python type: JSON distinguishes `161` from
    `161.0` and bitsandbytes' kernel declares `int step` and refuses the second.

    Returns `(0, 0)` when the optimiser has never stepped, which is a real state
    and not a failure. It **raises** when there is state and none of it could be
    represented: that is the shape of the defect this replaces, and silence
    about it cost a run's optimiser without a single line in a log.
    """
    from safetensors.torch import save_file

    entries = _optimizer_entries(model, opt)
    tensors: dict[str, torch.Tensor] = {}
    scalars: dict[str, list] = {}
    for name, entry in entries:
        for field, value in entry.items():
            key = f"{name}|{field}"
            if isinstance(value, torch.Tensor):
                if value.ndim == 0:
                    scalars[key] = [value.item(), True]
                else:
                    tensors[key] = value.detach().cpu().contiguous()
            elif isinstance(value, (int, float, bool)):
                # Not `float(value)`. JSON keeps an int an int, and the type is
                # load-bearing: bitsandbytes' kernel declares `int step` and
                # refuses a float outright - `Expected a value of type 'int' for
                # argument 'step' but instead found type 'float'`, on the first
                # optimiser step after a resume. torch's AdamW accepts either,
                # which is why no test caught it and a live run did.
                scalars[key] = [value, False]
            # Anything else is not state this can carry, and is left out rather
            # than guessed at. The check below is what stops that being silent.

    if not entries:
        return 0, 0
    if not tensors:
        # Scalars alone are not a resume. Adam's step count without its moments
        # restores the bias correction for a history that is gone, and this is
        # exactly the shape the bitsandbytes defect took: 272 parameters, 272
        # scalars, zero tensors, 17 KB, and no error.
        raise OptimizerStateError(
            f"{type(opt).__name__} has state for {len(entries)} parameter(s) and "
            f"none of it could be written as a tensor ({len(scalars)} scalar(s) "
            "only); a resume would restart the optimiser"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with whole(out) as tmp:
        save_file(tensors, str(tmp), metadata={
            "format": "pt", "kind": "optimizer", "scalars": json.dumps(scalars),
        })
    return len(tensors) + len(scalars), out.stat().st_size


def load_optimizer(model: Any, opt: Any, path: Path) -> int:
    """Restore whatever of this stage's state the file carries. Returns params.

    Missing keys are not an error, for the same reason they are not when loading
    an adapter: a replacement machine may hold layers nothing has trained yet,
    and starting those at zero is correct.

    The optimiser's state is created lazily on the first `step()`, so this seeds
    it directly rather than through `load_state_dict` - which would need the
    whole state to be present and correctly indexed for *this* process's
    parameter list, which is exactly what a re-plan invalidates.

    Tensors move device but **keep their dtype**. Casting them to the
    parameter's dtype is right for Adam's moments and destroys a quantised
    buffer, and the whole reason for `adamw8bit` is that the buffer is quantised.
    """
    from safetensors import safe_open

    by_name = {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }
    touched: set[str] = set()
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():  # noqa: SIM118 - a safe_open handle is not iterable
            name, _, field = key.rpartition("|")
            param = by_name.get(name)
            if param is None or not field:
                continue
            opt.state[param][field] = f.get_tensor(key).to(param.device)
            touched.add(name)
        # `or {}`: safetensors returns None for a file with no `__metadata__`,
        # and the orchestrator's merged resume copy is exactly that. Crashing
        # here would cost the whole resume to save the step counts, which is the
        # wrong way round - the moments are the expensive half.
        scalars = json.loads((f.metadata() or {}).get("scalars", "{}"))
        for key, (value, was_tensor) in scalars.items():
            name, _, field = key.rpartition("|")
            param = by_name.get(name)
            if param is None or not field:
                continue
            opt.state[param][field] = torch.tensor(value) if was_tensor else value
            touched.add(name)
    return len(touched)


def load_adapter(model: Any, path: Path) -> int:
    """Resume from a checkpoint, taking only the layers this stage holds.

    The file is the whole model's adapter, because that is the artefact the
    orchestrator assembles and the only thing it can hand back. A stage picks
    its own keys out of it and ignores the rest, so the same file resumes any
    stage of any re-plan: a machine taking over a dead node's layers reads the
    same checkpoint as the machine that had them before.

    Missing keys are not an error. A stage may legitimately hold layers that
    were never adapted, and starting those from scratch is correct.
    """
    from safetensors.torch import load_file

    saved = load_file(str(path))
    loaded = 0
    for mod_path, mod in model.named_modules():
        if not isinstance(mod, LoRALinear):
            continue
        a = saved.get(f"base_model.model.{mod_path}.lora_A.weight")
        b = saved.get(f"base_model.model.{mod_path}.lora_B.weight")
        if a is None or b is None:
            continue
        with torch.no_grad():
            mod.lora_a.copy_(a.to(mod.lora_a.device, mod.lora_a.dtype))
            mod.lora_b.copy_(b.to(mod.lora_b.device, mod.lora_b.dtype))
        loaded += 2
    return loaded


def load_weights(model: Any, path: Path) -> int:
    """Take back full weights written by `save_weights`, by their real names.

    The mirror of `load_adapter` for `--mode pretrain`. The keys are the module
    paths the model itself reports, so a stage picks out whatever of the file it
    holds and ignores the rest - which is the same property that lets a
    replacement machine resume a range that belonged to somebody else.

    A key the file does not have is not an error, for the reason it is not one
    in `load_adapter`: a stage may hold layers no other shard covers, and
    keeping what it has is correct.
    """
    from safetensors.torch import load_file

    saved = load_file(str(path))
    head, embed = _end_keys(model)
    out, inp = model.get_output_embeddings(), model.get_input_embeddings()
    if (head and embed and out.weight is not inp.weight and out.weight.numel()
            and head not in saved and embed in saved):
        # Written by a stage whose head was its embedding (one stage, tied), so
        # the file names only the embedding. Without this the new last stage
        # of a re-plan to more stages kept its own initial head while the rest
        # of the model resumed (review, 2026-11-08).
        saved = {**saved, head: saved[embed]}
    loaded = 0
    with torch.no_grad():
        for name, prm in model.named_parameters(recurse=True):
            got = saved.get(name)
            # Empty is a tensor this stage let go of (`untie_head`) and never reads.
            if got is None or prm.numel() == 0:
                continue
            prm.copy_(got.to(prm.device, prm.dtype))
            loaded += 1
    return loaded


def _end_keys(model: Any) -> tuple[str, str]:
    """The keys a file names the LM head's and the input embedding's weight
    by: their module paths, which is what `save_weights` writes for each when
    they are two tensors. Empty where the model has neither."""
    out, inp = model.get_output_embeddings(), model.get_input_embeddings()
    names = {id(m): n for n, m in model.named_modules()}
    if out is None or inp is None or id(out) not in names or id(inp) not in names:
        return "", ""
    return f"{names[id(out)]}.weight", f"{names[id(inp)]}.weight"


def trained_apart(model: Any, path: Path) -> bool:
    """Whether `path` holds a head trained apart from its embedding, for a
    model whose head is its embedding: written by a split run, whose last
    stage trains its own head (`untie_head`). One tied tensor cannot resume
    both, and loaded by name it took the embedding and lost the trained head
    (review, 2026-11-08)."""
    from safetensors import safe_open

    out, inp = model.get_output_embeddings(), model.get_input_embeddings()
    head, embed = _end_keys(model)
    if not head or out.weight is not inp.weight:
        return False
    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())
        if head not in keys or embed not in keys:
            return False
        return not torch.equal(f.get_tensor(head), f.get_tensor(embed))


def untie_head(model: Any, keep_input: bool = False) -> bool:
    """Give the last stage of a split full-weight run its own LM head.

    A tied head is the embedding by another name, and `named_parameters`
    lists a shared tensor once, under the embedding's name. So a stage holding
    the head but not the embedding trained nothing at that end: its copy of the
    head stayed at initialisation while stage 0 trained the embedding, and the
    artefact tied the head to stage 0's embedding, which is not the model whose
    loss was reported (T3). Keeping them tied across machines would mean
    exchanging an embedding-sized gradient every step.

    The head becomes a copy of its own, and the input embedding on this stage,
    which it never reads, is let go of, so the stage holds one such tensor as
    the planner charges it. Returns whether anything was tied.

    `keep_input` keeps the embedding too, for a stage that reads it: one
    resuming a split run's head and embedding, each trained apart.
    """
    out, inp = model.get_output_embeddings(), model.get_input_embeddings()
    if out is None or inp is None or out.weight is not inp.weight:
        return False
    out.weight = nn.Parameter(inp.weight.detach().clone())
    if not keep_input:
        inp.weight = nn.Parameter(inp.weight.new_empty(0), requires_grad=False)
    model.config.tie_word_embeddings = False
    return True


def layers_of(model: Any) -> Any:
    """The block list, found the way `load_stage` finds it.

    `save()` is handed the model and not the layer list, and a full-weight save
    needs to know which blocks this stage owns. Re-deriving it here beats
    threading the list through four call sites that do not otherwise want it.
    """
    _, layers = find_decoder_layers(model)
    return layers


def save_adapter(model: Any, out: Path, base_name: str) -> tuple[int, int]:
    """Write this stage's adapter weights, in the convention PEFT reads.

    The keys are derived from each module's real path rather than assembled from
    a layer number and a guess at the architecture, so a model that nests its
    decoder somewhere unexpected still produces correct names. PEFT prefixes
    everything with `base_model.model.`, and matching that exactly is what makes
    the finished file loadable by anyone who was not us. An adapter only this
    project can load is not something a student can take anywhere, which is the
    whole reason for handing it back (D2: the submitter owns these weights).

    Only this stage's layers appear here. The orchestrator puts the shards back
    together, and refuses to hand over a set with a hole in it.
    """
    from safetensors.torch import save_file

    tensors: dict[str, torch.Tensor] = {}
    for path, mod in model.named_modules():
        if not isinstance(mod, LoRALinear):
            continue
        tensors[f"base_model.model.{path}.lora_A.weight"] = (
            mod.lora_a.detach().cpu().contiguous()
        )
        tensors[f"base_model.model.{path}.lora_B.weight"] = (
            mod.lora_b.detach().cpu().contiguous()
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with whole(out) as tmp:
        save_file(tensors, str(tmp), metadata={"format": "pt", "base_model": base_name})
    return len(tensors), out.stat().st_size


def _positional(path: str) -> tuple[bool, bool]:
    """Which end of the model owns this parameter: `(embedding_side, head_side)`.

    One predicate, used by both `unfreeze_stage` and `save_weights`. They have to
    agree: a tensor trained by one and not written by the other is lost at the
    end of the run, and a tensor written without being trained is a random
    initialisation presented as an artefact.

    **The rule itself lives in `daemon/models/manifest.py`**, because the
    orchestrator needs it too - a manifest says which stage a tensor belongs to,
    and a second copy of this rule that drifted would put a tensor in a shard
    nobody reads. That is not hypothetical for this predicate: it used to match
    `lm_head`/`output` positively and return "neither" for anything else, which
    silently dropped `model.norm`. The final RMSNorm was never unfrozen, never
    written, and loaded from the merged artefact at its untouched `1.0`
    initialisation - a model that loads perfectly and generates.
    """
    return positional(path)


def unfreeze_stage(
    model: Any, layers: Any, start: int, end: int,
    embedding: bool = False, head: bool = False,
) -> list[Any]:
    """Make this stage's own parameters trainable (D21, `--mode pretrain`).

    `load_stage` freezes everything, which is right for D2's workload: a worker
    holds frozen base layers and owns nothing. Pre-training inverts that - the
    stage's blocks *are* the artefact - so exactly the blocks this stage holds
    are unfrozen, and nothing else is.

    **Only this stage's layers**, deliberately. Every stage loads the whole model
    object and replaces the blocks it does not own with `nn.Identity`, but the
    embedding and head are real everywhere. Unfreezing them on every stage would
    have each one compute and keep an optimiser state for tensors it does not own,
    and the merge would then find the same tensor in several shards - which
    `merger.plan` refuses, correctly, having no way to tell which stage's copy is
    the trained one.

    The embedding and head are unfrozen by **the one stage the plan says owns
    them**, which is the same condition `save_weights` writes them under. Leaving
    them frozen was wrong in a way a loss curve hides: a from-scratch run would
    train its blocks to read a random embedding table nobody was updating, fall
    for a while because the blocks can absorb some of it, and produce a model
    whose token representations had never been learned at all.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: list[Any] = []
    for i in range(start, end):
        block = layers[i]
        if isinstance(block, nn.Identity):
            continue
        for prm in block.parameters():
            prm.requires_grad_(True)
            trainable.append(prm)
    if embedding or head:
        # `id`-keyed, because a tied model is one tensor reachable by two paths
        # and appending it twice hands the optimiser the same parameter under
        # two names. Only one of the two flags is ever set on a given stage, so
        # this matters only for a single-stage job that holds both ends.
        seen: set[int] = {id(p) for p in trainable}
        for path, prm in model.named_parameters(recurse=True):
            is_embed, is_head = _positional(path)
            if not ((is_embed and embedding) or (is_head and head)):
                continue
            if id(prm) in seen:
                continue
            prm.requires_grad_(True)
            trainable.append(prm)
            seen.add(id(prm))
    model.train()
    return trainable


def save_weights(model: Any, layers: Any, args: Any, out: Path) -> tuple[int, int]:
    """Write this stage's full weights, keyed by their real parameter names.

    The keys are the module paths the model itself reports, so the shards merge
    back into something any consumer can load - the same property `save_adapter`
    buys by matching PEFT's convention, for the same reason. `daemon/models/merger.py`
    puts them together and refuses a set with a hole in it.

    The embedding and head are written **only by the stage that owns them**, which
    is the first and last. Every stage has them resident, so writing them
    everywhere would put one tensor in several shards and the merge would have no
    way to know which copy was trained.

    Written at the dtype the run trains in, which is what `save_adapter` has
    always done. Casting bf16 up to float32 adds no information - bf16 *is* the
    top 16 bits of a float32, so the widening writes zeros into the low mantissa
    - and it doubled every shard, every checkpoint upload and every DiLoCo sync
    payload over Wi-Fi. `daemon/models/diloco.py` supports BF16 and F32 alike and
    carries its momentum in float32 whatever the weights are, which is the buffer
    that actually has to accumulate small values.
    """
    from safetensors.torch import save_file

    owned: dict[int, Any] = {}
    for i in range(args.layer_start, args.layer_end):
        if not isinstance(layers[i], nn.Identity):
            owned[i] = layers[i]

    keep: dict[str, torch.Tensor] = {}
    blocks = {id(m): i for i, m in owned.items()}
    for path, mod in model.named_modules():
        if id(mod) not in blocks:
            continue
        for name, prm in mod.named_parameters(recurse=True):
            keep[f"{path}.{name}"] = prm.detach().cpu().contiguous()

    if getattr(args, "holds_embedding", False) or getattr(args, "holds_head", False):
        for path, prm in model.named_parameters(recurse=True):
            embed, head = _positional(path)
            if (embed and args.holds_embedding) or (head and args.holds_head):
                keep[path] = prm.detach().cpu().contiguous()

    out.parent.mkdir(parents=True, exist_ok=True)
    with whole(out) as tmp:
        save_file(keep, str(tmp), metadata={
            "format": "pt",
            "base_model": str(args.model_dir),
            "stage": str(args.stage_idx),
            "layers": f"{args.layer_start}-{args.layer_end}",
        })
    return len(keep), out.stat().st_size


# ─────────────────────── model, partially resident ───────────────────────


# What the planner's dtype names mean to torch. The planner sizes a job in one
# of these, and loading a different one makes the plan wrong: the same model is
# 33 GB at float32 and about 4 GB at nf4.
# The attention kernel the planner's memory model was fitted against.
#
# `profiler.py`'s activation coefficients have **no attention-score term**, which
# is what a kernel that never materialises the `seq x seq` matrix looks like.
# That is a property of SDPA's flash and memory-efficient backends, and it is a
# *default*, not a contract: transformers is pinned `>=4.40.0` with no upper
# bound, a release could change the default, and a checkpoint's own config can
# ask for eager attention. Any of those silently reintroduces a term quadratic in
# sequence length that the planner does not charge for, and the failure is an OOM
# it did not predict.
#
# So it is asked for and then checked, which is D19's rule applied to a
# dependency rather than to a model.
#
# Not flash-attn. It does not build for sm_120 - nvcc segfaults on the FA2
# backward kernels - and node-c is an RTX 5070, so only unofficial community
# wheels exist. SDPA's cuDNN flash backend already gives FA-class kernels, which
# is why the coefficients fit in the first place.
ATTENTION_IMPL = "sdpa"

def pin_attention(model: Any) -> str:
    """Check the model really got the kernel the plan was sized against.

    Passing `attn_implementation` is a request. This is the confirmation, and it
    is the half that matters: a silent fall back to eager attention materialises
    the score matrix, which the planner charges nothing for.
    """
    cfg = getattr(model, "config", None)
    got = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
    if got is None:
        # An older transformers that does not record it. Say so rather than
        # claim a check that did not happen.
        return "unknown (transformers does not report _attn_implementation)"
    if got != ATTENTION_IMPL:
        raise SystemExit(
            f"attention kernel is {got!r}, not {ATTENTION_IMPL!r}. The planner sized "
            f"this stage with no attention-score term, which is only true of a "
            f"kernel that never materialises one; {got!r} does, and the extra "
            f"memory is quadratic in sequence length. This stage would OOM at a "
            f"size the plan called safe."
        )
    return got


TORCH_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
QUANTISED = {"nf4", "4bit", "int8", "8bit"}


def _set_tensor(model: Any, key: str, value: torch.Tensor) -> None:
    """Attach one loaded tensor at its dotted path, replacing the meta placeholder."""
    parent, _, leaf = key.rpartition(".")
    mod = model.get_submodule(parent) if parent else model
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(value, requires_grad=False)
    else:
        mod._buffers[leaf] = value


def _unused_embedding_keys(model: Any, *, need_embed: bool, need_head: bool) -> set[str]:
    """Tensors the input embedding and LM head own that this stage never touches.

    A middle stage embeds nothing and decodes nothing: `embed_tokens` is called
    only when `first` and `run_epilogue` only when `last`. The planner already
    charges those bytes to the end stages alone, but the old loader kept them
    everywhere, so a middle stage silently carried a whole vocabulary the plan
    had not budgeted for. On Qwen3-4B at float32 that is 1.56 GB per stage.
    """
    if need_embed and need_head:
        return set()
    names = {id(m): n for n, m in model.named_modules()}
    drop: set[str] = set()
    for wanted_here, getter in ((need_embed, "get_input_embeddings"),
                                (need_head, "get_output_embeddings")):
        if wanted_here:
            continue
        mod = getattr(model, getter, lambda: None)()
        prefix = names.get(id(mod)) if mod is not None else None
        if prefix:
            drop |= {k for k, _ in model.state_dict().items()
                     if k == prefix or k.startswith(prefix + ".")}
    return drop


# One expert's tensor in a checkpoint, for a model that holds its experts fused
# (T8). transformers 5 keeps an MoE layer's experts as one `gate_up_proj` of
# [experts, 2 x intermediate, hidden], each expert's gate then its up, and one
# `down_proj` of [experts, hidden, intermediate]; a checkpoint on the Hub keeps
# a tensor per expert, and Mixtral's under its older module name. The mapping is
# the one transformers applies on load (`conversion_mapping`: MergeModulelist
# on 0, then Concatenate on 1), written out rather than imported because that
# module is internal and has moved between releases.
_EXPERT_KEY = re.compile(
    r"^(?P<pre>.+?)\.(?:mlp|block_sparse_moe)\.experts\.(?P<e>\d+)\."
    r"(?P<w>gate_proj|up_proj|down_proj|w1|w3|w2)\.weight$"
)
_EXPERT_PART = {
    "gate_proj": ("gate_up_proj", 0), "w1": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1), "w3": ("gate_up_proj", 1),
    "down_proj": ("down_proj", None), "w2": ("down_proj", None),
}


def _renamed(key: str, wanted: set[str]) -> str | None:
    """The model's name for a checkpoint key under Mixtral's older module name
    (`block_sparse_moe`, its router among them), when this stage owns it."""
    alias = key.replace(".block_sparse_moe.", ".mlp.")
    return alias if alias != key and alias in wanted else None


def _fused_expert(key: str, wanted: set[str]) -> tuple[str, int, int | None] | None:
    """`(fused key, expert, half)` when `key` is one expert's tensor of a fused
    one this stage owns; `half` 0 for the gate, 1 for the up, None for down."""
    m = _EXPERT_KEY.match(key)
    if m is None:
        return None
    name, half = _EXPERT_PART[m["w"]]
    target = f"{m['pre']}.mlp.experts.{name}"
    return (target, int(m["e"]), half) if target in wanted else None


def _stream_weights(
    model: Any, model_dir: Path, device: torch.device, dtype: torch.dtype,
    skip: set[str], quantised: dict[str, Any] | None = None,
) -> set[str]:
    """Read only the tensors this stage still owns, one at a time, from mmap to device.

    Returns the keys that were wanted but absent from the checkpoint. Peak host
    memory is one tensor, not one model: the reason a 12 GB card behind 7 GB of
    system RAM can hold a stage at all.

    `quantised` maps a weight's key to the bitsandbytes `Linear4bit` or
    `Linear8bitLt` it belongs to; that weight is quantised on its way to the
    device, exactly as `from_pretrained` does it, and everything else is cast
    to `dtype`.
    """
    from safetensors import safe_open

    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            shards.setdefault(shard, []).append(key)
    else:
        shards = {"model.safetensors": []}

    shapes = {k: v.shape for k, v in model.state_dict().items()}
    wanted = set(shapes) - skip
    seen: set[str] = set()
    # Fused expert tensors as their experts arrive, and how many parts each has.
    fused: dict[str, torch.Tensor] = {}
    parts: dict[str, int] = {}
    for shard, keys in sorted(shards.items()):
        path = model_dir / shard
        # A shard holding nothing this stage owns is never opened, and so is
        # never required to be here. A stage can run against the share of a
        # checkpoint its own layers live in, which is what makes it possible to
        # put a model on a machine that could not store the whole thing.
        if keys and not any(
            k in wanted or _renamed(k, wanted) or _fused_expert(k, wanted) for k in keys
        ):
            continue
        if not path.exists():
            raise SystemExit(f"checkpoint shard missing: {path}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in keys or list(f.keys()):
                name = key if key in wanted else _renamed(key, wanted)
                if name is None:
                    expert = _fused_expert(key, wanted)
                    if expert is not None:
                        target, e, half = expert
                        if target not in fused:
                            fused[target] = torch.empty(shapes[target], device=device, dtype=dtype)
                        rows = fused[target][e]
                        if half is not None:
                            n = rows.shape[0] // 2
                            rows = rows[half * n:(half + 1) * n]
                        rows.copy_(f.get_tensor(key).to(device=device, dtype=dtype))
                        parts[target] = parts.get(target, 0) + 1
                    # Otherwise a layer this stage does not own. Never read, so
                    # a stage pays for its own share of the checkpoint and no more.
                    continue
                if quantised and name in quantised:
                    import bitsandbytes as bnb

                    # transformers' own steps (`Bnb4bitQuantize.convert`,
                    # `Bnb8bitQuantize.convert`): the checkpoint's tensor
                    # wrapped with the meta parameter's settings, quantised by
                    # the move to the device.
                    module = quantised[name]
                    settings = dict(module.weight.__dict__)
                    if isinstance(module, bnb.nn.Linear8bitLt):
                        settings.pop("SCB", None)
                        module.weight = bnb.nn.Int8Params(
                            f.get_tensor(key), requires_grad=False, **settings
                        ).to(device)
                    else:
                        module.weight = bnb.nn.Params4bit(
                            f.get_tensor(key).to(device), requires_grad=False, **settings
                        ).to(device)
                else:
                    _set_tensor(model, name, f.get_tensor(key).to(device=device, dtype=dtype))
                seen.add(name)
    for target, value in fused.items():
        # Every expert's every part, or it is missing: a fused tensor with an
        # expert never written is uninitialised memory that trains.
        whole = shapes[target][0] * (2 if target.endswith("gate_up_proj") else 1)
        if parts[target] == whole:
            _set_tensor(model, target, value)
            seen.add(target)
    return wanted - seen


def _load_stage_streaming(
    model_dir: Path, device: torch.device, start: int, end: int, dtype: str
) -> tuple[Any, Any, int] | None:
    """Build on meta, drop unowned layers there, then materialise what is left.

    For nf4 and int8 too: the owned linears become bitsandbytes `Linear4bit` or
    `Linear8bitLt` on meta and are quantised as they stream in.
    `from_pretrained` quantises the *whole* model onto the card before a stage
    can drop anything, so every machine needed every shard and a 6 GB card
    could not hold the tail of a 7B - which is D21's QLoRA-at-7-40B case, and
    was unreachable. int8 stayed on that path until 2026-12-10, when the tail
    of Yi-1.5-6B, planned at 3.3 GB, ran a 6 GB card out of memory loading.

    `from_pretrained` builds the whole model in host memory and only then can it
    be sliced, so host RAM, not VRAM, sets the ceiling. Node C is the proof: a
    12 GB card behind 7 GB of RAM could not take any job needing three stages,
    despite having the most VRAM in the pool. Returns None when the pieces this
    needs are unavailable, so the caller falls back rather than failing.
    """
    try:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError:
        return None
    if not (model_dir / "model.safetensors.index.json").exists() and not (
        model_dir / "model.safetensors"
    ).exists():
        return None  # a .bin checkpoint; let from_pretrained deal with it

    quant = dtype in QUANTISED
    if quant and device.type != "cuda":
        return None  # bitsandbytes quantises on the GPU
    torch_dtype = torch.bfloat16 if quant else TORCH_DTYPES[dtype]
    cfg = AutoConfig.from_pretrained(model_dir)
    cfg._attn_implementation = ATTENTION_IMPL
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation=ATTENTION_IMPL)
    pin_attention(model)

    _, layers = find_decoder_layers(model)
    total = len(layers)
    if not 0 <= start < end <= total:
        raise SystemExit(f"layers [{start}:{end}] outside a {total}-layer model")
    for i in range(total):
        if not start <= i < end:
            layers[i] = nn.Identity()

    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    # A tied head is the embedding, so the last stage needs the embedding loaded
    # even though it never embeds a token: that is what it decodes through.
    need_head = end == total
    need_embed = start == 0 or (tied and need_head)
    skip = _unused_embedding_keys(model, need_embed=need_embed, need_head=need_head)
    quantised: dict[str, Any] | None = None
    if quant:
        import bitsandbytes as bnb
        from transformers.integrations.bitsandbytes import replace_with_bnb_linear

        # The configuration `load_stage` hands `from_pretrained`, and the head
        # left unquantised as `from_pretrained` leaves it.
        replace_with_bnb_linear(model, modules_to_not_convert=["lm_head"],
                                quantization_config=_bnb_config(dtype))
        quantised = {
            f"{name}.weight": m for name, m in model.named_modules()
            if isinstance(m, bnb.nn.Linear4bit | bnb.nn.Linear8bitLt)
        }
    missing = _stream_weights(model, model_dir, device, torch_dtype, skip, quantised)
    if missing:
        # A tied head is absent from the checkpoint by design, not by damage.
        untied = {k for k in missing if not (tied and k.endswith("lm_head.weight"))}
        if untied:
            raise SystemExit(
                f"checkpoint is missing {len(untied)} tensor(s) this stage needs, "
                f"first: {sorted(untied)[0]}"
            )
        if need_head:
            model.tie_weights()

    # Buffers built in __init__ (rotary inv_freq and friends) were never on meta
    # and so were never streamed. Moved, and **not cast**: `from_pretrained`
    # keeps them in float32 at any dtype, and casting RoPE's frequencies to
    # bfloat16 moved SmolLM2-360M's logits by up to 0.46 against it.
    for name, buf in list(model.named_buffers()):
        if buf.device != device:
            _set_tensor(model, name, buf.to(device=device))

    if quant:
        model.is_loaded_in_4bit = dtype in ("nf4", "4bit")
        model.is_loaded_in_8bit = dtype in ("int8", "8bit")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, layers, total


def _scratch_stage(
    model_dir: Path, device: torch.device, start: int, end: int, dtype: str
) -> tuple[Any, Any, int] | None:
    """`--init random` for one stage, built on meta (T15).

    `_from_scratch` builds and initialises the whole model in host memory on
    every stage before any of it can be dropped: a 2B pre-train at float32 is
    8 GB of RAM on a machine with 7, and every stage of a pipeline paid it.
    This builds on meta as `_load_stage_streaming` does, drops what the stage
    does not hold, and then makes and initialises its own modules one at a
    time, by the architecture's own `_init_weights`.

    **Each module from a seed of its own name, on the CPU.** Groups split the
    model in different places, and DiLoCo averages them from the start, so
    layer 7 has to come out the same on a stage holding 0-9 as on one holding
    6-11. A whole-model init got that from the order it drew in; drawn a
    module at a time, the name is what every split has in common, and the CPU
    because a CUDA generator draws different numbers from the same seed.
    None when accelerate is missing, and `_from_scratch` builds it the old way.
    """
    if dtype not in TORCH_DTYPES:
        return None
    try:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError:
        return None
    import zlib

    cfg = AutoConfig.from_pretrained(model_dir)
    cfg._attn_implementation = ATTENTION_IMPL
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation=ATTENTION_IMPL)
    pin_attention(model)
    _, layers = find_decoder_layers(model)
    total = len(layers)
    if not 0 <= start < end <= total:
        raise SystemExit(f"layers [{start}:{end}] outside a {total}-layer model")
    for i in range(total):
        if not start <= i < end:
            layers[i] = nn.Identity()

    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    need_head = end == total
    need_embed = start == 0 or (tied and need_head)
    skip = _unused_embedding_keys(model, need_embed=need_embed, need_head=need_head)
    torch_dtype = TORCH_DTYPES[dtype]
    made = 0
    # Forked, so the seeds drawn here leave the run's own generator as it was.
    with torch.random.fork_rng(devices=[]):
        for name, mod in model.named_modules():
            own = [k for k, p in mod.named_parameters(recurse=False)
                   if p.is_meta and (f"{name}.{k}" if name else k) not in skip]
            if not own:
                continue
            for k in own:
                shape = mod._parameters[k].shape
                mod._parameters[k] = nn.Parameter(torch.empty(shape, dtype=torch.float32), requires_grad=False)
            torch.manual_seed(SEED + zlib.crc32(name.encode()) % (1 << 30))
            model._init_weights(mod)
            for k in own:
                made += mod._parameters[k].numel()
                mod._parameters[k] = nn.Parameter(
                    mod._parameters[k].detach().to(device=device, dtype=torch_dtype), requires_grad=False)
    if tied and need_head:
        model.tie_weights()
    # Moved and not cast, for the reason `_load_stage_streaming` gives.
    for name, buf in list(model.named_buffers()):
        if buf.device != device:
            _set_tensor(model, name, buf.to(device=device))
    model.eval()
    note(f"initialised layers [{start}:{end}] of {cfg.model_type} from config, untrained "
         f"({made / 1e6:.1f}M parameters on this stage)")
    return model, layers, total


def _from_scratch(model_dir: Path, kwargs: dict[str, Any]) -> Any:
    """A model with this architecture and no trained weights (D21, `--init random`).

    `from_config` rather than `from_pretrained`: it reads `config.json` and runs
    the architecture's own `_init_weights`, so the initialisation is the one the
    model family was designed with rather than something this file invented. That
    matters more than it sounds - OLMo 2 traced a measurable share of its
    divergences to initialisation, and reports a gradient-norm spike score
    improving from 0.40 to 0.03 from an init change alone.

    **`--mode pretrain` without this is continued pre-training, not from scratch.**
    The two are different experiments and the distinction is invisible from a loss
    curve, so it is a flag rather than an inference.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_dir)
    # `from_config` takes neither a device map nor a quantisation config: there
    # is nothing to place or quantise until the weights exist.
    dtype = kwargs.get("dtype") or kwargs.get("torch_dtype")
    try:
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype)
    note(f"initialised {cfg.model_type} from config, untrained "
         f"({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters)")
    return model


def _bnb_config(dtype: str) -> Any:
    """The bitsandbytes configuration a quantised stage loads with, streamed or not."""
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit(f"{dtype} needs bitsandbytes: {exc}") from exc
    return BitsAndBytesConfig(
        load_in_4bit=dtype in ("nf4", "4bit"),
        load_in_8bit=dtype in ("int8", "8bit"),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_stage(
    model_dir: Path, device: torch.device, start: int, end: int, dtype: str,
    init: str = "pretrained",
) -> tuple[Any, Any, int]:
    """Load the model at the planned precision, keeping only this stage's layers.

    Unowned layers are replaced before anything reaches the device, so residency
    reflects the split rather than the whole model. Spike 5 measured a middle
    stage at 19% of the full model this way.
    """
    from transformers import AutoModelForCausalLM

    # D15 evicts by last *use*, and this is the moment a model is used. Recorded
    # before the load rather than after, so a model that takes a cold minute and
    # then OOMs still counts as wanted - it was, or nothing would have asked.
    from daemon.models.cache import touch

    touch(model_dir)

    # The streaming loader exists to read a checkpoint one tensor at a time.
    # There is no checkpoint to read from scratch, and letting it run would load
    # the trained weights this run is meant not to have.
    if (dtype in TORCH_DTYPES or dtype in QUANTISED) and init != "random":
        streamed = _load_stage_streaming(model_dir, device, start, end, dtype)
        if streamed is not None:
            return streamed
    if init == "random":
        scratch = _scratch_stage(model_dir, device, start, end, dtype)
        if scratch is not None:
            return scratch

    kwargs: dict[str, Any] = {"attn_implementation": ATTENTION_IMPL}
    if dtype in QUANTISED:
        # QLoRA (D2). bitsandbytes keeps the base in 4-bit and the adapters in
        # a compute dtype, which is the whole reason an 8B model fits on
        # laptops at all.
        kwargs["quantization_config"] = _bnb_config(dtype)
        kwargs["device_map"] = {"": device.index or 0} if device.type == "cuda" else None
    elif dtype in TORCH_DTYPES:
        kwargs["dtype"] = TORCH_DTYPES[dtype]
    else:
        raise SystemExit(
            f"unknown dtype {dtype!r}; expected one of "
            f"{sorted(set(TORCH_DTYPES) | QUANTISED)}"
        )

    if init == "random":
        model = _from_scratch(model_dir, kwargs)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
        except TypeError:  # `torch_dtype` was renamed `dtype` in transformers 5.x
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    model.eval()
    pin_attention(model)
    _, layers = find_decoder_layers(model)
    total = len(layers)
    if not 0 <= start < end <= total:
        raise SystemExit(f"layers [{start}:{end}] outside a {total}-layer model")

    for i in range(total):
        if not start <= i < end:
            layers[i] = nn.Identity()
    # A quantised model is already placed by device_map; moving it again is at
    # best wasted work and at worst breaks the bitsandbytes parameter types.
    if dtype not in QUANTISED:
        model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, layers, total


# ─────────────────────────── connections ───────────────────────────


def open_link(
    listen_port: int | None, dial_spec: str | None,
    token: str = "", job_id: str = "", who: str = "", side: str = "",
    interactive: bool = False,
) -> Channel | None:
    """One end of a boundary. Which end is the orchestrator's decision (D9).

    `token` is derived from the job and group both ends already know, so it
    needs no extra field on the wire. Empty means an unauthenticated pool, which
    is the same choice the control plane offers and is reported the same way.

    `dial_spec` is a list of candidates in the orchestrator's order - the cable
    first when there is one - and `daemon/net/paths.py` says why they are tried
    one at a time. Which one carried the link is emitted, because "the job ran
    over Wi-Fi with a cable plugged in" is the failure this list exists to stop,
    and it is invisible from the loss curve.

    `interactive` marks the link for Wi-Fi's video queue (`wire.mark_interactive`):
    inference, where a token waits on every round trip, and never training.
    """
    if listen_port is not None:
        srv = paths.listen(listen_port)
        note(f"  listening on :{listen_port}")
        conn, peer, seal = paths.accept_peer(srv, token, who, note=note)
        emit(event="path", job_id=job_id, side=side, role="listen", peer=peer,
             link_local=peer.lower().startswith("fe80:"), sealed=seal is not None)
        if interactive:
            mark_interactive(conn)
        return Channel(conn, seal=seal)
    if dial_spec:
        try:
            conn, via, seal = paths.dial(
                paths.parse_candidates(dial_spec), token, who, DIAL_TIMEOUT_S, note=note,
            )
        except (ConnectionError, ValueError) as exc:
            raise SystemExit(f"could not reach the {side} stage: {exc}") from exc
        emit(event="path", job_id=job_id, side=side, role="dial", peer=str(via),
             via=via.label, link_local=via.link_local, sealed=seal is not None)
        if interactive:
            mark_interactive(conn)
        return Channel(conn, seal=seal)
    return None


# ─────────────────────────── data ───────────────────────────

# Repetitive on purpose. A pretrained model already scores real text well, so a
# corpus it can memorise moves the loss far enough to compare two runs.
CORPUS = (
    "The department pools idle GPUs so students can fine-tune models no single "
    "laptop can hold. Lab machines anchor every group. Student laptops join and "
    "leave. The scheduler splits the model at layer boundaries, never below. "
)


def _to_tensors(windows: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """One batch of `Window`s as `(ids, labels)`, already shifted for causal LM.

    The shift lives here rather than in `corpus.py` so a window stays the thing
    it is - `seq + 1` aligned positions - and can be read and tested as one.
    """
    ids = torch.tensor([w.ids for w in windows], dtype=torch.long)
    labels = torch.tensor([w.labels for w in windows], dtype=torch.long)
    return ids[:, :-1].contiguous(), labels[:, 1:].contiguous()


# How many held-out windows to materialise. Evaluation reads a fixed sample
# rather than the whole held-out set: at D21's scale 5% of a 9.7M-window corpus
# is half a million windows, and scoring all of them every `eval_every` steps
# would cost more than the training it is measuring.
EVAL_WINDOWS = 256


def last_stage(args: Any) -> bool:
    """Whether this stage computes the loss, and so can see a spike at all."""
    return int(args.stage_idx) == int(args.total_stages) - 1


def decay_groups(trainable: list[Any], weight_decay: float, ends: set[int]) -> list[dict[str, Any]]:
    """Weight decay on the matrices, and not on norms, biases, the embedding
    or the head (`ends`, by `id`), as T9 asked: decaying an RMSNorm gain pulls
    it toward zero. One group where nothing is left out, as before (review,
    2026-11-08)."""
    decay = [p for p in trainable if p.ndim >= 2 and id(p) not in ends]
    rest = [p for p in trainable if not (p.ndim >= 2 and id(p) not in ends)]
    if not weight_decay or not rest:
        return [{"params": list(trainable), "weight_decay": weight_decay}]
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": rest, "weight_decay": 0.0}]


def build_optimizer(trainable: list[Any], args: Any, ends: set[int] | None = None) -> Any:
    """AdamW, or its 8-bit form when the state would not otherwise fit.

    **The optimiser is where full-weight training stops fitting.** Mixed-precision
    AdamW keeps fp32 `m`, `v` and master weights: 12 bytes per parameter against 2
    for the bf16 weights themselves, so the state is six times the model. At D21's
    1-2B that is 16-32 GB against 23.9 GB of pool VRAM. `adamw8bit` holds the
    moments blockwise-quantised at 2 bytes per parameter instead of 8, which takes
    the same job to 6-12 GB and is the difference between 2B fitting and not.

    Refused rather than silently downgraded when bitsandbytes is missing. A run
    that asked for 8-bit and got 32-bit does not fail - it OOMs several minutes
    in, on a different machine, with no indication that the flag was ignored.
    """
    kind = getattr(args, "optimizer", "adamw")
    groups = decay_groups(trainable, args.weight_decay, ends or set())
    if kind == "adamw":
        return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    if kind == "adamw8bit":
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise SystemExit(
                "--optimizer adamw8bit needs bitsandbytes, which is not "
                "installed in this runtime. Install it, or pass "
                "`--optimizer adamw` and size the job for 12 bytes per "
                "parameter of optimiser state instead of 2."
            ) from exc
        return bnb.optim.AdamW8bit(groups, lr=args.lr, weight_decay=args.weight_decay)
    raise SystemExit(f"unknown --optimizer {kind!r}; expected adamw or adamw8bit")


def select_held_out(corpus: Any, total_windows: int, width: int, spec: Any) -> list[Any]:
    """The held-out windows for a corpus, as `held_ids` picks them.

    Shared by training and post-training evaluation so both score the exact same windows,
    and only the ones that score a token (`teaches`): the evaluation after training
    kept the all-prompt ones, and one batch of them made a good instruction
    fine-tune's loss NaN, reported as diverged (data review, 2026-11-08).
    Empty when spec.holdout <= 0: no held-out windows exist, and training data must
    never be passed off as held-out.
    """
    from daemon.data.corpus import IGNORE_INDEX, Window
    from daemon.data.prepare import held_ids

    if not getattr(spec, "holdout", 0) or spec.holdout <= 0:
        return []
    held: list[Any] = []
    want_held = min(EVAL_WINDOWS, max(1, total_windows // 8))
    for wid in held_ids(total_windows, spec.holdout, spec.seed, want_held):
        ids, mask = corpus.window(wid, width)
        labels = ids if mask is None else [
            t if m else IGNORE_INDEX for t, m in zip(ids, mask, strict=True)
        ]
        held.append(Window(ids=tuple(ids), labels=tuple(labels)))
    return [w for w in held if teaches(w)]


def into_lease(start_step: int, sync_every: int, rate: float, per_step: int) -> int:
    """How many of its lease's positions a stage resuming at `start_step` has read.

    A lease is one outer interval, issued at its first step, a multiple of
    `sync_every`; with no outer sync it is the whole run, from step 0 (D25). So
    the answer is the steps since that boundary, at `rate` updates a step (D35).
    """
    step = max(0, int(start_step))
    if sync_every > 0:
        return rates.updates_before(step % sync_every, rate) * per_step
    return step * per_step


def skipped_into_lease(into: int, skip: int, width: int) -> int:
    """Where a rewound stage reads from: `into` its lease, `skip` positions on,
    and never past the lease's end (T6b).

    A rollback's skip is counted in the lease it was set in, and a lease is one
    interval: 200 steps of skip against a 20-step lease wrapped it ten times and
    read the positions of epoch e+10, ten passes over the same windows.
    """
    return into + min(max(0, skip), max(0, width - into))


def training_batches(args: Any, model_dir: Path, count: int, batch: int, seq: int):
    """The batches this job trains on, from its dataset. First stage only.

    Returns `(train_batches, holdout_windows)`. The held-out set is produced here
    rather than by whatever eventually scores it, because the split has to be a
    property of the corpus and not of the run: two runs that disagree about which
    examples were held out cannot be compared, which is the only thing a held-out
    number is for.

    ## What this used to do, and why it could not stay

    It tokenised the corpus, packed it, split it, sharded it and shuffled it, all
    resident, **on every run and every resume**. At D21's first workload that is
    322 GB of Python objects (measured at 16.1 bytes per token) and several
    minutes of tokenisation, repeated per restart, for a pre-training run that
    restarts often. `prepare()` now does it once into a file and `Corpus` reads
    windows out of it at 0.18 bytes per token.

    ## And why the sharding had to change, not just the storage

    `shard(train, group_id, groups)` took `windows[g::G]`, which makes the
    window-to-group mapping a function of `G`. D17 admits a new data-parallel
    group at an outer-sync boundary, and when `G` changed every group's slice
    became a *different set of windows*: measured, a job that trained 100 steps at
    `G=2` and then admitted a third group re-served 379 windows it had already
    trained and skipped 45 it had never seen, silently.

    Now a stage is handed a contiguous **span of positions** in a global order
    that is a pure function of `(window count, seed, epoch)` and takes no group
    count at all. Changing `G` re-slices the same order instead of producing a
    different one, so a position means the same window whatever `G` is, the union
    of the spans is always the whole corpus, and no window is ever in two spans.
    """
    from transformers import AutoTokenizer

    from daemon.data.corpus import IGNORE_INDEX, Window
    from daemon.data.prepare import cache_key, held_out, prepare
    from daemon.data.source import DatasetSpec, pin_revision
    from daemon.data.store import Corpus

    width = seq + 1
    # Pinned before the cache is keyed, so a corpus built from another commit is
    # not taken for this one, and the commit is reported (T27).
    spec = pin_revision(DatasetSpec.from_json(json.loads(args.dataset)))
    tok = AutoTokenizer.from_pretrained(model_dir)
    cache = Path(getattr(args, "corpus_dir", "") or Path(args.dataset_dir) / "corpora")
    guard = scan_guard(batch, spec.holdout)
    spans = None
    if getattr(args, "corpus_share", False):
        spans = _await_shared_corpus(
            args, cache / f"{cache_key(spec, tok, width)}.bin",
            width=width, spec=spec, guard=guard, positions=count * batch, batch=batch,
        )
    corpus = None
    if spans is None:
        path, stats = prepare(spec, tok, Path(args.dataset_dir), cache, width)
        corpus = Corpus(path)
        total = corpus.windows(width)
    else:
        # Leased windows and nothing else (D25): the corpus stays with the pool.
        first, path = spans.first, spans.corpus
        total = spans.total
        args.span_start, args.span_epoch = first.start, first.epoch
        args.span_end = first.start + first.windows - first.wrap
        stats = {"windows": total, "tokens": -1}
    if total == 0:
        raise SystemExit(f"{path} holds no windows of {width} ids")

    # This stage's span: a contiguous slice of the *global* order. Contiguous
    # rather than strided because the order is already a permutation - striding a
    # shuffled sequence buys nothing and reintroduces the dependence on `G`.
    #
    # **Leased if the orchestrator said so, derived if it did not** (D25). The
    # derivation is exact only while every group agrees on `groups`, which stops
    # being true the moment one joins mid-run: measured against the real 124,267
    # window corpus, admitting a third group while two still believe `G=2`
    # trains 41,423 windows twice. The orchestrator owns the answer now, and the
    # derivation stays as the fallback for a job whose corpus size nobody has
    # reported yet - which is every job's first stage, since the count comes
    # from this function.
    groups = max(1, int(args.groups))
    gid = min(max(0, int(args.group_id)), groups - 1)
    leased = int(getattr(args, "span_end", -1)) > int(getattr(args, "span_start", -1)) >= 0
    if leased:
        lo, hi = int(args.span_start), min(int(args.span_end), total)
        base_epoch = int(getattr(args, "span_epoch", 0) or 0)
    else:
        lo = total * gid // groups
        hi = total * (gid + 1) // groups
        base_epoch = 0
    width_of_span = hi - lo
    if width_of_span <= 0:
        raise SystemExit(
            f"group {gid} of {groups} gets no windows from a corpus of {total}; "
            f"the corpus is smaller than the number of groups"
        )

    # Where this run picks the corpus up. A resumed stage starts its loop at 0
    # however far the job had got, so the position cannot come from the loop - it
    # has to be baked into the batches. Without this a job recovered at step 400
    # retrains the first 400 steps' data, which is not a resume.
    #
    # Leased (D25), the position is how far into its lease the resume falls,
    # not 0: a stage woken mid-interval, or a one-group run woken at all, read
    # the head of its lease again and never reached its end (T6).
    if leased:
        offset = skipped_into_lease(
            into_lease(
                args.start_step, int(getattr(args, "sync_every", 0) or 0),
                float(getattr(args, "rate", 1.0) or 1.0), args.microbatches * batch,
            ),
            int(getattr(args, "skip_steps", 0) or 0) * args.microbatches * batch,
            width_of_span,
        )
    else:
        offset = args.start_step * args.microbatches * batch
        offset += int(getattr(args, "skip_steps", 0) or 0) * args.microbatches * batch

    window_at = WindowSource(
        corpus=corpus,
        total=total,
        width=width,
        seed=spec.seed,
        lo=lo,
        hi=hi,
        base_epoch=base_epoch,
        offset=offset,
        spans=spans,
        holdout=spec.holdout,
        guard=guard,
    )

    packed = Batches(window_at, count, batch, held_out, spec)
    packed.corpus_name, packed.window_width = path.name, width

    # The held-out set is scanned over window *ids*, not taken out of the
    # training stream. Taking it from the stream starves it: a run that wants
    # four batches of two reads eight windows, and a fifth of eight is often
    # none. Scanning ids from zero also means every group evaluates on the same
    # windows, which is the only thing that makes their numbers comparable.
    held: list[Any] = []
    want_held = min(EVAL_WINDOWS, max(1, total // 8))
    if spec.holdout and spans is not None:
        from daemon.data.store import Span

        kept = Span(spans.ask(held=want_held, holdout=spec.holdout))
        for i in range(kept.windows):
            ids, mask = kept.window(i)
            labels = ids if mask is None else [
                t if m else IGNORE_INDEX for t, m in zip(ids, mask, strict=True)
            ]
            held.append(Window(ids=tuple(ids), labels=tuple(labels)))
        kept.close()
    elif spec.holdout:
        held = select_held_out(corpus, total, width, spec)
    # A held-out batch that scores nothing is a NaN evaluation, for the reason
    # it is a NaN step (T7). The same windows on every stage: it is a filter.
    held = [w for w in held if teaches(w)]

    note(f"corpus: {stats['windows']} windows in {path.name} "
         f"({width_of_span} "
         + (f"leased to group {gid}" if leased else f"for group {gid}/{groups}")
         + f", positions [{lo}, {hi}) of epoch {base_epoch})"
         + (f", resuming at position {offset % width_of_span}" if offset else ""))
    emit(event="corpus", job_id=args.job_id, stage=args.stage_idx,
         source=spec.source, format=spec.fmt,
         documents=stats.get("documents", -1), skipped=stats.get("skipped", -1),
         windows=stats["windows"], tokens=stats["tokens"],
         train_windows=width_of_span, holdout_windows=len(held),
         span=[lo, hi], span_epoch=base_epoch, leased=leased,
         seed=spec.seed, resume_offset=offset, corpus=path.name, revision=spec.revision,
         # Where it is, so the supervisor can share it with a pool that has none.
         # Nowhere, when this stage holds only the windows it was leased.
         path=str(path) if corpus is not None else None,
         spans=spans is not None)
    return packed, held


# How long a stage waits to be handed a corpus or told to build one. Longer than
# the orchestrator holds a builder's claim, so a builder that died is replaced
# before this gives up; past it the stage builds its own, which is what every
# stage did before corpora were shared.
CORPUS_WAIT_S = 3600.0


# How long a stage waits for a span it asked for. A span is what it trains on
# next, so past this there is nothing to do but stop and be restarted.
SPAN_WAIT_S = 900.0


class _Spans:
    """The spans of one corpus, asked for through the supervisor.

    `daemon.data.spans.Leased` reads them; this is the asking. One event per
    span and a wait for the file, which is how a corpus is asked for too.
    """

    def __init__(self, args: argparse.Namespace, corpus: Path, width: int, seed: int, first: Path):
        from daemon.data.spans import Leased
        from daemon.data.store import Span

        self._args, self.corpus, self._width, self._seed = args, corpus, width, seed
        self.first = Span(first)
        self.total = self.first.total
        self._leased = Leased(
            lambda start, end, epoch, wrap: self.ask(start=start, end=end, epoch=epoch, wrap=wrap),
            self.first,
        )
        self.at, self.lease = self._leased.at, self._leased.lease

    def ask(self, **which: Any) -> Path:
        stem = self.corpus.stem
        name = (f"{stem}.held.span" if "held" in which
                else f"{stem}.{which['epoch']}.{which['start']}-{which['end']}.span")
        into = self.corpus.with_name(name)
        none = into.with_suffix(".none")
        if into.exists():
            return into
        none.unlink(missing_ok=True)
        emit(event="span_want", job_id=self._args.job_id, stage=self._args.stage_idx,
             corpus=self.corpus.name, want=str(into), width=self._width, seed=self._seed, **which)
        deadline = time.monotonic() + SPAN_WAIT_S
        while not into.exists():
            if none.exists() or time.monotonic() > deadline:
                none.unlink(missing_ok=True)
                raise SystemExit(
                    f"the pool did not send {name}: this stage holds only the windows "
                    "it is leased, and has none to go on with"
                )
            time.sleep(0.1)
        return into


def _await_shared_corpus(
    args: argparse.Namespace, want: Path, *, width: int = 0, spec: Any = None,
    guard: int = 0, positions: int = 0, batch: int = 1,
) -> Any:
    """Ask the pool for this corpus before building it.

    The supervisor answers through the filesystem, as it does for an outer sync:
    the corpus appearing at `want` means somebody else built it, and a `.build`
    marker beside it means this machine is the one to build. Either way `prepare`
    runs next and does the right thing - a cache hit, or the build.

    A third answer, when the pool holds the corpus and this stage has a lease
    (D25): the leased windows alone, as a span beside `want`. Then there is
    nothing to prepare, and what is returned reads the spans.
    """
    if want.exists():
        return None
    marker = want.with_suffix(".build")
    marker.unlink(missing_ok=True)
    want.parent.mkdir(parents=True, exist_ok=True)
    said: dict[str, Any] = {}
    span = want.with_name(f"{want.stem}.lease.span")
    if spec is not None:
        from daemon.data.spans import wrap_for

        # Spans left by an earlier run of this stage are of other leases.
        for old in want.parent.glob(f"{want.stem}.*.span"):
            old.unlink(missing_ok=True)
        leased = int(getattr(args, "span_end", -1)) > int(getattr(args, "span_start", -1)) >= 0
        # What one lease is read for: an outer-sync interval, or the whole run.
        every = int(getattr(args, "sync_every", 0) or 0)
        per_step = max(1, int(getattr(args, "microbatches", 1) or 1)) * max(1, batch)
        reads = (args.span_end - args.span_start if leased
                 else per_step * every if every > 0 else positions)
        said = dict(
            # What the corpus is built from and where an upload goes, for a
            # supervisor that is told this machine builds it.
            source=spec.source, dataset_dir=str(getattr(args, "dataset_dir", "") or ""),
            span=str(span), width=width, seed=spec.seed,
            wrap=wrap_for(reads, spec.holdout, guard),
            lease=[args.span_start, args.span_end, int(getattr(args, "span_epoch", 0) or 0)]
            if leased else None,
        )
    emit(event="corpus_want", job_id=args.job_id, stage=args.stage_idx,
         corpus=want.name, want=str(want), **said)
    deadline = time.monotonic() + CORPUS_WAIT_S
    while not want.exists() and not marker.exists():
        if span.exists():
            note(f"corpus: the leased windows of {want.name} came from the pool, not the corpus")
            return _Spans(args, want, width, spec.seed, span)
        if time.monotonic() > deadline:
            note(f"corpus: nobody shared {want.name} in {CORPUS_WAIT_S:.0f}s; building it here")
            return None
        time.sleep(1.0)
    if marker.exists() and not want.exists():
        note(f"corpus: this machine builds {want.name} for the pool")
    else:
        note(f"corpus: {want.name} came from the pool")
    marker.unlink(missing_ok=True)
    return None


class WindowSource:
    """Window stream for a stage, counting from its lease bounds and resume offset.

    Wrapping past the end of the span advances the epoch, so a second pass
    over the same windows is in a different order rather than the same one.
    Lease bounds can be updated dynamically at outer-sync boundaries via `update_lease`
    without restarting the process (D25).
    """

    def __init__(
        self,
        corpus: Any,
        total: int,
        width: int,
        seed: int,
        lo: int,
        hi: int,
        base_epoch: int = 0,
        offset: int = 0,
        spans: Any = None,
        holdout: float = 0.0,
        guard: int = 0,
    ):
        # With `spans`, the windows are read by position from what the pool
        # sent and there is no corpus here (D25).
        self.spans, self.holdout, self.guard = spans, holdout, guard
        self.corpus = corpus
        self.total = total
        self.width = width
        self.seed = seed
        self.lo = lo
        self.hi = hi
        self.base_epoch = base_epoch
        self.offset = offset
        self.width_of_span = max(1, hi - lo)
        self._read_offset = 0

    def update_lease(self, start: int, end: int, epoch: int, current_read: int) -> None:
        """Update lease bounds online at an outer-sync boundary (D25)."""
        self.lo = start
        self.hi = min(end, self.total)
        if self.spans is not None:
            from daemon.data.spans import wrap_for

            self.spans.lease(start, self.hi, epoch, wrap_for(self.hi - start, self.holdout, self.guard))
        self.base_epoch = epoch
        self.width_of_span = max(1, self.hi - self.lo)
        self.offset = 0
        self._read_offset = current_read

    def window_at_rel(self, rel_k: int) -> tuple[Any, int]:
        from daemon.data.corpus import IGNORE_INDEX, Window
        from daemon.data.schedule import permute

        step = self.offset + rel_k
        wraps, within = divmod(step, self.width_of_span)
        wid = permute(self.lo + within, self.total, self.seed, self.base_epoch + wraps)
        if self.spans is not None:
            ids, mask = self.spans.at(self.lo + within, self.base_epoch + wraps)
        else:
            ids, mask = self.corpus.window(wid, self.width)
        labels = ids if mask is None else [
            t if m else IGNORE_INDEX for t, m in zip(ids, mask, strict=True)
        ]
        return Window(ids=tuple(ids), labels=tuple(labels)), wid

    def __call__(self, k: int) -> tuple[Any, int]:
        return self.window_at_rel(k - self._read_offset)


class _LazyTensors:
    """`Batches`, converted to tensors as they are asked for.

    A thin thing on purpose. `Batches` is about which windows a stage trains on
    and this is about when they become tensors, and keeping them apart is what
    lets the smoke corpus - which is already a list of tensor pairs - go through
    the same loop with no branch.
    """

    def __init__(self, batches: Any):
        self._batches = batches

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, index: int) -> Any:
        return _to_tensors(self._batches[index])

    def named(self, index: int) -> dict[str, Any]:
        """What a claim about micro-batch `index` says it was made of (D20):
        its windows, their corpus and width; nothing when that is not known."""
        windows = getattr(self._batches, "windows_of", lambda _: None)(index)
        corpus = getattr(self._batches, "corpus_name", "")
        width = int(getattr(self._batches, "window_width", 0))
        if not windows or not corpus or width < 2:
            return {}
        return {"windows": windows, "corpus": corpus, "width": width}

    def update_lease(self, start: int, end: int, epoch: int) -> None:
        if hasattr(self._batches, "update_lease"):
            self._batches.update_lease(start, end, epoch)


def teaches(win: Any) -> bool:
    """Whether a window scores any token once shifted (T7).

    One that is all prompt - an instruction record whose prompt fills the
    window - does not: a micro-batch of them has a NaN loss by design, which the
    detector reads as a divergence and answers with a rollback. Position 0 is
    dropped by the causal shift, so a label there scores nothing either.
    """
    from daemon.data.corpus import IGNORE_INDEX

    return any(x != IGNORE_INDEX for x in win.labels[1:])


def scan_guard(batch: int, holdout: float) -> int:
    """How many windows a batch may scan past to step over held-out ones.

    **Sized on the holdout, which is what it steps over.** The old term was
    `4 * batch + width_of_span // count` - windows-of-span per window-requested,
    which is about 1 while a lease covers the whole run and **exactly 0 once
    D25 made a lease one outer-sync interval long**: 200 positions against a
    2000-window run floors to zero. So every job with `sync_every` set has run
    with a guard of `4 * batch` - four windows of slack at batch 1 - and dies
    the first time four held-out windows fall together. At holdout 0.1 that is
    one position in 10,000, which a 500-step run reaches about a fifth of the
    time. It killed O1's rerun at step 259 with a full checkpoint on disk.

    `batch / (1 - holdout)` is the expected scan to fill one batch; the rest is
    slack deep enough that the tail is not reachable - 40 windows at holdout 0.1
    is a probability of 1e-40. It stays finite so that a corpus which really is
    almost entirely held out is still reported rather than scanned forever,
    which is the reason the guard exists at all.
    """
    keep = max(0.05, 1.0 - min(0.95, max(0.0, float(holdout or 0.0))))
    return max(8 * batch, int(batch / keep) + 8 * batch + 32)


class Batches:
    """This stage's micro-batches, built one at a time.

    `training_batches` used to materialise the whole run before step 0:
    `need = args.steps * args.microbatches` rows of `batch` windows of `seq + 1`
    ids. Measured for a 1000-step run at 4 micro-batches of 3 windows of 1025
    ids: **199 MB held before the first forward pass, against 3.84 MB now** -
    52x, and it grew linearly with run length, so the longest runs paid the most
    for the thing they needed least. (The 98 MB this used to claim was the
    arithmetic for packed int64; a `Window` is tuples of Python ints, so the
    real cost was twice the estimate.)

    The memory is the smaller half. The real cost was that it fixed this
    stage's **span** at process start: the windows a group trains on were
    decided once, so giving a group different windows meant restarting its
    trainer - and an outer-sync boundary, which is exactly where D17 admits a
    new data-parallel group, is the one moment a trainer must not restart. A
    lazy stream is what makes a lease renewable (D25).

    **Sequential, deliberately.** Held-out windows are skipped rather than
    trained on, so which windows batch `i` holds depends on how many were
    skipped before it, and answering that for an arbitrary `i` means scanning
    from the start anyway. Both callers read in order - the loop asks for
    `step * microbatches + k` with both ascending, and a verifier asks for the
    first few of a stream it starts at the challenged step - so the cursor only
    ever goes forward. Asking for a batch already passed raises rather than
    quietly rebuilding a different one.
    """

    def __init__(
        self, window_at: Any, count: int, batch: int, held_out: Any, spec: Any,
    ):
        self._window_at = window_at
        self._count = count
        self._batch = batch
        self._held_out = held_out
        self._spec = spec
        # How far into this stage's window stream the cursor has read, which is
        # not the same as how many batches it has produced: the difference is
        # the held-out windows it stepped over.
        self._read = 0
        self._produced = 0
        # The batches already built, kept only as far back as one step's worth.
        # A stream that refused every backward look would be correct and
        # unusable: reading a batch and then looking at it again is the natural
        # thing to write, and the loop itself re-reads the micro-batches of the
        # step it is on. Bounded so this stays a stream: the whole point is not
        # to hold the run.
        self._recent: dict[int, list[Any]] = {}
        # Which corpus windows each of those was made of, which a claim about
        # it names (D20): a verifier reads those, not a stream it rebuilds.
        self._recent_windows: dict[int, list[int]] = {}
        self._keep = max(2, batch, count if count <= 8 else 8)
        # The corpus they are from and the width they were cut at, set by
        # `training_batches`; empty when unknown, and then nothing is named.
        self.corpus_name = ""
        self.window_width = 0
        # Enough to step over a plausible held-out fraction and no more. A
        # stream that cannot fill one batch inside this is looking at a corpus
        # that is almost entirely held out, and saying so beats scanning it.
        # `width_of_span` is no longer part of it; see `scan_guard`.
        self._guard = scan_guard(batch, getattr(spec, "holdout", 0.0))

    def update_lease(self, start: int, end: int, epoch: int) -> None:
        """Update the underlying window source with a renewed lease (D25)."""
        if hasattr(self._window_at, "update_lease"):
            self._window_at.update_lease(start, end, epoch, current_read=self._read)
        # Unchanged by a renewal: the guard is about the held-out fraction, and
        # a new span does not change it. Recomputing it from the span width is
        # what made a renewed lease quietly narrow the slack to nothing.
        self._guard = scan_guard(self._batch, getattr(self._spec, "holdout", 0.0))

    def windows_of(self, index: int) -> list[int] | None:
        """The corpus windows micro-batch `index` was made of, while it is held."""
        return self._recent_windows.get(index)

    def __len__(self) -> int:
        """How many were asked for, not how many exist yet.

        The callers use this to bound an index, which is a question about the
        plan rather than about what has been built.
        """
        return self._count

    def _next(self) -> list[Any]:
        row: list[Any] = []
        wids: list[int] = []
        scanned = 0
        while len(row) < self._batch and scanned < self._guard:
            win, wid = self._window_at(self._read)
            self._read += 1
            scanned += 1
            if self._held_out(wid, self._spec.holdout, self._spec.seed) or not teaches(win):
                continue
            row.append(win)
            wids.append(int(wid))
        if len(row) < self._batch:
            raise SystemExit(
                f"could not fill a batch of {self._batch} in {self._guard} windows; "
                "the corpus is too small, almost all of it is held out, or its "
                "windows are prompt with nothing scored (prompts longer than --seq)"
            )
        self._recent[self._produced] = row
        self._recent.pop(self._produced - self._keep, None)
        self._recent_windows[self._produced] = wids
        self._recent_windows.pop(self._produced - self._keep, None)
        self._produced += 1
        return row

    def __getitem__(self, index: int) -> Any:
        # `IndexError` and not `SystemExit`, because Python's sequence protocol
        # is what ends a `for` loop over this object: without it, anything that
        # iterates a stream which wraps its span forever iterates forever. That
        # is not hypothetical - it hung the test suite for twelve minutes.
        if isinstance(index, slice):
            raise TypeError(
                "this stream is built one batch at a time and cannot be sliced; "
                "read it in order"
            )
        if index < 0 or index >= self._count:
            raise IndexError(
                f"micro-batch {index} is outside the {self._count} this stream "
                "was asked for"
            )
        if index in self._recent:
            return self._recent[index]
        if index < self._produced:
            raise SystemExit(
                f"micro-batch {index} was built {self._produced - index} batches "
                "ago and is no longer held; this stream reads forward"
            )
        row: list[Any] = []
        while self._produced <= index:
            row = self._next()
        return row

    def first_windows(self, want: int) -> list[Any]:
        """Windows from the start of the span, without moving the cursor.

        Only for the case where a dataset names no held-out fraction and
        something still wants to evaluate. It scores training data, which
        measures memorisation rather than convergence, and the caller says so.
        """
        out: list[Any] = []
        k = 0
        get_rel = getattr(self._window_at, "window_at_rel", None)
        while len(out) < want and k < want * 4:
            win, _ = get_rel(k) if get_rel is not None else self._window_at(k)
            k += 1
            out.append(win)
        return out


def fixed_batches(model_dir: Path, count: int, batch: int, seq: int):
    """The smoke-test corpus: three sentences, used when no dataset is named.

    Kept because it is what proves the pipeline computes what one process would
    without needing anything to be uploaded first, which is the check worth
    having before a real run. It is not training data, and a loss curve from it
    is a correctness signal rather than a learning signal.

    It used to be read by both ends, and the docstring here used to claim that
    was a privacy property: *"labels never cross the wire; the last stage scores
    a batch the first stage never sent it."* That was true, and it was not the
    protection it sounded like. For a causal LM the labels are the input ids
    shifted by one, so the labels **are** the raw text - the last stage was not
    being kept from the data, it was being handed a second copy of it, and the
    only reason nothing leaked is that `CORPUS` is a public hardcoded string.

    D12 was amended on 2026-08-30 to say so. Labels now travel forward with the
    activation, which costs about 5 KB against a megabyte and makes the exposure
    a thing the code states rather than a thing a comment denies. What actually
    protects a private dataset is `--tier1-only`.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = tok(CORPUS * 64, return_tensors="pt").input_ids[0]
    need = count * batch * (seq + 1)
    if ids.numel() < need:
        ids = ids.repeat(need // ids.numel() + 1)
    ids = ids[:need].view(count, batch, seq + 1)
    return [(ids[i, :, :-1].contiguous(), ids[i, :, 1:].contiguous()) for i in range(count)]


def loss_fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1)
    )


def update_is_finite(grad_norm: float, loss: float | None) -> bool:
    """Whether a stage may apply this update.

    Every stage asks, not only the last: a NaN loss sends NaN gradients back
    through every boundary (D32 passes non-finite tensors unchanged), and a
    stage that only the last one protected stepped on them, so its weights
    became NaN and every later step was NaN too. The gradient norm is what
    an earlier stage can see; the loss is the last stage's own reading.
    """
    return math.isfinite(grad_norm) and (loss is None or math.isfinite(loss))


def labels_in_range(labels: Any, vocab: int) -> None:
    """Refuse labels from the wire that no row of the head can score.

    The last stage takes them from the stage before it, which may be a Tier 2
    laptop. Out of range, cross-entropy on CUDA is a device-side assert: the
    honest stage's CUDA context is gone, where a refusal ends one link
    (wire review, 2026-11-08). Checked on the CPU copy, before it is moved.
    """
    from daemon.data.corpus import IGNORE_INDEX
    from daemon.net.wire import WireError

    if not isinstance(labels, torch.Tensor) or labels.is_floating_point() or labels.is_complex():
        raise WireError(f"labels are not integer token ids: {getattr(labels, 'dtype', type(labels))}")
    if labels.numel() == 0:
        return
    scored = labels[labels != IGNORE_INDEX]
    if scored.numel() and (int(scored.min()) < 0 or int(scored.max()) >= vocab):
        raise WireError(
            f"labels run {int(scored.min())}..{int(scored.max())}, outside a vocabulary of {vocab}"
        )


def chunked_loss(
    model: Any, hidden: torch.Tensor, labels: torch.Tensor, chunk: int
) -> torch.Tensor:
    """Cross-entropy without ever holding the whole logits tensor.

    Logits are `tokens x vocab` and they are the largest single tensor in the
    run: Spike 9 measured 12 bytes per vocab entry per token, which on Qwen3-4B
    is 1.8 MB per token against 0.15 for a whole decoder layer. At 4096 tokens
    that is 7.5 GB on the last stage alone, and it is the fixed cost that makes
    the last stage non-interchangeable with the first - which is what constrains
    the solver's choice of ends.

    So the head runs over slices of the sequence, and each slice is
    `checkpoint`ed: its logits are freed as soon as its loss is a scalar and
    recomputed in backward. Peak holds one chunk's worth instead of all of it.

    Not Cut Cross-Entropy, which fuses the matmul and the log-sum-exp into one
    kernel and reports far more. This is plain PyTorch, needs no new dependency
    on a pool where a student's laptop has to install it, and attacks the same
    term. The exact loss is unchanged: a mean over chunks weighted by how many
    positions each actually scored, which is not the same as a mean of means
    when the last chunk is short or a chunk is entirely `IGNORE_INDEX`.
    """
    from daemon.data.corpus import IGNORE_INDEX

    if chunk <= 0 or hidden.shape[1] <= chunk:
        return loss_fn(run_epilogue(model, hidden), labels)

    def one(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(
            run_epilogue(model, h).float().reshape(-1, model.config.vocab_size),
            y.reshape(-1),
            reduction="sum",
        )

    from torch.utils.checkpoint import checkpoint

    total = hidden.new_zeros((), dtype=torch.float32)
    scored = int((labels != IGNORE_INDEX).sum())
    if scored == 0:
        # Every position ignored. Summing to zero and dividing would be a silent
        # zero loss for a batch that taught nothing; the unchunked path returns
        # NaN here, and the two must agree.
        return loss_fn(run_epilogue(model, hidden), labels)

    for h, y in zip(hidden.split(chunk, dim=1), labels.split(chunk, dim=1), strict=True):
        total = total + checkpoint(one, h, y, use_reentrant=False)
    return total / scored


def carried(up: Any, down: Any) -> dict[str, int]:
    """What this stage's links have moved so far, both ways."""
    links = [c for c in (up, down) if c is not None]
    return {"bytes_sent": sum(c.bytes_sent for c in links),
            "bytes_received": sum(c.bytes_received for c in links)}


class PassReporter:
    """What a generating stage calls after each pass: a `step` every
    `GENERATE_REPORT_EVERY` passes, and after any pass that ends
    `REPORT_AT_LEAST_S` past the last report, so a long prefill is not taken
    for a stage that stopped. `step` counts reports, because the coordinator
    drops one that does not advance as a resend."""

    def __init__(self, args: Any, device: torch.device, up: Any, down: Any,
                 clock: Any = time.monotonic) -> None:
        self.args, self.device, self.up, self.down, self.clock = args, device, up, down, clock
        self.passes = 0
        self.reports = 0
        self.said = clock()

    def __call__(self) -> None:
        self.passes += 1
        now = self.clock()
        if self.passes % GENERATE_REPORT_EVERY and now - self.said < REPORT_AT_LEAST_S:
            return
        self.said = now
        emit(event="step", job_id=self.args.job_id, stage=self.args.stage_idx,
             step=self.reports, ms=0.0, vram_mb=vram_mb(self.device),
             **carried(self.up, self.down))
        self.reports += 1


def vram_mb(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0


# ─────────────────────────── the loop ───────────────────────────


def lr_schedule(
    peak: float, steps: int, warmup: int, min_ratio: float,
    kind: str = "cosine", decay_steps: int = 0,
) -> Any:
    """The learning rate as a plain function of the absolute step.

    A function rather than a `torch.optim.lr_scheduler` because a resumed run
    starts at `--start-step` on a fresh optimiser: a stateful scheduler would
    have to be wound forward by hand to the same place, and forgetting to is a
    silent wrong learning rate rather than an error.

    There was no schedule at all before this - `AdamW(trainable, lr=args.lr)`
    and nothing else. Against three hardcoded sentences that is invisible;
    at `lr=1e-3` on real data it is not.

    **`cosine` needs to know when the run ends, and under this requirement
    nothing does.** `steps` is what one launch was told to run, while the step
    handed in here is absolute, so on a resume the two are not measured from the
    same origin: a 200-step job resumed at step 99 asks for `progress` of
    `99/200` on its first step back and reaches the floor at step 200 with a
    third of the run still to go. The schedule is not merely arbitrary across a
    hibernate - it is discontinuous at the resume.

    **`wsd` removes the horizon instead of guessing it.** Linear warmup, then a
    constant peak for as long as the run lasts, then - only if somebody has said
    where the end is - a linear decay over the final `decay_steps`. With
    `decay_steps=0` it never decays, which is the honest schedule for a job that
    may run for one afternoon or for a fortnight: **every checkpoint in the
    stable phase is at the same learning rate**, so a resume is not resuming
    into a different regime from the one that wrote it.

    The decay is linear rather than cosine because a cosine tail over a window
    somebody picked is two arbitrary choices where one will do.
    """
    warmup = max(0, min(warmup, steps))
    floor = peak * min_ratio

    def warming(step: int) -> float | None:
        if warmup and step < warmup:
            # From one step's worth rather than from zero: a first step at
            # exactly 0 is a step that did nothing.
            return peak * (step + 1) / warmup
        return None

    def cosine(step: int) -> float:
        got = warming(step)
        if got is not None:
            return got
        if steps <= warmup:
            return peak
        progress = (step - warmup) / max(1, steps - warmup)
        return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    def wsd(step: int) -> float:
        got = warming(step)
        if got is not None:
            return got
        if decay_steps <= 0:
            return peak                     # stable, and no end has been named
        begins = max(warmup, steps - decay_steps)
        if step < begins:
            return peak
        progress = (step - begins) / max(1, steps - begins)
        return peak + (floor - peak) * min(1.0, progress)

    return wsd if kind == "wsd" else cosine


def _optimizer_path(args: Any) -> Path:
    """Beside the adapter, with a name nothing will mistake for one."""
    out = Path(args.adapter_out)
    return out.with_name(out.stem + ".optim" + out.suffix)


def _rng_path(args: Any) -> Path:
    """Beside the adapter too, and deliberately not inside it.

    JSON rather than safetensors: these are opaque byte blobs and one small
    Python tuple, and a reader with no torch should still be able to see what a
    checkpoint carries.
    """
    return Path(args.adapter_out).with_suffix(".rng.json")


def rng_state() -> dict[str, Any]:
    """Every generator this process draws from, as bytes that survive JSON.

    **Not the seed - the state.** A resume runs `torch.manual_seed(SEED)` and
    starts the sequence again from the beginning, so with dropout on, every
    resume re-uses the masks the run already used at step 0. That is worse than
    an arbitrary continuation: it correlates the noise across exactly the
    boundaries a hibernating job has most of.

    Today `--lora-dropout` defaults to 0 and the data order is a pure function
    of `(count, seed, epoch)` rather than of a generator, so on a default run
    there is little in here that moves. That is a reason to write it down while
    it is cheap, not a reason to skip it: the cost of not having it is only ever
    discovered by the run that needed it.
    """
    import base64

    out: dict[str, Any] = {
        "torch_cpu": base64.b64encode(
            torch.get_rng_state().numpy().tobytes()
        ).decode("ascii"),
        "python": None,
        "cuda": [],
    }
    out["python"] = json.dumps(random.getstate())
    if torch.cuda.is_available():
        out["cuda"] = [
            base64.b64encode(state.numpy().tobytes()).decode("ascii")
            for state in torch.cuda.get_rng_state_all()
        ]
    try:
        import numpy as np
    except ImportError:
        return out
    py_state = np.random.get_state()
    out["numpy"] = [
        py_state[0],
        base64.b64encode(py_state[1].tobytes()).decode("ascii"),
        int(py_state[2]), int(py_state[3]), float(py_state[4]),
    ]
    return out


def restore_detector(detector: Any, saved: Any, args: Any) -> bool:
    """Take back the baseline a checkpoint wrote, where it still describes this run.

    Only on a resume at or after the step it was written at: a rewind, or a
    rollback stepping past a spike's windows, resumes before it, and the
    baseline of weights that no longer exist would call ordinary losses there
    a spike, which is why `SpikeDetector.reset` exists.
    """
    if not isinstance(saved, dict) or getattr(args, "skip_steps", 0) > 0:
        return False
    try:
        step, ema, seen = int(saved["step"]), float(saved["ema"]), int(saved["seen"])
    except (KeyError, TypeError, ValueError):
        return False
    if step > args.start_step or not math.isfinite(ema) or seen < 0:
        return False
    detector.ema, detector.seen = ema, seen
    return True


def restore_rng(state: dict[str, Any]) -> list[str]:
    """Put every generator back. Returns which ones were restored.

    Each generator is restored on its own, because they fail independently: a
    checkpoint written on a CUDA box and resumed on a CPU one has a `cuda` entry
    with nowhere to go, and refusing the whole restore over it would throw away
    the CPU state that *is* usable. A resume onto different hardware is the
    ordinary case here, not the exception.
    """
    import base64

    done: list[str] = []
    blob = state.get("torch_cpu")
    if blob:
        raw = base64.b64decode(blob)
        torch.set_rng_state(torch.tensor(list(raw), dtype=torch.uint8))
        done.append("torch_cpu")
    if state.get("python"):
        py = json.loads(state["python"])
        # JSON has no tuples, and `random.setstate` wants one, two deep.
        random.setstate((py[0], tuple(py[1]), py[2]))
        done.append("python")
    cuda = state.get("cuda") or []
    if cuda and torch.cuda.is_available():
        want = torch.cuda.device_count()
        if len(cuda) == want:
            torch.cuda.set_rng_state_all([
                torch.tensor(list(base64.b64decode(b)), dtype=torch.uint8)
                for b in cuda
            ])
            done.append("cuda")
        else:
            # A different number of cards is not an error and not something to
            # paper over by restoring the first n: the Philox offsets belong to
            # devices that are not these ones.
            note(f"  checkpoint holds {len(cuda)} CUDA generator(s) and this "
                 f"machine has {want}; CUDA randomness restarts from the seed")
    got = state.get("numpy")
    if got:
        try:
            import numpy as np
        except ImportError:
            return done
        np.random.set_state((
            got[0],
            np.frombuffer(base64.b64decode(got[1]), dtype=np.uint32),
            got[2], got[3], got[4],
        ))
        done.append("numpy")
    return done


def _write_adapter(
    model: Any, args: Any, *, step: int, checkpoint: bool, opt: Any = None, detector: Any = None,
) -> None:
    """Save and announce, or announce that saving failed.

    A failed save must not look like a failed run. The training really happened
    and the loss curve is real; only the write did not, and the two are
    different outcomes with different remedies.
    """
    if not args.adapter_out:
        return
    try:
        # In pretrain mode the stage's own weights are the artefact, not an
        # adapter over a frozen base. Same path and same event, because
        # everything downstream - upload, checkpoint, resume - cares that a
        # shard was written and not which kind.
        count, size = (
            save_weights(model, layers_of(model), args, Path(args.adapter_out))
            if args.mode == "pretrain"
            else save_adapter(model, Path(args.adapter_out), args.model_dir)
        )
        # Beside the adapter, never inside it: the adapter is the artefact and
        # its keys are what make it loadable by anyone else. Written after, so a
        # crash between the two leaves an adapter with no moments - which
        # resumes correctly, just without the head start - rather than moments
        # with no weights, which resumes nothing.
        # In its own guard, so a failure here costs the moments and not the
        # shard. They are different outcomes: without the shard there is nothing
        # to resume from at all, and without the moments a resume is merely
        # worse. Reported rather than swallowed, because writing nothing and
        # saying nothing is exactly the defect this replaces.
        moments = opt_bytes = 0
        opt_error = ""
        if opt is not None:
            try:
                moments, opt_bytes = save_optimizer(model, opt, _optimizer_path(args))
            except Exception as exc:  # noqa: BLE001 - the weights are already safe
                opt_error = f"{type(exc).__name__}: {exc}"
        # Its own guard again, and last, for the same reason the moments have
        # one: losing the generators costs a resume its stochastic continuity
        # and nothing else, while a raise here would cost the shard that was
        # already written and the moments beside it.
        rng_error = ""
        if checkpoint:
            try:
                state = rng_state()
                # The spike detector's baseline too, at the step it was written
                # at (T19): restarted at every launch, it saw only NaN for the
                # 50 steps after every nightly wake.
                if detector is not None:
                    state["spike"] = {"step": step, **detector.as_json()}
                with whole(_rng_path(args)) as tmp:
                    tmp.write_text(json.dumps(state))
            except Exception as exc:  # noqa: BLE001 - the shard is already safe
                rng_error = f"{type(exc).__name__}: {exc}"
        emit(event="adapter", job_id=args.job_id, stage=args.stage_idx,
             path=str(args.adapter_out), tensors=count, bytes=size,
             rank=args.lora_rank, alpha=args.lora_alpha, targets=args.lora_target_names,
             layers=[args.layer_start, args.layer_end],
             optimizer_tensors=moments, optimizer_bytes=opt_bytes,
             optimizer_error=opt_error, rng_error=rng_error,
             step=step, checkpoint=checkpoint)
    except Exception as exc:  # noqa: BLE001 - the run succeeded; saying so matters
        emit(event="adapter_failed", job_id=args.job_id, stage=args.stage_idx,
             error=f"{type(exc).__name__}: {exc}")


def commit_activation(
    args: Any, tensor: Any, step: int, microbatch: int
) -> dict[str, Any] | None:
    """A TOPLOC-style commitment to one boundary activation (#33, D14).

    Returns the JSON a `daemon.accounting.commit.Commitment` parses, or None
    when commitments are off.

    **Computed with torch rather than through `commit()`.** That module is pure
    Python so the orchestrator - which has no tensor library - can verify with
    it, and a pure-Python top-k over the ~650k elements of a real activation,
    once per micro-batch per step, would cost more than the training step it is
    summarising. `torch.topk` is the same selection in one kernel.

    Two implementations of one thing is the risk that buys, and it is a real
    one, so `test_trainer.py` runs both over the same data and requires them to
    agree.

    The commitment is made **at float32** whatever the run trains in. The
    calibrated tolerance for bfloat16 is a 15% relative bound - eight mantissa
    bits need it to admit honest cross-hardware disagreement - and `tolerance.py`
    says in as many words that 15% "admits a great deal of dishonest work too".
    Upcasting a 32-element summary costs nothing and is the difference between a
    check that means something and one that does not.
    """
    if not args.commit_every or step % args.commit_every:
        return None
    with torch.no_grad():
        flat = tensor.detach().reshape(-1).to(torch.float32)
        k = min(args.commit_k, flat.numel())
        # By magnitude, matching `commit()`'s selection. Sorted indices after
        # the fact so the commitment is the same whichever order topk returned
        # ties in - two runs on one machine must produce the same bytes.
        top = torch.topk(flat.abs(), k)
        idx = torch.sort(top.indices).values
        return {
            "job_id": args.job_id,
            # No `node_id`. The trainer does not know it and should not claim
            # it: the orchestrator fills it in from the token the upload was
            # authenticated with, so a stage cannot commit as another stage.
            "step": step,
            "microbatch": microbatch,
            "layers": [args.layer_start, args.layer_end],
            "dtype": "float32",
            "count": int(flat.numel()),
            "norm": float(torch.linalg.vector_norm(flat).item()),
            "indices": [int(i) for i in idx.tolist()],
            "values": [float(v) for v in flat[idx].tolist()],
        }


def _sync_due(args: Any, step: int) -> bool:
    """Whether this step ends with a DiLoCo outer sync (#31).

    From arguments alone, as `_eval_due` is: a sync out of lockstep silently
    averages one group at step 40 against another at step 60, and the result
    converges - just to something nobody chose.

    **From the absolute step**, which `_eval_due` is not. It was relative, and
    agreed with `_outer_label`, the orchestrator and the dispatcher only while a
    group resumed on a boundary. A group admitted mid-run does; a job woken from
    hibernation resumes from its last checkpoint, which need not be one. In the
    2026-09-30 pilot rehearsal a job woke at step 99 of a sync every 10, synced
    ten steps later labelled outer step 10 while the orchestrator still had 9
    open, waited for weights that never came, and was failed by the stall clock
    the first morning. The stages of one group share `--start-step`, so they
    still agree with each other.

    The last step never syncs. The weights are uploaded as the artefact at that
    point anyway, and an outer step whose result nothing will train from is a
    barrier every stage waits at for nothing.
    """
    # Not `groups <= 1`: a lone group syncs too when the job asks, because an
    # outer close is the only moment another group can be admitted (D17), and
    # its weights are what the newcomer starts from.
    if args.sync_every <= 0:
        return False
    if step + 1 >= args.steps:
        return False
    return (args.start_step + step + 1) % args.sync_every == 0


def _checkpoint_due(args: Any, step: int) -> bool:
    """Whether this step ends with a checkpoint (T14).

    **From the absolute step**, as `_sync_due` is, and on a job that syncs only
    on an interval's last step. A resume from the sync's weights at boundary
    `b` takes this stage's moments from step `b - 1` (`own_moments_path`), and
    a checkpoint counted from the launch landed there only when the launch
    did: a wake at step 59, or a sync every 50 with a checkpoint every 20,
    never wrote one there, and Adam restarted from zero at every such resume.
    So the interval becomes the nearest whole number of sync intervals, at
    least one.

    Not on the last step: the finished weights are written just after, with
    the same moments, and the same step twice was a second full upload at the
    end of every job (540 MB for a 135M pre-train, a minute on Wi-Fi).
    """
    every = args.checkpoint_every
    if not every or step + 1 >= args.steps:
        return False
    if args.sync_every > 0:
        every = max(1, round(every / args.sync_every)) * args.sync_every
    return (args.start_step + step + 1) % every == 0


def _outer_label(args: Any, step: int) -> int:
    """The outer step the sync after loop index `step` contributes to.

    From the **absolute** step, unlike `_sync_due`. When a sync happens only
    has to agree inside a group, whose stages share `--start-step`; which step
    it is has to agree across groups. Labelled from the loop index, a stage
    resumed at step 40 of a 20-step interval called its first upload outer
    step 0, the orchestrator answered "already closed", and every other group
    waited an interval for it (2026-09-29).
    """
    return (args.start_step + step) // args.sync_every + getattr(args, "outer_offset", 0)


def _recode(path: Path, *, int8: bool) -> int:
    """Rewrite a sync file as int8 blocks, or back from them (D34). Returns its size.

    The whole file rather than inside `save_weights` and `load_weights`, so the
    two ends of the codec are the only code that knows it exists. Decoding runs
    on whatever arrives: a file with no scales in it is left alone.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        coded = any(name.endswith(codec.SCALE) for name in f.keys())  # noqa: SIM118
    if not int8 and not coded:
        # The header alone says so: a plain sync is not read twice.
        return path.stat().st_size
    tensors = load_file(str(path))
    tensors = codec.encode(tensors, tuple(tensors)) if int8 else codec.decode(tensors)
    with whole(path) as tmp:
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp), metadata=meta)
    return path.stat().st_size


# O16 (3.3), an experiment and not a codec: SparseLoCo's sync simulated on the
# wire this pool already has. A pre-training group's change over an interval is
# compressed as SparseLoCo compresses it (arXiv:2508.15706: error feedback
# e = beta * e + delta, the top k of each 4,096 values of e at 2 bits, and what
# was sent taken back out of e), then uploaded as the weights it started from
# minus that change. The coordinator's mean of the uploads is then SparseLoCo's
# outer step at momentum 0, which is this pool's (O1), so its effect on the loss
# is measured with nothing else changed; the bytes it would have sent are
# counted, not sent. On only with `DSCP_SIM_SPARSELOCO=<density>`, and only for
# a job synced without int8, the control arm. The first sync has no base yet and
# goes whole. The paper does not give its 2-bit quantiser: here a value keeps its
# sign and one of two magnitudes per chunk, the means of its chunk's selected
# values below and above their median.
SLOCO_CHUNK = 4096
SLOCO_BETA = float(os.environ.get("DSCP_SIM_SPARSELOCO_BETA", "0.95") or 0.95)
_sloco: dict[str, dict[str, torch.Tensor]] = {"base": {}, "err": {}}


def _sloco_density() -> float:
    try:
        return float(os.environ.get("DSCP_SIM_SPARSELOCO", "0") or 0)
    except ValueError:
        return 0.0


def _sloco_compress(e: torch.Tensor, k: int) -> torch.Tensor:
    """What SparseLoCo sends of `e` (float32, flat): its top `k` of each chunk at 2 bits."""
    n = e.numel()
    pad = (-n) % SLOCO_CHUNK
    chunks = torch.nn.functional.pad(e, (0, pad)).view(-1, SLOCO_CHUNK)
    idx = chunks.abs().topk(k, dim=1).indices
    vals = chunks.gather(1, idx)
    mag = vals.abs()
    split = mag.median(dim=1, keepdim=True).values
    high = mag >= split
    def mean_where(m: torch.Tensor) -> torch.Tensor:
        return (mag * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
    level = torch.where(high, mean_where(high), mean_where(~high))
    out = torch.zeros_like(chunks)
    out.scatter_(1, idx, torch.sign(vals) * level)
    return out.view(-1)[:n]


def _sloco_upload(path: Path) -> int | None:
    """Rewrite this group's upload as SparseLoCo would have sent it. Returns the
    bytes SparseLoCo's own wire would have carried: per chunk, k values at 2
    bits, k 12-bit positions, and two 16-bit magnitudes. None when it was left
    whole, with no base to compress against yet."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    density = _sloco_density()
    base, err = _sloco["base"], _sloco["err"]
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
    tensors = load_file(str(path))
    if not base or set(base) != set(tensors):
        return None
    k = max(1, round(density * SLOCO_CHUNK))
    wire = 0
    out: dict[str, torch.Tensor] = {}
    for name, local in tensors.items():
        b = base[name]
        e = err.get(name)
        delta = (b - local.float()).view(-1)
        e = delta if e is None else SLOCO_BETA * e + delta
        sent = _sloco_compress(e, k)
        up = (b.view(-1) - sent).to(local.dtype)
        # What the coordinator really reads, its rounding included, is what
        # leaves the buffer.
        err[name] = e - (b.view(-1) - up.float())
        out[name] = up.view(local.shape).contiguous()
        chunks = -(-local.numel() // SLOCO_CHUNK)
        wire += chunks * (k * 14 // 8 + 4)
    with whole(path) as tmp:
        save_file(out, str(tmp), metadata=meta)
    return wire


def _sloco_base(theirs: Path, reseed: bool) -> None:
    """The weights the next interval starts from, as the coordinator served them."""
    from safetensors.torch import load_file

    _sloco["base"] = {k: v.float() for k, v in load_file(str(theirs)).items()}
    if reseed:
        _sloco["err"] = {}


def _read_served(theirs: Path) -> dict[str, Any]:
    """What the supervisor wrote beside the weights: their outer step, and
    whether they re-seed this group. Consumed: `{}` when absent or unreadable,
    which reads as an ordinary sync of the step that was asked for."""
    path = theirs.with_name(f"{theirs.stem}.served.json")
    try:
        got = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    finally:
        with contextlib.suppress(OSError):
            path.unlink()
    return got if isinstance(got, dict) else {}


def _sync_paths(args: Any, outer_step: int) -> tuple[Path, Path]:
    """Where this stage puts its weights, and where it waits for the answer.

    Beside the adapter, because that directory already exists and is already the
    one the supervisor writes into.
    """
    out = Path(args.adapter_out or f"sync-{args.job_id}.safetensors")
    stem = out.stem
    return (
        out.with_name(f"{stem}.sync-{outer_step}{out.suffix}"),
        out.with_name(f"{stem}.global-{outer_step}{out.suffix}"),
    )


def outer_sync(
    args: Any, model: Any, opt: Any, outer_step: int, *, batches: Any = None,
    account: Account | None = None,
) -> bool:
    """Hand this group's weights to the pool and take back the average.

    Returns whether the sync completed. A `False` is not fatal: the group keeps
    its own weights and trains on, which is worse than syncing and much better
    than stopping a job because one other group is slow.

    The supervisor does the network half, as D4 requires - Rust owns anything
    facing the network, and these weights arrive from other people's machines.
    This is the same shape as the resume path: the supervisor fetches, writes a
    file, and the trainer loads it.
    """
    mine, theirs = _sync_paths(args, outer_step)
    # What this group actually owns. `save_adapter` finds no `LoRALinear` in a
    # pre-training run and writes a header and nothing else, so every group
    # uploaded 96 bytes, took back 96 bytes, and trained on alone - a barrier
    # that cost a round trip per interval and averaged nothing.
    pretrain = getattr(args, "mode", "lora") == "pretrain"
    # What an earlier sync that timed out uploaded is not sent again: this one
    # is the group's next word. Left, every timeout over the relay kept a
    # stage-sized file until the run ended (T12).
    for old in mine.parent.glob(f"{mine.name.split('.sync-')[0]}.sync-*{mine.suffix}"):
        if old != mine:
            with contextlib.suppress(OSError):
                old.unlink()
    try:
        if pretrain:
            count, size = save_weights(model, layers_of(model), args, mine)
        else:
            count, size = save_adapter(model, mine, args.model_dir)
        if getattr(args, "sync_codec", "none") == "int8":
            size = _recode(mine, int8=True)
        elif pretrain and _sloco_density() > 0:
            sim_bytes = _sloco_upload(mine)
            if sim_bytes is None:
                note(f"  outer sync {outer_step}: SparseLoCo has no base yet; sent whole")
            else:
                note(f"  outer sync {outer_step}: SparseLoCo would send {sim_bytes} bytes of {size}")
    except Exception as exc:  # noqa: BLE001 - a failed sync must not fail the run
        emit(event="sync_failed", job_id=args.job_id, stage=args.stage_idx,
             outer_step=outer_step, error=f"{type(exc).__name__}: {exc}")
        return False

    emit(event="sync", job_id=args.job_id, stage=args.stage_idx,
         outer_step=outer_step, path=str(mine), want=str(theirs),
         tensors=count, bytes=size, layers=[args.layer_start, args.layer_end])

    # The supervisor writes `theirs` by rename, so it appears whole or not at
    # all - a half-written file read here would load as garbage weights into
    # every group at once.
    began = time.monotonic()
    deadline = began + args.sync_timeout
    while not theirs.exists():
        if time.monotonic() > deadline:
            if account is not None:
                account.add("wait", time.monotonic() - began)
            emit(event="sync_failed", job_id=args.job_id, stage=args.stage_idx,
                 outer_step=outer_step,
                 error=f"no global weights within {args.sync_timeout:.0f}s")
            note(f"  outer sync {outer_step} timed out; continuing on this "
                 f"group's own weights")
            return False
        time.sleep(0.25)

    # At the barrier, waiting for the other groups and for the averaging: the
    # time D35's rates exist to shrink, reported so it can be seen.
    waited = time.monotonic() - began
    if account is not None:
        account.add("wait", waited)
    _recode(theirs, int8=False)
    loaded = load_weights(model, theirs) if pretrain else load_adapter(model, theirs)

    # Adam's moments are kept across an ordinary outer sync and dropped on a
    # re-seed (D27, D33): zeroing them every sync discards what took
    # `sync_every` steps to build. `--inner-moments reset` is the old behaviour,
    # kept as O4's control arm - O4 is what measures which is better.
    served = _read_served(theirs)
    reseed = bool(served.get("reseed"))
    if pretrain and _sloco_density() > 0:
        _sloco_base(theirs, reseed)
    # D35. The group's updates per step for the interval these weights start,
    # set at the close that produced them.
    if "rate" in served:
        args.rate = float(served["rate"])
    # Weights from a later step than this one: the group fell behind, and was
    # handed where the others are. Its next upload is labelled by that step, so
    # the orchestrator measures it against the weights it really started from
    # rather than against ones it skipped (D33).
    ahead = int(served.get("outer_step", outer_step + 1)) - (outer_step + 1)
    if ahead > 0:
        args.outer_offset = getattr(args, "outer_offset", 0) + ahead
        note(f"  outer sync {outer_step}: served step {outer_step + 1 + ahead}; "
             f"later syncs are labelled {ahead} further on")

    lease_path = theirs.with_name(f"{theirs.stem}.lease.json")
    lease_data = None
    if lease_path.exists():
        try:
            with open(lease_path) as f:
                lease_data = json.load(f)
        except Exception as exc:  # noqa: BLE001
            note(f"  outer sync {outer_step}: failed to parse companion lease: {exc}")

    if reseed or getattr(args, "inner_moments", "keep") == "reset":
        opt.state.clear()
        if reseed:
            note(f"  outer sync {outer_step}: re-seeded; Adam's moments dropped")

    emit(event="synced", job_id=args.job_id, stage=args.stage_idx,
         outer_step=outer_step, tensors=loaded, waited_s=round(waited, 3))

    # If the supervisor received a renewed lease companion JSON (D25), update
    # the batch stream online without restarting the trainer.
    if lease_data is not None:
        try:
            new_start = int(lease_data["span_start"])
            new_end = int(lease_data["span_end"])
            new_epoch = int(lease_data.get("span_epoch", 0))
            if batches is not None and hasattr(batches, "update_lease"):
                batches.update_lease(new_start, new_end, new_epoch)
            args.span_start = new_start
            args.span_end = new_end
            args.span_epoch = new_epoch
            emit(
                event="lease_renewed", job_id=args.job_id, stage=args.stage_idx,
                outer_step=outer_step, span=[new_start, new_end], span_epoch=new_epoch,
            )
            note(f"  outer sync {outer_step}: lease renewed to [{new_start}, {new_end}) epoch {new_epoch}")
        except Exception as exc:  # noqa: BLE001
            note(f"  outer sync {outer_step}: failed to apply companion lease: {exc}")
        finally:
            with contextlib.suppress(OSError):
                lease_path.unlink()

    # This group's upload is not needed again. The global weights it was
    # served are, until the next ones: they are what a coordinator that takes
    # over collects from the groups when no standby holds the job (D39). Any
    # older one goes, including one that arrived after its sync timed out, so
    # a stage keeps one copy and not one an interval.
    with contextlib.suppress(OSError):
        mine.unlink()
    for old in theirs.parent.glob(f"{theirs.name.split('.global-')[0]}.global-*{theirs.suffix}"):
        if old != theirs:
            with contextlib.suppress(OSError):
                old.unlink()
    return True


def _eval_due(args, step: int) -> bool:
    """Whether this step ends with an evaluation pass.

    Computed from the **relative** step, not the absolute one, so every stage of
    a resumed run agrees: a replacement machine starts its loop at 0 whatever
    `--start-step` says, and a stage keying off the absolute step would evaluate
    on different iterations from its peers and deadlock the pipeline.

    The last step always evaluates when evaluation is on at all, because a run
    that never reports a held-out number produced an adapter nobody can judge.
    """
    if not args.eval_every or not args.eval_batches:
        return False
    return (step + 1) % args.eval_every == 0 or step == args.steps - 1


def remaining_steps(target: int, start_step: int) -> int:
    """Iterations left for a run resumed at `start_step` of `target`.

    At least one, so a resume at or past the target still writes its artefact
    and reports `done` rather than exiting with nothing to show for the launch.
    """
    return max(1, target - max(0, start_step))


def outgoing(args: Any, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """What a training boundary puts on the wire: `h` forward, `t` back (D32).

    Encoded on the GPU, before the host copy, so the bytes that cross PCIe are
    the smaller ones too. The labels are never touched.
    """
    if args.boundary_codec == "int8":
        return codec.encode(tensors, ("h", "t"))
    return tensors


def evaluate(
    args, model, layers, device: torch.device, links, windows, *, first: bool, last: bool
) -> float | None:
    """One forward-only pass over held-out data. Returns the loss, or None.

    None on every stage but the last, which is the only one that sees logits.

    **Every stage runs exactly `--eval-batches` forwards, whatever the held-out
    set contains.** That is not a detail: the stages agree on the shape of this
    pass the way they agree on the 1F1B schedule, by both computing it from the
    same arguments, and there is no message that could tell them otherwise. If
    stage 0 decided to send fewer because it happened to hold fewer windows, the
    stage after it would block in `recv` for a frame nobody will send, and the
    dispatcher would eventually fail a job that was working. So a short held-out
    set is cycled rather than truncating the pass.

    No `backward`, no optimiser step, and `eval()` for the duration - LoRA
    dropout during evaluation would make the number noisy in a way that has
    nothing to do with the model.
    """
    up, down = links
    # Each module's own mode, not the model's: `load_stage` leaves the model in
    # eval and the adapters `apply_lora` adds after it in train, so restoring
    # by the top-level flag turned LoRA dropout off for the rest of the run at
    # the first evaluation (review, 2026-11-08).
    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    total, counted = 0.0, 0
    try:
        with torch.no_grad():
            for i in range(args.eval_batches):
                if first:
                    batch = windows[(i * args.batch) % len(windows):][: args.batch]
                    if len(batch) < args.batch:      # wrapped short; take from the top
                        batch = (batch + windows)[: args.batch]
                    ids, labels = _to_tensors(batch)
                    x = embed(model, ids.to(device))
                    labels = labels.to(device)
                else:
                    assert up is not None
                    got = codec.decode(up.recv_tensors("h", "labels"), device)
                    x, labels = got["h"], got["labels"]
                y = run_layers(
                    layers, x, boundary_kwargs(model, x)[0],
                    args.layer_start, args.layer_end,
                )
                if last:
                    total += chunked_loss(model, y, labels, args.loss_chunk).item()
                    counted += 1
                else:
                    assert down is not None
                    down.send_tensors(outgoing(args, {"h": y, "labels": labels}))
    finally:
        # Set, not `train(mode)`, which recurses and would undo a child
        # restored before a parent that reaches it by another path.
        for m, mode in modes:
            m.training = mode
    return total / counted if counted else None


def verify(args: Any, device: torch.device) -> int:
    """Recompute one stage-0 microbatch and report what it came to (#33, D14).

    The answer to a challenge from `GET /verify/work`. It loads the layers the
    claim covers, loads the adapter **as it was at the challenged step**, builds
    the same micro-batch from the same shard of the same corpus, runs the
    forward, and prints the four small things a verdict needs.

    ## Stage 0 only, and that is not a shortcut

    A stage's boundary activation is a function of its input. For the first
    stage that input is the tokens, which a verifier can reconstruct from the
    dataset. For any later stage it is the *previous* stage's output, so
    checking one means recomputing every layer before it as well - affordable
    for a 1% sample and a different amount of work, needing VRAM for the prefix
    rather than for one stage. Stage 0 is exact, cheap, and needs no decision;
    the rest is AUDIT 10l.

    A stage that does not hold layer 0 is refused rather than approximated. A
    verifier that guessed at the missing prefix would produce a tensor that
    disagrees with an honest claim, and the node it condemned would have done
    nothing wrong.

    ## Everything else about the run has to match

    Same shard (`--group-id`), because groups train disjoint slices of the
    corpus (#31) and reading the wrong one recomputes a different micro-batch.
    Same seed, so `order()` shuffles the same way. Same batch and micro-batch
    sizes, because the window offset is derived from them.

    ## Float32, whatever the job trained in

    The calibrated bfloat16 tolerance is 15% relative - eight mantissa bits need
    it - and `tolerance.py` says in as many words that 15% "admits a great deal
    of dishonest work too". A verifier computing at bfloat16 would be comparing
    two weak numbers; at float32 the claim is the weak one and the check is not.
    """
    if args.layer_start != 0:
        raise SystemExit(
            f"this verifier recomputes stage 0 only, and the claim covers "
            f"[{args.layer_start}, {args.layer_end}). A later stage's input is "
            f"the previous stage's output, so checking one means recomputing "
            f"the whole prefix - see AUDIT 10l."
        )

    model_dir = Path(args.model_dir)
    model, layers, _ = load_stage(
        model_dir, device, args.layer_start, args.layer_end, "float32"
    )
    apply_lora(
        layers, range(args.layer_start, args.layer_end), args.lora_rank,
        args.lora_alpha, torch.float32, mode=args.lora_mode, dropout=0.0,
    )
    # The weights as they were when the claim was made. "The current adapter" is
    # a different model, and comparing against it would fail every honest stage.
    if args.adapter_in:
        loaded = load_adapter(model, Path(args.adapter_in))
        note(f"verifier loaded {loaded} adapter tensors from {args.adapter_in}")

    # The same window the claimant trained on, chosen exactly as `train` chooses
    # it. Mirroring rather than reimplementing: a verifier that built its batches
    # a slightly different way would recompute a different micro-batch and
    # condemn honest work, and it would do it silently.
    if getattr(args, "windows_file", ""):
        # The windows the claim says it read, fetched from the pool by id
        # (D20). A leased stage trains what it was handed (D25), and a stream
        # rebuilt from the step reads other windows and condemns honest work.
        from daemon.data.corpus import IGNORE_INDEX, Window
        from daemon.data.store import Span

        span = Span(Path(args.windows_file))
        try:
            row = []
            for i in range(span.windows):
                got, mask = span.window(i)
                labels = got if mask is None else [
                    t if m else IGNORE_INDEX for t, m in zip(got, mask, strict=True)]
                row.append(Window(ids=tuple(got), labels=tuple(labels)))
        finally:
            span.close()
        micro: Any = [_to_tensors(row)]
        want = 0
    elif args.dataset:
        # `training_batches` takes the resume offset in steps, so asking for the
        # challenged step starts the stream there and the micro-batch is a
        # position within it.
        args.start_step = args.step
        packed, _ = training_batches(
            args, model_dir, args.microbatches, args.batch, args.seq
        )
        micro = _LazyTensors(packed)
        want = args.microbatch
    else:
        # The three-sentence smoke corpus ignores any offset, so the whole
        # stream up to this step has to be built and indexed absolutely - the
        # same arithmetic `train`'s own loop does.
        need = (args.step + 1) * args.microbatches
        micro = fixed_batches(model_dir, need, args.batch, args.seq)
        want = args.step * args.microbatches + args.microbatch

    if want >= len(micro):
        raise SystemExit(
            f"micro-batch {want} is past the {len(micro)} this shard produced; "
            f"the challenge and the corpus disagree"
        )
    ids, _ = micro[want]
    ids = ids.to(device)

    model.eval()
    with torch.no_grad():
        hidden = embed(model, ids)
        # `boundary_kwargs` rebuilds the rotary embeddings, position ids and
        # masks from the activation's own shape - the same contract a real stage
        # uses, and the reason only the tensor ever crosses the wire.
        out = run_layers(
            layers, hidden, boundary_kwargs(model, hidden)[0],
            args.layer_start, args.layer_end,
        )
        flat = out.detach().reshape(-1).to(torch.float32)

        indices = torch.tensor(args.indices, dtype=torch.long, device=flat.device)
        if int(indices.max()) >= flat.numel():
            raise SystemExit(
                f"the challenge names index {int(indices.max())} of a tensor "
                f"with {flat.numel()} elements; the claim and this "
                f"recomputation are different shapes"
            )
        k = min(len(args.indices), flat.numel())
        emit(
            event="verdict",
            job_id=args.job_id,
            node_id=args.verify_node,
            step=args.step,
            microbatch=args.microbatch,
            count=int(flat.numel()),
            norm=float(torch.linalg.vector_norm(flat).item()),
            # The claim's own positions, in the claim's order - check 1 is about
            # those and no others.
            at_indices=[float(v) for v in flat[indices].tolist()],
            # And this tensor's own largest, which is the only thing that can
            # answer whether the claim's values really were the top-k.
            top_magnitudes=[
                float(v) for v in torch.topk(flat.abs(), k).values.tolist()
            ],
        )
    return 0


def time_account(device: torch.device) -> Account:
    """This stage's time account (D38): on unless `DSCP_TIME_ACCOUNT=0`.

    On a GPU the compute and codec parts end on a synchronize, or the card's
    work would be charged to whatever blocks on it next. That adds no work but
    removes the overlap between Python and the card, measured at up to 2.3% of
    a step, so a training loop does it one step in ten (`Account.begin_step`).
    """
    enabled = os.environ.get("DSCP_TIME_ACCOUNT", "1") != "0"
    settle = torch.cuda.synchronize if device.type == "cuda" else None
    return Account(settle=settle, enabled=enabled)


def timed_recv(acct: Account, ch: Channel) -> tuple[int, Any]:
    """The next frame, with the time blocked for it split into wire and wait."""
    wire, wait = ch.wire_s, ch.wait_s
    got = ch.recv()
    acct.add("wire", ch.wire_s - wire)
    acct.add("wait", ch.wait_s - wait)
    return got


def timed_take(acct: Account, ch: Channel, *names: str) -> dict[str, Any]:
    """`recv_tensors`, accounted as `timed_recv` is."""
    wire, wait = ch.wire_s, ch.wait_s
    got = ch.recv_tensors(*names)
    acct.add("wire", ch.wire_s - wire)
    acct.add("wait", ch.wait_s - wait)
    return got


def timed_send(acct: Account, ch: Channel, tensors: dict[str, Any]) -> None:
    """Encode and hand over: codec, less whatever a full outbox held it for."""
    blocked = ch.send_blocked_s
    with acct.spend("codec"):
        ch.send_tensors(tensors)
    acct.move("codec", "wire", ch.send_blocked_s - blocked)


def link_fault(exc: BaseException) -> bool:
    """Whether an error is the link's: the peer's socket closed, reset or went
    quiet. The coordinator waits for a machine that still answers after one
    rather than planning the job away from it (a cable pulled for 90 s,
    2026-11-09)."""
    return isinstance(exc, (ChannelClosed, ConnectionError, TimeoutError))


def warm_up(model: Any, layers: Any, args: Any, first: bool, device: torch.device,
            compute_dtype: torch.dtype) -> None:
    """One forward through this stage's layers before a peer waits on it.

    A later stage's input is in the dtype the stage before sends: its layers'
    own, the job's precision, or the compute dtype under a quantised base. Not
    `compute_dtype` itself, which is bfloat16 for a float16 job: the norm
    promoted bfloat16 by float16 to float32, and `q_proj` refused it.
    """
    with torch.no_grad():
        h = (
            embed(model, torch.zeros(1, 8, dtype=torch.long, device=device))
            if first
            else torch.zeros(1, 8, model.config.hidden_size, device=device,
                             dtype=TORCH_DTYPES.get(args.dtype, compute_dtype))
        )
        run_layers(layers, h, boundary_kwargs(model, h)[0], args.layer_start, args.layer_end)


def train(args, device: torch.device) -> int:
    model_dir = Path(args.model_dir)
    model, layers, total_layers = load_stage(
        model_dir, device, args.layer_start, args.layer_end, args.dtype,
        init=getattr(args, "init", "pretrained"),
    )
    # Adapters train in a dtype autograd is happy with. float16 gradients
    # underflow without a loss scaler, so bfloat16 is used for both half
    # precisions and for the quantised bases.
    compute_dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    pretrain = args.mode == "pretrain"
    if getattr(args, "init", "pretrained") == "random" and not pretrain:
        # Adapting randomly initialised weights trains an adapter to correct
        # noise. It runs, it produces a loss curve, and the artefact is
        # meaningless - which is exactly the class of mistake a flag should
        # catch rather than a reviewer.
        raise SystemExit(
            "--init random only makes sense with --mode pretrain: a LoRA run "
            "adapts a frozen base, and a randomly initialised base is not one."
        )
    if pretrain:
        # D21's first workload. The stage's blocks are the artefact, so they are
        # trained directly rather than adapted - and `load_stage` froze them,
        # which is right for D2 and exactly wrong here.
        if args.dtype in QUANTISED:
            raise SystemExit(
                f"--mode pretrain cannot train a {args.dtype} base: a quantised "
                f"weight has no gradient to take. nf4 exists so a frozen base "
                f"fits (D2); full-weight training needs bfloat16 or float32."
            )
        if (getattr(args, "holds_head", False) and not getattr(args, "holds_embedding", False)
                and untie_head(model)):
            note("untied the LM head: this stage trains its own (the embedding is stage 0's)")
        elif (args.adapter_in and getattr(args, "holds_head", False)
                and trained_apart(model, Path(args.adapter_in)) and untie_head(model, keep_input=True)):
            # One more embedding-sized tensor than the planner charges a tied
            # stage, and the price of not losing what the last stage trained.
            note("untied the LM head: the checkpoint's head was trained apart from its embedding")
        trainable = unfreeze_stage(
            model, layers, args.layer_start, args.layer_end,
            embedding=bool(getattr(args, "holds_embedding", False)),
            head=bool(getattr(args, "holds_head", False)),
        )
        args.lora_target_names = []
        note(f"training {len(trainable)} tensors of layers "
             f"[{args.layer_start}:{args.layer_end}] directly, no adapters")
    else:
        trainable = apply_lora(
            layers, range(args.layer_start, args.layer_end), args.lora_rank,
            args.lora_alpha, compute_dtype, mode=args.lora_mode,
            dropout=args.lora_dropout,
        )
        # Reported rather than assumed: which projections were adapted depends on
        # the architecture, so the only honest answer comes from asking a block
        # after the fact. This is what the adapter event carries.
        args.lora_target_names = sorted({
            p.rsplit(".", 1)[-1]
            for p, m in model.named_modules() if isinstance(m, LoRALinear)
        })
        note(f"adapting {len(trainable) // 2} projections per stage: "
             f"{', '.join(args.lora_target_names)}")
    # After the adapters, so the recomputed region contains them: an MLP wrapped
    # before `apply_lora` would recompute the base projections and store the
    # adapter ones, which is the worst of both.
    if args.recompute == "mlp":
        n = recompute_mlp(layers, args.layer_start, args.layer_end)
        note(f"recomputing the MLP of {n} block(s); attention stays resident")
    # Resume, if this run is picking up after a machine went away, a group was
    # rolled back, or a stage was replaced. Before the optimiser exists, so it
    # never sees the pre-resume parameters.
    #
    # **A full-weight run resumes too.** This used to be `and not pretrain`,
    # which silently threw the checkpoint away: `--init random` then rebuilt the
    # architecture untrained and the stage carried on reporting from
    # `--start-step`, so a recovery or a rollback restarted the run from scratch
    # while every number said it had resumed. Caught on a live three-group run
    # where one group discarded 99 steps and began again from a random
    # initialisation - and it had trained fine, the restart was spurious.
    if args.adapter_in:
        if pretrain:
            n = load_weights(model, Path(args.adapter_in))
            note(f"resumed {n} full-weight tensors from {args.adapter_in}")
            if not n:
                raise SystemExit(
                    f"{args.adapter_in} held nothing this stage owns. Resuming a "
                    f"pre-training run from a checkpoint with no matching "
                    f"parameter names would train from the random initialisation "
                    f"while reporting from step {args.start_step}."
                )
        else:
            n = load_adapter(model, Path(args.adapter_in))
            note(f"resumed {n} adapter tensors from {args.adapter_in}")
    elif args.start_step > 0:
        # The supervisor passes the step whether or not the checkpoint arrived,
        # so the group agrees on how many iterations are left. Said here, where
        # the log of the stage that started fresh is the one somebody reads.
        note(f"resuming at step {args.start_step} WITHOUT a checkpoint: this "
             f"stage's weights start fresh while its peers' do not")
    ends = {id(m.weight) for m in (model.get_input_embeddings(), model.get_output_embeddings())
            if m is not None} if pretrain else set()
    opt = build_optimizer(trainable, args, ends)
    # Only the last stage computes a loss, so only it can see a spike. The other
    # stages learn about it the same way anyone else does: from the orchestrator.
    detector = SpikeDetector(
        threshold=args.spike_threshold, warmup=args.spike_warmup
    ) if (args.spike_threshold > 1.0 and last_stage(args)) else None
    if args.optimizer_in and Path(args.optimizer_in).exists():
        # After the optimiser exists and before any step, so the moments are the
        # ones the previous run left rather than ones this run has begun to
        # overwrite. A missing file is not an error: a job resumed from a
        # checkpoint written before this existed still resumes, just from zero
        # moments, which is what every resume did until now.
        n = load_optimizer(model, opt, Path(args.optimizer_in))
        note(f"resumed Adam moments for {n} adapter tensors from {args.optimizer_in}")
    elif args.optimizer_in:
        note(f"no optimiser state at {args.optimizer_in}; Adam restarts from zero")

    # The generators, from this machine's own copy beside its shard. Not fetched
    # from the orchestrator like the moments are: a Philox offset belongs to the
    # card that produced it, and there is nothing sound to do with one that came
    # off a different machine. So this restores a resume **on the same machine**
    # - which is what a nightly hibernate is - and stays quiet otherwise, rather
    # than pretending a cross-machine resume is continuous when it cannot be.
    if args.start_step > 0 and args.adapter_out:
        path = _rng_path(args)
        if path.exists():
            try:
                saved = json.loads(path.read_text())
                back = restore_rng(saved)
            except Exception as exc:  # noqa: BLE001 - a worse resume, not a failed one
                note(f"  could not restore randomness from {path.name}: "
                     f"{type(exc).__name__}: {exc}")
            else:
                note(f"  restored randomness: {', '.join(back) or 'nothing usable'}")
                if detector is not None and restore_detector(detector, saved.get("spike"), args):
                    note(f"  restored the spike detector's baseline ({detector.seen} steps seen)")
    lr_at = lr_schedule(
        args.lr, args.steps, args.warmup_steps, args.min_lr_ratio,
        kind=args.lr_schedule, decay_steps=args.decay_steps,
    )
    # `--steps` is the job's target, not this launch's share of it. A 200-step
    # job resumed at 99 used to run 200 more and stop at 299; under D23 that
    # happened every night. The schedule above keeps the job's horizon; from
    # here on `args.steps` is what is left, and every stage of the group gets
    # the same `--start-step` from its assignment, so they still agree on how
    # many iterations there are.
    args.steps = remaining_steps(args.steps, args.start_step)

    first = args.stage_idx == 0
    last = args.stage_idx == args.total_stages - 1
    sched = stage_schedule(args.stage_idx, args.total_stages, args.microbatches)

    # **Only the first stage reads data.** It used to be both ends, with the
    # last stage recomputing the same batches from the same corpus - which
    # worked only because the corpus was a hardcoded public string, and would
    # have meant shipping the dataset to two machines the moment it was not.
    # Now the labels travel with the activation, so data delivery is one stage's
    # problem: the one the submitter's own machine holds under D12.
    # The smoke corpus has no split to hold out of, so evaluation is off for it.
    # Decided **before** the `first` branch and from `args.dataset` alone, which
    # every stage is given: a stage that turned evaluation off because *it*
    # found no held-out windows would skip a pass its peers were still running,
    # and they would block on a frame nobody sends. Every decision about the
    # shape of the run has to be one every stage reaches independently.
    if not args.dataset and args.eval_every:
        note("no dataset: evaluation is skipped on the smoke corpus")
        args.eval_every = 0

    # A `Window` carries its own labels, so a batch is a pair of tensors built
    # here rather than a slice of one big tensor. `fixed_batches` already
    # returns that shape, which is why the smoke-test path needs no branch below.
    micro: list[tuple[torch.Tensor, torch.Tensor]] = []
    holdout: list[Any] = []
    if first:
        need = args.steps * args.microbatches
        if args.sync_every > 0:
            # D35: a group may take up to `RATE_CAP` updates a step, each on its
            # own batch. A bound on the stream, not a build: it is lazy.
            need *= math.ceil(rates.RATE_CAP)
        if args.dataset:
            packed, holdout = training_batches(
                args, model_dir, need, args.batch, args.seq
            )
            # Converted per batch, as the loop asks for them, rather than all of
            # them here: materialising the tensors is the other half of what
            # used to be built before step 0.
            micro = _LazyTensors(packed)
            if not holdout and args.eval_every:
                # Every stage reads `--eval-every` and will run the pass whatever
                # this stage found, so refusing here would block the pipeline
                # rather than skip the evaluation. Say what the number means
                # instead: scored against training data, it measures memorisation.
                note("no held-out windows: evaluation will score training data, "
                     "which cannot tell overfitting from convergence. Raise "
                     "`holdout` on the dataset spec.")
                holdout = packed.first_windows(EVAL_WINDOWS)
        else:
            micro = fixed_batches(model_dir, need, args.batch, args.seq)

    emit(
        event="ready", job_id=args.job_id, stage=args.stage_idx,
        total_stages=args.total_stages, layers=[args.layer_start, args.layer_end],
        trainable_params=sum(p.numel() for p in trainable), dtype=args.dtype,
        schedule=[str(o) for o in sched], device=str(device),
        attention=pin_attention(model), lora_mode=args.lora_mode,
        recompute=args.recompute,
        dataset=args.dataset and json.loads(args.dataset).get("source") or "smoke-corpus",
        holdout_windows=len(holdout),
        # Said once here rather than repeated on every step. The orchestrator
        # meters credit in FLOPs (D14) and cannot work these out for itself:
        # batch and microbatch count are the trainer's own arguments.
        microbatches=args.microbatches,
        tokens_per_step=args.microbatches * args.batch * args.seq,
    )

    # Warm up before a peer is waiting on us. The first CUDA op pays for context
    # setup and for cuBLAS and cuDNN being paged in, which on a slow disk is tens
    # of seconds; paying it inside step 0 makes a cold start look like a network
    # fault. It did, once.
    warm_up(model, layers, args, first, device, compute_dtype)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    if not (args.link_up or args.link_down) and args.total_stages > 1:
        note("  data plane is unauthenticated: no link keys, so any host that "
             "reaches the port can be a stage")
    up = open_link(args.upstream_listen, args.upstream_dial,
                   args.link_up, args.job_id, f"stage{args.stage_idx}", side="upstream")
    down = open_link(args.downstream_listen, args.downstream_dial,
                     args.link_down, args.job_id, f"stage{args.stage_idx}", side="downstream")
    if not first and up is None:
        raise SystemExit("a stage after the first needs an upstream link")
    if not last and down is None:
        raise SystemExit("a stage before the last needs a downstream link")

    emit(event="connected", job_id=args.job_id, stage=args.stage_idx)

    losses: list[float] = []
    acct = time_account(device)
    t0 = time.perf_counter()
    # Optimizer updates taken so far, which is what indexes the batches: a step
    # at rate `r` takes `r` of them, each on its own batch (D35).
    taken = 0
    for step in range(args.steps):
        # The absolute step, so a resumed run continues the schedule rather than
        # warming up a second time over the top of the first.
        absolute = args.start_step + step
        lr = lr_at(absolute)
        for group in opt.param_groups:
            group["lr"] = lr
        # Where this step sits in its outer interval, counted as `_sync_due`
        # counts it, so every stage of the group takes the same updates here.
        position = absolute % args.sync_every if args.sync_every > 0 else 0
        updates = rates.updates_at(position, args.rate) if args.sync_every > 0 else 1
        # A commitment is only checkable against weights nothing has moved since
        # the last boundary, so a step that already had extra updates this
        # interval does not make one (D35). At rate 1 this is every step.
        checkable = rates.updates_before(position, args.rate) == position
        total = 0.0
        grad_norm = 0.0
        t_step = time.perf_counter()
        acct.begin_step(step, int(os.environ.get("DSCP_TIME_ACCOUNT_EVERY", "0") or 0) or 10)

        for u in range(updates):
            opt.zero_grad(set_to_none=True)
            held_in: dict[int, torch.Tensor] = {}    # detached leaf we must return a grad for
            held_out: dict[int, torch.Tensor] = {}   # our output, still attached
            held_loss: dict[int, torch.Tensor] = {}
            update_loss = 0.0

            for op in sched:
                k = op.microbatch
                if op.kind is OpKind.FORWARD:
                    if first:
                        with acct.spend("compute"):
                            ids, labels = micro[taken * args.microbatches + k]
                            ids, labels = ids.to(device), labels.to(device)
                            x = embed(model, ids)
                    else:
                        assert up is not None
                        arrived = timed_take(acct, up, "h", "labels")
                        if last:
                            labels_in_range(arrived["labels"], model.config.vocab_size)
                        with acct.spend("codec", settle=True):
                            got = codec.decode(arrived, device)
                        x = got["h"].requires_grad_(True)
                        labels = got["labels"]
                        held_in[k] = x
                    with acct.spend("compute", settle=True):
                        y = run_layers(
                            layers, x, boundary_kwargs(model, x)[0],
                            args.layer_start, args.layer_end,
                            recompute=args.recompute == "block",
                        )
                        if last:
                            loss = chunked_loss(model, y, labels, args.loss_chunk)
                            held_loss[k] = loss
                            update_loss += loss.item()
                    if not last:
                        assert down is not None
                        held_out[k] = y
                        # What this stage claims it computed (#33). Emitted before
                        # the send, so a stage cannot see how the next one reacted
                        # and adjust - the commitment is to the tensor it is about
                        # to put on the wire, not to whatever happened afterwards.
                        with acct.spend("compute"):
                            claim = (
                                commit_activation(args, y, absolute, k)
                                if u == 0 and checkable else None
                            )
                        if claim is not None:
                            named = getattr(micro, "named", None) if first else None
                            if named is not None:
                                claim.update(named(taken * args.microbatches + k))
                            emit(event="commitment", **claim)
                        # The labels go with the activation, and a middle stage
                        # forwards the ones it was given. `batch x seq` int64 is
                        # about 5 KB against a megabyte of activation, so this is
                        # free - and it is what makes the exposure explicit rather
                        # than accidental. See D12, revised 2026-08-30.
                        with acct.spend("codec"):
                            coded = outgoing(args, {"h": y, "labels": labels})
                        timed_send(acct, down, coded)
                else:
                    if last:
                        # 1/m so the accumulated gradient is the mean over the whole
                        # update, matching one un-microbatched update exactly.
                        with acct.spend("compute", settle=True):
                            (held_loss.pop(k) / args.microbatches).backward()
                    else:
                        assert down is not None
                        arrived = timed_take(acct, down, "t")
                        with acct.spend("codec", settle=True):
                            grad = codec.decode(arrived, device)["t"]
                        with acct.spend("compute", settle=True):
                            held_out.pop(k).backward(grad)
                    if not first:
                        assert up is not None
                        with acct.spend("codec"):
                            coded = outgoing(args, {"t": held_in.pop(k).grad})
                        timed_send(acct, up, coded)

            # Clipped before the update, per stage, over that stage's own adapters.
            # Not a global norm: the stages never see each other's gradients and an
            # all-reduce to compute one would be a boundary exchange per step for a
            # scalar. Per-stage clipping is what a pipeline can actually do, and it
            # is what stops one bad batch from moving the adapter a long way.
            # Measured even with clipping off (an infinite bound scales by 1),
            # because the norm is how a stage that is not the last one learns
            # its gradient is not finite.
            with acct.spend("compute", settle=True):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    trainable, args.max_grad_norm if args.max_grad_norm > 0 else math.inf))

            # A spike is the orchestrator's decision - it owns the checkpoints and
            # the data schedule - but a *non-finite* one is not a decision at all.
            # Stepping on a NaN gradient makes every weight it touches NaN, and no
            # later rollback can undo that for the steps between here and the next
            # checkpoint. So the update is skipped locally and reported; whether to
            # rewind is still decided upstream.
            mean = update_loss / args.microbatches
            if not update_is_finite(grad_norm, mean if last and detector is not None else None):
                opt.zero_grad(set_to_none=True)
                note(f"step {absolute}: loss {mean}, gradient norm {grad_norm}; not stepping")
            else:
                with acct.spend("compute", settle=True):
                    opt.step()
            taken += 1
            total += update_loss

        spike = None
        if last and detector is not None:
            spike = detector.observe(absolute, total / (args.microbatches * updates))
        elapsed_ms = (time.perf_counter() - t_step) * 1000
        record: dict[str, Any] = {
            "event": "step", "job_id": args.job_id, "stage": args.stage_idx,
            "step": absolute, "ms": round(elapsed_ms, 1),
            "vram_mb": round(vram_mb(device), 1),
            "lr": round(lr, 8),
            "grad_norm": round(grad_norm, 4),
            **carried(up, down),
        }
        if updates > 1:
            # D35. Credit pays per update, and the rate is set from per-update time.
            record["updates"] = updates
        # Where `ms` went (D38): compute, codec, wire and wait, in milliseconds.
        # On one step in ten, the ones that waited for the card to say.
        parts = acct.end_step()
        if parts is not None:
            record["account"] = parts
        if last:
            losses.append(total / (args.microbatches * updates))
            # A non-finite loss has no rounding. `round(nan, 6)` is nan, and
            # `json.dumps` writes it as a bare NaN token that a strict parser on
            # the orchestrator refuses - losing the whole batch of events,
            # including the report of the thing that went wrong.
            record["loss"] = (
                round(losses[-1], 6) if math.isfinite(losses[-1]) else None
            )
        if spike is not None:
            record["spike"] = spike.as_json()
        emit(**record)

        # Held out, so a student can tell a fine-tune that worked from one that
        # memorised - which is the only question they actually have, and which
        # the training loss alone cannot answer. Every stage takes this branch on
        # the same steps because every stage computes it from the same
        # arguments; there is no message here to disagree about.
        if _eval_due(args, step):
            with acct.spend("eval"):
                value = evaluate(
                    args, model, layers, device, (up, down), holdout,
                    first=first, last=last,
                )
            if value is not None:
                emit(event="eval", job_id=args.job_id, stage=args.stage_idx,
                     step=absolute, loss=round(value, 6),
                     batches=args.eval_batches, windows=len(holdout))

        # What turns a machine going away from the end of a job into the loss of
        # at most this many steps. Written during the run rather than only at the
        # end, because the end is exactly what a dead node never reaches.
        if _checkpoint_due(args, step):
            with acct.spend("disk"):
                _write_adapter(model, args, step=absolute, checkpoint=True, opt=opt, detector=detector)

        # DiLoCo (#31). After the checkpoint, so a stage that dies waiting at
        # the barrier still leaves the step it reached recoverable - the sync
        # is the longest a stage is ever deliberately idle, and it would be a
        # poor moment to have nothing on disk.
        if _sync_due(args, step):
            # The barrier is `wait`; writing and reading the files around it is `disk`.
            began, waited = time.perf_counter(), acct.total["wait"]
            outer_sync(args, model, opt, _outer_label(args, step), batches=micro, account=acct)
            acct.add("disk", time.perf_counter() - began - (acct.total["wait"] - waited))

    wall = time.perf_counter() - t0

    # Flush before counting. The writer runs on its own thread, so reading the
    # counters straight after the loop misses whatever is still in flight: a
    # six-step run reported five gradients sent while the peer had received all
    # six. The bytes were fine; the number was not.
    #
    # Suppressed because by now a peer that finished first has legitimately hung
    # up, and a closed channel must not stop this stage reporting its own result.
    # Reporting goes to stdout, never over the peer link: the link carries
    # tensors, and each stage tells the supervisor its own outcome.
    for ch in (down, up):
        if ch is not None:
            with contextlib.suppress(Exception):
                ch.drain()

    # Saved before the done event, so a supervisor that acts on `done` finds the
    # file already there rather than racing the write.
    _write_adapter(
        model, args, step=args.start_step + args.steps - 1, checkpoint=False, opt=opt
    )

    emit(
        event="done", job_id=args.job_id, stage=args.stage_idx, steps=args.steps,
        wall_s=round(wall, 2), peak_vram_mb=round(vram_mb(device), 1),
        bytes_sent=(up.bytes_sent if up else 0) + (down.bytes_sent if down else 0),
        bytes_received=(up.bytes_received if up else 0) + (down.bytes_received if down else 0),
        # Full precision, not rounded. The per-step "loss" above is rounded for
        # reading; this one gets compared against a reference curve, and six
        # decimals is not enough to tell an exact reproduction from a near one.
        losses=losses or None,
        # The step `losses[0]` is of: this launch's first.
        first_step=args.start_step,
        # Where the wall clock went (D38). None when the account is off.
        account=acct.report(wall),
    )
    for ch in (down, up):
        if ch is not None:
            ch.close()
    return 0


# ─────────────────────────── generation ───────────────────────────

# How often a generating stage reports a step, in tokens. The dispatcher calls a
# job stalled when nothing moves for two minutes, and a long answer on a slow
# pipeline is minutes of tokens with no training step in sight.
GENERATE_REPORT_EVERY = 16
# The longest a generating stage goes without a report while it computes. The
# coordinator re-plans a job none of whose stages reported for 120 s, and a
# 29,951-token prompt took node-b's GTX 1650 Ti over 108 s of prefill, 15 chunks
# and no report: the answer was moved to node-a mid-way (2026-11-09).
REPORT_AT_LEAST_S = 20.0
# How often an idle served stage looks for the request its supervisor fetched.
SERVE_POLL_S = 0.01
# How long a stage waits for an adapter a request named. A whole adapter is
# megabytes; past this the link or the coordinator is the problem.
ADAPTER_WAIT_S = 120.0
# How long a stage after the first waits for an adapter when a request opens.
# Its fetch started when the first stage's did (the `fetch` op), so this is
# only the difference between two fetches; past it the row is refused rather
# than every conversation held up behind it (I5). The fetch carries on, so the
# client's next attempt finds the adapter there.
ADAPTER_LATE_WAIT_S = 10.0


def end_tokens(model_dir: Path, tok: Any) -> set[int]:
    """What ends a turn besides the config's end token.

    A chat model ends its turn with a token of its own (`<|im_end|>`), which
    `generation_config.json` and the tokenizer name and `config.json` often does
    not. Without it a served answer runs on into an invented next question.
    """
    ids: set[int] = set()
    if getattr(tok, "eos_token_id", None) is not None:
        ids.add(int(tok.eos_token_id))
    try:
        listed = json.loads((model_dir / "generation_config.json").read_text()).get("eos_token_id")
    except (OSError, ValueError):
        return ids
    for t in listed if isinstance(listed, list) else [listed]:
        if isinstance(t, int):
            ids.add(t)
    return ids


@dataclass
class Talk:
    """One conversation in a served batch: a row of the cache and whose it is."""

    rid: str
    stream: Any
    limit: int
    asked: int
    gone: Path
    started: float
    spent: dict[str, float]
    feed: int = 0
    at: int = 0
    ttft: float = 0.0
    out: list[int] = dc_field(default_factory=list)
    # Pieces said so far: each is numbered, so the coordinator can tell a
    # batch the supervisor sent again from new text.
    said: int = 0


def serve(
    args: Any, device: torch.device, model: Any, layers: Any, tok: Any, eos_ids: set[int],
    spec: dict[str, Any], up: Any, down: Any, acct: Any, report: Any,
) -> None:
    """Answer requests until stopped, several conversations to a pass (Q2, Q3).

    Every stage holds one `SlotCache`: a row per conversation, at most
    `--batch` of them. A pass is either one conversation's prompt (its prefill)
    or one token for every conversation that is talking, so a stage that used
    to wait while one person's token was on another machine now carries
    everybody's at once, for close to the price of one.

    The first stage decides everything: which row a request gets, where each
    row is writing, when one ends. What goes down the pipe says so on every
    pass (`slot`, or `at` with -1 for a free row), so no other stage keeps a
    length that could disagree. The last stage draws each row's token with
    that request's own settings, which reach it in the `begin` that opens the
    request.
    """
    from daemon.models.attach import Attached, AttachError
    from daemon.models.boundary import embed, run_epilogue
    from daemon.models.generate import (
        SlotCache,
        TextStream,
        bound_attention,
        chat_prompt,
        needs_bounded_attention,
        sample,
        slots_forward,
    )
    from daemon.net.wire import KIND_JSON

    if needs_bounded_attention(device, model.dtype):
        bound_attention()
        note("this card has no fused bfloat16 attention: attending in blocks of query rows")
    first, last = args.stage_idx == 0, last_stage(args)
    slots = max(1, int(spec.get("slots") or args.batch))
    context = int(spec.get("context") or 0) or int(
        getattr(model.config, "max_position_embeddings", 2048))
    cache = SlotCache(slots, context)
    draws: dict[int, dict[str, Any]] = {}
    # Adapters attached for a conversation (Q5): which row uses which, and the
    # ones this stage has loaded. Fetched the first time a request names one.
    inbox = Path(args.serve_dir)
    (inbox / "adapters").mkdir(parents=True, exist_ok=True)
    attached = Attached(model, args.layer_start, args.layer_end, device, model.dtype)
    uses: dict[int, str] = {}
    # Adapters this stage's supervisor is fetching: asked for once, until the
    # file or its `.failed` arrives, which the supervisor always writes.
    asking: set[str] = set()
    # Rows a later stage could not open, and why: their prefill answers -1 up
    # the pipe, and the first stage ends that one request (I5).
    refused: dict[int, str] = {}

    def want(meta: dict[str, Any]) -> str:
        """Start fetching the adapter a request names, unless it is here or coming."""
        name = str(meta.get("id", ""))
        if not name or not all(c.isalnum() or c in "-_" for c in name) or len(name) > 64:
            raise AttachError(f"{name!r} is not an adapter's name")
        into = inbox / "adapters" / f"{name}.safetensors"
        if attached.has(name) or into.exists() or name in asking:
            return name
        into.with_suffix(".failed").unlink(missing_ok=True)
        asking.add(name)
        emit(event="adapter_want", job_id=args.job_id, stage=args.stage_idx,
             adapter=name, into=str(into))
        return name

    def have(name: str) -> bool | None:
        """Whether the adapter is here: yes, not yet, or None when its fetch failed."""
        into = inbox / "adapters" / f"{name}.safetensors"
        if attached.has(name) or into.exists():
            asking.discard(name)
            return True
        if into.with_suffix(".failed").exists():
            asking.discard(name)
            return None
        return False

    def attach(meta: dict[str, Any], wait: float) -> str:
        """Have the adapter a request names, waiting up to `wait` for its fetch."""
        name = want(meta)
        if attached.has(name):
            return name
        into = inbox / "adapters" / f"{name}.safetensors"
        deadline = time.monotonic() + wait
        while (got := have(name)) is False:
            if time.monotonic() > deadline:
                raise AttachError(f"adapter {name} is still arriving on stage "
                                  f"{args.stage_idx}; ask again shortly")
            time.sleep(SERVE_POLL_S)
        if got is None:
            raise AttachError(
                f"adapter {name}: {into.with_suffix('.failed').read_text()[:200]}")
        took = attached.load(name, into, float(meta.get("alpha", 16)), set(uses.values()))
        note(f"adapter {name}: {took} projections on layers "
             f"{args.layer_start}-{args.layer_end}")
        return name

    def begin(op: dict[str, Any]) -> None:
        slot = int(op.get("slot", 0))
        uses.pop(slot, None)
        refused.pop(slot, None)
        if op.get("adapter"):
            # The first stage holds a request until its own copy is here, so
            # it never waits; a later one waits only for the difference.
            uses[slot] = attach(dict(op["adapter"]), 0.0 if first else ADAPTER_LATE_WAIT_S)
        draws[slot] = {
            "temperature": float(op.get("temperature", 0.0)),
            "top_p": float(op.get("top_p", 1.0)),
            "gen": torch.Generator().manual_seed(int(op.get("seed", SEED))),
        }

    def run(
        h: Any, slot: int | None = None, at: Any = None, offset: int = 0, partial: bool = False,
    ) -> list[int]:
        """One pass through this stage and the rest of the pipe: a token per row.

        `at` stays on the host: it is a handful of integers that this reads,
        sends on, and only then gives the card a copy of. A prefill chunk
        writes its row from `offset`; one that is not the prompt's last
        (`partial`) draws nothing, so a seeded answer draws what it would
        have from the whole prompt.
        """
        if slot is not None and slot in refused:
            # Not computed and not sent on: the row was never opened here, and
            # the stages after this one have nothing to do for it.
            return [-1]
        live = [slot] if slot is not None else [i for i, a in enumerate(at.tolist()) if a >= 0]
        attached.routing.rows = [uses.get(slot)] if slot is not None else [
            uses.get(i) if i in live else None for i in range(at.shape[0])]
        pos = None if at is None else at.clamp(min=0)
        with acct.spend("compute", settle=True):
            h = slots_forward(
                model, layers, args.layer_start, args.layer_end, h, cache,
                slot=slot, at=None if pos is None else pos.to(device),
                top=None if pos is None else int(pos.max()), offset=offset)
        report()
        if not last:
            assert down is not None
            where = {"slot": torch.tensor([slot])} if slot is not None else {"at": at}
            if offset or partial:
                where["from"] = torch.tensor([offset, int(partial)])
            timed_send(acct, down, {"h": h, **where})
            return [int(t) for t in timed_take(acct, down, "tok")["tok"]]
        if partial:
            return [0]
        with acct.spend("compute", settle=True):
            # The head over the last position only: the rest of a prompt's
            # logits are a vocabulary row per token that nobody reads.
            logits = run_epilogue(model, h[:, -1:])
            toks = [0] * h.shape[0]
            for b in live:
                j = 0 if slot is not None else b
                d = draws[b]
                toks[j] = sample(logits[j:j + 1], d["temperature"], d["gen"], d["top_p"])
        return toks

    if not first:
        assert up is not None
        while True:
            kind, value = timed_recv(acct, up)
            if kind == KIND_JSON:
                if down is not None:
                    down.send_json(value)
                if value.get("op") == "end":
                    return
                if value.get("op") == "fetch":
                    # Bad names are refused by the first stage, which sends this.
                    with contextlib.suppress(AttachError):
                        want(dict(value.get("adapter") or {}))
                if value.get("op") == "begin":
                    try:
                        begin(value)
                    except AttachError as exc:
                        # This one conversation's, not the model everyone uses:
                        # it was uncaught here, and ended the trainer (I5).
                        refused[int(value.get("slot", 0))] = str(exc)
                        note(f"row {value.get('slot', 0)} refused: {exc}")
                continue
            with acct.spend("codec", settle=True):
                h = value["h"].to(device)
                slot = int(value["slot"][0]) if "slot" in value else None
                at = value["at"].cpu() if "at" in value else None
                offset, partial = (int(v) for v in value["from"]) if "from" in value else (0, 0)
            timed_send(acct, up, {"tok": torch.tensor(
                run(h, slot, at, offset=offset, partial=bool(partial)))})

    waiting = inbox / "next.json"
    talks: dict[int, Talk] = {}
    asked_for_more = False

    def say(t: Talk, piece: str) -> None:
        if piece:
            emit(event="token", job_id=args.job_id, request=t.rid, text=piece, n=t.said)
            t.said += 1

    def end(b: int, why: str) -> None:
        t = talks.pop(b)
        uses.pop(b, None)
        say(t, t.stream.finish())
        dropped = t.gone.exists()
        t.gone.unlink(missing_ok=True)
        emit(event="answered", job_id=args.job_id, request=t.rid,
             finish="cancelled" if dropped else why, prompt_tokens=t.asked, tokens=len(t.out),
             ttft_ms=round(t.ttft * 1000, 1), slot=b, beside=len(talks),
             tok_s=round((len(t.out) - 1) / max(time.perf_counter() - t.started - t.ttft, 1e-9), 2)
             if len(t.out) > 1 else 0.0,
             # Milliseconds of a pass on this stage while this request was
             # being answered (D38). A pass carries every conversation, so
             # this is what a token cost the stage, not one person's share.
             account=acct.since(t.spent, per=max(1, len(t.out))))

    def took(b: int, token: int) -> None:
        """Row `b` drew `token`: show it, and end the conversation if that was it."""
        t = talks[b]
        if token < 0:
            # A later stage could not open the row: its adapter failed there
            # or is still arriving. That request's answer, nobody else's.
            talks.pop(b)
            name = uses.pop(b, None)
            t.gone.unlink(missing_ok=True)
            emit(event="answered", job_id=args.job_id, request=t.rid, status=502,
                 error=f"adapter {name} could not be loaded on every stage of this "
                       f"model; ask again shortly")
            return
        if not t.out:
            t.ttft = time.perf_counter() - t.started
        t.out.append(token)
        if token in eos_ids:
            return end(b, "stop")
        say(t, t.stream.push(token))
        # A hang-up leaves this file (the supervisor is told on a report).
        if t.stream.stopped or t.gone.exists():
            return end(b, "stop")
        if len(t.out) >= t.limit:
            return end(b, "length")
        t.feed, t.at = token, t.asked + len(t.out) - 1

    def admit(req: dict[str, Any], b: int) -> None:
        """Give a request row `b`: prompt it, prefill, and take its first token."""
        rid = str(req.get("id", ""))
        try:
            if "prompt" in req:
                # `/v1/completions`: continued as it is, no template.
                text, templated = str(req["prompt"]), False
            else:
                text, templated = chat_prompt(tok, list(req["messages"]), req.get("tools") or None)
            ids = tok(text, return_tensors="pt",
                      add_special_tokens=not templated).input_ids.to(device)
        except Exception as exc:
            # A conversation the model's own template refuses (a role it does
            # not know, two system turns) is the client's mistake, not ours.
            emit(event="answered", job_id=args.job_id, request=rid, status=400,
                 error=f"the messages could not be turned into a prompt: {exc}"[:300])
            return
        asked = int(ids.shape[1])
        if asked >= context:
            emit(event="answered", job_id=args.job_id, request=rid, status=400,
                 code="context_length_exceeded",
                 error=f"the prompt is {asked} tokens and this placement was sized "
                       f"for {context}, prompt and answer together")
            return
        opening = {
            "op": "begin", "slot": b, "temperature": float(req.get("temperature", 0.0)),
            "top_p": float(req.get("top_p", 1.0)),
            "seed": int(req["seed"]) if req.get("seed") is not None
            else int.from_bytes(os.urandom(4), "big") >> 1,
            **({"adapter": req["adapter"]} if req.get("adapter") else {}),
        }
        try:
            begin(opening)
        except AttachError as exc:
            # Refused here, before the rest of the pipe hears of it: the first
            # stage holds layer 0, so an adapter that is missing or was trained
            # on another model is found out on this machine.
            emit(event="answered", job_id=args.job_id, request=rid, status=502,
                 error=str(exc)[:300])
            return
        except (ValueError, OverflowError, RuntimeError) as exc:
            # Anything else in this one request the first stage cannot take
            # (a seed torch refuses) is that request's answer, not the end of
            # the model everyone is using (I1).
            emit(event="answered", job_id=args.job_id, request=rid, status=400,
                 error=str(exc)[:300])
            return
        if down is not None:
            down.send_json(opening)
        talks[b] = Talk(
            rid=rid, stream=TextStream(tok, list(req.get("stop") or [])),
            limit=min(int(req.get("max_tokens", 512)), context - asked), asked=asked,
            gone=inbox / f"{rid}.drop", started=time.perf_counter(), spent=acct.snapshot(),
        )
        for lo in range(0, asked, PREFILL_CHUNK):
            hi = min(lo + PREFILL_CHUNK, asked)
            with acct.spend("compute"):
                x = embed(model, ids[:, lo:hi])
            token = run(x, slot=b, offset=lo, partial=hi < asked)[0]
            if token < 0 or hi == asked:
                return took(b, token)

    # Requests whose adapter is still being fetched, each with a row promised
    # to it. Held here rather than waited for inside `admit`, which stopped
    # every other conversation for up to two minutes (I5).
    held: list[tuple[dict[str, Any], str, float]] = []

    while True:
        free = [b for b in range(slots) if b not in talks]
        for item in list(held):
            req, name, deadline = item
            got = have(name)
            if got is False and time.monotonic() < deadline:
                continue
            held.remove(item)
            if got:
                admit(req, free.pop(0))
                continue
            failed = inbox / "adapters" / f"{name}.failed"
            why = failed.read_text()[:200] if got is None else (
                f"did not arrive in {ADAPTER_WAIT_S:.0f} s")
            emit(event="answered", job_id=args.job_id, request=str(req.get("id", "")),
                 status=502, error=f"adapter {name}: {why}")
        room = len(free) - len(held)
        # Asked for only while there is a row to put it in, and one at a time:
        # two groups serving one model then share the queue between them rather
        # than one of them holding requests it cannot start.
        if room > 0 and waiting.exists():
            try:
                req = json.loads(waiting.read_text())
            finally:
                waiting.unlink(missing_ok=True)
            asked_for_more = False
            if req.get("adapter"):
                try:
                    name = want(dict(req["adapter"]))
                except AttachError as exc:
                    emit(event="answered", job_id=args.job_id, request=str(req.get("id", "")),
                         status=502, error=str(exc)[:300])
                    continue
                if have(name) is not True:
                    # Every stage starts its own fetch now, not when the
                    # request reaches it, one after another.
                    if down is not None:
                        down.send_json({"op": "fetch", "adapter": dict(req["adapter"])})
                    held.append((req, name, time.monotonic() + ADAPTER_WAIT_S))
                    continue
            # The lowest free row, so the rows in use stay a prefix.
            admit(req, free[0])
            continue
        if room > 0 and not asked_for_more:
            emit(event="serve_want", job_id=args.job_id, stage=args.stage_idx)
            asked_for_more = True
        if not talks:
            time.sleep(SERVE_POLL_S)
            continue
        hi = max(talks) + 1
        at = torch.tensor([talks[b].at if b in talks else -1 for b in range(hi)])
        ids = torch.tensor([[talks[b].feed if b in talks else 0] for b in range(hi)],
                           device=device)
        with acct.spend("compute"):
            x = embed(model, ids)
        toks = run(x, at=at)
        for b in sorted(talks):
            took(b, toks[b])


def generate_spec(args: Any) -> dict[str, Any]:
    """A generate job's spec: from `--generate-file` when given, else `--generate`."""
    path = getattr(args, "generate_file", "") or ""
    raw = Path(path).read_text() if path else (getattr(args, "generate", "") or "{}")
    spec = json.loads(raw)
    return spec if isinstance(spec, dict) else {}


def generate(args: Any, device: torch.device) -> int:
    """Serve text from a model split across machines. D21's workloads, read back.

    Every stage keeps a KV cache for its own layers (`daemon/models/generate.py`
    says why), so per token a boundary carries one position's activation forward
    and one token id back. The first stage owns the tokenizer and the prompts;
    the last owns the head and does the sampling; a stage between relays the
    token back upstream so the first can feed it in again.

    Prompts are shared among data-parallel groups by index, so G groups answer G
    prompts at once.
    """
    from transformers import AutoConfig

    from daemon.models.generate import check_config, new_cache, sample, stage_forward
    from daemon.net.wire import KIND_JSON

    spec = generate_spec(args)
    prompts = [str(x) for x in spec.get("prompts", [])]
    max_new = int(spec.get("max_new_tokens", 64))
    temperature = float(spec.get("temperature", 0.0))
    groups = max(1, int(getattr(args, "groups", 1)))
    mine = [(i, p) for i, p in enumerate(prompts) if i % groups == args.group_id]

    model_dir = Path(args.model_dir)
    # Before a weight is read: a model that cannot be split for generation is
    # refused in a second, not after every stage has loaded it (I18).
    cfg = AutoConfig.from_pretrained(model_dir)
    check_config(cfg, cfg.model_type)
    model, layers, _ = load_stage(model_dir, device, args.layer_start, args.layer_end, args.dtype)
    model.eval()
    first = args.stage_idx == 0
    last = last_stage(args)
    eos = model.config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
    serving = bool(spec.get("serve"))
    if serving and not args.serve_dir:
        raise SystemExit("a served stage needs --serve-dir")
    tok = None
    if first:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_dir))
        if serving:
            eos_ids |= end_tokens(model_dir, tok)
    emit(event="ready", job_id=args.job_id, stage=args.stage_idx,
         total_stages=args.total_stages, layers=[args.layer_start, args.layer_end],
         mode="generate", prompts=len(mine), device=str(device.type))

    up = open_link(args.upstream_listen, args.upstream_dial,
                   args.link_up, args.job_id, f"stage{args.stage_idx}", side="upstream",
                   interactive=True)
    down = open_link(args.downstream_listen, args.downstream_dial,
                     args.link_down, args.job_id, f"stage{args.stage_idx}", side="downstream",
                     interactive=True)
    if not first and up is None:
        raise SystemExit("a stage after the first needs an upstream link")
    if not last and down is None:
        raise SystemExit("a stage before the last needs a downstream link")
    emit(event="connected", job_id=args.job_id, stage=args.stage_idx)

    acct = time_account(device)
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(SEED)
    report = PassReporter(args, device, up, down)

    def next_token(h: Any, pos: int, cache: Any, gen: Any) -> int:
        """This stage's layers over `h`, then either the head or the rest of the pipe."""
        with acct.spend("compute", settle=True):
            h = stage_forward(model, layers, args.layer_start, args.layer_end, h, cache, pos)
        report()
        if last:
            from daemon.models.boundary import run_epilogue

            with acct.spend("compute", settle=True):
                return sample(run_epilogue(model, h), temperature, gen)
        assert down is not None
        timed_send(acct, down, {"h": h, "pos": torch.tensor([pos])})
        return int(timed_take(acct, down, "tok")["tok"][0])

    def rate(tokens: int, ttft: float, took: float) -> float:
        return round((tokens - 1) / max(took - ttft, 1e-9), 2) if tokens > 1 else 0.0

    with torch.inference_mode():
        if serving:
            serve(args, device, model, layers, tok, eos_ids, spec, up, down, acct, report)
        elif first:
            from daemon.models.boundary import embed

            assert tok is not None
            for index, prompt in mine:
                ids = tok(prompt, return_tensors="pt").input_ids.to(device)
                cache, pos, out = new_cache(model), 0, []
                gen = torch.Generator().manual_seed(SEED + index)
                started = time.perf_counter()
                spent = acct.snapshot()
                ttft = 0.0
                for k in range(max_new):
                    with acct.spend("compute"):
                        x = embed(model, ids)
                    t = next_token(x, pos, cache, gen)
                    if k == 0:
                        ttft = time.perf_counter() - started
                    pos += ids.shape[1]
                    out.append(t)
                    if t in eos_ids:
                        break
                    ids = torch.tensor([[t]], device=device)
                took = time.perf_counter() - started
                if down is not None:
                    down.send_json({"op": "reset"})
                emit(event="generated", job_id=args.job_id, stage=args.stage_idx,
                     group=args.group_id, index=index, prompt=prompt[:200],
                     text=tok.decode(out, skip_special_tokens=True), tokens=len(out),
                     ttft_ms=round(ttft * 1000, 1), tok_s=rate(len(out), ttft, took),
                     # Where a token's time went on this stage, in milliseconds
                     # (D38); `wait` is the rest of the pipeline and the link.
                     account=acct.since(spent, per=len(out)))
            if down is not None:
                down.send_json({"op": "end"})
        else:
            assert up is not None
            cache = new_cache(model)
            while True:
                kind, value = timed_recv(acct, up)
                if kind == KIND_JSON:
                    op = value.get("op")
                    if down is not None:
                        down.send_json(value)
                    if op == "end":
                        break
                    cache = new_cache(model)
                    continue
                with acct.spend("codec", settle=True):
                    h = value["h"].to(device)
                t = next_token(h, int(value["pos"][0]), cache, gen)
                timed_send(acct, up, {"tok": torch.tensor([t])})

    for ch in (up, down):
        if ch is not None:
            ch.close()
    wall = time.perf_counter() - t0
    emit(event="done", job_id=args.job_id, stage=args.stage_idx, steps=report.passes,
         wall_s=round(wall, 2), peak_vram_mb=vram_mb(device), account=acct.report(wall),
         bytes_sent=sum(c.bytes_sent for c in (up, down) if c is not None),
         bytes_received=sum(c.bytes_received for c in (up, down) if c is not None),
         losses=[])
    return 0


def evaluate_post_training(args: argparse.Namespace, device: torch.device) -> int:
    """Run post-training evaluation on a single machine."""
    import time

    from transformers import AutoTokenizer

    from daemon.data.prepare import prepare
    from daemon.data.source import DatasetSpec
    from daemon.data.store import Corpus
    from daemon.evals.evaluator import (
        evaluate_benchmark,
        load_micro_eval_questions,
    )

    t0 = time.time()
    model_dir = Path(args.model_dir)

    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise SystemExit(f"no config.json found in {model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    total_layers = (
        cfg.get("num_hidden_layers")
        or cfg.get("n_layer")
        or cfg.get("text_config", {}).get("num_hidden_layers")
    )
    if total_layers is None:
        raise SystemExit(f"could not determine layer count from {cfg_path}")

    tok = AutoTokenizer.from_pretrained(str(model_dir))

    model, layers, total = load_stage(
        model_dir, device, start=0, end=total_layers, dtype=args.dtype, init=args.init
    )
    if args.adapter_in and Path(args.adapter_in).exists():
        compute_dtype = TORCH_DTYPES.get(args.dtype, torch.float32)
        apply_lora(
            layers,
            range(0, total_layers),
            args.lora_rank,
            args.lora_alpha,
            compute_dtype,
            mode=args.lora_mode,
            dropout=0.0,
        )
        loaded = load_adapter(model, Path(args.adapter_in))
        lora_modules = sum(1 for m in model.modules() if isinstance(m, LoRALinear))
        expected_tensors = 2 * lora_modules
        if loaded != expected_tensors:
            raise RuntimeError(
                f"evaluator adapter loaded {loaded} tensors from {args.adapter_in}, "
                f"expected {expected_tensors} (2 x {lora_modules} LoRALinear modules)"
            )
        note(f"evaluator loaded all {loaded} adapter tensors from {args.adapter_in}")
    model.eval()

    # 1. Micro-benchmarks
    bm_report = None
    if args.questions:
        questions_file = Path(args.questions)
        questions = load_micro_eval_questions(questions_file)
        bm_report = evaluate_benchmark(
            model, tok, questions, alpha=1.0, device=device
        )

    # 2. Held-out perplexity
    eval_loss = None
    perplexity = None
    if args.dataset:
        spec_data = json.loads(args.dataset) if isinstance(args.dataset, str) else args.dataset
        spec = DatasetSpec.from_json(spec_data)
        if getattr(spec, "holdout", 0) and spec.holdout > 0:
            width = args.seq + 1
            cache = Path(getattr(args, "corpus_dir", "") or Path(args.dataset_dir) / "corpora")
            path, stats = prepare(spec, tok, Path(args.dataset_dir), cache, width)
            corpus = Corpus(path)
            total_windows = corpus.windows(width)
            held = select_held_out(corpus, total_windows, width, spec)
            corpus.close()

            if held:
                total_loss, counted = 0.0, 0
                with torch.no_grad():
                    for i in range(args.eval_batches):
                        batch = held[(i * args.batch) % len(held):][: args.batch]
                        if len(batch) < args.batch:
                            batch = (batch + held)[: args.batch]
                        ids, labels = _to_tensors(batch)
                        x = embed(model, ids.to(device))
                        labels = labels.to(device)
                        y = run_layers(
                            layers, x, boundary_kwargs(model, x)[0],
                            0, total_layers,
                        )
                        total_loss += chunked_loss(model, y, labels, args.loss_chunk).item()
                        counted += 1
                if counted > 0:
                    loss_val = total_loss / counted
                    eval_loss = loss_val
                    perplexity = math.exp(loss_val) if loss_val < 100.0 else float("inf")

    duration = round(time.time() - t0, 3)
    is_diverged = False
    if eval_loss is not None and (math.isnan(eval_loss) or math.isinf(eval_loss) or eval_loss > 50.0):
        is_diverged = True
        eval_loss = None
        perplexity = None

    out = {
        "eval_loss": eval_loss,
        "perplexity": perplexity,
        "micro_eval": bm_report,
        "diverged": is_diverged,
        "eval_duration_s": duration,
    }

    if args.eval_out:
        Path(args.eval_out).write_text(json.dumps(out), encoding="utf-8")
    else:
        print(f"DSCP_EVAL_JSON:{json.dumps(out)}")

    emit(event="eval_done", diverged=is_diverged, duration_s=duration)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run one pipeline stage of a LoRA job.")
    ap.add_argument("--job-id", default="local")
    ap.add_argument("--stage-idx", type=int, default=None)
    ap.add_argument("--total-stages", type=int, default=None)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--layer-start", type=int, default=None)
    ap.add_argument("--layer-end", type=int, default=None)
    ap.add_argument("--eval", action="store_true",
                    help="run post-training evaluation on full model and exit")
    ap.add_argument("--eval-out", default="", metavar="PATH",
                    help="write evaluation result JSON to this path")
    ap.add_argument("--questions", default="", metavar="PATH",
                    help="path to micro_eval.json questions file")
    # Each link is either answered or dialled. Which end does which is the
    # orchestrator's decision, not this process's: a volunteer laptop sits
    # behind a firewall nobody administers, so the anchor listens.
    ap.add_argument("--upstream-listen", type=int, default=None)
    # A comma-separated list of candidates, in preference order: the
    # supervisor expands link-local addresses with this machine's own zones.
    ap.add_argument("--upstream-dial", default=None, metavar="[LABEL=]HOST:PORT,...")
    ap.add_argument("--downstream-listen", type=int, default=None)
    ap.add_argument("--downstream-dial", default=None, metavar="[LABEL=]HOST:PORT,...")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--microbatches", "-m", type=int, default=1)
    ap.add_argument("--rate", type=float, default=1.0,
                    help="optimizer updates per step for this group (D35); "
                         "each outer sync may change it")
    ap.add_argument("--loss-chunk", type=int, default=0, metavar="N",
                    help="run the head over N positions at a time, freeing each "
                         "chunk's logits before the next. 0 keeps the whole tensor, "
                         "which on Qwen3-4B is 1.8 MB per token - the largest single "
                         "tensor in the run and the reason the last stage is not "
                         "interchangeable with the first.")
    ap.add_argument("--boundary-codec", default="none", choices=codec.CODECS,
                    help="what this stage sends across a training boundary: the "
                         "activation forward and its gradient back. `int8` is one "
                         "byte per value and a scale per 32 values (D32). A receiving "
                         "stage decodes whatever arrives, so only senders read this.")
    ap.add_argument("--sync-codec", default="none", choices=codec.CODECS,
                    help="what this stage uploads at an outer sync: its weights "
                         "as they are, or as int8 blocks (D34). Downloads are "
                         "decoded whatever they are.")
    ap.add_argument("--inner-moments", default="keep", choices=("keep", "reset"),
                    help="keep Adam's moments across an ordinary outer sync (D33), "
                         "or reset them on every one (O4's control). A re-seed "
                         "resets them either way.")
    ap.add_argument("--recompute", default="none", choices=("none", "mlp", "block"),
                    help="what to recompute in backward instead of storing. `block` is "
                         "the whole decoder layer - about a thirtieth of the activation "
                         "memory for about 50%% more compute. `mlp` recomputes only the "
                         "feed-forward half, which is 63-74%% of the stored activation "
                         "on the models measured, for the cheaper half of the compute.")
    ap.add_argument("--gradient-checkpointing", action="store_true",
                    help="deprecated spelling of `--recompute block`, kept because the "
                         "orchestrator field is still called this")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="linear warmup before the peak. Off by default because "
                         "LoRA initialises B to zero, so step 0 is the base model "
                         "and the early updates are small already. **That argument "
                         "is about adapters and does not cover --mode pretrain**: a "
                         "random init at lr 1e-3 with Adam's moments still empty is "
                         "exactly the instability warmup exists for, and a "
                         "from-scratch job should set this")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1,
                    help="the floor a decay ends at, as a fraction of --lr")
    ap.add_argument("--lr-schedule", choices=("wsd", "cosine"), default="wsd",
                    help="wsd holds the peak for as long as the run lasts and "
                         "decays only over --decay-steps, if any. cosine needs "
                         "to know when the run ends, and a job under this "
                         "requirement does not")
    ap.add_argument("--decay-steps", type=int, default=0,
                    help="the final steps of --steps over which wsd decays to "
                         "--min-lr-ratio. 0 means never: the run has no agreed "
                         "end yet, so every checkpoint is a usable one")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="AdamW decay on the adapters; the base is frozen either way")
    ap.add_argument("--max-grad-norm", type=float, default=1.0,
                    help="per-stage gradient clipping; 0 disables it")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.0,
                    help="dropout on the low-rank path only, never on the frozen base")
    ap.add_argument("--init", default="pretrained",
                    choices=("pretrained", "random"),
                    help="random builds the architecture from config.json with no "
                         "trained weights, which is what makes --mode pretrain a "
                         "from-scratch run rather than continued pre-training")
    ap.add_argument("--skip-steps", type=int, default=0,
                    help="steps' worth of windows to step past after resuming, "
                         "set by the orchestrator after a loss-spike rollback")
    ap.add_argument("--spike-threshold", type=float, default=SPIKE_THRESHOLD,
                    help="report a step whose loss exceeds this multiple of the "
                         "running mean; 0 disables the ratio test, and a "
                         "non-finite loss is always reported and never stepped on")
    ap.add_argument("--spike-warmup", type=int, default=SPIKE_WARMUP,
                    help="steps before the ratio test may fire. From-scratch loss "
                         "falls steeply at first and a ratio test applied there "
                         "fires on ordinary progress")
    # Which end of the model this stage owns. Only the owner trains and writes
    # the embedding or the head; every stage has both resident, because a middle
    # stage still needs the module tree intact to run its blocks.
    ap.add_argument("--holds-embedding", action="store_true",
                    help="this stage owns the input embedding (it is the first)")
    ap.add_argument("--holds-head", action="store_true",
                    help="this stage owns the output head (it is the last)")
    ap.add_argument("--mode", default="lora", choices=("lora", "pretrain", "generate"),
                    help="lora trains adapters over a frozen base (D2); pretrain "
                         "trains this stage's own weights (D21)")
    ap.add_argument("--optimizer", default="adamw", choices=("adamw", "adamw8bit"),
                    help="adamw8bit holds the moments blockwise-quantised at 2 "
                         "bytes per parameter instead of 8, which is what makes "
                         "a 2B full-weight run fit this pool")
    ap.add_argument("--lora-mode", default=DEFAULT_LORA_MODE,
                    choices=("all-linear", "attention"),
                    help="which projections to adapt. all-linear is the default because "
                         "QLoRA finds adapter count matters more than rank; attention is "
                         "q_proj and v_proj only, which is cheaper and weaker")
    ap.add_argument("--dtype", default="float32",
                    help="the precision the job was planned at. A plan is only "
                         "valid for its own dtype.")
    ap.add_argument("--device", default=None, choices=("cuda", "cpu"))
    ap.add_argument("--adapter-out", default=None, metavar="PATH",
                    help="where to write this stage's LoRA weights when training ends")
    ap.add_argument("--adapter-in", default=None, metavar="PATH",
                    help="resume from a checkpoint; only this stage's layers are read")
    ap.add_argument("--optimizer-in", default=None, metavar="PATH",
                    help="Adam's moments from the run being resumed. Without them every "
                         "recovery restarts the optimiser at zero, which measures as a "
                         "loss spike at each restart.")
    ap.add_argument("--checkpoint-every", type=int, default=0, metavar="N",
                    help="also save every N steps, so a lost node costs N steps not the run")
    ap.add_argument("--eval-every", type=int, default=0, metavar="N",
                    help="score the held-out set every N steps, and at the end. "
                         "0 disables it. Every stage must agree, so this comes "
                         "from the job rather than from a machine's environment.")
    ap.add_argument("--eval-batches", type=int, default=4,
                    help="forward passes per evaluation. Fixed rather than derived "
                         "from the held-out size, because a stage that sent fewer "
                         "would block the one after it forever.")
    # For `--mode generate`: `{"prompts": [...], "max_new_tokens": N,
    # "temperature": T}`, from the job, passed through verbatim.
    ap.add_argument("--generate", default="", metavar="JSON")
    # The same, in a file: what the supervisor sends, since a spec over 128 KiB
    # cannot be one argument (W5).
    ap.add_argument("--generate-file", default="", metavar="PATH")
    # Where the supervisor leaves the next request for a served first stage
    # (`next.json`), and a `<request>.drop` when its client has gone.
    ap.add_argument("--serve-dir", default="", metavar="DIR")
    ap.add_argument("--dataset", default="",
                    help="the job's DatasetSpec as JSON. Empty runs the three-sentence "
                         "smoke corpus, which proves the pipeline and teaches nothing.")
    ap.add_argument("--dataset-dir", default=".",
                    help="where uploaded corpora were fetched to")
    ap.add_argument("--corpus-share", action="store_true",
                    help="ask the supervisor for the tokenised corpus before building "
                         "it, so one machine in a pool builds and the rest fetch")
    ap.add_argument("--group-id", type=int, default=0,
                    help="this stage's data-parallel group, which decides its shard")
    ap.add_argument("--groups", type=int, default=1)
    # D25. The half-open range of positions in the global order this group is
    # leased, and which epoch's permutation they are positions in. Absent means
    # no lease, and the span is derived from `--groups` as it always was.
    ap.add_argument("--span-start", type=int, default=-1, metavar="POS")
    ap.add_argument("--span-end", type=int, default=-1, metavar="POS")
    ap.add_argument("--span-epoch", type=int, default=0, metavar="N")
    # ── the verifier (#33, D14) ──
    ap.add_argument("--verify-node", default="", metavar="NODE",
                    help="recompute one micro-batch and report what it came to, "
                         "instead of training. NODE is whose claim is being "
                         "checked; its presence is what selects this mode.")
    ap.add_argument("--step", type=int, default=0,
                    help="the step whose claim is being checked")
    ap.add_argument("--microbatch", type=int, default=0,
                    help="which micro-batch of that step")
    ap.add_argument("--windows-file", default="", metavar="PATH",
                    help="a span of the windows the claim names (D20), which the "
                         "verifier recomputes from instead of rebuilding the stream")
    ap.add_argument("--indices", type=int, nargs="*", default=[],
                    help="the positions the claim committed to. The values there "
                         "are deliberately not given: a verifier handed them "
                         "could echo them back without computing anything.")
    ap.add_argument("--commit-every", type=int, default=0, metavar="N",
                    help="commit to boundary activations every N steps (#33, D14). "
                         "0 disables it. The commitment is cheap; what costs is "
                         "recomputing a sampled one, which the orchestrator asks "
                         "for separately.")
    ap.add_argument("--commit-k", type=int, default=32, metavar="K",
                    help="how many of the largest activation elements a "
                         "commitment carries")
    ap.add_argument("--sync-every", type=int, default=0, metavar="N",
                    help="DiLoCo outer sync every N steps (#31). 0 disables it, "
                         "and one group has nothing to average against. Every "
                         "stage of every group must agree, so this comes from "
                         "the job: a stage syncing on different steps from its "
                         "peers averages them at a point nobody chose.")
    ap.add_argument("--sync-timeout", type=float, default=600.0, metavar="S",
                    help="how long to wait at an outer sync before carrying on "
                         "with this group's own weights. Longer than the "
                         "orchestrator's own deadline for the slowest group, so "
                         "that a step which does close is not abandoned here "
                         "moments before its answer arrives.")
    ap.add_argument("--start-step", type=int, default=0,
                    help="the step this run resumes at, so the loss curve continues")
    return ap


def settle_mode(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Where in a pipeline this run is, which training must be told.

    An evaluation and a verifier are not in one: each runs the model alone,
    and a verifier recomputes stage 0 by itself (D14). The supervisor never
    told a verifier `--stage-idx`, so every spot-check ended in argparse's
    usage error before it computed anything (D20, `netns_chaos.py` 9).
    """
    if not args.eval and not args.verify_node:
        for name in ("stage_idx", "total_stages", "layer_start", "layer_end"):
            if getattr(args, name) is None:
                ap.error(f"the following arguments are required: --{name.replace('_', '-')}")
    else:
        args.stage_idx = 0 if args.stage_idx is None else args.stage_idx
        args.total_stages = 1 if args.total_stages is None else args.total_stages
        args.layer_start = 0 if args.layer_start is None else args.layer_start
        args.layer_end = 0 if args.layer_end is None else args.layer_end


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    # This stage's two boundaries' tokens (D79). In the environment, which only
    # this user can read, never on the command line, which every user on the
    # machine can (W2); taken out of it so nothing this starts inherits them.
    # Empty leaves the sockets unauthenticated: whoever reaches the port first
    # is the upstream stage.
    args.link_up = os.environ.pop("DSCP_LINK_UP", "")
    args.link_down = os.environ.pop("DSCP_LINK_DOWN", "")

    settle_mode(ap, args)

    # One spelling from here on. The flag predates the mode and the orchestrator
    # still sends the boolean, so it is folded in rather than removed.
    if args.gradient_checkpointing and args.recompute == "none":
        args.recompute = "block"

    if args.upstream_listen and args.upstream_dial:
        raise SystemExit("an upstream link is either answered or dialled, not both")
    if args.downstream_listen and args.downstream_dial:
        raise SystemExit("a downstream link is either answered or dialled, not both")

    # Python's default disposition for SIGTERM ends the process where it
    # stands: no unwinding, no `finally`, and no chance for torch to tear down
    # the CUDA context. A context left that way can leave the card needing a
    # reset, which is the one failure on this pool that needs root to clear.
    # Raising instead means a cancel walks out through the same path an ordinary
    # exit does. SystemExit and not Exception, so `main`'s handler does not
    # report a cancel as an error - being asked to stop is not a fault.
    def _asked_to_stop(signum: int, _frame: object) -> None:
        raise SystemExit(f"stopped by signal {signum}")

    signal.signal(signal.SIGTERM, _asked_to_stop)
    # Where the supervisor has no SIGTERM to send it makes a file instead
    # (Windows), and that is taken as the same signal.
    if stop_file := os.environ.get("DSCP_STOP_FILE"):
        stop.watch(Path(stop_file))

    if args.adapter_out and (swept := sweep_unfinished(Path(args.adapter_out))):
        note(f"removed {swept} unfinished file(s) an earlier run left behind")

    # Set before the first allocation, which is what initialises the caching
    # allocator. Fragmentation is the real OOM mechanism on a card shared with
    # somebody else's work - both node-a (Speech-to-Text) and node-c
    # (`nepali-v5`) were during the three-GPU run - because the failure is not
    # "no free memory" but "no free *contiguous* block". Expandable segments let
    # the allocator grow a segment instead of needing a new one.
    #
    # `setdefault`, so an operator who has tuned this keeps their setting.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        # Never fall back silently. The plan sized this stage against a GPU, and
        # bfloat16 on a CPU is about 67 s a step against 1 s - so the job does
        # not fail, it crawls, and the orchestrator eventually kills it on the
        # stall clock with a reason about machines that stopped reporting. That
        # is exactly what happened once a card needed a reset: `nvidia-smi`
        # showed it fine, `torch.cuda.is_available()` was False, and the run
        # reported `"device": "cpu"` and looked like a network fault.
        why = (
            "no usable CUDA device: torch.cuda.is_available() is False. "
            f"torch reports {torch.cuda.device_count()} device(s), so if that is "
            "not zero the card is present but unusable - check `nvidia-smi -q` "
            "for 'GPU requires reset'. Pass --device cpu to run anyway, which "
            "is far slower than the plan assumed."
        )
        # Said as an error, not only as the exit message: this is outside
        # `main`'s handler, and a refusal the coordinator never hears about is
        # an assignment it hands straight back out. On 2026-11-05 that was 95
        # times in ten minutes, and then the week's job failed on its start
        # clock. `fault` says it is this machine's, so the job is planned
        # around it rather than failed, and the supervisor steps aside.
        emit(event="error", job_id=args.job_id, stage=args.stage_idx, error=why,
             fault="machine")
        raise SystemExit(why)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        # A verifier runs one forward and reports; it never trains, never opens
        # a peer socket and never writes an adapter, so it takes its own path
        # rather than a flag threaded through `train`.
        if args.eval:
            return evaluate_post_training(args, device)
        if args.verify_node:
            return verify(args, device)
        if args.mode == "generate":
            return generate(args, device)
        return train(args, device)
    except Exception as exc:  # noqa: BLE001 - the supervisor needs this as data
        emit(event="error", job_id=args.job_id, stage=args.stage_idx,
             error=f"{type(exc).__name__}: {exc}",
             **({"fault": "link"} if link_fault(exc) else {}))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
