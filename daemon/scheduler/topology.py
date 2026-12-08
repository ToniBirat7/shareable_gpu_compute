"""Topology solver: assign peers to G data-parallel groups of P pipeline stages.

This replaces `pipeline.allocate_layers()`, which sorted on free VRAM alone. Two
measurements made that insufficient:

- Spike 1 found a **2.7x directional throughput asymmetry** between two laptops
  in the same building (26.6 vs 9.8 MB/s), caused by one machine's 162 Mbit/s
  receive path. The better-specified radio was the slower uploader, so hardware
  specs do not predict link quality. A pipeline runs at the speed of its slowest
  hop, which makes link placement a first-class part of the problem.
- Spike 1 also collapsed the compute-to-communication margin from an assumed
  6.1x to between 2.3x and 1.0x, which is why D6 now targets 4-6 stages per
  group rather than 10.

Constraints encoded here, each traceable to a decision:

  D6   4-6 stages per group; memory-weighted assignment; link-aware ordering
  D12  the submitter keeps layers [0, k) so raw-adjacent activations stay local
  D16  every group is anchored by a Tier 1 machine, so jobs do not depend on
       volunteers being simultaneously present
  D19  MoE layers are indivisible and heavy; per-layer cost is never averaged

See `docs/spikes/SPIKE1_RESULTS.md` and `docs/DECISIONS.md`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from daemon.models.generate import PREFILL_CHUNK
from daemon.net.wire import MAX_FRAME
from daemon.utils.plural import counted

# D6, revised after Spike 1. Deeper pipelines add hops that no longer hide
# behind compute now that the margin is 1-2x rather than 6x.
#
# There is deliberately no minimum. There used to be, `max(p_min, 4)`, which
# read D6's "target 4-6 stages per group" as a floor and so forced pipelines
# *deeper* than they needed to be. D6's revision asks for the opposite in as
# many words: "prefer shorter pipelines, and recover scale through more
# data-parallel groups." Pipeline depth is how a model that does not fit is made
# to fit. It is not a way to go faster, and every stage past the first buys a
# boundary transfer nobody wanted.
#
# The floor was invisible while every machine was a 6 GB laptop and everything
# interesting needed four of them. A 12 GB card joined and Qwen3-8B at nf4,
# 4.40 GB, which fits on that card alone, was refused for wanting four stages
# from a pool of three.
PREFERRED_STAGES_MAX = 6
TIER_LAB = 1
TIER_LAPTOP = 2

# Per-process CUDA context, cuBLAS and cuDNN workspaces, and allocator slack:
# everything a real run holds that no term in `profiler.py` describes.
#
# Was 0.5, from Spike 3. Spike 9 checked the whole model against 13 measured
# peaks across three architectures on an RTX 3060, and **595 MB** is the least
# that leaves nothing underpredicted - so 0.5 was admitting jobs it should not
# have. 0.7 for margin, because this is also the headroom that lets a card
# shared with somebody else's work stay shared: node-a runs a Speech-to-Text
# service beside the pool.
#
# Underpredicting here is the failure that matters. Over-reserving costs a
# fraction of a card; under-reserving admits a job that OOMs at step 0, after
# every stage has spent a cold minute loading weights.
RESERVED_VRAM_GB = 0.7

# A boundary frame's safetensors header, and room to spare: what a frame
# carries beyond its tensors' bytes.
FRAME_HEADER_BYTES = 64 * 1024


def _mode(recompute: bool | str) -> str:
    """`recompute=True` predates the modes and still means the whole block."""
    if isinstance(recompute, bool):
        return "block" if recompute else "none"
    return recompute


@dataclass(frozen=True)
class Peer:
    node_id: str
    tier: int
    vram_free_gb: float
    tflops: float
    # The base port this machine answers on. Boundary `j` of a group uses
    # `port + j`, so the solver needs this to know which port a candidate
    # arrangement would actually require (#34).
    port: int = 47600

    @property
    def usable_gb(self) -> float:
        return max(self.vram_free_gb - RESERVED_VRAM_GB, 0.0)


@dataclass(frozen=True)
class ModelProfile:
    """Per-layer costs, never averaged.

    Averaging hides exactly the cases that break assignment: a stage holding MoE
    layers carries far more weight than a dense one, and Gemma 3's interleaved
    local/global attention gives layers different KV footprints.
    """

    name: str
    hidden_size: int
    per_layer_bytes: tuple[int, ...]
    per_layer_kv_bytes: tuple[int, ...]
    embedding_bytes: int
    lm_head_bytes: int
    tie_word_embeddings: bool = False
    moe_layer_indices: frozenset[int] = field(default_factory=frozenset)
    # What training costs on top of the weights, per token of one micro-batch.
    # Zero means "not modelled", which is what a profile built by hand in a test
    # gets; `profile_config` fills both in. Measured, not derived: see
    # `docs/spikes/GOLDEN_RUN.md`.
    activation_bytes_per_token: int = 0     # per layer
    logit_bytes_per_token: int = 0          # last stage only
    # The same logits when nothing is trained: compute precision only, with no
    # fp32 copies for the loss and no gradient. Zero means "not modelled", and
    # the training figure is charged instead, which over-sizes but never under.
    logit_inference_bytes_per_token: int = 0
    # What a layer keeps instead when the stage recomputes. `block` recomputes
    # the whole decoder layer; `mlp` only its feed-forward half, which is 63-74%
    # of the stored activation on the models measured and costs proportionally
    # that much of the time. Neither is free - see `profiler.RECOMPUTE_MLP_KEPT`.
    recompute_bytes_per_token: int = 0
    recompute_mlp_bytes_per_token: int = 0
    # Bytes one stored parameter occupies. Needed because a full-weight run pays
    # for gradients and optimiser state, and those scale with *parameters* while
    # everything else here is already in bytes. Zero means "not modelled" - the
    # convention the activation fields above use - and the training term is then
    # zero, which is exactly right for every LoRA plan.
    weight_bytes_per_param: float = 0.0

    def per_token(self, recompute: bool | str) -> int:
        """Stored activation per token per layer, under a recompute mode."""
        mode = _mode(recompute)
        if mode == "block":
            return self.recompute_bytes_per_token
        if mode == "mlp":
            return self.recompute_mlp_bytes_per_token
        return self.activation_bytes_per_token

    @property
    def num_layers(self) -> int:
        return len(self.per_layer_bytes)

    def total_bytes(self) -> int:
        return (
            sum(self.per_layer_bytes)
            + sum(self.per_layer_kv_bytes)
            + self.embedding_bytes
            + self.lm_head_bytes
        )

    def activation_bytes(self, seq_len: int, batch: int = 1, dtype_bytes: int = 2) -> int:
        """Bytes crossing one stage boundary in one direction."""
        return seq_len * batch * self.hidden_size * dtype_bytes

    def params_between(self, start: int, end: int) -> int:
        """Parameters held by the blocks in `[start, end)`."""
        if self.weight_bytes_per_param <= 0:
            return 0
        return int(sum(self.per_layer_bytes[start:end]) / self.weight_bytes_per_param)

    def trainable_params(self, start: int, end: int, *, embedding: bool, head: bool) -> int:
        """Parameters a full-weight stage owns, and therefore trains.

        Its own blocks, plus whichever end of the model the plan says it owns.
        A tied head is the embedding: one stage holding both trains it once. A
        stage holding the head but not the embedding unties it and trains a
        copy of its own (`untie_head` in the trainer), so that copy's gradient
        and moments are charged there too. Before, it was frozen at that end and
        the artefact's head was stage 0's embedding (T3).
        """
        if self.weight_bytes_per_param <= 0:
            return 0
        n = self.params_between(start, end)
        wb = self.weight_bytes_per_param
        if embedding:
            n += int(self.embedding_bytes / wb)
        if head and not self.tie_word_embeddings:
            n += int(self.lm_head_bytes / wb)
        elif head and not embedding:
            n += int(self.embedding_bytes / wb)
        return n


@dataclass(frozen=True)
class Stage:
    node_id: str
    layer_start: int
    layer_end: int
    holds_embedding: bool
    holds_head: bool
    bytes_required: int

    @property
    def num_layers(self) -> int:
        return self.layer_end - self.layer_start


@dataclass(frozen=True)
class Group:
    group_id: int
    stages: tuple[Stage, ...]
    # MB/s, not megabits. The field was called `mbps`, which conventionally
    # means megabits per second and would read 8x wrong to anyone who trusted
    # the name in a scheduler whose whole job is bandwidth.
    slowest_link_mb_s: float


@dataclass(frozen=True)
class Plan:
    groups: tuple[Group, ...]
    stages_per_group: int
    unassigned: tuple[str, ...]
    activation_bytes: int
    warnings: tuple[str, ...] = ()
    tier1_group_limit_warning: str | None = None

    @property
    def num_groups(self) -> int:
        return len(self.groups)

    def slowest_boundary_seconds(self) -> float:
        """Worst per-boundary transfer across every group, forward + backward.

        This is the number to compare against per-micro-batch compute. Spike 1
        measured 4.10 s of compute against 1.78-3.99 s of transfer, so this
        routinely lands within the same order of magnitude as compute.
        """
        worst = 0.0
        for g in self.groups:
            if len(g.stages) < 2:
                continue    # one stage has no boundary, measured or not
            if g.slowest_link_mb_s <= 0:
                # Unmeasured, not fast. Skipping it used to make a plan built
                # entirely on unmeasured links report zero communication cost,
                # which is the most dangerous direction to be wrong in: it makes
                # any compute-to-communication comparison pass. Spike 1 is the
                # reason there is no default to fall back on. Hardware does not
                # predict link quality, so an unmeasured link is unknown.
                return math.inf
            worst = max(worst, 2 * self.activation_bytes / (g.slowest_link_mb_s * 1e6))
        return worst

    @property
    def has_unmeasured_links(self) -> bool:
        # A group of one stage has no link at all, and its 0.0 is "no hops",
        # not "unmeasured": the pilot's 2 x 1 job carried the warning all week.
        return any(g.slowest_link_mb_s <= 0 and len(g.stages) > 1 for g in self.groups)


class TopologyError(ValueError):
    """Raised when no valid assignment exists. Never guess a plan.

    `code` and `fields` name the condition in the one catalogue
    (`daemon/problems.json`) where a person can act on it, so the job's page
    says what the planner found in a sentence with its remedy. Empty where the
    message is about the arithmetic and not about the pool.
    """

    def __init__(self, message: str, code: str = "", **fields: str) -> None:
        super().__init__(message)
        self.code = code
        self.fields = fields


def _boundary_dtype_bytes(model: ModelProfile) -> int:
    """What one activation element crosses a boundary in: the compute dtype,
    float32 for a float32 job and two bytes for every other, quantised included."""
    return 4 if model.weight_bytes_per_param >= 4 else 2


def _frame_too_large(model: ModelProfile, seq_len: int, batch: int) -> TopologyError | None:
    """Why a training micro-batch cannot cross a boundary, or None.

    It crosses as one frame, the hidden state with its labels (int64), and
    `wire.MAX_FRAME` is the most a stage sends or takes in one. Past it the
    sender's writer refuses the frame and the receiver waits in `recv` for good
    (D80), so a pipeline at that batch is never planned. A prompt is sent in
    chunks (I8b) and is no concern here.
    """
    per_row = seq_len * (model.hidden_size * _boundary_dtype_bytes(model) + 8)
    room = MAX_FRAME - FRAME_HEADER_BYTES
    if per_row <= 0 or max(batch, 1) * per_row <= room:
        return None
    fit = room // per_row
    # One decimal: just past the bound, a whole number reads "256 MB, past 256 MB".
    size = f"{max(batch, 1) * per_row / 2**20:.1f} MB"
    return TopologyError(
        f"a micro-batch of {max(batch, 1)} x {seq_len} tokens at hidden "
        f"{model.hidden_size} is {size} across a stage boundary, past the "
        f"{MAX_FRAME >> 20} MB one frame carries",
        "job-frame-too-large",
        model=model.name,
        size=size,
        limit=f"{MAX_FRAME >> 20} MB",
        batch=str(fit),
        tokens=str(room // (model.hidden_size * _boundary_dtype_bytes(model) + 8)),
    )


def training_bytes_per_param(
    mode: str, optimizer: str, weight_bytes: float
) -> float:
    """What one *trainable* parameter costs beyond the weight already charged.

    A gradient the size of the parameter, plus Adam's two moments. `adamw8bit`
    holds those blockwise-quantised at one byte each; plain AdamW keeps them in
    the parameter's own dtype, because `torch.optim.AdamW` allocates its state
    with `zeros_like` and this trainer never builds fp32 master weights. The
    docstring on `build_optimizer` quotes 12 bytes for mixed-precision AdamW,
    which is what a run with fp32 master weights costs and not what this one
    does - measuring beat reasoning here.

    Zero under `lora`, which is why the planner needed no such term until now:
    D2 freezes the base, so the only gradients and moments in the run belong to
    the adapters and those are a fraction of a percent of the weights.

    **The weight itself is not counted.** `per_layer_bytes` already charges it,
    and adding it again over-sizes a bf16 stage by a third.
    """
    if mode != "pretrain":
        return 0.0
    moments = 2.0 if optimizer == "adamw8bit" else 2.0 * weight_bytes
    return weight_bytes + moments


def _gb_strings(need_gb: float, have_gb: float) -> tuple[str, str]:
    need_s = f"{need_gb:.1f} GB"
    have_s = f"{have_gb:.1f} GB"
    if need_s == have_s:
        return f"{need_gb:.2f} GB", f"{have_gb:.2f} GB"
    return need_s, have_s


def _min_stages(
    model: ModelProfile, peers: list[Peer], train_per_param: float = 0.0
) -> int:
    """Fewest stages such that the model can fit across the best `p` peers."""
    total = model.total_bytes()
    if train_per_param > 0:
        # Depth is chosen from what the whole model costs, so a full-weight run
        # that needs more stages than its weights alone suggest has to say so
        # here. Otherwise the search starts too shallow and every arrangement it
        # tries is refused for a reason that reads like a pool that is too small.
        total += int(
            model.trainable_params(0, model.num_layers, embedding=True, head=True)
            * train_per_param
        )
    total_gb = total / 1e9
    by_cap = sorted(peers, key=lambda p: p.usable_gb, reverse=True)
    running = 0.0
    for i, p in enumerate(by_cap, start=1):
        running += p.usable_gb
        if running >= total_gb:
            return i
    need_s, have_s = _gb_strings(total_gb, running)
    raise TopologyError(
        f"{model.name} needs {total_gb:.2f} GB but the pool offers only "
        f"{running:.2f} GB across {len(peers)} peers",
        "job-too-large", model=model.name, need=need_s,
        have=have_s,
        machines="1 machine" if len(peers) == 1 else f"{len(peers)} machines",
    )


def fixed_bytes(
    model: ModelProfile, idx: int, last: int, tokens: int = 0, loss_chunk: int = 0,
    generate: bool = False, logit_rows: int = 0,
) -> int:
    """What a stage owes to its *position*, before it holds a single layer.

    The first stage carries the input embedding and the last the LM head, and a
    tied head is the embedding again, needed at both ends because the two stages
    are different machines. The last stage also materialises the logits, which
    are `tokens x vocab` and so are the largest single tensor in the whole run:
    on Qwen3-4B they are 0.61 MB per token, against 0.16 MB per token per layer
    for everything else. None of it scales with the layer count.

    `logit_rows` is how many positions a forward-only pass runs the head over,
    where that is not every token: a served model draws from each row's last
    position only. Zero is every token, as an evaluation's loss needs.
    """
    need = model.embedding_bytes if idx == 0 else 0
    if generate:
        # Nothing is kept for a backward pass, so a layer's activations are
        # freed as the next one runs: one layer's worth is alive at a time,
        # whatever the stage holds. Charged per layer as training does, the
        # Qwen2.5-7B nf4 split planned 9.4 and 4.8 GB and used 4.0 and 1.9.
        need += model.activation_bytes_per_token * tokens
    if idx == last:
        need += model.lm_head_bytes
        if model.tie_word_embeddings and idx != 0:
            need += model.embedding_bytes
        if generate:
            need += (
                model.logit_inference_bytes_per_token or model.logit_bytes_per_token
            ) * (logit_rows or tokens)
            return need
        # With a loss chunk the head runs over slices and only one slice's
        # logits are alive at a time, so the largest tensor in the run shrinks by
        # the ratio. Measured at 13.2% of a whole stage's peak for 1.9% more
        # time - the best trade in the run, and what brings the last stage
        # closer to interchangeable with the others.
        need += model.logit_bytes_per_token * (
            min(loss_chunk, tokens) if loss_chunk > 0 else tokens
        )
    return need


_fixed_bytes = fixed_bytes


def _load(layers: int, capacity: float) -> float:
    """How full a stage is for the layers it is handed. A stage with nothing
    left for layers is full whatever it holds: dividing by its zero raised a
    `ZeroDivisionError` past the depth search, which failed the submission and
    then every dispatcher pass after it (review, 2026-11-08). The fit check
    below refuses it as `TopologyError`, which the search does catch."""
    return layers / capacity if capacity > 0 else math.inf


def _split_by_speed(
    n: int,
    rates: list[float],
    fits: Callable[[int, int, int], bool],
    pinned_first_k: int = 0,
) -> list[int] | None:
    """The contiguous split of `n` layers whose slowest stage is fastest, each
    stage within its memory, or None when none fits (D100).

    Stage `i` takes `rates[i]` seconds a layer, so its time is that times its
    layers; a pipeline steps at its slowest stage's pace. The linear partition
    problem, solved as PipeDream's planner does in spirit, by searching the
    bound: for each candidate time, from the smallest, each stage in order
    takes as many layers as the time and its memory allow, leaving one for
    each stage after it. At a few dozen layers and a handful of stages that is
    microseconds, so no heuristic stands in for it.
    """
    stages = len(rates)
    if stages == 0 or n < stages:
        return None

    def within(bound: float) -> list[int] | None:
        shares, cursor = [], 0
        for i, rate in enumerate(rates):
            after = stages - i - 1
            if i == 0 and pinned_first_k > 0:
                most = least = pinned_first_k
            elif after == 0:
                most = least = n - cursor
            else:
                most, least = n - cursor - after, 1
            most = min(most, int(bound / rate + 1e-9))
            take = next((k for k in range(most, least - 1, -1)
                         if fits(i, cursor, cursor + k)), 0)
            if take < max(least, 1):
                return None
            shares.append(take)
            cursor += take
        return shares if cursor == n else None

    bounds = sorted({rate * k for rate in rates for k in range(1, n + 1)})
    lo, hi, best = 0, len(bounds) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        got = within(bounds[mid])
        if got is not None:
            best, hi = got, mid - 1
        else:
            lo = mid + 1
    return best


def _assign_layers(
    model: ModelProfile,
    members: list[Peer],
    pinned_first_k: int,
    tokens: int = 0,
    microbatches: int = 1,
    recompute: bool | str = False,
    loss_chunk: int = 0,
    train_per_param: float = 0.0,
    generate: bool = False,
    logit_rows: int = 0,
    speeds: dict[str, float] | None = None,
) -> tuple[Stage, ...]:
    """Layer assignment across one group's stages: by speed where every member's
    is measured, by memory otherwise.

    `speeds` is each machine's measured seconds per layer for this job's model
    (`JobQueue.speeds`, D100). With one for every member the split is the
    contiguous one whose slowest stage is fastest within each stage's memory
    (`_split_by_speed`); a member never measured leaves the group weighted by
    memory, as before.

    Weighted by the VRAM each peer has left *for layers*, then checked so no
    stage exceeds its capacity. `pinned_first_k` forces layers [0, k) onto the
    first stage, which is how D12 keeps raw-adjacent activations on the
    submitter's machine.

    Position costs come off the top. Distributing by raw `usable_gb` and only
    then adding the embedding and the head charges the ends for a vocabulary the
    weighting never saw, so the two stages that can least afford it are handed
    the most. On the real pool that put a 4 GB laptop 0.35 GB over its own
    budget and had the whole plan refused, on a model the pool could hold.
    """
    n = model.num_layers
    last = len(members) - 1
    per_token = model.per_token(recompute)
    capacity = [
        max(
            p.usable_gb
            - _fixed_bytes(model, i, last, tokens, loss_chunk, generate, logit_rows) / 1e9
            - (
                model.trainable_params(
                    0, 0, embedding=(i == 0), head=(i == last)
                ) * train_per_param / 1e9
            ),
            0.0,
        )
        for i, p in enumerate(members)
    ]
    total_cap = sum(capacity)
    if total_cap <= 0:
        need_s, have_s = _gb_strings(model.total_bytes() / 1e9, sum(p.usable_gb for p in members))
        raise TopologyError(
            "no usable VRAM across the group's members once the embedding and "
            "head are accounted for",
            "job-too-large",
            model=model.name,
            need=need_s,
            have=have_s,
            machines="1 machine" if len(members) == 1 else f"{len(members)} machines",
        )

    # proportional share, at least one layer each
    shares = [max(int(round(n * c / total_cap)), 1) for c in capacity]
    while sum(shares) > n:
        shares[shares.index(max(shares))] -= 1
    while sum(shares) < n:
        shares[shares.index(min(shares))] += 1

    if pinned_first_k > 0:
        if pinned_first_k > n:
            raise TopologyError(f"pinned_first_k={pinned_first_k} exceeds {n} layers")
        # The submitter takes exactly its pinned prefix and the rest is shared
        # out again, by capacity, over everyone else. One rule for both
        # directions: it does not matter whether the pin is larger or smaller
        # than the memory-weighted share it replaces.
        #
        # It used to be two branches, and the smaller-than-share one handed the
        # surplus round-robin starting at stage 1, which ignored capacity
        # entirely and reliably overloaded that stage. The four-stage floor hid
        # it by leaving more stages to spread across.
        rest = list(range(1, len(shares)))
        remaining = n - pinned_first_k
        if remaining < len(rest):
            raise TopologyError(
                f"cannot pin {pinned_first_k} layers to the submitter without "
                f"starving the remaining {len(rest)} stages"
            )
        shares[0] = pinned_first_k
        if rest:
            rest_cap = sum(capacity[i] for i in rest)
            if rest_cap <= 0:
                need_s, have_s = _gb_strings(
                    model.total_bytes() / 1e9, sum(members[i].usable_gb for i in rest)
                )
                raise TopologyError(
                    "no usable VRAM outside the submitter's stage",
                    "job-too-large",
                    model=model.name,
                    need=need_s,
                    have=have_s,
                    machines="1 machine" if len(rest) == 1 else f"{len(rest)} machines",
                )
            for i in rest:
                shares[i] = max(int(remaining * capacity[i] / rest_cap), 1)
            # Rounding leaves the total off by a layer or two either way. Correct
            # it against the stage that can best afford to move, so the fix does
            # not undo the weighting it is fixing.
            while sum(shares) > n:
                # Take from whichever stage is carrying most relative to what it
                # can hold, never below one layer: a stage with no layers is not
                # a stage.
                movable = [j for j in rest if shares[j] > 1]
                if not movable:
                    break
                shares[max(movable, key=lambda j: _load(shares[j], capacity[j]))] -= 1
            while sum(shares) < n:
                shares[min(rest, key=lambda j: _load(shares[j], capacity[j]))] += 1
        else:
            # One stage holds every layer, so it holds layers 0..k as well. D12
            # asks that raw-adjacent activations never leave the submitter's
            # machine; with a single stage they never leave any machine at all.
            # The pin is satisfied, not violated. This used to raise, and was
            # unreachable while the solver forced four stages.
            shares[0] = n

    # Every layer must be assigned exactly once. This is the invariant the
    # pinning arithmetic broke, so it is checked rather than assumed.
    if sum(shares) != n:
        raise TopologyError(
            f"internal: shares sum to {sum(shares)} for a {n}-layer model"
        )

    def need_of(idx: int, lo: int, hi: int) -> int:
        need = sum(model.per_layer_bytes[lo:hi]) + sum(model.per_layer_kv_bytes[lo:hi])
        holds_embed = idx == 0
        holds_head = idx == last
        # A tied embedding is one tensor needed at both ends. Under D2 the base
        # is frozen, so replicating it is safe and costs only memory: frozen
        # weights cannot diverge, so there is nothing to keep in sync.
        # With the loss chunk: the shares were weighted with it, and checking
        # against the whole vocabulary's logits charged Qwen2.5-14B's last stage
        # for 152,064 per token it never allocates, refusing a job this pool holds.
        need += _fixed_bytes(model, idx, last, tokens, loss_chunk, generate, logit_rows)
        # 1F1B keeps several micro-batches alive at once, and stage i holds the
        # most it will ever hold at the start: P - i of them. The activations of
        # each are what the backward pass reads, so they cannot be freed until
        # it runs. Charging one micro-batch here understated a first stage by a
        # factor of P.
        in_flight = min(microbatches, last - idx + 1)
        if not generate:
            need += (hi - lo) * per_token * tokens * in_flight
        # Gradients and optimiser state, for a stage that trains its own weights
        # rather than adapters over a frozen base. Zero under LoRA. Measured on
        # the live 135M run: the planner said 1.60 GB against 2.25 GB actually
        # used, 29% under, and this is the term that was missing. Harmless at
        # 135M on a 6 GB card; at D21's 1-2B it is the difference between a plan
        # that fits and one that OOMs on somebody else's machine.
        if train_per_param > 0:
            need += int(
                model.trainable_params(
                    lo, hi, embedding=holds_embed, head=holds_head
                ) * train_per_param
            )
        return need

    def needs(counts: list[int]) -> list[int]:
        out, cursor = [], 0
        for idx, count in enumerate(counts):
            out.append(need_of(idx, cursor, cursor + count))
            cursor += count
        return out

    # The proportional shares are a first guess: they weight by what is left for
    # layers and cannot see that activations and the ends cost differently per
    # stage. A stage over its card hands a layer to the one with the most room,
    # until none is over or none can take one - moving a layer is cheaper than
    # refusing a job the pool can hold. A pinned first stage keeps its layers.
    rates = [speeds.get(p.node_id, 0.0) for p in members] if speeds else []
    by_speed = (
        _split_by_speed(
            n, rates, lambda i, lo, hi: need_of(i, lo, hi) / 1e9 <= members[i].usable_gb,
            pinned_first_k,
        )
        if rates and all(r > 0 for r in rates) else None
    )
    if by_speed is not None:
        shares = by_speed
    free_to_move = range(1 if pinned_first_k > 0 else 0, len(shares))
    for _ in range(0 if by_speed is not None else n * len(shares)):
        got = needs(shares)
        over = [i for i in free_to_move
                if got[i] / 1e9 > members[i].usable_gb and shares[i] > 1]
        if not over:
            break
        worst = max(over, key=lambda i: got[i] / 1e9 - members[i].usable_gb)
        room = {i: members[i].usable_gb - got[i] / 1e9 for i in free_to_move if i != worst}
        taker = max(room, key=room.__getitem__, default=None)
        if taker is None or room[taker] <= 0:
            break
        trial = list(shares)
        trial[worst] -= 1
        trial[taker] += 1
        if needs(trial)[taker] / 1e9 > members[taker].usable_gb:
            break
        shares = trial

    stages: list[Stage] = []
    cursor = 0
    for idx, (peer, count) in enumerate(zip(members, shares, strict=True)):
        lo, hi = cursor, cursor + count
        need = need_of(idx, lo, hi)
        holds_embed = idx == 0
        holds_head = idx == last
        if need / 1e9 > peer.usable_gb:
            # The person is told the whole of it: what the model needs on every
            # stage and what every machine has. One stage's need beside one
            # machine's room, said as "across 2 machines", read as if the pool
            # had 10.9 GB in all when it had 16.
            need_s, have_s = _gb_strings(
                sum(needs(shares)) / 1e9, sum(p.usable_gb for p in members))
            most = max(p.usable_gb for p in members)
            if sum(needs(shares)) / 1e9 <= sum(p.usable_gb for p in members) and need / 1e9 > most:
                # The pool holds it in all, and this stage on no machine: said as
                # the pool's total, it read "needs 8.4 GB, and 8.8 GB is free"
                # beside its own refusal (2026-11-09).
                need_s, have_s = _gb_strings(need / 1e9, most)
                raise TopologyError(
                    f"stage {idx} on {peer.node_id} needs {need/1e9:.2f} GB "
                    f"but only {peer.usable_gb:.2f} GB is usable",
                    "job-stage-too-large",
                    model=model.name,
                    need=need_s,
                    have=have_s,
                    machines="1 machine" if len(members) == 1 else f"{len(members)} machines",
                )
            raise TopologyError(
                f"stage {idx} on {peer.node_id} needs {need/1e9:.2f} GB "
                f"but only {peer.usable_gb:.2f} GB is usable",
                "job-too-large",
                model=model.name,
                need=need_s,
                have=have_s,
                machines="1 machine" if len(members) == 1 else f"{len(members)} machines",
            )
        stages.append(
            Stage(peer.node_id, lo, hi, holds_embed, holds_head, need)
        )
        cursor = hi
    return tuple(stages)


def carries(
    ports: dict[tuple[str, str], dict[int, bool]] | None,
    src: str, dst: str, port: int,
) -> bool:
    """Can `src` open a socket to `dst` on this port?

    Three states, and the third is the common one:

    - **recorded open** -> yes
    - **recorded closed** -> no
    - **never tried** -> yes, because absence of a measurement is not evidence
      against it and is not treated as evidence anywhere else in this scheduler

    That last rule is what keeps a pool nobody has probed behaving exactly as it
    did before per-port reachability existed. It also means a single "open on
    47600" measurement constrains nothing on its own: a *blocked* result is what
    rules a boundary out, which is why `record_port` stores both answers.
    """
    seen = (ports or {}).get((src, dst))
    if not seen:
        return True
    return seen.get(int(port), True)


def boundary_is_workable(
    a: Peer, b: Peer, j: int,
    ports: dict[tuple[str, str], dict[int, bool]] | None,
) -> bool:
    """Could boundary `j` between these two be opened by *either* end answering?

    The listener is chosen later, by `_link_owners`, so the planner cannot ask
    about one arrangement - it asks whether any arrangement works. Both use the
    same rule, and they have to: an order the planner accepted because one end
    could answer, handed to an owner-picker that chose the other end, is a stage
    hanging on connect.

    Link `j` listens on `listener.port + j`, so which port is needed depends on
    which end answers, which is the whole reason this is not a property of the
    pair alone.
    """
    return (
        carries(ports, b.node_id, a.node_id, a.port + j)
        or carries(ports, a.node_id, b.node_id, b.port + j)
    )


def _order_by_link(
    members: list[Peer],
    links: dict[tuple[str, str], float],
    ports: dict[tuple[str, str], dict[int, bool]] | None = None,
) -> list[Peer]:
    """Order stages so anchors carry the boundaries and slow links cross fewest.

    A pipeline of P stages has P-1 boundaries, and every micro-batch crosses all
    of them. Greedy nearest-neighbour on measured directional throughput: start
    from the best-connected peer and repeatedly take the fastest onward hop.

    Anchor placement outranks throughput, because a fast link nobody can open is
    worth nothing. `_link_owners` hands each boundary to the Tier 1 machine when
    one is adjacent, but only adjacency decides that, and a lab machine parked at
    an end of the pipeline touches one boundary instead of two. The leftover
    boundary then joins two volunteer laptops, each behind a host firewall no
    administrator controls, which is the single case D16 exists to avoid. It is
    not hypothetical: on the three-machine pool the anchor sorted to stage 0, and
    the remaining boundary asked a laptop to answer on a port its own firewall
    dropped. Preferring interior anchors puts both boundaries on the one machine
    every peer can dial.

    A preference, not a guarantee: with more volunteers than interior positions
    some boundary must still join two of them, and nothing here measures whether
    a pair can actually connect.
    """
    if len(members) <= 2:
        return members

    def bw(a: Peer, b: Peer) -> float:
        return links.get((a.node_id, b.node_id), 0.0)

    def volunteer_boundaries(order: list[Peer]) -> int:
        return sum(
            1 for a, b in zip(order, order[1:], strict=False)
            if a.tier != TIER_LAB and b.tier != TIER_LAB
        )

    def unconnectable(order: list[Peer]) -> int:
        """Boundaries where neither peer has ever been measured reaching the other.

        A measurement is proof a connection can be opened; its absence is not
        proof of the opposite, which is why this only ranks orders and never
        refuses one. With nothing measured every order scores the same and the
        tier heuristic below decides, exactly as before.
        """
        return sum(
            1 for a, b in zip(order, order[1:], strict=False)
            if (a.node_id, b.node_id) not in links
            and (b.node_id, a.node_id) not in links
        )

    def blocked(order: list[Peer]) -> int:
        """Boundaries whose port is *known* to be closed both ways (#34).

        Different in kind from `unconnectable`, which counts absence of
        evidence. This counts evidence of absence, and it depends on the
        position: `node-b -> node-a` works on 47600 and nowhere else, so that
        pair is fine at boundary 0 and dead at boundary 1. A pair-level model
        could not say that, which is why the link was thrown away instead.
        """
        return sum(
            1 for j, (a, b) in enumerate(zip(order, order[1:], strict=False))
            if not boundary_is_workable(a, b, j, ports)
        )

    best_order: list[Peer] = []
    best_key: tuple[int, int, int, float] | None = None
    for start in members:
        remaining = [p for p in members if p is not start]
        order = [start]
        min_hop = float("inf")
        while remaining:
            nxt = max(remaining, key=lambda p: bw(order[-1], p))
            min_hop = min(min_hop, bw(order[-1], nxt))
            order.append(nxt)
            remaining.remove(nxt)
        # Reachability outranks anchor placement, which outranks throughput. A
        # boundary between two peers that cannot open a socket is not a slow
        # boundary, it is a stage hanging on connect forever, and no amount of
        # bandwidth elsewhere makes up for it. On the real pool node-a and
        # node-b cannot reach each other at all, so every arrangement with them
        # adjacent is dead, however the tiers are labelled.
        # A port measured closed outranks everything: it is the one term here
        # backed by evidence rather than by inference, and a boundary that
        # cannot be opened is not a slow boundary, it is a stage hanging on
        # connect while the rest of the pipeline waits behind it.
        key = (
            -blocked(order),
            -unconnectable(order),
            -volunteer_boundaries(order),
            min_hop,
        )
        if best_key is None or key > best_key:
            best_key, best_order = key, order
    return best_order


def _build_groups(
    peers: list[Peer],
    links: dict[tuple[str, str], float],
    model: ModelProfile,
    lab: list[Peer],
    *,
    ports: dict[tuple[str, str], dict[int, bool]] | None = None,
    stages_per_group: int,
    max_groups: int | None,
    submitter_id: str | None,
    pinned_first_k: int,
    tokens: int,
    microbatches: int,
    recompute: bool | str,
    loss_chunk: int = 0,
    train_per_param: float = 0.0,
    generate: bool = False,
    logit_rows: int = 0,
    speeds: dict[str, float] | None = None,
) -> tuple[list[Group], int, list[str], str | None]:
    """One candidate arrangement at a fixed pipeline depth, or a refusal.

    Split out of `solve` so a depth that does not work can be discarded and the
    next one tried, rather than ending the whole attempt.
    """
    notes: list[str] = []
    tier1_group_limit_warning = None
    n_groups = len(peers) // stages_per_group
    if max_groups is not None:
        n_groups = min(n_groups, max_groups)
    if n_groups < 1:
        raise TopologyError("not enough peers to form even one group", "job-no-machines")
    if lab and n_groups > len(lab):
        n_groups = len(lab)
        tier1_group_limit_warning = (
            f"limited to {counted(n_groups, 'group')} so each is anchored by a Tier 1 "
            f"machine (D16); more groups would depend on contributors alone"
        )
        notes.append(tier1_group_limit_warning)

    # Anchor each group with a lab machine, then fill by capability so no group
    # is systematically starved.
    laptops = sorted(
        (p for p in peers if p.tier != TIER_LAB),
        key=lambda p: (p.usable_gb, p.tflops),
        reverse=True,
    )
    lab_sorted = sorted(lab, key=lambda p: (p.usable_gb, p.tflops), reverse=True)

    spare = lab_sorted[n_groups:] + laptops

    def arrange(buckets: list[list[Peer]]) -> list[Group]:
        groups: list[Group] = []
        for g, members in enumerate(buckets):
            if len(members) < stages_per_group:
                raise TopologyError(
                    f"group {g} has {len(members)} of {stages_per_group} stages"
                )
            ordered = _order_by_link(members, links, ports)
            sub = None
            if submitter_id is not None and pinned_first_k > 0:
                sub = next((p for p in ordered if p.node_id == submitter_id), None)
                if sub is not None:
                    ordered.remove(sub)
                    ordered.insert(0, sub)
            # The pin is the submitter's (D12), so it goes where the submitter
            # is. It went on group 0's first machine, which was the submitter
            # only by chance: another lab machine held the first layers and
            # the submitter, in group 1, held none pinned (review, 2026-11-08).
            stages = _assign_layers(
                model, ordered, pinned_first_k if sub is not None else 0, tokens, microbatches,
                recompute, loss_chunk, train_per_param, generate, logit_rows, speeds,
            )
            hops = [
                links.get((a.node_id, b.node_id), 0.0)
                for a, b in zip(ordered, ordered[1:], strict=False)
            ]
            groups.append(Group(g, stages, min(hops) if hops else 0.0))
        return groups

    # Wired islands first: a pipeline kept on one cable runs at cable speed, and
    # one that straddles two rooms runs at the speed of the air between them.
    # Only when that arrangement cannot hold the model does capability balance
    # win, because a group of the two weakest machines on one switch may not fit
    # what a round-robin mix would.
    islands = _fill(lab_sorted, spare, n_groups, stages_per_group, links, by_island=True)
    plain = _fill(lab_sorted, spare, n_groups, stages_per_group, links, by_island=False)
    if islands != plain:
        try:
            groups = arrange(islands)
            return groups, n_groups, notes, tier1_group_limit_warning
        except TopologyError as exc:
            notes.append(f"wired islands could not hold the model ({exc}); mixed instead")
    return arrange(plain), n_groups, notes, tier1_group_limit_warning


# A link at least this fast is a cable, not the air. Spike 1's best Wi-Fi was
# 26.6 MB/s and gigabit Ethernet carries about 117, so the line sits well clear
# of both. Only links above it pull a machine into a group: grouping by Wi-Fi
# throughput would trade capability balance for a difference of a few MB/s.
WIRED_MB_S = 60.0


def _fill(
    lab_sorted: list[Peer],
    spare: list[Peer],
    n_groups: int,
    stages_per_group: int,
    links: dict[tuple[str, str], float],
    *,
    by_island: bool,
) -> list[list[Peer]]:
    """Share machines out among groups, anchors first.

    Round-robin by capability, so no group is systematically starved. With
    `by_island`, a machine that has a cable to some group's members joins that
    group instead of the next in turn - which on a pool with no cables, or no
    measurements, is exactly the round-robin, so an unmeasured pool plans as it
    always did.
    """
    buckets: list[list[Peer]] = [[] for _ in range(n_groups)]
    for g in range(n_groups):
        if g < len(lab_sorted):
            buckets[g].append(lab_sorted[g])
    queue = list(spare)

    def wired_to(p: Peer, bucket: list[Peer]) -> float:
        best = 0.0
        for m in bucket:
            bw = max(links.get((p.node_id, m.node_id), 0.0),
                     links.get((m.node_id, p.node_id), 0.0))
            if bw >= WIRED_MB_S:
                best = max(best, bw)
        return best

    gi = 0
    while queue and any(len(b) < stages_per_group for b in buckets):
        turn = gi % n_groups
        if len(buckets[turn]) >= stages_per_group:
            gi += 1
            continue
        p = queue.pop(0)
        target = turn
        if by_island:
            open_ = [g for g in range(n_groups) if len(buckets[g]) < stages_per_group]
            best = max(open_, key=lambda g: wired_to(p, buckets[g]))
            if wired_to(p, buckets[best]) > wired_to(p, buckets[turn]):
                target = best
        buckets[target].append(p)
        if target == turn:
            gi += 1
    return buckets


def _tokens_rate(groups: list[Group], speeds: dict[str, float], microbatches: int) -> float:
    """Steps a second the groups make together, on measured speeds (D111).

    A group of one stage steps in its compute; a pipeline at its slowest
    stage's, stretched by 1F1B's fill and drain, `(m + P - 1) / m` at `m`
    micro-batches. Groups add: outer sync lets each go at its own rate (D35).
    Compute only: the links are another estimate (`slowest_boundary_seconds`),
    and leaving them out favours a pipeline, never a machine alone.
    """
    m = max(microbatches, 1)
    rate = 0.0
    for g in groups:
        slowest = max(speeds[s.node_id] * s.num_layers for s in g.stages)
        rate += 1.0 / (slowest * (m + len(g.stages) - 1) / m)
    return rate


def solve(
    peers: list[Peer],
    links: dict[tuple[str, str], float],
    model: ModelProfile,
    *,
    ports: dict[tuple[str, str], dict[int, bool]] | None = None,
    seq_len: int = 2048,
    submitter_id: str | None = None,
    pinned_first_k: int = 0,
    max_groups: int | None = None,
    batch: int = 0,
    microbatches: int = 1,
    recompute: bool | str = False,
    loss_chunk: int = 0,
    tier1_only: bool = False,
    mode: str = "lora",
    optimizer: str = "adamw",
    speeds: dict[str, float] | None = None,
) -> Plan:
    """Produce a G x P assignment, or raise. Never returns a guessed plan.

    `speeds` is each machine's measured seconds of compute per layer for one
    step of this job (D100, D111). It splits a group's layers by speed
    (`_assign_layers`), and where every machine offered has one, a depth at
    which the full count of groups does not fit is tried with fewer, and the
    arrangement estimated fastest wins (`_tokens_rate`), leaving out a machine
    the plan is faster without.

    `links` maps (src, dst) to measured throughput in MB/s and is directional:
    Spike 1 showed the two directions differ by 2.7x between identical-looking
    laptops.

    `tier1_only` is D12's answer for a private dataset, and since the 2026-08-30
    amendment it is the **only** one: labels travel forward with the activation,
    so every stage after the first sees the submitter's text. Pinning the first
    k layers does not cover that. This drops Tier 2 before anything is placed,
    rather than filtering afterwards, so a job that cannot be held by the lab
    machines alone is refused with a reason instead of quietly planned onto
    student laptops.
    """
    if not peers:
        raise TopologyError("no peers offered", "job-no-machines")

    # What a trained parameter costs beyond its weight. Derived once here rather
    # than at each use, because a plan sized against one number and assigned
    # against another is the failure this whole module exists to avoid.
    train_per_param = training_bytes_per_param(
        mode, optimizer, model.weight_bytes_per_param
    )

    # A generation job keeps a key-value cache for every conversation it holds
    # at once, and `batch` is how many that is (Q3); the profile's figure is one
    # conversation's. The activations and the logits are another matter: a pass
    # is one conversation's prompt or one token for each, never `batch` whole
    # sequences. Charged for `batch` of them, eight conversations at 7B asked
    # 30 GB of a stage that uses five. Nor one whole sequence: a prompt goes in
    # chunks of `PREFILL_CHUNK` (I8b), and the head runs over each row's last
    # position only, so the logits are `batch` rows. Charged for the context,
    # Qwen2.5-0.5B serving 16,384 tokens asked 6.29 GB of a stage (2026-11-09).
    tokens = batch * seq_len
    logit_rows = 0
    if mode == "generate":
        tokens = max(min(seq_len, PREFILL_CHUNK), batch, 1)
        logit_rows = max(batch, 1)
        if batch > 1:
            model = replace(
                model, per_layer_kv_bytes=tuple(k * batch for k in model.per_layer_kv_bytes))

    warnings: list[str] = []
    if tier1_only:
        volunteers = [p for p in peers if p.tier != TIER_LAB]
        peers = [p for p in peers if p.tier == TIER_LAB]
        if not peers:
            raise TopologyError(
                "tier1_only was requested and no Tier 1 machine is available; "
                "a private dataset must not be planned onto contributors' machines",
                "job-needs-lab",
            )
        if volunteers:
            warnings.append(
                f"tier1_only: {counted(len(volunteers), 'contributor')} excluded, "
                f"planned on {counted(len(peers), 'anchor')} alone"
            )
    # A machine that cannot hold one layer anywhere, a card mostly in use by
    # another program, is left out before anything is grouped: packed into a
    # group, it made a pool that fits the job on its good machines refuse it at
    # every depth (review, 2026-11-08). Checked as a middle stage, the cheapest
    # position, so only a machine no position could use goes.
    smallest = min(b + k for b, k in zip(model.per_layer_bytes, model.per_layer_kv_bytes,
                                          strict=True))
    middle = _fixed_bytes(model, 1, 2, tokens, loss_chunk, mode == "generate")
    useless = [p for p in peers if p.usable_gb * 1e9 - middle < smallest]
    if useless and len(useless) < len(peers):
        peers = [p for p in peers if p not in useless]
        warnings.append(
            f"left out: {', '.join(p.node_id for p in useless)}, which cannot "
            f"hold one layer of {model.name}"
        )
    lab = [p for p in peers if p.tier == TIER_LAB]
    if not lab:
        warnings.append(
            "no Tier 1 machine in the pool: every group depends on contributors "
            "being simultaneously present, which D16 exists to avoid"
        )

    # The fewest stages that fit, and no more. See PREFERRED_STAGES_MAX above
    # for why there is no floor.
    p_min = _min_stages(model, peers, train_per_param)
    if p_min > len(peers):
        total_gb = model.total_bytes() / 1e9
        running = sum(p.usable_gb for p in peers)
        need_s, have_s = _gb_strings(total_gb, running)
        raise TopologyError(
            f"{model.name} needs {p_min} stages but only "
            f"{len(peers)} peers are available",
            "job-too-large",
            model=model.name,
            need=need_s,
            have=have_s,
            machines="1 machine" if len(peers) == 1 else f"{len(peers)} machines",
        )

    # `_min_stages` answers "how few stages could hold this model" and cannot
    # answer "how few stages can hold it *given the pin*". Pinning skews the
    # distribution: eight layers held on the submitter can leave the next stage
    # with more than it can carry, at a stage count that would have been fine
    # for an even split. So the minimum is a starting point and the loop tries
    # deeper pipelines rather than giving up on the first refusal.
    known = bool(speeds) and all((speeds or {}).get(p.node_id, 0.0) > 0 for p in peers)

    def build(depth: int, groups_at_most: int | None) -> tuple[list[Group], int, list[str], str | None]:
        return _build_groups(
            peers, links, model, lab,
            ports=ports,
            stages_per_group=depth,
            max_groups=groups_at_most,
            tokens=tokens,
            microbatches=microbatches,
            recompute=recompute,
            loss_chunk=loss_chunk,
            train_per_param=train_per_param,
            generate=mode == "generate",
            logit_rows=logit_rows,
            submitter_id=submitter_id,
            pinned_first_k=pinned_first_k,
            speeds=speeds,
        )

    errors: dict[int, TopologyError] = {}
    last_error: TopologyError | None = None
    too_large = None if mode == "generate" else _frame_too_large(model, seq_len, batch)
    # Each a depth and what was built there. The first that holds every group
    # it can is today's plan; before it, with every machine's speed measured, a
    # shallower depth holding fewer groups (D111).
    options: list[tuple[int, tuple[list[Group], int, list[str], str | None]]] = []
    for depth in range(p_min, len(peers) + 1):
        if depth > 1 and too_large is not None:
            # Deeper is the same frame: what refuses this depth refuses them all.
            if not options:
                raise too_large
            break
        try:
            options.append((depth, build(depth, max_groups)))
        except TopologyError as exc:
            errors[depth] = last_error = exc
            if known:
                full = len(peers) // depth if max_groups is None else min(len(peers) // depth, max_groups)
                for fewer in range(full - 1, 0, -1):
                    try:
                        options.append((depth, build(depth, fewer)))
                        break
                    except TopologyError:
                        continue
            continue
        break
    if not options:
        raise last_error or TopologyError("no arrangement of these peers fits")
    stages_per_group, (groups, n_groups, group_notes, tier1_group_limit_warning) = options[-1]
    if known and len(options) > 1:
        rate = {d: _tokens_rate(built[0], speeds or {}, microbatches) for d, built in options}
        best = max(rate, key=lambda d: (rate[d], -d))
        if best != stages_per_group:
            usual = rate[stages_per_group]
            stages_per_group, (groups, n_groups, group_notes, tier1_group_limit_warning) = next(
                o for o in options if o[0] == best)
            used = {s.node_id for grp in groups for s in grp.stages}
            out = [p.node_id for p in peers if p.node_id not in used]
            warnings.append(
                f"{counted(n_groups, 'group')} of {counted(stages_per_group, 'stage')}"
                + (f", leaving out {', '.join(out)}" if out else "")
                + f": on measured speeds about {rate[best] * 60:.3g} steps a minute "
                f"against {usual * 60:.3g} for the plan that uses every machine (D111)"
            )
    warnings.extend(group_notes)
    if stages_per_group > p_min:
        # Say what actually refused the shallower arrangement, which is
        # sitting in `errors` and used to be discarded. The old wording
        # blamed pinning unconditionally - "because pinning 0 layers to the
        # submitter does not fit any shallower arrangement" - which is not a
        # sentence about anything, and it sent an operator looking at a
        # feature that was not in use while the real answer was 50 MB of
        # per-card memory.
        #
        # That 50 MB matters more than it sounds: a job that needs one extra
        # stage gets one *fewer group*, and below two groups there is no
        # outer sync at all. The difference between `batch: 3` and
        # `batch: 4` on this pool is the difference between DiLoCo running
        # and not, so the reason has to be legible from the plan.
        because = (
            f"pinning {pinned_first_k} layers to the submitter leaves no "
            f"shallower arrangement that fits"
            if pinned_first_k > 0
            else f"no shallower arrangement fits: {errors.get(stages_per_group - 1, last_error)}"
        )
        warnings.append(
            f"{stages_per_group} stages rather than the {p_min} the model "
            f"needs, because {because}. Fewer stages per group means more "
            f"groups, and below two groups there is no outer sync"
        )
    if stages_per_group > PREFERRED_STAGES_MAX:
        warnings.append(
            f"{stages_per_group} stages needed to fit {model.name}, above the "
            f"D6 preference of {PREFERRED_STAGES_MAX}; each extra hop costs "
            f"transfer time that no longer hides behind compute"
        )

    assigned = {s.node_id for grp in groups for s in grp.stages}
    unassigned = tuple(p.node_id for p in peers if p.node_id not in assigned)

    # A machine left out for now joins as a group of its own at an outer close,
    # and only whole. One too small for that is never used, and the job has to
    # say so: the dry run's first job (2026-10-02) needed 7.85 GB a group, ran
    # on the anchor alone beside a healthy 6 GB laptop, and its warnings named
    # D16 and nothing else. Only for one-stage groups, where "a group" is one
    # number; in a pipeline the same machine might still hold a stage.
    if stages_per_group == 1:
        need = min(s.bytes_required for grp in groups for s in grp.stages) / 1e9
        small = [
            p for p in peers
            if p.node_id not in assigned and p.usable_gb < need
        ]
        if small:
            names = ", ".join(p.node_id for p in small[:5])
            if len(small) > 5:
                names += f" and {len(small) - 5} more"
            advice = (
                ""
                if _mode(recompute) == "block" and loss_chunk > 0
                else "; `recompute: block` and `loss_chunk` lower what a group needs"
            )
            who = "it" if len(small) == 1 else "the largest of them"
            warnings.append(
                f"{names} cannot hold a group of this job and will not be used: "
                f"a group needs {need:.2f} GB and {who} has "
                f"{max(p.usable_gb for p in small):.2f} GB usable{advice}"
            )

    return Plan(
        groups=tuple(groups),
        stages_per_group=stages_per_group,
        unassigned=unassigned,
        # A micro-batch's worth, in the dtype it crosses in: at batch 1 and
        # two bytes, a float32 job's or a batch of four's boundary time was
        # shown two to four times too short (review, 2026-11-08).
        activation_bytes=model.activation_bytes(
            seq_len, 1 if mode == "generate" else max(batch, 1), _boundary_dtype_bytes(model)),
        warnings=tuple(warnings),
        tier1_group_limit_warning=tier1_group_limit_warning,
    )
