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
from dataclasses import dataclass, field

# D6, revised after Spike 1. Deeper pipelines add hops that no longer hide
# behind compute now that the margin is 1-2x rather than 6x.
PREFERRED_STAGES_MIN = 4
PREFERRED_STAGES_MAX = 6
TIER_LAB = 1
TIER_LAPTOP = 2

# Per-process CUDA context plus allocator slack, measured in Spike 3.
RESERVED_VRAM_GB = 0.5


@dataclass(frozen=True)
class Peer:
    node_id: str
    tier: int
    vram_free_gb: float
    tflops: float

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
        return any(g.slowest_link_mb_s <= 0 for g in self.groups)


class TopologyError(ValueError):
    """Raised when no valid assignment exists. Never guess a plan."""


def _min_stages(model: ModelProfile, peers: list[Peer]) -> int:
    """Fewest stages such that the model can fit across the best `p` peers."""
    total_gb = model.total_bytes() / 1e9
    by_cap = sorted(peers, key=lambda p: p.usable_gb, reverse=True)
    running = 0.0
    for i, p in enumerate(by_cap, start=1):
        running += p.usable_gb
        if running >= total_gb:
            return i
    raise TopologyError(
        f"{model.name} needs {total_gb:.2f} GB but the pool offers only "
        f"{running:.2f} GB across {len(peers)} peers"
    )


def _assign_layers(
    model: ModelProfile,
    members: list[Peer],
    pinned_first_k: int,
) -> tuple[Stage, ...]:
    """Memory-weighted layer assignment across one group's stages.

    Weighted by each peer's usable VRAM, then corrected so no stage exceeds its
    capacity. `pinned_first_k` forces layers [0, k) onto the first stage, which
    is how D12 keeps raw-adjacent activations on the submitter's machine.
    """
    n = model.num_layers
    capacity = [p.usable_gb for p in members]
    total_cap = sum(capacity)
    if total_cap <= 0:
        raise TopologyError("no usable VRAM across the group's members")

    # proportional share, at least one layer each
    shares = [max(int(round(n * c / total_cap)), 1) for c in capacity]
    while sum(shares) > n:
        shares[shares.index(max(shares))] -= 1
    while sum(shares) < n:
        shares[shares.index(min(shares))] += 1

    if pinned_first_k > 0:
        if pinned_first_k > n:
            raise TopologyError(f"pinned_first_k={pinned_first_k} exceeds {n} layers")
        deficit = pinned_first_k - shares[0]
        shares[0] = pinned_first_k
        if deficit > 0:
            # The submitter wants more than its memory-weighted share. Take from
            # the tail, never below one layer per stage.
            i = len(shares) - 1
            while deficit > 0 and i > 0:
                take = min(deficit, shares[i] - 1)
                shares[i] -= take
                deficit -= take
                i -= 1
            if deficit > 0:
                raise TopologyError(
                    f"cannot pin {pinned_first_k} layers to the submitter without "
                    f"starving the remaining {len(shares) - 1} stages"
                )
        elif deficit < 0:
            # The submitter wants *fewer* layers than its share. Those layers
            # have to go somewhere. They used to be dropped: shares[0] shrank
            # and nothing took up the slack, so a 36-layer model planned onto
            # 30 layers and the last six were silently never executed. Wrong
            # gradients, no error.
            surplus = -deficit
            if len(shares) == 1:
                raise TopologyError(
                    f"cannot pin only {pinned_first_k} of {n} layers with a single stage"
                )
            i = 1
            while surplus > 0:
                shares[i] += 1
                surplus -= 1
                i = i + 1 if i + 1 < len(shares) else 1

    # Every layer must be assigned exactly once. This is the invariant the
    # pinning arithmetic broke, so it is checked rather than assumed.
    if sum(shares) != n:
        raise TopologyError(
            f"internal: shares sum to {sum(shares)} for a {n}-layer model"
        )

    stages: list[Stage] = []
    cursor = 0
    last = len(members) - 1
    for idx, (peer, count) in enumerate(zip(members, shares, strict=True)):
        lo, hi = cursor, cursor + count
        need = sum(model.per_layer_bytes[lo:hi]) + sum(model.per_layer_kv_bytes[lo:hi])
        holds_embed = idx == 0
        holds_head = idx == last
        if holds_embed:
            need += model.embedding_bytes
        if holds_head:
            need += model.lm_head_bytes
        # A tied embedding is one tensor needed at both ends. Under D2 the base
        # is frozen, so replicating it is safe and costs only memory: frozen
        # weights cannot diverge, so there is nothing to keep in sync.
        if model.tie_word_embeddings and holds_head and not holds_embed:
            need += model.embedding_bytes
        if need / 1e9 > peer.usable_gb:
            raise TopologyError(
                f"stage {idx} on {peer.node_id} needs {need/1e9:.2f} GB "
                f"but only {peer.usable_gb:.2f} GB is usable"
            )
        stages.append(
            Stage(peer.node_id, lo, hi, holds_embed, holds_head, need)
        )
        cursor = hi
    return tuple(stages)


def _order_by_link(
    members: list[Peer],
    links: dict[tuple[str, str], float],
) -> list[Peer]:
    """Order stages so the slowest links sit at the fewest boundaries.

    A pipeline of P stages has P-1 boundaries, and every micro-batch crosses all
    of them. Greedy nearest-neighbour on measured directional throughput: start
    from the best-connected peer and repeatedly take the fastest onward hop.
    """
    if len(members) <= 2:
        return members

    def bw(a: Peer, b: Peer) -> float:
        return links.get((a.node_id, b.node_id), 0.0)

    best_order: list[Peer] = []
    best_min = -1.0
    for start in members:
        remaining = [p for p in members if p is not start]
        order = [start]
        min_hop = float("inf")
        while remaining:
            nxt = max(remaining, key=lambda p: bw(order[-1], p))
            min_hop = min(min_hop, bw(order[-1], nxt))
            order.append(nxt)
            remaining.remove(nxt)
        if min_hop > best_min:
            best_min, best_order = min_hop, order
    return best_order


def solve(
    peers: list[Peer],
    links: dict[tuple[str, str], float],
    model: ModelProfile,
    *,
    seq_len: int = 2048,
    submitter_id: str | None = None,
    pinned_first_k: int = 0,
    max_groups: int | None = None,
) -> Plan:
    """Produce a G x P assignment, or raise. Never returns a guessed plan.

    `links` maps (src, dst) to measured throughput in MB/s and is directional:
    Spike 1 showed the two directions differ by 2.7x between identical-looking
    laptops.
    """
    if not peers:
        raise TopologyError("no peers offered")

    warnings: list[str] = []
    lab = [p for p in peers if p.tier == TIER_LAB]
    if not lab:
        warnings.append(
            "no Tier 1 machine in the pool: every group depends on volunteers "
            "being simultaneously present, which D16 exists to avoid"
        )

    p_min = _min_stages(model, peers)
    stages_per_group = max(p_min, PREFERRED_STAGES_MIN)
    if stages_per_group > PREFERRED_STAGES_MAX:
        warnings.append(
            f"{stages_per_group} stages needed to fit {model.name}, above the "
            f"D6 preference of {PREFERRED_STAGES_MAX}; each extra hop costs "
            f"transfer time that no longer hides behind compute"
        )
    if stages_per_group > len(peers):
        raise TopologyError(
            f"{model.name} needs {stages_per_group} stages but only "
            f"{len(peers)} peers are available"
        )

    n_groups = len(peers) // stages_per_group
    if max_groups is not None:
        n_groups = min(n_groups, max_groups)
    if n_groups < 1:
        raise TopologyError("not enough peers to form even one group")
    if lab and n_groups > len(lab):
        n_groups = len(lab)
        warnings.append(
            f"limited to {n_groups} group(s) so each is anchored by a Tier 1 "
            f"machine (D16); more groups would depend on volunteers alone"
        )

    # Anchor each group with a lab machine, then fill by capability so no group
    # is systematically starved.
    laptops = sorted(
        (p for p in peers if p.tier != TIER_LAB),
        key=lambda p: (p.usable_gb, p.tflops),
        reverse=True,
    )
    lab_sorted = sorted(lab, key=lambda p: (p.usable_gb, p.tflops), reverse=True)

    buckets: list[list[Peer]] = [[] for _ in range(n_groups)]
    for g in range(n_groups):
        if g < len(lab_sorted):
            buckets[g].append(lab_sorted[g])
    pool = lab_sorted[n_groups:] + laptops
    gi = 0
    while pool and any(len(b) < stages_per_group for b in buckets):
        if len(buckets[gi % n_groups]) < stages_per_group:
            buckets[gi % n_groups].append(pool.pop(0))
        gi += 1

    groups: list[Group] = []
    for g, members in enumerate(buckets):
        if len(members) < stages_per_group:
            raise TopologyError(
                f"group {g} has {len(members)} of {stages_per_group} stages"
            )
        ordered = _order_by_link(members, links)
        if submitter_id is not None and pinned_first_k > 0:
            sub = next((p for p in ordered if p.node_id == submitter_id), None)
            if sub is not None:
                ordered.remove(sub)
                ordered.insert(0, sub)
        stages = _assign_layers(model, ordered, pinned_first_k if g == 0 else 0)
        hops = [
            links.get((a.node_id, b.node_id), 0.0)
            for a, b in zip(ordered, ordered[1:], strict=False)
        ]
        groups.append(Group(g, stages, min(hops) if hops else 0.0))

    assigned = {s.node_id for grp in groups for s in grp.stages}
    unassigned = tuple(p.node_id for p in peers if p.node_id not in assigned)

    return Plan(
        groups=tuple(groups),
        stages_per_group=stages_per_group,
        unassigned=unassigned,
        activation_bytes=model.activation_bytes(seq_len),
        warnings=tuple(warnings),
    )
