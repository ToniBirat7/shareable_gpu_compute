"""Tests for the G x P topology solver.

Where possible these use numbers measured in the spikes rather than invented
ones, so a regression shows up as a contradiction with reality.
"""

from __future__ import annotations

import pytest

from daemon.scheduler.topology import (
    PREFERRED_STAGES_MAX,
    TIER_LAB,
    ModelProfile,
    Peer,
    TopologyError,
    solve,
    training_bytes_per_param,
)

GB = 1_000_000_000


def uniform_model(layers: int, layer_gb: float, hidden: int = 2048, **kw) -> ModelProfile:
    n = int(layer_gb * GB)
    return ModelProfile(
        name=kw.pop("name", "test-model"),
        hidden_size=hidden,
        per_layer_bytes=tuple([n] * layers),
        per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=kw.pop("embedding_bytes", 0),
        lm_head_bytes=kw.pop("lm_head_bytes", 0),
        **kw,
    )


def pool(n: int, vram: float = 5.5, tier: int = 1, prefix: str = "n") -> list[Peer]:
    return [Peer(f"{prefix}{i}", tier, vram, 12.7) for i in range(n)]


def fast_links(peers: list[Peer], mb_s: float = 25.0) -> dict[tuple[str, str], float]:
    return {
        (a.node_id, b.node_id): mb_s
        for a in peers
        for b in peers
        if a.node_id != b.node_id
    }


# ───────────────────────── basic assignment ─────────────────────────


def test_every_layer_assigned_exactly_once():
    peers = pool(4)
    m = uniform_model(24, 0.5)
    plan = solve(peers, fast_links(peers), m)
    for group in plan.groups:
        covered: list[int] = []
        for s in group.stages:
            covered.extend(range(s.layer_start, s.layer_end))
        assert covered == list(range(24)), "layers must tile the model with no gap or overlap"


def test_stage_count_respects_d6_preference():
    """D6's 4-to-6 is a ceiling, not a range.

    It used to be read as both, and `max(p_min, 4)` forced pipelines deeper than
    they needed to be. D6's revision says the opposite in as many words: prefer
    shorter pipelines and recover scale through more data-parallel groups.
    """
    peers = pool(8)
    plan = solve(peers, fast_links(peers), uniform_model(24, 0.2))
    assert plan.stages_per_group <= PREFERRED_STAGES_MAX


def test_a_model_that_fits_on_one_machine_is_not_split():
    """Every stage past the first buys a boundary transfer nobody wanted, and
    Spike 1 measured those at 1.78 to 3.99 s against 4.10 s of compute. A pool
    of three was refusing a 4.40 GB model that fits on one 12 GB card."""
    peers = [Peer("big", 1, 12.4, 30.0), Peer("a", 2, 6.1, 12.7), Peer("b", 2, 6.1, 12.7)]
    plan = solve(peers, fast_links(peers), uniform_model(36, 0.12))
    assert plan.stages_per_group == 1
    only = plan.groups[0].stages[0]
    assert (only.layer_start, only.layer_end) == (0, 36)
    assert only.holds_embedding and only.holds_head


def test_more_machines_become_more_groups_not_a_deeper_pipeline():
    """The other half of D6's revision: scale comes from G, never from P."""
    small = solve(pool(4, vram=8.0), fast_links(pool(4, vram=8.0)), uniform_model(16, 0.9))
    big = solve(pool(8, vram=8.0), fast_links(pool(8, vram=8.0)), uniform_model(16, 0.9))
    assert big.stages_per_group == small.stages_per_group
    assert big.num_groups > small.num_groups


def test_embedding_and_head_land_on_first_and_last_stages():
    peers = pool(4)
    m = uniform_model(16, 0.5, embedding_bytes=GB // 2, lm_head_bytes=GB // 2)
    plan = solve(peers, fast_links(peers), m)
    stages = plan.groups[0].stages
    assert stages[0].holds_embedding and not stages[0].holds_head
    assert stages[-1].holds_head and not stages[-1].holds_embedding


# ───────────────────────── capacity ─────────────────────────


def test_refuses_when_pool_cannot_hold_the_model():
    peers = pool(4, vram=2.0)
    with pytest.raises(TopologyError, match="offers only"):
        solve(peers, fast_links(peers), uniform_model(24, 1.0))


def test_no_stage_exceeds_its_peers_usable_vram():
    peers = pool(6, vram=4.0)
    plan = solve(peers, fast_links(peers), uniform_model(24, 0.3))
    by_id = {p.node_id: p for p in peers}
    for group in plan.groups:
        for s in group.stages:
            assert s.bytes_required / 1e9 <= by_id[s.node_id].usable_gb


def test_memory_weighted_assignment_favours_larger_peers():
    peers = [
        Peer("big", 1, 12.0, 20.0),
        Peer("small_a", 1, 3.0, 8.0),
        Peer("small_b", 1, 3.0, 8.0),
        Peer("small_c", 1, 3.0, 8.0),
    ]
    # Sized to land between the two: too big for `big` alone, so the model is
    # actually split and the weighting is observable, and small enough that the
    # pool can hold it. With the stage floor gone, a model that fits on one
    # machine is put on one machine and there is nothing to weigh.
    plan = solve(peers, fast_links(peers), uniform_model(24, 0.55))
    layers = {s.node_id: s.num_layers for s in plan.groups[0].stages}
    assert layers["big"] > layers["small_a"], "a peer with 4x the VRAM should hold more layers"


def test_moe_layers_make_stages_uneven_without_breaking_capacity():
    """Per-layer costs are never averaged (D19): an MoE layer is far heavier."""
    per_layer = [GB // 5] * 12
    for i in (3, 7):  # two MoE layers
        per_layer[i] = GB * 2
    m = ModelProfile(
        name="moe",
        hidden_size=2048,
        per_layer_bytes=tuple(per_layer),
        per_layer_kv_bytes=tuple([0] * 12),
        embedding_bytes=0,
        lm_head_bytes=0,
        moe_layer_indices=frozenset({3, 7}),
    )
    peers = pool(4, vram=6.0)
    plan = solve(peers, fast_links(peers), m)
    by_id = {p.node_id: p for p in peers}
    for s in plan.groups[0].stages:
        assert s.bytes_required / 1e9 <= by_id[s.node_id].usable_gb


# ───────────────────────── link awareness (Spike 1) ─────────────────────────


def test_slowest_link_is_reported_per_group():
    peers = pool(4)
    links = fast_links(peers, 25.0)
    links[("n1", "n2")] = 3.0
    links[("n2", "n1")] = 3.0
    plan = solve(peers, links, uniform_model(16, 0.5))
    assert plan.groups[0].slowest_link_mb_s <= 25.0


def test_boundary_time_uses_measured_asymmetric_link():
    """Spike 1 measured 26.6 MB/s one way and 9.8 the other between two laptops."""
    peers = pool(4)
    links = fast_links(peers, 26.6)
    for a in peers:
        for b in peers:
            if a.node_id != b.node_id:
                links[(b.node_id, a.node_id)] = 9.8
    plan = solve(peers, links, uniform_model(16, 0.5, hidden=4096))
    # 2048 x 4096 x 2 bytes = 16.8 MB, doubled for forward + backward
    assert plan.activation_bytes == 2048 * 4096 * 2
    secs = plan.slowest_boundary_seconds()
    assert 2.0 < secs < 5.0, f"expected seconds-scale transfer on real Wi-Fi, got {secs}"


# ───────────────────────── D12 and D16 ─────────────────────────


def test_submitter_keeps_the_first_k_layers():
    peers = pool(4)
    plan = solve(
        peers, fast_links(peers), uniform_model(24, 0.3),
        submitter_id="n2", pinned_first_k=4,
    )
    first = plan.groups[0].stages[0]
    assert first.node_id == "n2"
    assert (first.layer_start, first.layer_end) == (0, 4)


@pytest.mark.parametrize("layers", [16, 24, 30, 36])
@pytest.mark.parametrize("k", [1, 2, 4, 7, 8])
# 0.2 GB a layer fits on one machine; 0.6 does not and forces a split. 0.6 is
# also the heaviest that lets the largest pin here, 8 layers, still fit on the
# 7.5 GB a peer has usable: pinning more than a machine can hold is a legitimate
# refusal and not what this test is about.
@pytest.mark.parametrize("layer_gb", [0.2, 0.6])
def test_pinning_never_loses_layers(layers, k, layer_gb):
    """Regression: pinning fewer layers than the submitter's share dropped them.

    `shares[0]` was lowered to `k` and nothing took up the slack, so a 36-layer
    model planned onto 30 layers and the last six were never executed. The plan
    looked valid, the run would have produced wrong gradients, and nothing would
    have raised.

    Both regimes, because the stage count is no longer floored: one layer weight
    fits on a single machine and the other does not, and the invariant has to
    hold either way.
    """
    peers = pool(4, vram=8.0)
    plan = solve(
        peers, fast_links(peers), uniform_model(layers, layer_gb),
        submitter_id="n2", pinned_first_k=k,
    )
    stages = plan.groups[0].stages
    covered: list[int] = []
    for stage in stages:
        assert stage.num_layers >= 1, "a stage with no layers is not a stage"
        covered.extend(range(stage.layer_start, stage.layer_end))
    assert covered == list(range(layers))

    # D12 asks that layers 0..k sit on the submitter. Holding *more* than that
    # is not a violation, and a single stage holds all of them.
    assert stages[0].num_layers >= k
    if len(stages) > 1:
        assert stages[0].num_layers == k


def test_a_single_stage_satisfies_the_privacy_pin_by_holding_everything():
    """D12 keeps raw-adjacent activations on the submitter's machine. With one
    stage they never leave any machine, so the pin is satisfied rather than
    impossible. This used to raise."""
    peers = [Peer("big", 1, 12.4, 30.0)]
    plan = solve(
        peers, fast_links(peers), uniform_model(24, 0.2),
        submitter_id="big", pinned_first_k=4,
    )
    only = plan.groups[0].stages[0]
    assert only.node_id == "big"
    assert (only.layer_start, only.layer_end) == (0, 24)


def test_pinning_more_layers_than_exist_is_refused():
    peers = pool(4)
    with pytest.raises(TopologyError):
        solve(
            peers, fast_links(peers), uniform_model(8, 0.3),
            submitter_id="n0", pinned_first_k=99,
        )


def test_warns_when_no_tier1_anchor_exists():
    peers = pool(4, tier=2)
    plan = solve(peers, fast_links(peers), uniform_model(16, 0.5))
    assert any("Tier 1" in w for w in plan.warnings)


def test_groups_are_capped_by_available_lab_anchors():
    lab = pool(1, vram=8.0, tier=1, prefix="lab")
    laptops = pool(7, vram=8.0, tier=2, prefix="lap")
    peers = lab + laptops
    plan = solve(peers, fast_links(peers), uniform_model(16, 0.4))
    assert plan.num_groups == 1, "one lab machine anchors at most one group"
    assert any("anchored by a Tier 1" in w for w in plan.warnings)


def test_a_machine_too_small_for_a_group_is_named_at_planning():
    """The dry run's first job, 2026-10-02: a 1.7B LoRA whose group needed
    7.85 GB ran on the anchor alone while a 6 GB laptop sat registered and
    healthy for the whole run, and nothing in the job said why."""
    lab = pool(1, vram=12.0, tier=1, prefix="lab")
    small = pool(1, vram=3.0, tier=2, prefix="small")
    big = pool(1, vram=12.0, tier=2, prefix="big")
    peers = lab + small + big
    plan = solve(peers, fast_links(peers), uniform_model(16, 0.4))
    assert plan.stages_per_group == 1
    told = [w for w in plan.warnings if "cannot hold a group" in w]
    assert len(told) == 1
    assert "small0" in told[0] and "big0" not in told[0] and "lab0" not in told[0]
    assert "2.30 GB" in told[0], "what the machine has, so the gap can be read off"
    assert "recompute" in told[0], "and what a submitter can change"

    asked = solve(peers, fast_links(peers), uniform_model(16, 0.4),
                  recompute="block", loss_chunk=128)
    again = [w for w in asked.warnings if "cannot hold a group" in w]
    assert again and "recompute" not in again[0], "not advice already taken"


def test_a_machine_that_can_join_later_is_not_called_too_small():
    lab = pool(1, vram=12.0, tier=1, prefix="lab")
    laptops = pool(2, vram=12.0, tier=2, prefix="lap")
    peers = lab + laptops
    plan = solve(peers, fast_links(peers), uniform_model(16, 0.4))
    assert plan.unassigned, "the laptops wait for an outer close"
    assert not [w for w in plan.warnings if "cannot hold a group" in w]


def test_two_lab_machines_allow_two_groups():
    lab = pool(2, vram=8.0, tier=1, prefix="lab")
    laptops = pool(6, vram=8.0, tier=2, prefix="lap")
    peers = lab + laptops
    plan = solve(peers, fast_links(peers), uniform_model(16, 0.4))
    assert plan.num_groups == 2
    for group in plan.groups:
        assert any(s.node_id.startswith("lab") for s in group.stages)


# ───────────────────────── tied embeddings (D19) ─────────────────────────


def test_tied_embeddings_are_replicated_and_charged_for():
    """The base is frozen under D2, so replication is safe. It is not free."""
    peers = pool(4, vram=6.0)
    m = uniform_model(16, 0.2, embedding_bytes=GB, lm_head_bytes=0, tie_word_embeddings=True)
    plan = solve(peers, fast_links(peers), m)
    stages = plan.groups[0].stages
    layer_cost = sum(m.per_layer_bytes[stages[-1].layer_start:stages[-1].layer_end])
    assert stages[-1].bytes_required >= layer_cost + m.embedding_bytes


# ───────────────────────── refusal, not guessing ─────────────────────────


def test_empty_pool_is_refused():
    with pytest.raises(TopologyError, match="no peers"):
        solve([], {}, uniform_model(8, 0.1))


def test_too_few_peers_for_required_stages_is_refused():
    peers = pool(2, vram=1.0)
    with pytest.raises(TopologyError):
        solve(peers, fast_links(peers), uniform_model(24, 1.0))


def test_the_anchor_takes_the_interior_so_two_volunteers_never_face_each_other():
    """D16 from the transport side, applied to ordering rather than per link.

    `_link_owners` gives a boundary to a Tier 1 machine only when one is
    adjacent, so an anchor parked at an end of the pipeline answers one boundary
    instead of two and leaves the other joining two volunteer laptops. That is
    the case the real pool hit: node A was asked to answer on a port its own
    firewall dropped, while the anchor everyone could dial sat at stage 0 with
    nothing to do.
    """
    peers = [Peer("anchor", 1, 12.0, 30.0), Peer("lap_a", 2, 6.0, 12.7),
             Peer("lap_b", 2, 6.0, 12.7)]
    model = uniform_model(9, 2.0)

    plan = solve(peers, {}, model)

    stages = plan.groups[0].stages
    assert len(stages) == 3
    assert stages[1].node_id == "anchor", [s.node_id for s in stages]
    tiers = {p.node_id: p.tier for p in peers}
    assert not [
        (a.node_id, b.node_id)
        for a, b in zip(stages, stages[1:], strict=False)
        if tiers[a.node_id] != 1 and tiers[b.node_id] != 1
    ]


def test_an_unavoidable_volunteer_boundary_is_still_allowed():
    """A preference, not a precondition: one anchor cannot cover four stages."""
    peers = [Peer("anchor", 1, 6.0, 30.0)] + pool(3, vram=6.0, tier=2, prefix="lap")
    model = uniform_model(8, 2.0)

    plan = solve(peers, {}, model)

    stages = plan.groups[0].stages
    assert len(stages) == 4
    assert stages[0].node_id != "anchor"  # still pulled off the end


def test_the_vocabulary_comes_off_a_stage_budget_before_layers_are_dealt():
    """The ends pay for the embedding and the head, so weight them accordingly.

    Dealing layers by raw `usable_gb` and only then adding the vocabulary charges
    the two end stages for something the weighting never saw, and hands the most
    layers to the stages that can least afford them. This pool holds the model
    comfortably in total; before the fix the last stage came out over its own
    budget and the whole plan was refused.
    """
    big, small = Peer("big", 1, 12.0, 30.0), Peer("small", 2, 6.0, 12.7)
    vocab = 2 * GB
    model = uniform_model(24, 0.45, embedding_bytes=vocab, lm_head_bytes=0,
                          tie_word_embeddings=True)

    plan = solve([big, small], {}, model)

    stages = plan.groups[0].stages
    assert len(stages) == 2
    for s, p in zip(stages, [big, small], strict=True):
        assert s.bytes_required / GB <= p.usable_gb, (
            f"{s.node_id} over budget: {s.bytes_required/GB:.2f} > {p.usable_gb:.2f}"
        )
    # The end carrying the tied vocabulary gets fewer layers than raw capacity
    # alone would give it: 6.0/18.0 of 24 is 8, and it must come out under that.
    assert stages[1].num_layers < 8, stages[1].num_layers


def test_a_first_stage_is_charged_for_every_microbatch_1f1b_keeps_alive():
    """Stage i of P holds P-i micro-batches at the deepest point of the schedule.

    Their activations are what the backward pass reads, so none of them can be
    freed until it runs. Charging one micro-batch understated a first stage by a
    factor of P, and it is the first stage that holds the most.
    """
    model = uniform_model(12, 0.8, activation_bytes_per_token=1_000_000)
    peers = [Peer("a", 1, 8.0, 20.0), Peer("b", 1, 8.0, 20.0)]

    one = solve(peers, {}, model, batch=1, seq_len=100, microbatches=1)
    four = solve(peers, {}, model, batch=1, seq_len=100, microbatches=4)

    first_one = one.groups[0].stages[0]
    first_four = four.groups[0].stages[0]
    assert first_four.bytes_required > first_one.bytes_required
    # Two stages, so the first holds two micro-batches however many there are.
    extra = first_four.bytes_required - first_one.bytes_required
    assert extra == first_one.num_layers * 1_000_000 * 100


def test_only_the_last_stage_pays_for_the_logits():
    """`tokens x vocab` is the largest single tensor in the run, and it is
    materialised exactly once, by whoever runs the epilogue."""
    model = uniform_model(12, 0.8, logit_bytes_per_token=2_000_000)
    peers = [Peer("a", 1, 8.0, 20.0), Peer("b", 1, 8.0, 20.0)]

    plan = solve(peers, {}, model, batch=1, seq_len=100, microbatches=1)
    first, last = plan.groups[0].stages[0], plan.groups[0].stages[-1]

    bare = solve(peers, {}, uniform_model(12, 0.8), batch=1, seq_len=100)
    assert first.bytes_required == bare.groups[0].stages[0].bytes_required
    assert last.bytes_required - bare.groups[0].stages[-1].bytes_required == 2_000_000 * 100


def test_two_peers_that_cannot_reach_each_other_are_never_put_side_by_side():
    """A boundary nobody can open is not a slow boundary, it is a hung stage.

    On the real pool node-a cannot reach node-b in either usable direction, so
    every arrangement with them adjacent is dead however the tiers are labelled.
    Only the anchor sits between them, and only measurement can say so: tier is
    a proxy for having a reachable address, not the fact itself.
    """
    peers = [Peer("anchor", 1, 12.0, 30.0), Peer("x", 1, 6.0, 12.7), Peer("y", 1, 6.0, 12.7)]
    # x and y each reach the anchor; nothing reaches x or y, and they never
    # reach each other.
    links = {("x", "anchor"): 20.0, ("y", "anchor"): 20.0}
    model = uniform_model(9, 2.0)

    stages = solve(peers, links, model).groups[0].stages

    assert len(stages) == 3
    assert stages[1].node_id == "anchor", [s.node_id for s in stages]


def test_an_unmeasured_pool_orders_exactly_as_it_did_before():
    """Absence of a measurement is not evidence of unreachability.

    With nothing measured every arrangement scores the same on reachability and
    the anchor-placement rule decides, so adding reachability changed no plan
    that was already being made.
    """
    peers = [Peer("anchor", 1, 12.0, 30.0), Peer("lap_a", 2, 6.0, 12.7),
             Peer("lap_b", 2, 6.0, 12.7)]
    model = uniform_model(9, 2.0)

    assert solve(peers, {}, model).groups[0].stages[1].node_id == "anchor"


# ───────────────── full-weight sizing (D21) ─────────────────


def test_a_lora_plan_charges_nothing_for_training():
    """The term has to be invisible to every job that existed before it.

    D2 freezes the base, so the only gradients and moments in a LoRA run belong
    to the adapters - a fraction of a percent of the weights, and already inside
    the fitted activation coefficients.
    """
    assert training_bytes_per_param("lora", "adamw", 2.0) == 0.0
    assert training_bytes_per_param("lora", "adamw8bit", 2.0) == 0.0

    peers, model = pool(4, vram=6.0), uniform_model(8, 1.0)
    links = fast_links(peers)
    before = solve(peers, links, model).groups[0].stages[0].bytes_required
    after = solve(peers, links, model, mode="lora").groups[0].stages[0].bytes_required
    assert before == after


def test_a_full_weight_stage_pays_for_gradients_and_moments():
    """A gradient the size of the parameter, plus Adam's two moments.

    **Not the weight itself** - `per_layer_bytes` already charges that, and
    counting it twice over-sizes a bf16 stage by a third.
    """
    assert training_bytes_per_param("pretrain", "adamw8bit", 2.0) == 4.0
    assert training_bytes_per_param("pretrain", "adamw", 2.0) == 6.0
    assert training_bytes_per_param("pretrain", "adamw", 4.0) == 12.0


def test_eight_bit_moments_are_what_make_a_stage_fit():
    """The whole reason `adamw8bit` is refused rather than downgraded: it is the
    difference between a plan the pool can hold and one it cannot."""
    peers = pool(2, vram=6.0)
    links = fast_links(peers)
    # 3.2 GB of weights at 2 bytes a parameter is 1.6e9 parameters. 8-bit
    # moments add 4 bytes each for 9.6 GB in total, which two 6 GB cards hold
    # (10.6 GB usable after headroom); plain AdamW adds 6, for 12.8 GB.
    model = uniform_model(4, 0.8, weight_bytes_per_param=2.0)

    cheap = solve(peers, links, model, mode="pretrain", optimizer="adamw8bit")
    charged = sum(s.bytes_required for s in cheap.groups[0].stages)
    assert charged > 2.5 * model.total_bytes(), charged

    with pytest.raises(TopologyError):
        solve(peers, links, model, mode="pretrain", optimizer="adamw")


def test_a_profile_with_no_parameter_size_charges_nothing():
    """`weight_bytes_per_param` is zero on a hand-built profile, which is the
    same "not modelled" convention the activation fields use. A term that
    guessed instead would put every test fixture on a different plan."""
    peers = pool(4, vram=6.0)
    links = fast_links(peers)
    model = uniform_model(8, 1.0)
    assert model.weight_bytes_per_param == 0.0
    assert model.trainable_params(0, 8, embedding=True, head=True) == 0
    plain = solve(peers, links, model)
    trained = solve(peers, links, model, mode="pretrain")
    assert plain.groups[0].stages[0].bytes_required == \
        trained.groups[0].stages[0].bytes_required


def test_a_tied_head_is_charged_once():
    """A tied head *is* the embedding. `named_parameters` de-duplicates shared
    tensors, so the stage at the other end neither trains nor writes it, and
    charging both would size two machines for one tensor."""
    model = uniform_model(
        4, 1.0, weight_bytes_per_param=2.0,
        embedding_bytes=200 * 1_000_000, lm_head_bytes=0,
        tie_word_embeddings=True,
    )
    one = model.trainable_params(0, 4, embedding=True, head=True)
    just_blocks = model.params_between(0, 4)
    assert one == just_blocks + 100_000_000

    untied = uniform_model(
        4, 1.0, weight_bytes_per_param=2.0,
        embedding_bytes=200 * 1_000_000, lm_head_bytes=200 * 1_000_000,
        tie_word_embeddings=False,
    )
    assert untied.trainable_params(0, 4, embedding=True, head=True) == \
        just_blocks + 200_000_000


def test_a_tied_head_split_from_its_embedding_is_trained_at_both_ends():
    """Split across machines, the stage holding the head unties it and trains a
    copy of its own, so its gradient and moments are that stage's to hold (T3).
    Charging it nothing sized the last machine for a frozen head."""
    model = uniform_model(
        4, 1.0, weight_bytes_per_param=2.0,
        embedding_bytes=200 * 1_000_000, lm_head_bytes=0,
        tie_word_embeddings=True,
    )
    blocks = model.params_between(2, 4)
    assert model.trainable_params(2, 4, embedding=False, head=True) == blocks + 100_000_000
    assert model.trainable_params(0, 2, embedding=True, head=False) == \
        model.params_between(0, 2) + 100_000_000


def test_the_depth_search_starts_from_what_training_costs():
    """`_min_stages` picks the shallowest pipeline the *weights* fit in. A
    full-weight run needs more, and a search that started too shallow would
    refuse every arrangement it tried with a message about a pool that is too
    small."""
    peers = pool(4, vram=6.0)
    links = fast_links(peers)
    # 4 GB of weights fits one card; the same run with gradients and 8-bit
    # moments is 12 GB and needs two.
    model = uniform_model(8, 0.5, weight_bytes_per_param=2.0)

    lora = solve(peers, links, model)
    full = solve(peers, links, model, mode="pretrain", optimizer="adamw8bit")
    assert lora.stages_per_group == 1
    assert full.stages_per_group > lora.stages_per_group


def test_a_deeper_plan_says_what_actually_refused_the_shallower_one():
    """It used to blame pinning unconditionally - "because pinning 0 layers to
    the submitter does not fit any shallower arrangement" - which is not a
    sentence about anything, and it sent an operator looking at a feature that
    was not in use while the real answer was 50 MB of per-card memory.

    That 50 MB decides the topology: one more stage per group is one fewer
    group, and below two groups there is no outer sync at all. On the live pool
    it was the whole difference between `batch: 3` and `batch: 4` at 360M.
    """
    model = uniform_model(layers=8, layer_gb=1.8, name="wide")

    peers = [
        Peer(node_id=f"n{i}", tier=TIER_LAB, vram_free_gb=6.0, tflops=10.0)
        for i in range(4)
    ]
    links = {(a.node_id, b.node_id): 25.0 for a in peers for b in peers if a is not b}

    plan = solve(peers, links, model, seq_len=256)
    deeper = [w for w in plan.warnings if "rather than the" in w]
    if not deeper:
        pytest.skip("this pool fitted the model at p_min; nothing to explain")

    why = deeper[0]
    assert "pinning 0 layers" not in why, "still blaming a feature nobody used"
    assert "usable" in why or "GB" in why, f"no measurement in the reason: {why}"
    assert "no outer sync" in why, "the consequence of being deeper is not stated"


def _this_pool() -> list[Peer]:
    """node-c (RTX 5070, 12 GB) and node-a (RTX 3060, 6 GB), as they report."""
    return [Peer("node-c", TIER_LAB, 11.8, 30.9), Peer("node-a", TIER_LAB, 5.4, 12.7)]


def _qwen14b() -> ModelProfile:
    import json
    from pathlib import Path

    from daemon.models.profiler import profile_config

    cfg = json.loads((Path(__file__).parents[1] / "fixtures/configs/qwen2.5-14b.json").read_text())
    return profile_config(cfg, name="Qwen2.5-14B", dtype="nf4", seq_len=512)


def test_a_generation_stage_is_sized_for_inference_not_for_training():
    """Nothing is stored for a backward pass and the logits are compute precision
    only. Sized as training, the Qwen2.5-7B nf4 split on this pool planned 9.44
    and 4.77 GB and used 4.04 and 1.91 (2026-09-28), which refuses models the
    pool can serve."""
    import json
    from pathlib import Path

    from daemon.models.profiler import profile_config

    cfg = json.loads((Path(__file__).parents[1] / "fixtures/configs/qwen2.5-7b.json").read_text())
    model = profile_config(cfg, name="Qwen2.5-7B", dtype="nf4", seq_len=512)
    peers = _this_pool()
    gen = solve(peers, fast_links(peers, 10.0), model, seq_len=512, batch=1, mode="generate")
    planned = sum(s.bytes_required for g in gen.groups for s in g.stages) / GB
    assert abs(planned - (4.04 + 1.91)) / (4.04 + 1.91) < 0.10, planned
    train = solve(peers, fast_links(peers, 10.0), model, seq_len=512, batch=1, mode="lora")
    assert planned < sum(s.bytes_required for g in train.groups for s in g.stages) / GB


def test_every_conversation_a_served_model_holds_is_charged_its_cache():
    """`batch` conversations at once is `batch` key-value caches on every stage
    (Q3). The profile carries one conversation's; a plan that charged only that
    would hand eight slots to a card sized for one."""
    import json
    from pathlib import Path

    from daemon.models.profiler import profile_config

    cfg = json.loads((Path(__file__).parents[1] / "fixtures/configs/qwen2.5-7b.json").read_text())
    model = profile_config(cfg, name="Qwen2.5-7B", dtype="nf4", seq_len=512)
    peers = _this_pool()

    def planned(batch: int) -> float:
        plan = solve(peers, fast_links(peers, 10.0), model, seq_len=512, batch=batch,
                     mode="generate")
        return sum(s.bytes_required for g in plan.groups for s in g.stages)

    one_cache = sum(model.per_layer_kv_bytes)
    # Eight against one: seven more caches, and seven more tokens in a step.
    # Not seven more sequences of activations and logits: a pass is one prompt
    # or one token each, and charging eight sequences refused this very plan.
    more = planned(8) - planned(1)
    assert 7 * one_cache < more < 8 * one_cache
    assert sum(model.per_layer_kv_bytes) == one_cache, "the caller's profile is not changed"


def test_a_loss_chunk_is_counted_where_the_plan_is_checked_too():
    """The share was weighted with the chunked logits and then checked against
    the whole vocabulary's: 14B's last stage was charged 152,064 logits per token
    it would never allocate, and a pool that holds the model refused it."""
    peers = _this_pool()
    plan = solve(peers, fast_links(peers, 10.0), _qwen14b(), seq_len=512, batch=2,
                 recompute="block", loss_chunk=128)
    (group,) = plan.groups
    assert len(group.stages) == 2


def test_a_stage_over_its_card_hands_layers_to_one_with_room():
    """Proportional shares are a first guess. When one stage is over and another
    has room, moving layers is cheaper than refusing the job."""
    peers = _this_pool()
    plan = solve(peers, fast_links(peers, 10.0), _qwen14b(), seq_len=1024, batch=2,
                 recompute="block", loss_chunk=128)
    by_node = {s.node_id: s for s in plan.groups[0].stages}
    for p in peers:
        assert by_node[p.node_id].bytes_required / GB <= p.usable_gb


def test_a_group_of_one_stage_has_no_link_to_be_unmeasured():
    """The pilot's job, two groups of one stage, said all week that some links had
    never been measured and its boundary time was unknown. It has no boundary."""
    import math

    from daemon.scheduler.topology import Group, Plan, Stage

    def stage(node, lo, hi):
        return Stage(node, lo, hi, holds_embedding=lo == 0, holds_head=hi == 24, bytes_required=1)

    one = Plan(groups=(Group(0, (stage("c", 0, 24),), 0.0), Group(1, (stage("a", 0, 24),), 0.0)),
               stages_per_group=1, unassigned=(), activation_bytes=2_000_000)
    assert not one.has_unmeasured_links
    assert one.slowest_boundary_seconds() == 0.0

    two = Plan(groups=(Group(0, (stage("c", 0, 12), stage("a", 12, 24)), 0.0),),
               stages_per_group=2, unassigned=(), activation_bytes=2_000_000)
    assert two.has_unmeasured_links
    assert math.isinf(two.slowest_boundary_seconds())



def test_a_pinned_plan_with_a_machine_that_holds_no_layer_is_refused_not_crashed():
    """Dividing by a stage's capacity of zero raised `ZeroDivisionError` past
    the depth search: the submission failed with a 500, and the job, left
    queued, raised on every dispatcher pass after it (review, 2026-11-08)."""
    peers = [Peer("s", 1, 8.0, 12.7), Peer("l1", 2, 4.0, 12.7), Peer("l2", 2, 4.0, 12.7),
             Peer("l3", 2, 4.0, 12.7), Peer("t", 2, 1.0, 12.7)]
    model = uniform_model(12, 1.4, lm_head_bytes=int(0.5 * GB))
    try:
        plan = solve(peers, fast_links(peers), model, submitter_id="s", pinned_first_k=1)
    except TopologyError:
        return
    assert sum(st.layer_end - st.layer_start for st in plan.groups[0].stages) == 12


def test_machines_that_cannot_hold_a_layer_do_not_sink_a_plan_that_fits():
    """Every machine was packed into some group, so two cards that cannot
    hold one layer made a pool that fits the job on two good machines refuse
    it at every depth (review, 2026-11-08)."""
    good = [Peer("a", 1, 8.0, 12.7), Peer("b", 1, 8.0, 12.7)]
    weak = [Peer("c", 1, 1.0, 12.7), Peer("d", 1, 1.0, 12.7)]
    model = uniform_model(12, 1.0)
    alone = solve(good, fast_links(good), model)
    peers = good + weak
    plan = solve(peers, fast_links(peers), model)
    assert {s.node_id for g in plan.groups for s in g.stages} == {"a", "b"}
    assert plan.stages_per_group == alone.stages_per_group


def test_the_pin_goes_where_the_submitter_is():
    """It went on group 0's first machine: here machine A held the first two
    layers and the submitter, in group 1, held none pinned (review,
    2026-11-08)."""
    peers = [Peer("A", 1, 10.0, 12.7), Peer("B", 1, 9.0, 12.7), Peer("C", 1, 8.0, 12.7),
             Peer("S", 1, 7.0, 12.7)]
    plan = solve(peers, fast_links(peers), uniform_model(8, 1.0),
                 submitter_id="S", pinned_first_k=2)
    for g in plan.groups:
        first = g.stages[0]
        if first.node_id == "S":
            assert (first.layer_start, first.layer_end) == (0, 2)
        else:
            assert "S" not in {s.node_id for s in g.stages}
    assert "S" in {s.node_id for g in plan.groups for s in g.stages}


def test_the_boundary_time_shown_is_for_a_micro_batch():
    """Sized at batch 1 and two bytes, it was two to four times too short for
    a batch of four or a float32 job (review, 2026-11-08)."""
    peers = pool(2, vram=4.0)
    m = uniform_model(16, 0.4)
    one = solve(peers, fast_links(peers), m, seq_len=512, batch=1)
    four = solve(peers, fast_links(peers), m, seq_len=512, batch=4)
    assert four.activation_bytes == 4 * one.activation_bytes


# ───────────────────────── the boundary frame ─────────────────────────


def test_a_micro_batch_too_big_for_one_frame_is_not_split_across_machines():
    """One micro-batch crosses a boundary as one frame, and a frame past the
    wire's bound is refused by the sender's writer thread while the receiver
    waits in `recv` for good (D80). 7B to 40B is hidden 4096 to 8192, so batch 4
    at 4,096 tokens and hidden 8192 is 268 MB: D21's own jobs, planned and hung."""
    model = uniform_model(24, 0.5, hidden=8192)
    peers = pool(2, vram=8.0)
    with pytest.raises(TopologyError) as refused:
        solve(peers, fast_links(peers), model, seq_len=4096, batch=4)
    assert refused.value.code == "job-frame-too-large"
    assert refused.value.fields["batch"] == "3", refused.value.fields
    assert refused.value.fields["size"] == "256.1 MB", "just past the bound reads as at it"
    plan = solve(peers, fast_links(peers), model, seq_len=4096, batch=3)
    assert plan.stages_per_group == 2


def test_a_micro_batch_on_one_machine_crosses_no_boundary():
    """One stage sends nothing, so the frame bound is no reason to refuse it."""
    model = uniform_model(24, 0.5, hidden=8192)
    plan = solve([Peer("big", TIER_LAB, 16.0, 30.0)], {}, model, seq_len=4096, batch=4)
    assert plan.stages_per_group == 1


def test_a_long_prompt_is_not_refused_for_the_frame():
    """A prompt goes down the pipe in chunks of 2,048 tokens (I8b), so a long
    context is no larger a frame than a short one."""
    model = uniform_model(24, 0.5, hidden=8192)
    peers = pool(2, vram=8.0)
    plan = solve(peers, fast_links(peers), model, seq_len=32768, batch=1, mode="generate")
    assert plan.stages_per_group == 2


def test_a_served_context_is_charged_for_the_chunk_and_the_row_it_computes():
    """A prompt goes down the pipe 2,048 tokens at a time (I8b) and the head runs
    over each row's last position only, so neither the activations nor the
    logits grow with the context. Charged for all of it, Qwen2.5-0.5B serving
    16,384 tokens asked 6.29 GB of a stage and was refused on a pool that holds
    it (live, 2026-11-09): 151,936 logits a token for 16,386 tokens."""
    import json
    from pathlib import Path

    from daemon.models.profiler import profile_config

    cfg = json.loads((Path(__file__).parents[1] / "fixtures/configs/qwen2.5-7b.json").read_text())

    def served(seq_len: int, batch: int = 1) -> tuple[int, ModelProfile]:
        model = profile_config(cfg, name="Qwen2.5-7B", dtype="nf4", seq_len=seq_len)
        plan = solve([Peer("big", TIER_LAB, 40.0, 30.0)], {}, model, seq_len=seq_len,
                     batch=batch, mode="generate")
        (stage,) = plan.groups[0].stages
        return stage.bytes_required, model

    need, model = served(32_768)
    caches = sum(model.per_layer_kv_bytes)
    beyond = need - (model.total_bytes() - caches) - caches
    logit = model.logit_inference_bytes_per_token or model.logit_bytes_per_token
    assert beyond == model.activation_bytes_per_token * 2048 + logit, (beyond, logit)
    # Eight conversations decode a token each: eight rows of logits.
    need8, model8 = served(32_768, batch=8)
    beyond8 = need8 - model8.total_bytes() - 7 * sum(model8.per_layer_kv_bytes)
    assert beyond8 == model8.activation_bytes_per_token * 2048 + 8 * logit, beyond8


def test_a_stage_no_machine_can_hold_is_not_said_as_a_pool_too_small():
    """The pool held more than the model in all, and the last stage alone, with
    its logits, was larger than any machine: refused as "needs 8.4 GB of GPU
    memory, and 8.8 GB is free across the 2 machines" (live, 2026-11-09), a
    sentence that contradicts its own refusal."""
    import daemon.problems as problems

    model = uniform_model(24, 0.1, logit_bytes_per_token=4_000_000)
    peers = pool(2, vram=4.2)
    with pytest.raises(TopologyError) as refused:
        solve(peers, fast_links(peers), model, seq_len=1000, batch=1)
    exc = refused.value
    assert exc.code == "job-stage-too-large", (exc.code, str(exc))
    said = problems.say(exc.code, **exc.fields)
    need = float(exc.fields["need"].split()[0])
    have = float(exc.fields["have"].split()[0])
    assert need > have, said["sentence"]
