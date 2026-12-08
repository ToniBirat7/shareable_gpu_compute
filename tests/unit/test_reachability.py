"""Per-port reachability, which is what the real pool turned out to need (#34).

Reachability was modelled per **pair**, and the three-machine pool showed why
that is not enough. The measured matrix:

    dials ->    node-a      node-b      node-c
    node-a      -           blocked     open
    node-b      open, 47600 -           open
                 only
    node-c      blocked     blocked     -

`node-b -> node-a` works on 47600 and nowhere else. A pipeline's boundary `j`
binds `base + j`, so that pair is usable at boundary 0 and dead at boundary 1 -
which a pair-level model cannot express. So the link was deliberately *not*
recorded, and a usable link was thrown away to avoid a plan that hangs.

Three states, and the third is the one that keeps an unprobed pool behaving
exactly as it did:

- recorded **open**   -> usable
- recorded **closed** -> not usable
- **never tried**     -> assumed usable, because absence of a measurement is not
  evidence anywhere else in this scheduler either

The two places that read this have to agree. The planner asks whether *either*
end could answer a boundary; `_link_owners` picks which one does. An order the
planner accepted because one end could answer, handed to an owner-picker that
chose the other, is a stage hanging on connect - so both call the same rule.
"""

from __future__ import annotations

import pytest

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.assignments import _link_owners
from daemon.scheduler.topology import (
    Peer,
    Stage,
    boundary_is_workable,
    carries,
)

BASE = 47600


def peer(node_id: str, tier: int = 1, port: int = BASE) -> Peer:
    return Peer(node_id=node_id, tier=tier, vram_free_gb=8.0, tflops=12.7, port=port)


def stage(node_id: str, start: int = 0, end: int = 4) -> Stage:
    return Stage(
        node_id=node_id, layer_start=start, layer_end=end,
        holds_embedding=start == 0, holds_head=False, bytes_required=1,
    )


def report(node_id: str, tier: int = 1, port: int = BASE) -> WorkerReport:
    return WorkerReport(
        node_id=node_id, tier=tier, vram_free_gb=8.0, tflops=12.7,
        host=f"10.0.0.{abs(hash(node_id)) % 200 + 1}", port=port,
    )


# ─────────────────────────── the three states ───────────────────────────


def test_a_pair_nobody_probed_is_assumed_reachable():
    """The rule that keeps every existing pool behaving as it did. Absence of a
    measurement has never been treated as evidence anywhere else here."""
    assert carries({}, "a", "b", BASE) is True
    assert carries(None, "a", "b", BASE) is True


def test_a_port_measured_open_is_usable():
    assert carries({("b", "a"): {BASE: True}}, "b", "a", BASE) is True


def test_a_port_measured_closed_is_not():
    assert carries({("b", "a"): {BASE + 1: False}}, "b", "a", BASE + 1) is False


def test_one_open_port_says_nothing_about_the_others():
    """The subtle half, and the reason `record_port` stores both answers.

    Having measured 47600 open is not evidence that 47601 is closed - nobody
    tried it. If a single open measurement made every other port blocked, then
    recording a link would *lose* information, which is how this model would
    quietly become worse than the pair-level one it replaces.
    """
    ports = {("b", "a"): {BASE: True}}
    assert carries(ports, "b", "a", BASE) is True
    assert carries(ports, "b", "a", BASE + 1) is True, "untried is not blocked"


# ───────────────── the pool that motivated all of this ─────────────────


@pytest.fixture
def real_pool():
    """The measured three-machine matrix, ports and all."""
    return {
        # node-b reaches node-a on 47600 and nowhere else.
        ("node-b", "node-a"): {BASE: True, BASE + 1: False, BASE + 2: False},
        # node-a cannot reach node-b at all, on any port.
        ("node-a", "node-b"): {BASE: False, BASE + 1: False, BASE + 2: False},
    }


def test_the_pair_works_at_boundary_zero_and_not_at_boundary_one(real_pool):
    """The whole issue, in one assertion.

    A pair-level model has one answer for this pair and it is wrong at one of
    the two positions, whichever answer it gives.
    """
    a, b = peer("node-a"), peer("node-b")
    assert boundary_is_workable(a, b, 0, real_pool) is True
    assert boundary_is_workable(a, b, 1, real_pool) is False


def test_the_direction_that_works_is_the_one_that_dials(real_pool):
    """`node-b -> node-a` means node-a answers and node-b dials. Modelling it
    the other way round would place the listener on the machine nobody can
    reach and call the boundary healthy."""
    assert carries(real_pool, "node-b", "node-a", BASE) is True
    assert carries(real_pool, "node-a", "node-b", BASE) is False


def test_a_pair_blocked_both_ways_is_never_workable(real_pool):
    """node-a and node-b at boundary 1: node-a cannot dial node-b on 47601, and
    node-b cannot dial node-a there either. No listener choice helps."""
    a, b = peer("node-a"), peer("node-b")
    assert boundary_is_workable(a, b, 1, real_pool) is False
    assert boundary_is_workable(b, a, 1, real_pool) is False


# ──────────────────── the planner and the owner agree ────────────────────


def test_the_listener_swaps_to_the_end_that_can_be_dialled(real_pool):
    """`_link_owners` picks which end answers, and it has to pick the one the
    other end can actually reach - or an order the planner accepted for a good
    reason becomes a stage hanging on connect."""
    stages = [stage("node-b", 0, 2), stage("node-a", 2, 4)]
    reports = [report("node-b"), report("node-a")]
    owners = _link_owners(stages, reports, {}, real_pool)

    listener, port = owners[0]
    assert stages[listener].node_id == "node-a", (
        "node-a must answer: it is the end node-b can dial"
    )
    assert port == BASE


def test_the_listener_is_left_alone_when_nothing_was_probed():
    """An unprobed pool has to land exactly where it did before per-port
    reachability existed, or this change silently re-plans every deployment."""
    stages = [stage("lab0", 0, 2), stage("lab1", 2, 4)]
    reports = [report("lab0"), report("lab1")]
    with_ports = _link_owners(stages, reports, {}, {})
    without = _link_owners(stages, reports, {})
    assert with_ports == without


def test_a_tier_preference_is_overridden_by_a_blocked_port():
    """D16 says the lab machine answers, because it has an address an
    administrator controls. A measurement that says nobody can reach it on this
    boundary's port is the stronger fact - the preference exists to predict
    reachability, and here reachability has been observed."""
    stages = [stage("lab0", 0, 2), stage("laptop", 2, 4)]
    reports = [report("lab0", tier=1), report("laptop", tier=2)]
    # Nobody can dial the lab machine on the boundary's port; the laptop is fine.
    ports = {("laptop", "lab0"): {BASE: False}}

    listener, port = _link_owners(stages, reports, {}, ports)[0]
    assert stages[listener].node_id == "laptop"
    assert port == BASE


def test_a_boundary_blocked_at_both_ends_keeps_the_tier_choice():
    """There is nothing better to swap to, so swapping would only make the
    reason harder to read in the logs."""
    stages = [stage("lab0", 0, 2), stage("laptop", 2, 4)]
    reports = [report("lab0", tier=1), report("laptop", tier=2)]
    ports = {("laptop", "lab0"): {BASE: False}, ("lab0", "laptop"): {BASE: False}}

    listener, _ = _link_owners(stages, reports, {}, ports)[0]
    assert stages[listener].node_id == "lab0", "the tier preference still decides"


def test_a_machine_on_a_different_base_port_is_measured_at_that_port():
    """`base + j`, where the base is the *listener's*. A pool where one machine
    answers on 48000 and the rest on 47600 would otherwise be probed at ports
    nobody binds."""
    stages = [stage("lab0", 0, 2), stage("odd", 2, 4)]
    reports = [report("lab0", tier=2), report("odd", tier=1, port=48000)]
    # `odd` is Tier 1 so it answers, on 48000 + 0.
    listener, port = _link_owners(stages, reports, {}, {})[0]
    assert stages[listener].node_id == "odd"
    assert port == 48000


# ─────────────────────────── recording it ───────────────────────────


def test_the_registry_keeps_both_answers():
    reg = WorkerRegistry()
    reg.record_port("node-b", "node-a", BASE, ok=True)
    reg.record_port("node-b", "node-a", BASE + 1, ok=False)
    got = reg.ports()
    assert got[("node-b", "node-a")] == {BASE: True, BASE + 1: False}


def test_recording_a_link_with_a_port_records_the_port_too():
    """So the common case - measuring throughput over one port - does not need
    two calls and cannot record one without the other."""
    reg = WorkerRegistry()
    reg.record_link("node-b", "node-a", 25.0, port=BASE)
    assert reg.links()[("node-b", "node-a")] == 25.0
    assert reg.ports()[("node-b", "node-a")] == {BASE: True}


def test_a_link_without_a_port_records_no_port_claim():
    """Every existing caller passes no port, and must not be taken to have
    claimed anything about one."""
    reg = WorkerRegistry()
    reg.record_link("a", "b", 25.0)
    assert reg.ports() == {}


def test_the_ports_map_is_a_copy():
    """`links()` hands out a copy for the same reason: the solver reads this
    while the registry is being written to."""
    reg = WorkerRegistry()
    reg.record_port("a", "b", BASE, ok=True)
    got = reg.ports()
    got[("a", "b")][BASE] = False
    got[("x", "y")] = {1: True}
    assert reg.ports() == {("a", "b"): {BASE: True}}


# ──────────────── what the solver does with it end to end ────────────────


def test_the_solver_avoids_putting_a_pair_at_a_boundary_it_cannot_carry():
    """The payoff, and the case the old model gets wrong.

    Bandwidth deliberately favours `c -> a -> b`, which puts node-a and node-b
    at boundary **1** - where neither can dial the other on 47601. The
    pair-level model has no way to see that and picks it for its throughput;
    with ports recorded the ordering moves them to boundary 0, where node-b can
    dial node-a on 47600.

    The assertion is about `boundary_is_workable`, not about which of the two
    comes first. Order does not decide who answers - `_link_owners` does, and it
    picks the end that can be dialled - so demanding a particular direction here
    would be testing something the planner does not control.
    """
    from daemon.scheduler.topology import _order_by_link

    members = [peer("node-a"), peer("node-b"), peer("node-c")]
    links = {
        ("node-c", "node-a"): 30.0, ("node-a", "node-b"): 30.0,
        ("node-a", "node-c"): 5.0,  ("node-c", "node-b"): 5.0,
        ("node-b", "node-c"): 5.0,  ("node-b", "node-a"): 30.0,
    }
    ports = {
        ("node-b", "node-a"): {BASE: True, BASE + 1: False},
        ("node-a", "node-b"): {BASE: False, BASE + 1: False},
    }

    # Without the port model the fastest order wins and strands the pair.
    old_order = _order_by_link(members, links, {})
    assert [p.node_id for p in old_order] == ["node-c", "node-a", "node-b"]
    assert not boundary_is_workable(old_order[1], old_order[2], 1, ports), (
        "this test only means something if the old ordering really is unusable"
    )

    # With it, every boundary of the chosen order can actually be opened.
    order = _order_by_link(members, links, ports)
    for j, (a, b) in enumerate(zip(order, order[1:], strict=False)):
        assert boundary_is_workable(a, b, j, ports), (
            f"boundary {j} between {a.node_id} and {b.node_id} cannot be opened"
        )


def test_an_unprobed_pool_orders_exactly_as_it_did():
    """The safety property. Every deployment that has never probed a port must
    get the same plan it got before this existed, or the change silently
    re-plans jobs for reasons nobody asked for."""
    from daemon.scheduler.topology import _order_by_link

    members = [peer("node-a"), peer("node-b"), peer("node-c")]
    links = {
        ("node-c", "node-a"): 30.0, ("node-a", "node-b"): 30.0,
        ("node-a", "node-c"): 5.0,  ("node-c", "node-b"): 5.0,
        ("node-b", "node-c"): 5.0,  ("node-b", "node-a"): 30.0,
    }
    assert _order_by_link(members, links, {}) == _order_by_link(members, links, None)
    assert _order_by_link(members, links) == _order_by_link(members, links, {})


def test_planning_a_job_hands_the_planner_the_ports_measured_closed(monkeypatch):
    """`JobQueue` never passed the measured ports to the planner, so every
    boundary was taken to be openable when it ordered a group, and #34 reached
    only `_link_owners`: a stage could be placed across a boundary closed both
    ways and hang on connect (review, 2026-11-08)."""
    from daemon.scheduler import jobs
    from daemon.scheduler.jobs import JobQueue, JobState
    from daemon.scheduler.topology import ModelProfile

    reg = WorkerRegistry()
    for n in ("node-a", "node-b"):
        reg.register(report(n), at=0.0)
        reg.heartbeat(n, at=30.0)
    reg.record_port("node-a", "node-b", BASE, ok=False)
    seen: list[object] = []
    real = jobs.solve

    def spy(*args, **kw):
        seen.append(kw.get("ports"))
        return real(*args, **kw)

    monkeypatch.setattr(jobs, "solve", spy)
    model = ModelProfile(name="m", hidden_size=2048, per_layer_bytes=(int(1e9),) * 4,
                         per_layer_kv_bytes=(0,) * 4, embedding_bytes=0, lm_head_bytes=0)
    q = JobQueue(reg)
    assert q.plan(q.submit("m", model), now=30.0).state is JobState.PLANNED
    assert seen and all(p == reg.ports() for p in seen), seen
