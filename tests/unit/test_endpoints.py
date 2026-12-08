"""Wire + Wi-Fi: what a worker advertises, the order a peer tries it, and islands.

Pure policy, no sockets. `test_paths.py` covers what happens when the list is
dialled; this covers which list is built, which is the half that decides whether
a cable plugged in beside Wi-Fi carries anything at all.
"""

from __future__ import annotations

import pytest

from daemon.net.endpoints import (
    Endpoint,
    dial_candidates,
    dial_spec,
    parse_endpoints,
)
from daemon.node.workers import LinkPath, WorkerRegistry, WorkerReport, wired_islands
from daemon.scheduler.topology import WIRED_MB_S, ModelProfile, Peer, solve

GB = 1_000_000_000

CABLE = Endpoint("fe80::1c2d:3e4f:5a6b:7c8d", "wired", "enp3s0", 1000)
CABLE_V4 = Endpoint("10.42.0.2", "wired", "enp3s0", 1000)
AIR = Endpoint("192.168.1.23", "wireless", "wlp4s0")
TAILNET = Endpoint("100.101.102.103", "tunnel", "tailscale0")


# ───────────────────────── advertising ─────────────────────────


def test_a_worker_advertisement_is_validated_whole():
    eps = parse_endpoints([
        {"addr": "fe80::1", "kind": "wired", "iface": "enp3s0", "mbps": 1000},
        {"addr": "192.168.1.23", "kind": "wireless", "iface": "wlp4s0"},
    ])
    assert [e.kind for e in eps] == ["wired", "wireless"]
    assert eps[0].link_local and not eps[1].link_local


@pytest.mark.parametrize("bad", [
    {"addr": "fe80::1%3", "kind": "wired"},     # a zone is the dialler's business
    {"addr": "not-an-ip", "kind": "wired"},
    {"addr": "127.0.0.1", "kind": "wired"},     # nobody else can reach loopback
    {"addr": "10.0.0.1", "kind": "ethernet"},   # an unknown kind is a bug, not a guess
])
def test_a_malformed_endpoint_refuses_the_whole_list(bad):
    with pytest.raises(ValueError):
        parse_endpoints([bad])


def test_too_many_endpoints_is_a_worker_advertising_its_docker_bridges():
    with pytest.raises(ValueError, match="at most"):
        parse_endpoints([{"addr": f"10.0.{i}.1", "kind": "other"} for i in range(17)])


# ───────────────────────── ordering ─────────────────────────


def test_the_cable_comes_before_the_air():
    c = dial_candidates((AIR, CABLE), host="192.168.1.23", port=47600)
    assert [x.addr for x in c] == [CABLE.addr, AIR.addr]
    assert c[0].link_local and c[0].kind == "wired"


def test_link_local_on_the_cable_comes_before_a_routed_address_on_it():
    """A bare cable between two laptops has only link-local; on a switch with
    DHCP both work, and link-local needs nothing to have gone right first."""
    c = dial_candidates((CABLE_V4, CABLE, AIR), host=AIR.addr, port=1)
    assert [x.addr for x in c][:2] == [CABLE.addr, CABLE_V4.addr]


def test_the_address_that_always_worked_is_kept_before_the_other_direct_ones():
    """`host` routes to the orchestrator, which is what every link used until
    now, so among direct addresses it is tried first."""
    other = Endpoint("10.0.0.9", "other", "eth9")
    c = dial_candidates((other, AIR), host=AIR.addr, port=1)
    assert [x.addr for x in c] == [AIR.addr, other.addr]


def test_a_peer_on_the_same_wifi_is_reached_directly_before_the_tunnel():
    """D101 (D43): node-b's host was its tailnet address, so a pipeline between
    two laptops on one Wi-Fi ran through WireGuard over the same radio, 47 Mbps
    against 152 direct. A tunnel is tried last, even when it is the host."""
    c = dial_candidates((AIR, TAILNET), host=TAILNET.addr, port=1)
    assert [x.addr for x in c] == [AIR.addr, TAILNET.addr]


def test_a_path_measured_while_the_cable_was_down_does_not_outrank_it():
    """D103 (D43): after a cable was cut and plugged back, the tunnel a probe
    had measured meanwhile came first, and the next pipeline ran at 47 Mbps
    beside a 915 Mbps cable."""
    c = dial_candidates((CABLE, AIR, TAILNET), host=AIR.addr, port=1, measured_addr=TAILNET.addr)
    assert [x.addr for x in c] == [CABLE.addr, AIR.addr, TAILNET.addr]
    c = dial_candidates((CABLE, AIR), host=AIR.addr, port=1, measured_addr=AIR.addr)
    assert [x.addr for x in c] == [CABLE.addr, AIR.addr]


def test_a_measured_path_is_tried_first_among_its_own_kind():
    """Measured beats inferred, but only between paths of one kind."""
    c = dial_candidates((CABLE, CABLE_V4, AIR), host=AIR.addr, port=1, measured_addr=CABLE_V4.addr)
    assert [x.addr for x in c] == [CABLE_V4.addr, CABLE.addr, AIR.addr]
    second = Endpoint("192.168.1.24", "wireless", "wlp5s0")
    c = dial_candidates((AIR, second), host=AIR.addr, port=1, measured_addr=second.addr)
    assert [x.addr for x in c] == [second.addr, AIR.addr]


def test_an_old_worker_with_no_endpoints_gets_exactly_what_it_always_did():
    c = dial_candidates((), host="10.0.0.5", port=47600)
    assert [(x.addr, x.kind) for x in c] == [("10.0.0.5", "route")]
    assert dial_spec(c) == "10.0.0.5:47600"


def test_the_legacy_dial_string_never_carries_a_zoneless_link_local():
    """An old worker reading `dial` cannot add a zone, so fe80 there is a
    string that looks dialable and is not."""
    c = dial_candidates((CABLE, AIR), host=AIR.addr, port=47600)
    assert dial_spec(c) == "192.168.1.23:47600"


def test_the_legacy_dial_string_for_ipv6_is_what_the_old_trainer_splits():
    c = dial_candidates((), host="2001:db8::5", port=47600)
    assert dial_spec(c) == "2001:db8::5:47600"


def test_duplicates_are_tried_once():
    c = dial_candidates((AIR, AIR), host=AIR.addr, port=1)
    assert len(c) == 1


# ───────────────────────── measuring ─────────────────────────


def _registry(*reports: WorkerReport) -> WorkerRegistry:
    r = WorkerRegistry()
    for rep in reports:
        r.register(rep, at=0.0)
    return r


def test_probe_targets_skip_busy_machines_and_fresh_measurements():
    r = _registry(*(WorkerReport(n, 2, 6.0, endpoints=(AIR,)) for n in ("a", "b", "c", "d")))
    assert {t.node_id for t in r.probe_targets("a", now=1.0)} == {"b", "c", "d"}
    r.record_link("a", "b", 110.0, via_addr=CABLE.addr, via_kind="wired", at=1.0)
    targets = {t.node_id for t in r.probe_targets("a", busy={"c"}, now=2.0)}
    assert targets == {"d"}
    # Stale again after the window, because a cable can be unplugged.
    for n in ("a", "b", "c", "d"):
        r.heartbeat(n, at=600.0)
    assert "b" in {t.node_id for t in r.probe_targets("a", now=602.0)}


def test_a_measurement_remembers_which_address_carried_it():
    r = _registry(WorkerReport("a", 2, 6.0), WorkerReport("b", 2, 6.0))
    r.record_link("a", "b", 112.0, via_addr=CABLE.addr, via_kind="wired", at=0.0)
    p = r.path("a", "b")
    assert p is not None and (p.addr, p.kind, p.mb_s) == (CABLE.addr, "wired", 112.0)


def test_islands_are_the_machines_a_cable_joins():
    paths = {
        ("a", "b"): LinkPath(CABLE.addr, "wired", 110.0, 0.0),
        ("c", "b"): LinkPath(CABLE.addr, "wired", 108.0, 0.0),
        ("d", "e"): LinkPath("fe80::9", "wired", 280.0, 0.0),
        ("a", "d"): LinkPath(AIR.addr, "wireless", 20.0, 0.0),
    }
    assert wired_islands(paths) == [["a", "b", "c"], ["d", "e"]]


# ───────────────────────── planning ─────────────────────────


def _model(layers: int, layer_gb: float) -> ModelProfile:
    n = int(layer_gb * GB)
    return ModelProfile(
        name="m", hidden_size=2048, per_layer_bytes=tuple([n] * layers),
        per_layer_kv_bytes=tuple([0] * layers), embedding_bytes=0, lm_head_bytes=0,
    )


def _links(pairs: dict[tuple[str, str], float], ids: list[str], air: float) -> dict:
    out = {(a, b): air for a in ids for b in ids if a != b}
    for (a, b), v in pairs.items():
        out[(a, b)] = out[(b, a)] = v
    return out


def test_groups_form_inside_wired_islands():
    """Four laptops, two cables. Round-robin by capability would pair each
    cable's ends into different groups and send every activation through the
    air; each pipeline belongs on its own cable."""
    ids = ["p", "q", "r", "s"]
    # Capability order p > q > r > s, so round-robin pairs (p, r) and (q, s);
    # the cables join p-q and r-s.
    peers = [Peer("p", 2, 5.5, 13), Peer("q", 2, 5.4, 13), Peer("r", 2, 5.3, 13),
             Peer("s", 2, 5.2, 13)]
    links = _links({("p", "q"): 112.0, ("r", "s"): 110.0}, ids, air=20.0)
    plan = solve(peers, links, _model(24, 0.35), seq_len=256, max_groups=2)
    assert plan.num_groups == 2 and plan.stages_per_group == 2
    groups = sorted(sorted(s.node_id for s in g.stages) for g in plan.groups)
    assert groups == [["p", "q"], ["r", "s"]]
    assert all(g.slowest_link_mb_s >= WIRED_MB_S for g in plan.groups)


def test_an_all_wifi_pool_plans_exactly_as_it_did():
    """No cable, no change: Wi-Fi throughput differences are not a reason to
    trade away capability balance."""
    ids = ["p", "q", "r", "s"]
    peers = [Peer(n, 2, 5.5 - i * 0.1, 13) for i, n in enumerate(ids)]
    links = _links({("p", "q"): 26.6}, ids, air=9.8)
    plan = solve(peers, links, _model(24, 0.35), seq_len=256, max_groups=2)
    groups = sorted(sorted(s.node_id for s in g.stages) for g in plan.groups)
    assert groups == [["p", "r"], ["q", "s"]]


# ───────────── a probe that collided with another (netns_switch, 2026-09-30) ─────────────


def _registry_with(*nodes, at=None):
    from daemon.node.workers import WorkerRegistry, WorkerReport

    reg = WorkerRegistry()
    for n in nodes:
        reg.register(WorkerReport(node_id=n, tier=1, vram_free_gb=8, vram_total_gb=8, tflops=10), at=at)
    return reg


def test_a_lower_measurement_does_not_replace_a_recent_best():
    reg = _registry_with("a", "b")
    reg.record_link("a", "b", 118.0, via_kind="wired", at=100.0)
    reg.record_link("a", "b", 29.0, via_kind="wired", at=160.0)
    assert reg.links()[("a", "b")] == 118.0
    # Once the best has aged out, what is measured now is what the link is.
    reg.record_link("a", "b", 29.0, via_kind="wired", at=100.0 + 601)
    assert reg.links()[("a", "b")] == 29.0
    # A higher one always replaces.
    reg.record_link("a", "b", 110.0, via_kind="wired", at=800.0)
    assert reg.links()[("a", "b")] == 110.0


def test_a_slow_wired_path_is_measured_again_at_the_next_round():
    # Registered on the test's clock: registered on the real one, a runner up
    # for less than 1000 s read every peer as silent for 1061 s and due to none.
    reg = _registry_with("a", "b", "c", at=1000.0)
    reg.record_link("a", "b", 29.0, via_kind="wired", at=1000.0)
    reg.record_link("a", "c", 118.0, via_kind="wired", at=1000.0)
    due = lambda t: sorted(r.node_id for r in reg.probe_targets("a", now=t))  # noqa: E731
    assert due(1030.0) == []
    assert due(1061.0) == ["b"]
    # Wi-Fi at 29 MB/s is just Wi-Fi: left for ten minutes like anything else.
    reg.record_link("a", "b", 29.0, via_kind="wireless", at=2000.0)
    assert "b" not in due(2061.0)
