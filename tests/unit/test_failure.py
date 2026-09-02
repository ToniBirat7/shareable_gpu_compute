"""Tests for phi-accrual failure detection (D13).

The property under test is not "does it notice a dead node" but "does it avoid
evicting a live one". D13 puts recovery at tens of seconds even with warm
standbys, so a false eviction costs far more than a slow detection, and campus
Wi-Fi produces exactly the multi-second spikes that make fixed timeouts wrong.
"""

from __future__ import annotations

import random

import pytest

from daemon.scheduler.failure import (
    NodeHealth,
    PhiDetector,
    Thresholds,
)


def feed(detector, node_id, intervals, start=0.0):
    """Drive a node's history and return the time of its last heartbeat."""
    t = start
    detector.heartbeat(node_id, at=t)
    for gap in intervals:
        t += gap
        detector.heartbeat(node_id, at=t)
    return t


def regular(n=40, interval=30.0, jitter=0.0, seed=7):
    rng = random.Random(seed)
    return [interval + rng.uniform(-jitter, jitter) for _ in range(n)]


# ───────────────────── do not guess without evidence ─────────────────────


def test_an_unknown_node_is_unknown_not_dead():
    d = PhiDetector()
    assert d.status("never-seen") is NodeHealth.UNKNOWN
    assert d.phi("never-seen") == 0.0


def test_startup_jitter_does_not_accuse_a_node_that_has_not_shown_a_rhythm():
    """Startup is when heartbeats are least regular and eviction is most wrong.

    A node with two samples has not demonstrated an interval, so a late beat is
    judged against the nominal one with a deliberately wide spread. One interval
    of silence has to remain unremarkable.
    """
    d = PhiDetector()
    t = feed(d, "new", [30.0, 30.0])  # below MIN_SAMPLES
    assert d.status("new", now=t + 45) is NodeHealth.HEALTHY
    assert d.status("new", now=t + 60) is NodeHealth.HEALTHY


def test_a_node_that_registers_and_dies_does_not_stay_healthy_forever():
    """The blind spot this replaced: below MIN_SAMPLES the detector reported
    zero suspicion, so a worker that registered and never beat again never
    accumulated the samples that would have accused it. It sat in
    `dispatchable_peers()` indefinitely, which is precisely the "solver places a
    stage on a machine that stopped answering" failure the registry exists to
    prevent. Four dead workers held healthy for seven minutes before this."""
    d = PhiDetector()
    d.heartbeat("ghost", at=0.0)  # registration, and nothing after it
    assert d.status("ghost", now=30.0) is NodeHealth.HEALTHY
    assert d.status("ghost", now=120.0) is NodeHealth.DRAINING
    assert d.dispatchable("ghost", now=120.0) is False


def test_not_knowing_a_rhythm_makes_the_detector_slower_to_accuse_not_faster():
    """Otherwise the fallback would be more aggressive than the real thing, and
    a node would be safest once it had stopped telling us anything."""
    unknown = PhiDetector()
    unknown.heartbeat("a", at=0.0)
    known = PhiDetector()
    t = feed(known, "b", regular(n=40, interval=30.0))
    assert unknown.phi("a", now=90.0) < known.phi("b", now=t + 90.0)


def test_suspicion_is_nil_immediately_after_a_heartbeat():
    d = PhiDetector()
    t = feed(d, "lab", regular())
    assert d.phi("lab", now=t) == 0.0
    assert d.status("lab", now=t) is NodeHealth.HEALTHY


def test_suspicion_only_grows_while_a_node_stays_silent():
    d = PhiDetector()
    t = feed(d, "lab", regular())
    values = [d.phi("lab", now=t + late) for late in range(0, 120, 5)]
    assert values == sorted(values)
    assert values[-1] > values[0]


# ───────────── the property a fixed timeout cannot have ─────────────


def test_a_jittery_node_earns_more_slack_than_a_metronomic_one():
    """The whole reason for phi-accrual.

    Both nodes are silent for the same wall-clock time. The lab machine has
    heartbeated like a metronome, so silence is strong evidence. The laptop on
    congested Wi-Fi has always been erratic, so the same silence means little.
    A shared deadline would treat them identically and evict a healthy laptop.
    """
    d = PhiDetector()
    t_lab = feed(d, "lab", regular(jitter=1.0))
    t_lap = feed(d, "laptop", regular(interval=30.0, jitter=20.0, seed=11))

    assert d.status("lab", now=t_lab + 55) is NodeHealth.DRAINING
    assert d.status("laptop", now=t_lap + 55) is NodeHealth.HEALTHY


def test_a_consistently_slow_node_is_not_treated_as_a_failing_one():
    """"Slow" and "dead" are different, which D13 says a timeout cannot express."""
    d = PhiDetector()
    t = feed(d, "slow", regular(interval=120.0, jitter=4.0))
    # 90 s of silence would be well past dead for a 30 s node, and is early here.
    assert d.status("slow", now=t + 90) is NodeHealth.HEALTHY


def test_the_graded_middle_state_is_actually_reachable():
    """D13's middle action exists: stop new dispatch without draining the group.

    A floor on the standard deviation that ignores the heartbeat interval
    collapses this band to a second or two, so SUSPECT never fires in practice
    and the only choices become healthy or drain.
    """
    d = PhiDetector()
    t = feed(d, "lab", regular(jitter=1.5))
    seen = {d.status("lab", now=t + late) for late in range(0, 90)}
    assert NodeHealth.SUSPECT in seen, "no elapsed time produces the middle state"
    assert {NodeHealth.HEALTHY, NodeHealth.DRAINING} <= seen


def test_suspicion_escalates_through_the_states_in_order():
    d = PhiDetector()
    t = feed(d, "lab", regular(jitter=1.5))
    order = []
    for late in range(0, 90):
        s = d.status("lab", now=t + late)
        if not order or order[-1] is not s:
            order.append(s)
    assert order == [NodeHealth.HEALTHY, NodeHealth.SUSPECT, NodeHealth.DRAINING]


# ───────────── states that are not failures (D13) ─────────────


def test_a_yielded_worker_is_never_suspected():
    """PAUSE_YIELD is a laptop behaving exactly as designed, not a fault."""
    d = PhiDetector()
    t = feed(d, "laptop", regular())
    d.set_yielded("laptop")
    assert d.status("laptop", now=t + 3600) is NodeHealth.YIELDED
    assert not d.dispatchable("laptop", now=t + 3600)


def test_releasing_a_yield_restores_normal_judgement():
    d = PhiDetector()
    t = feed(d, "laptop", regular())
    d.set_yielded("laptop")
    d.set_yielded("laptop", False)
    assert d.status("laptop", now=t) is NodeHealth.HEALTHY


def test_a_migrating_node_is_never_suspected():
    """QUIC keys the session on a Connection ID, so an IP change is not a death."""
    d = PhiDetector()
    t = feed(d, "roamer", regular())
    d.set_migrating("roamer")
    assert d.status("roamer", now=t + 3600) is NodeHealth.MIGRATING


def test_a_heartbeat_ends_a_migration():
    """Arriving at all is proof it found its way back."""
    d = PhiDetector()
    t = feed(d, "roamer", regular())
    d.set_migrating("roamer")
    d.heartbeat("roamer", at=t + 5)
    assert d.status("roamer", now=t + 5) is NodeHealth.HEALTHY


def test_a_yield_carries_which_guard_fired():
    """#35: "yielded" alone cannot tell a flat battery from an overheating rack."""
    d = PhiDetector()
    t = feed(d, "laptop", regular())
    d.set_yielded("laptop", True, "battery,fullscreen")
    assert d.status("laptop", now=t) is NodeHealth.YIELDED
    assert d.yield_reason("laptop") == "battery,fullscreen"


def test_a_released_yield_does_not_keep_its_reason():
    """A machine taking work again that still says "battery" reads as one that
    is still on battery, and nobody can tell that from a stale field."""
    d = PhiDetector()
    t = feed(d, "laptop", regular())
    d.set_yielded("laptop", True, "battery")
    d.set_yielded("laptop", False)
    assert d.status("laptop", now=t) is NodeHealth.HEALTHY
    assert d.yield_reason("laptop") == ""


def test_a_worker_that_never_yielded_has_no_reason():
    d = PhiDetector()
    feed(d, "laptop", regular())
    assert d.yield_reason("laptop") == ""
    assert d.yield_reason("never-seen") == ""


def test_yield_outranks_migration_and_both_outrank_timing():
    d = PhiDetector()
    t = feed(d, "n", regular())
    d.set_migrating("n")
    d.set_yielded("n")
    assert d.status("n", now=t + 10_000) is NodeHealth.YIELDED


# ───────────────────────── dispatch decisions ─────────────────────────


def test_only_healthy_nodes_receive_new_microbatches():
    d = PhiDetector()
    t = feed(d, "lab", regular(jitter=1.0))
    assert d.dispatchable("lab", now=t)
    assert not d.dispatchable("lab", now=t + 300)


def test_forgetting_a_node_removes_it_entirely():
    d = PhiDetector()
    feed(d, "gone", regular())
    d.forget("gone")
    assert "gone" not in d.known()
    assert d.status("gone") is NodeHealth.UNKNOWN


# ───────────────────────── arithmetic safety ─────────────────────────


def test_a_heartbeat_arriving_early_does_not_overflow():
    """The tail approximation raises OverflowError far below the mean."""
    d = PhiDetector()
    t = feed(d, "eager", regular(interval=300.0))
    value = d.phi("eager", now=t + 0.001)
    assert value == pytest.approx(0.0, abs=1e-6)


def test_extreme_lateness_stays_finite():
    d = PhiDetector()
    t = feed(d, "lab", regular())
    value = d.phi("lab", now=t + 10_000_000)
    assert value == value and value != float("inf"), "phi must never be nan or inf"


def test_perfectly_regular_heartbeats_do_not_divide_by_zero():
    """Zero measured variance is what the floor on the deviation is for."""
    d = PhiDetector()
    t = feed(d, "metronome", [30.0] * 40)
    assert d.phi("metronome", now=t + 31) < float("inf")
    assert d.status("metronome", now=t) is NodeHealth.HEALTHY


def test_thresholds_must_be_ordered():
    with pytest.raises(ValueError, match="suspect < drain"):
        Thresholds(suspect=9.0, drain=2.0)
    with pytest.raises(ValueError):
        Thresholds(suspect=0.0, drain=8.0)


def test_interval_stats_report_what_was_observed():
    d = PhiDetector()
    feed(d, "lab", [30.0] * 20)
    mean, std, n = d.interval_stats("lab")
    assert mean == pytest.approx(30.0)
    assert std == pytest.approx(0.0, abs=1e-9)
    assert n == 20
    assert d.interval_stats("nobody") == (0.0, 0.0, 0)


def test_one_short_gap_does_not_become_a_node_s_rhythm():
    """A worker whose first heartbeat follows its registration by a fraction of
    a second has not shown a rhythm of a fraction of a second. Taking that as
    the mean read every real 30 s beat as catastrophically late, and declared
    four healthy workers draining twenty seconds after they joined."""
    d = PhiDetector()
    d.heartbeat("lab", at=0.0)     # registration counts as a heartbeat
    d.heartbeat("lab", at=0.3)     # and the supervisor beat again at once
    assert d.status("lab", now=20.7) is NodeHealth.HEALTHY
    assert d.status("lab", now=45.0) is NodeHealth.HEALTHY


def test_a_slow_node_is_judged_against_its_own_pace_not_the_nominal_one():
    """The nominal interval is a floor, not a default. A node that legitimately
    beats every two minutes must not be accused for keeping its own pace."""
    d = PhiDetector()
    t = feed(d, "slow", [120.0, 120.0])
    assert d.status("slow", now=t + 130) is NodeHealth.HEALTHY
