"""How many optimizer updates a group takes per step (D35).

The trainer takes `updates_at` updates a step and the orchestrator sizes a lease
from `updates_in_interval`; if the two disagree a group reads more batches than
it was leased, or fewer. So the property that matters is that they agree, at
every rate, which is what these check.
"""

from __future__ import annotations

import pytest

from daemon.scheduler import rates


@pytest.mark.parametrize("rate", [1.0, 1.01, 1.1, 1.33, 1.5, 2.0, 2.82, 3.7, 7.99, 8.0])
@pytest.mark.parametrize("every", [1, 7, 20, 50])
def test_the_steps_of_an_interval_add_up_to_what_its_lease_is_sized_for(rate, every):
    per_step = [rates.updates_at(j, rate) for j in range(every)]
    assert sum(per_step) == rates.updates_in_interval(every, rate)
    assert all(n >= 1 for n in per_step), "a step with no update would stall a pipeline"
    for j in range(every):
        assert rates.updates_before(j, rate) == sum(per_step[:j])


def test_a_fractional_rate_is_spread_evenly_over_the_interval():
    assert [rates.updates_at(j, 1.5) for j in range(6)] == [1, 2, 1, 2, 1, 2]
    assert [rates.updates_at(j, 1.0) for j in range(4)] == [1, 1, 1, 1]
    assert rates.updates_in_interval(20, 2.82) == 56


def test_a_rate_is_clamped_between_one_and_the_cap():
    assert rates.updates_at(0, 0.5) == 1
    assert rates.updates_in_interval(10, 50.0) == int(10 * rates.RATE_CAP)


def test_with_no_interval_measured_the_rate_is_per_update_time_alone():
    # node-a against node-c, measured 2026-09-29.
    got = rates.rates_to_arrive_together(20, {0: 268.0, 1: 95.0}, {}, {})
    assert got == {0: 1.0, 1: 2.82}, "the slowest group never speeds up or slows down"
    assert rates.rates_to_arrive_together(20, {0: 268.0, 1: 268.0}, {}, {}) == {0: 1.0, 1: 1.0}
    assert rates.rates_to_arrive_together(20, {0: 268.0, 1: 0.0}, {}, {}) == {0: 1.0, 1: 1.0}, (
        "an unmeasured group stays at one"
    )
    assert rates.rates_to_arrive_together(20, {0: 268.0}, {}, {}) == {0: 1.0}


def test_a_group_with_a_dearer_sync_is_waited_for_by_that_much_more():
    """The acceptance run, 2026-09-29: node-c (group 0) levelled with node-a on
    compute, at 2.96, and still waited about a second a close, because node-a's
    interval also held an upload over Wi-Fi and a slower held-out eval."""
    every, ms = 20, {0: 94.3, 1: 279.0}
    current = {0: 2.96, 1: 1.0}
    # node-c: 59 updates and 0.3 s besides. node-a: 20 updates and 1.3 s besides.
    span = {0: 59 * 0.0943 + 0.3, 1: 20 * 0.279 + 1.3}
    got = rates.rates_to_arrive_together(every, ms, span, current)
    assert got[1] == 1.0
    assert got[0] == 3.49, got
    # Arriving together is the point: predict each group's next interval.
    arrive = {g: span[g] - rates.updates_in_interval(every, current[g]) * ms[g] / 1000
                 + rates.updates_in_interval(every, got[g]) * ms[g] / 1000 for g in ms}
    assert abs(arrive[0] - arrive[1]) < ms[0] / 1000, arrive


def test_the_answer_does_not_depend_on_the_rate_a_group_ran_at():
    """So nothing oscillates: the same group measured at two rates gets one answer."""
    every, ms, fixed = 20, {0: 100.0, 1: 300.0}, {0: 0.2, 1: 1.0}
    answers = set()
    for r in (1.0, 2.0, 3.5):
        span = {g: fixed[g] + rates.updates_in_interval(every, r if g == 0 else 1.0) * ms[g] / 1000
                for g in ms}
        answers.add(rates.rates_to_arrive_together(every, ms, span, {0: r, 1: 1.0})[0])
    assert answers == {3.4}, answers


def test_a_group_that_is_slowest_only_because_of_its_sync_sets_the_pace():
    """Faster per update but with a far dearer interval: it takes one update, and
    the other is levelled up to it."""
    got = rates.rates_to_arrive_together(10, {0: 100.0, 1: 120.0}, {0: 1.0 + 5.0, 1: 1.2}, {})
    assert got == {0: 1.0, 1: 5.0}, got


def test_the_first_step_after_a_boundary_is_always_checkable():
    """A commitment is only verifiable against weights unmoved since the boundary."""
    for rate in (1.0, 1.5, 2.82, 8.0):
        assert rates.updates_before(0, rate) == 0
    assert all(rates.updates_before(j, 1.0) == j for j in range(20))
    assert rates.updates_before(1, 2.0) == 2
