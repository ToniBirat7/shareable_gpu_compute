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


def test_the_rate_brings_a_faster_group_level_with_the_slowest():
    # node-a against node-c, measured 2026-09-29.
    assert rates.rate_for(268.0, 95.0) == 2.82
    assert rates.rate_for(95.0, 268.0) == 1.0, "the slowest group never slows down"
    assert rates.rate_for(268.0, 268.0) == 1.0
    assert rates.rate_for(268.0, 0.0) == 1.0, "an unmeasured group stays at one"


def test_the_first_step_after_a_boundary_is_always_checkable():
    """A commitment is only verifiable against weights unmoved since the boundary."""
    for rate in (1.0, 1.5, 2.82, 8.0):
        assert rates.updates_before(0, rate) == 0
    assert all(rates.updates_before(j, 1.0) == j for j in range(20))
    assert rates.updates_before(1, 2.0) == 2
