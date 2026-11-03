"""The attendance record, and the four ways it could quietly lie.

Every arithmetic claim in `design/ELASTIC_PARTICIPATION.md` rests on a duty
cycle of about five hours a day, which was an estimate somebody made once. This
table is what turns it into a measurement, so what matters is not that it
records something but that it cannot record the wrong thing: a session left
open reads as attendance that never happened, and one closed early reads as a
pool that went home when it did not.
"""

from __future__ import annotations

import pytest

from daemon.store.sqlite import Store

HOUR = 3600.0
DAY = 24 * HOUR


@pytest.fixture
def store() -> Store:
    return Store()


def test_a_session_opens_on_attach_and_closes_on_departure(store):
    store.open_session("lab0", 100.0, tier=1, gpu_name="RTX 5070")
    assert store.close_session("lab0", 100.0 + HOUR, "detached") == 1

    (row,) = store.sessions("lab0")
    assert row["started_at"] == 100.0
    assert row["ended_at"] == 100.0 + HOUR
    assert row["end_reason"] == "detached"
    assert row["gpu_name"] == "RTX 5070"


def test_re_registering_does_not_open_a_second_session(store):
    """A worker re-registers after every job. Without closing the old one a
    laptop accumulates an open session per job and one afternoon is counted
    several times over."""
    store.open_session("lab0", 0.0)
    store.open_session("lab0", HOUR)
    store.open_session("lab0", 2 * HOUR)

    rows = store.sessions("lab0")
    assert len(rows) == 3
    assert [r["end_reason"] for r in rows] == ["", "rejoined", "rejoined"]
    assert sum(1 for r in rows if r["ended_at"] is None) == 1
    # And the closed ones do not overlap the one that is still open.
    assert store.attached_seconds(0.0, 3 * HOUR) == {"lab0": 3 * HOUR}


def test_closing_a_session_nobody_opened_is_not_an_error(store):
    """A node the detector condemns twice, or one evicted after it already said
    goodbye, has nothing left to close."""
    assert store.close_session("ghost", 10.0, "timed_out") == 0


def test_an_open_session_counts_up_to_now_and_no_further(store):
    store.open_session("lab0", 0.0)
    assert store.attached_seconds(0.0, 2 * HOUR) == {"lab0": 2 * HOUR}
    # And not beyond the window it is asked about.
    assert store.attached_seconds(0.0, HOUR) == {"lab0": HOUR}


def test_a_session_is_clamped_to_the_window_at_both_ends(store):
    """A session that started last week contributes only the part of it that
    falls inside the window being asked about."""
    store.open_session("lab0", 0.0)
    store.close_session("lab0", 10 * HOUR, "detached")

    assert store.attached_seconds(2 * HOUR, 5 * HOUR) == {"lab0": 3 * HOUR}
    assert store.attached_seconds(20 * HOUR, 30 * HOUR) == {}


def test_a_session_the_orchestrator_lost_track_of_is_sealed_not_left_running(tmp_path):
    """An orchestrator that stops mid-afternoon leaves a session per attached
    machine with no end. Left alone they run to the present forever and report a
    duty cycle of 100%, which is the one number this table exists to get right.
    """
    db = str(tmp_path / "orch.db")
    first = Store(db)
    first.open_session("lab0", 0.0)
    first.close()

    second = Store(db)
    (row,) = second.sessions("lab0")
    assert row["ended_at"] is not None
    assert row["end_reason"] == "restart"
    # And a fresh start-up seals nothing, because there is nothing open.
    assert Store(db).seal_open_sessions(999.0) == 0


def test_two_machines_are_measured_apart(store):
    store.open_session("lab0", 0.0)
    store.close_session("lab0", 5 * HOUR, "detached")
    store.open_session("laptop", 3 * HOUR)
    store.close_session("laptop", 4 * HOUR, "detached")

    assert store.attached_seconds(0.0, DAY) == {"lab0": 5 * HOUR, "laptop": HOUR}


def test_the_duty_cycle_is_per_machine_and_not_per_pool(store):
    """"How long is a machine here on a given day" is what sizes a run. Summing
    across machines answers a different question with the same word: twenty
    laptops at five hours each is not a hundred-hour day."""
    for node in ("a", "b", "c", "d"):
        store.open_session(node, 0.0)
        store.close_session(node, 5 * HOUR, "detached")

    attached = store.attached_seconds(0.0, DAY)
    per_node = {n: s / DAY * 24.0 for n, s in attached.items()}
    assert sum(per_node.values()) / len(per_node) == pytest.approx(5.0)


def test_a_devices_totals_count_every_session_not_the_latest_200(store):
    """The pilot's node-a went from 154 hours shared to 129 in half an hour: the
    total was summed over the history the page draws, which is the latest 200."""
    for i in range(250):
        sid = store.open_session("lab0", i * HOUR)
        store.bind_session(sid, "dev-a")
        store.close_session("lab0", i * HOUR + 600.0, "detached")
    assert len(store.sessions_for_device("dev-a")) == 200
    count, attached = store.session_totals("dev-a", 300 * HOUR)
    assert count == 250
    assert attached == pytest.approx(250 * 600.0)
    open_id = store.open_session("lab0", 400 * HOUR)
    store.bind_session(open_id, "dev-a")
    assert store.session_totals("dev-a", 400 * HOUR + 60.0) == (251, pytest.approx(250 * 600.0 + 60.0))


def test_a_machine_that_registers_again_is_one_visit_not_several(store):
    """A worker re-registers after every job and every trainer restart; the
    session it was in closes as `rejoined` and the next one starts that second."""
    for t in (0.0, 600.0, 1200.0):
        store.bind_session(store.open_session("lab0", t), "dev-a")
    store.close_session("lab0", 1800.0, "detached")
    assert store.session_totals("dev-a", 1800.0) == (1, pytest.approx(1800.0))

