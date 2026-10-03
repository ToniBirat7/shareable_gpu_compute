"""The time account: one thread's wall clock in parts that add up (D38, Q1)."""

from __future__ import annotations

from daemon.utils.account import PARTS, STEP_PARTS, Account


class Clock:
    """Time that moves only when the test says so."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def tick(self, seconds: float) -> None:
        self.now += seconds


def test_time_inside_a_block_is_charged_to_its_part():
    clock = Clock()
    acct = Account(clock=clock)
    with acct.spend("compute"):
        clock.tick(0.5)
    with acct.spend("codec"):
        clock.tick(0.1)
    clock.tick(0.05)                       # between blocks: nobody's
    assert acct.total["compute"] == 0.5
    assert round(acct.total["codec"], 6) == 0.1
    assert set(acct.total) == set(PARTS)


def test_the_card_is_waited_for_inside_the_block_that_asked_for_it():
    """CUDA returns before the work is done. Without this a forward pass is
    charged to whatever next touches the card, which is the encode's copy."""
    clock = Clock()
    acct = Account(settle=lambda: clock.tick(0.3), clock=clock)
    with acct.spend("compute", settle=True):
        clock.tick(0.01)                   # the launch
    with acct.spend("codec"):
        clock.tick(0.02)
    assert round(acct.total["compute"], 6) == 0.31
    assert round(acct.total["codec"], 6) == 0.02


def test_a_step_is_the_difference_between_two_snapshots_in_milliseconds():
    clock = Clock()
    acct = Account(clock=clock)
    with acct.spend("disk"):
        clock.tick(2.0)                    # a checkpoint, before the step
    before = acct.snapshot()
    with acct.spend("compute"):
        clock.tick(0.4)
    acct.add("wait", 0.1)
    acct.add("wire", 0.025)
    parts = acct.since(before)
    assert parts == {"compute": 400.0, "codec": 0.0, "wire": 25.0, "wait": 100.0}
    assert set(parts) == set(STEP_PARTS), "a step is the four, not the files between steps"
    # Per token, for a prompt of four.
    assert acct.since(before, per=4)["compute"] == 100.0


def test_time_moved_between_parts_is_neither_lost_nor_invented():
    clock = Clock()
    acct = Account(clock=clock)
    with acct.spend("codec"):
        clock.tick(0.2)
    acct.move("codec", "wire", 0.15)       # the outbox was full for that long
    assert round(acct.total["codec"], 6) == 0.05
    assert round(acct.total["wire"], 6) == 0.15
    acct.move("codec", "wire", 5.0)        # never more than was there
    assert acct.total["codec"] == 0.0
    assert round(acct.total["wire"], 6) == 0.2


def test_the_report_says_what_no_part_covers():
    clock = Clock()
    acct = Account(clock=clock)
    with acct.spend("compute"):
        clock.tick(3.0)
    with acct.spend("eval"):
        clock.tick(1.0)
    report = acct.report(wall=4.1)
    assert report["compute_s"] == 3.0 and report["eval_s"] == 1.0
    assert report["wall_s"] == 4.1 and report["unaccounted_s"] == 0.1
    assert set(report) == {f"{p}_s" for p in PARTS} | {"wall_s", "unaccounted_s"}


def test_an_account_that_is_off_costs_nothing_and_reports_nothing():
    """Off is how its own cost is measured, so off must mean no synchronize."""
    settled = []
    acct = Account(settle=lambda: settled.append(1), enabled=False)
    before = acct.snapshot()
    with acct.spend("compute", settle=True):
        pass
    acct.add("wait", 1.0)
    acct.move("codec", "wire", 1.0)
    assert settled == []
    assert acct.since(before) is None and acct.report(1.0) is None


def test_a_training_loop_settles_one_step_in_ten_and_only_those_say_their_parts():
    """Settling every step measured up to 2.3% of a step. One in ten is a
    tenth of that, and the per-step account is of the steps that paid it."""
    clock = Clock()
    settled = []
    acct = Account(settle=lambda: settled.append(1), clock=clock)
    said = []
    for step in range(25):
        acct.begin_step(step)
        with acct.spend("compute", settle=True):
            clock.tick(0.1)
        said.append(acct.end_step())
    assert [i for i, parts in enumerate(said) if parts is not None] == [1, 11, 21]
    assert len(settled) == 3
    assert said[1]["compute"] == 100.0


def test_the_runs_totals_draw_the_line_where_the_settled_steps_did():
    """Unsettled, the card's work is charged to the encode that next waits for
    it. Compute and codec together are right on every step; the split is not."""
    clock = Clock()
    acct = Account(settle=lambda: clock.tick(0.09), clock=clock)
    for step in range(20):
        acct.begin_step(step)
        with acct.spend("compute", settle=True):
            clock.tick(0.01)               # the launch; the settle adds the work
        with acct.spend("codec"):
            # Settled: the copy alone. Not settled: the copy and the forward
            # pass it had to wait for.
            clock.tick(0.01 if acct.settling else 0.10)
        acct.end_step()
    report = acct.report(wall=20 * 0.11)
    # Every step is 0.10 of compute and 0.01 of codec, whichever saw it.
    assert round(report["compute_s"], 2) == 2.0
    assert round(report["codec_s"], 2) == 0.2
    assert report["unaccounted_s"] == 0.0


def test_a_loop_asked_to_settle_every_step_does():
    clock = Clock()
    settled = []
    acct = Account(settle=lambda: settled.append(1), clock=clock)
    for step in range(5):
        acct.begin_step(step, every=1)
        with acct.spend("compute", settle=True):
            clock.tick(0.1)
        assert acct.end_step() is not None
    assert len(settled) == 5
