"""Tests for the structured logger and the audit channel.

The point of #15 is that a job which was rejected, failed, recovered or settled
leaves a trace. So these check two different things: that the formatters render
fields without losing or mangling them, and that the scheduler actually emits
the events - the second being the one that regresses, because a log line has no
caller to break when it is deleted.
"""

from __future__ import annotations

import io
import json
import logging

import pytest

from daemon.utils.logging import (
    AUDIT,
    JsonFormatter,
    TextFormatter,
    configure,
    get_logger,
)


@pytest.fixture(autouse=True)
def _restore_root():
    """`configure()` owns the root logger, and pytest's caplog lives there too."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in handlers:
        root.addHandler(h)
    root.setLevel(level)


def emit(fmt: str = "json", level: str = "DEBUG"):
    """Configure onto a buffer and hand back the lines it collects."""
    buf = io.StringIO()
    configure(level=level, fmt=fmt, stream=buf)
    return buf


# ───────────────────────── rendering ─────────────────────────


def test_json_line_carries_the_fields():
    buf = emit()
    get_logger("dscp.test").info("job planned", job_id="abc", groups=1, stages=3)

    rec = json.loads(buf.getvalue().strip())
    assert rec["event"] == "job planned"
    assert rec["level"] == "INFO"
    assert rec["logger"] == "dscp.test"
    assert rec["job_id"] == "abc"
    assert rec["groups"] == 1


def test_a_field_that_collides_with_a_core_key_is_renamed_not_dropped():
    """An audit record that quietly lost its level is worse than an ugly key."""
    buf = emit()
    get_logger("dscp.test").info("settled", level="fine", event="other")

    rec = json.loads(buf.getvalue().strip())
    assert rec["level"] == "INFO" and rec["event"] == "settled"
    assert rec["level_"] == "fine" and rec["event_"] == "other"


def test_json_survives_a_value_it_cannot_serialise():
    buf = emit()
    get_logger("dscp.test").info("odd", profile=object())

    rec = json.loads(buf.getvalue().strip())
    assert "object object at" in rec["profile"]


def test_text_quotes_a_value_with_spaces_in_it():
    buf = emit(fmt="text")
    get_logger("dscp.test").warning(
        "job rejected", job_id="abc", reason="Tier 1 alone cannot hold this job"
    )

    line = buf.getvalue().strip()
    assert "job_id=abc" in line
    assert 'reason="Tier 1 alone cannot hold this job"' in line


def test_an_exception_is_carried_in_the_record():
    buf = emit()
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        get_logger("dscp.test").error("dispatcher tick failed", exc_info=True, tick=4)

    rec = json.loads(buf.getvalue().strip())
    assert rec["tick"] == 4
    assert "RuntimeError: boom" in rec["exc"]


def test_a_level_that_is_off_emits_nothing():
    buf = emit(level="INFO")
    get_logger("dscp.test").debug("progress", job_id="abc")
    assert buf.getvalue() == ""


def test_configure_twice_does_not_double_every_line():
    configure(level="INFO", fmt="json", stream=io.StringIO())
    buf = emit()
    get_logger("dscp.test").info("once")
    assert len(buf.getvalue().strip().splitlines()) == 1


def test_the_file_is_json_even_when_the_console_is_text(tmp_path):
    path = tmp_path / "logs" / "dscp.jsonl"
    buf = io.StringIO()
    configure(level="INFO", fmt="text", file=path, stream=buf)
    get_logger("dscp.test").info("credit settled", node_id="lab1", credits=0.29952)
    logging.shutdown()

    assert "credits=0.29952" in buf.getvalue()      # console, aligned for reading
    rec = json.loads(path.read_text().strip())      # file, for querying later
    assert rec["node_id"] == "lab1" and rec["credits"] == 0.29952


def test_formatters_can_render_a_record_that_has_no_fields():
    """Anything else on the root logger - uvicorn, a library - goes through these."""
    record = logging.LogRecord(
        "uvicorn", logging.INFO, __file__, 1, "started", None, None
    )
    assert "started" in TextFormatter().format(record)
    assert json.loads(JsonFormatter().format(record))["event"] == "started"


# ───────────────────────── the events themselves ─────────────────────────


def test_a_rejected_job_says_why(caplog):
    from daemon.node.workers import WorkerRegistry
    from daemon.scheduler.jobs import JobQueue, JobState
    from tests.unit.test_workers_jobs import lab, model, populate

    reg = WorkerRegistry()
    t = populate(reg, [lab(1, vram=2.0)])
    queue = JobQueue(reg)
    job = queue.submit("big", model(layers=16, layer_gb=1.8))

    with caplog.at_level(logging.INFO, logger="daemon.scheduler.jobs"):
        queue.plan(job, now=t)

    assert job.state is JobState.REJECTED
    rejected = [r for r in caplog.records if r.getMessage() == "job rejected"]
    assert len(rejected) == 1
    assert rejected[0].levelno == logging.WARNING
    assert rejected[0].dscp_fields["job_id"] == job.job_id
    assert rejected[0].dscp_fields["reason"] == job.reason


def test_settlement_writes_to_the_audit_channel(caplog):
    from daemon.node.workers import WorkerRegistry
    from daemon.scheduler.jobs import JobQueue
    from tests.unit.test_workers_jobs import lab, model, populate

    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(1, 5)])
    queue = JobQueue(reg)
    job = queue.submit("m", model(), steps=4)
    queue.plan(job, now=t)
    node = next(iter(job.progress.stages))
    queue.record_progress(job, node, [
        {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
        {"event": "step", "step": 4, "loss": 1.9},
    ])

    with caplog.at_level(logging.INFO, logger=AUDIT):
        queue.mark_failed(job, "lab2 stopped answering")

    events = [r.getMessage() for r in caplog.records if r.name == AUDIT]
    assert "job settled" in events
    settled = next(r for r in caplog.records if r.getMessage() == "job settled")
    assert settled.dscp_fields["final_state"] == "failed"
    assert settled.dscp_fields["reason"] == "lab2 stopped answering"
    # One line per entry, so a dispute has the per-node numbers and not just a total.
    per_node = [r for r in caplog.records if r.getMessage() == "credit settled"]
    assert len(per_node) == settled.dscp_fields["entries"]


def test_every_state_change_lands_on_the_audit_channel(caplog):
    """The store keeps where a job ended up. This is the only record of how it
    got there, including the transitions the dispatcher makes by hand."""
    from daemon.node.workers import WorkerRegistry
    from daemon.scheduler.jobs import JobQueue
    from tests.unit.test_workers_jobs import lab, model, populate

    reg = WorkerRegistry()
    t = populate(reg, [lab(i) for i in range(1, 5)])
    queue = JobQueue(reg)

    with caplog.at_level(logging.INFO, logger=AUDIT):
        job = queue.submit("m", model(), steps=4)
        queue.plan(job, now=t)
        node = next(iter(job.progress.stages))
        queue.record_progress(job, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 2, "loss": 1.9},
        ])
        queue.cancel(job, why="wrong dataset")

    moves = [
        (r.dscp_fields["was"], r.dscp_fields["now"])
        for r in caplog.records if r.getMessage() == "job state changed"
    ]
    assert moves == [
        ("new", "queued"), ("queued", "admitted"),
        ("admitted", "planned"), ("planned", "running"), ("running", "cancelled"),
    ]
    final = [r for r in caplog.records if r.getMessage() == "job state changed"][-1]
    assert final.dscp_fields["reason"] == "wrong dataset"
    assert final.dscp_fields["steps_done"] == 2


def test_a_console_line_carries_no_terminal_escapes():
    """A value with no whitespace went to the console bare, escapes and all: a
    device id posted to an unauthenticated route reached the operator's
    terminal raw (UI review, 2026-11-08)."""
    record = logging.LogRecord("dscp", logging.INFO, __file__, 1, "resume refused", None, None)
    record.__dict__["dscp_fields"] = {"device_id": "\x1b[2J\x1b]52;c;cm0gLXJmIH4=\x07"}
    line = TextFormatter().format(record)
    assert "\x1b" not in line and "\x07" not in line, repr(line)
