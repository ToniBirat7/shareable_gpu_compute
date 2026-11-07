"""The checks `netns_pilot` reads from a run's log, without the namespaces."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "ops"))

import netns_pilot  # noqa: E402

STORED = ("2026-11-08T00:56:17 INFO    daemon.store.sqlite  shard stored  job_id=db043c19d34c "
          "node_id={node} kind=optimizer bytes=9892632 tensors=0 rank=8 step={step} on_disk=true")
ASKED = ('INFO:     ::ffff:10.77.0.10:34884 - "GET /api/v1/jobs/db043c19d34c/resume?node_id={node}'
         '&kind=optimizer&step={step} HTTP/1.1" {code} Not Found')


def test_a_resume_by_a_machine_that_held_moments_is_counted_and_a_404_is_missed():
    log = "\n".join([
        # A first resume, before the machine uploaded any: nothing to give back.
        ASKED.format(node="pilot-a", step=10, code=404),
        STORED.format(node="pilot-a", step=39),
        ASKED.format(node="pilot-a", step=130, code=404),
        STORED.format(node="pilot-c", step=239),
        ASKED.format(node="pilot-c", step=240, code=200),
        # Its only moments are from after the step it resumes at (a rollback).
        STORED.format(node="pilot-b", step=300),
        ASKED.format(node="pilot-b", step=250, code=404),
    ])
    assert netns_pilot.moments_missed(log) == (2, ["pilot-a at 130"])


def test_a_server_error_is_found_in_an_access_line_only():
    assert netns_pilot.SERVER_ERROR.search(
        'INFO:     ::ffff:10.77.0.9:55110 - "GET /api/v1/replica/files?node_id=pilot-c HTTP/1.1" 500 Internal')
    assert not netns_pilot.SERVER_ERROR.search(ASKED.format(node="pilot-a", step=10, code=404))
    assert not netns_pilot.SERVER_ERROR.search("trained 500 steps")
