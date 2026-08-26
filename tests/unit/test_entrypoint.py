"""The process that serves the training router must start what is behind it."""

from __future__ import annotations

import sys


def test_the_daemon_entry_point_brings_the_orchestrator_up(tmp_path, monkeypatch):
    """`create_app` mounts the training router and does not start it.

    That is deliberate - the suite builds an app per test and a background
    thread per test is a way to make a suite flaky - but it left this process,
    the one `docker compose up daemon-bootstrap` actually runs, serving 22
    endpoints with no store and no dispatcher. Every adapter upload answered
    503, so the artefact a job exists to produce could not be stored, and
    nothing was ever re-planned or recovered.

    The integration suite cannot see this: `httpx.ASGITransport` does not run
    the lifespan, so nothing there exercises startup at all.
    """
    from daemon.api import orchestrator as orch
    from daemon.config import get_settings

    db = tmp_path / "orchestrator.db"
    monkeypatch.setenv("DSCP_ORCHESTRATOR_DB", str(db))
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    get_settings.cache_clear()

    # Sampled while it is serving, which is the only moment that matters: the
    # entry point stops the orchestrator again on the way out.
    served: dict[str, object] = {}

    def fake_serve(app, **kw):
        served["app"] = app
        served["store"] = orch.get_queue().store
        served["dispatching"] = orch.get_dispatcher().is_running()

    monkeypatch.setattr("uvicorn.run", fake_serve)
    monkeypatch.setattr(sys, "argv", ["daemon/main.py", "--role=bootstrap"])

    import daemon.main as entry

    try:
        entry.main()

        assert served, "the entry point never served anything"
        # The store is what `record_adapter` needs, and it was None here.
        assert served["store"] is not None, "no store behind the router"
        assert served["dispatching"], "no dispatcher watching the jobs"
        assert db.exists(), "nothing was persisted where the config said"
    finally:
        orch.stop()
        get_settings.cache_clear()


def test_create_app_still_starts_nothing_by_itself():
    """The reason it does not is a real one, so pin it rather than drift back."""
    from daemon.api import orchestrator as orch

    orch.reset_state()
    from daemon.api.server import create_app

    create_app()

    assert not orch.get_dispatcher().is_running()
