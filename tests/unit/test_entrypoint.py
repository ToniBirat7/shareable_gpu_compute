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


def test_the_orchestrator_script_starts_and_stops_what_it_serves(tmp_path):
    """`scripts/ops/orchestrator.py` is what `pool.sh` runs, and its startup
    handlers had never been executed by a test.

    The integration suite cannot reach them: `httpx.ASGITransport` does not run
    the lifespan at all, which is exactly how the Docker deployment shipped
    serving 22 endpoints with no store behind them (#11). `TestClient` used as a
    context manager does run it, which is the whole reason for using it here.
    """
    import importlib.util

    from starlette.testclient import TestClient

    from daemon.api import orchestrator as orch

    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "ops_orchestrator", root / "scripts" / "ops" / "orchestrator.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    db = tmp_path / "orchestrator.db"
    app = module.create_app(str(db))

    with TestClient(app) as client:
        # Everything the router needs, brought up by the lifespan and not by
        # importing the module.
        assert orch.get_queue().store is not None
        assert orch.get_dispatcher().is_running()
        assert db.exists()

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["checks"]["store"]["path"] == str(db)
        assert client.get("/api/v1/workers").status_code == 200

    # And taken down again on the way out, rather than left as a thread.
    assert not orch.get_dispatcher().is_running()


def test_health_answers_503_from_the_path_pool_sh_curls(tmp_path, monkeypatch):
    """`scripts/ops/pool.sh` curls plain `/health`, which was a hardcoded dict.
    A wedged dispatcher answered exactly like a working one, so the pool script
    reported an orchestrator up when its loop had stopped."""
    import importlib.util
    import time

    from starlette.testclient import TestClient

    from daemon.api import orchestrator as orch

    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "ops_orchestrator", root / "scripts" / "ops" / "orchestrator.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with TestClient(module.create_app(str(tmp_path / "o.db"))) as client:
        assert client.get("/health").status_code == 200

        d = orch.get_dispatcher()
        d.interval_s = 3600.0
        d.started_at = time.monotonic() - 4 * d.interval_s

        r = client.get("/health")
        assert r.status_code == 503
        assert r.json()["checks"]["dispatcher"]["ok"] is False


def test_the_daemon_lifespan_runs_end_to_end(tmp_path, monkeypatch):
    """`create_app`'s own lifespan, which no test had ever executed.

    The DHT is faked because hivemind is not in the test image and never will
    be: what is being checked is that the startup sequence completes and leaves
    the daemon serving, not that hivemind works.
    """
    from starlette.testclient import TestClient

    from daemon.config import get_settings

    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    monkeypatch.setenv("DSCP_DB_PATH", str(tmp_path / "ledger.db"))
    monkeypatch.setenv("DSCP_ORCHESTRATOR_DB", str(tmp_path / "orchestrator.db"))
    get_settings.cache_clear()

    class FakeDHT:
        def __init__(self) -> None:
            self.shut = False

        def get_visible_maddrs(self) -> list[str]:
            return []

        def shutdown(self) -> None:
            self.shut = True

    dht = FakeDHT()

    async def fake_dht(*_a, **_k):
        return dht

    monkeypatch.setattr("daemon.api.server.create_dht_node", fake_dht)
    monkeypatch.setattr("daemon.api.server.start_heartbeat", lambda *a, **k: None)

    from daemon.api.server import create_app

    try:
        with TestClient(create_app()) as client:
            assert client.get("/health").json()["readiness"] == "ready"
            assert client.get("/live").status_code == 200
        assert dht.shut, "the DHT was never shut down"
    finally:
        get_settings.cache_clear()
