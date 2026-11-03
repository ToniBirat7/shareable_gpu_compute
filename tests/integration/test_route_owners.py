"""Every route has an owner (ZERO_SETUP 4.15, Sprint T).

A route is open unless its handler asks for a credential, so a new one is open
by accident the day somebody forgets to. This walks every route the
coordinator serves and requires each to be in the table below, with the
credential it takes: adding a route means saying who may call it, here, in
the same change.

Two checks per route, because either alone can be fooled. The handler's source
must call the check its row names (and no stronger or weaker one), and a
request with no credential, and one with the wrong kind, must be answered 401
before anything else is looked at.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

import httpx
import pytest

SECRET = "enrol-me-please"
OPERATOR = "operator-only"

# Who may call it.
ANYONE = "anyone"        # no credential: reads a page needs before anybody signs in
JOINING = "joining"      # the enrolment secret, an invitation, or a proof of a key
DEVICE = "device"        # a worker's token, bound to its own name
PERSON = "person"        # a key the owner gave a person, or the owner: the served model
OWNER = "owner"          # the operator token

V1 = "/api/v1"
OWNERS: dict[tuple[str, str], str] = {
    # ── joining, and what a machine does once it has ──
    ("POST", f"{V1}/workers/register"): JOINING,
    ("POST", f"{V1}/devices/enrol"): JOINING,
    ("POST", f"{V1}/devices/challenge"): JOINING,
    ("POST", f"{V1}/devices/resume"): JOINING,
    ("POST", f"{V1}/invites/claim"): JOINING,
    ("POST", f"{V1}/pool/prove"): JOINING,
    ("POST", f"{V1}/pool/handover"): JOINING,
    # The token the handover's sealed state carries, to the maker alone.
    ("GET", f"{V1}/pool/handover/files/{{job_id}}/{{name}}"): JOINING,
    ("POST", f"{V1}/pool/handover/done"): JOINING,
    ("POST", f"{V1}/pair/claim"): JOINING,
    ("POST", f"{V1}/workers/heartbeat"): DEVICE,
    ("POST", f"{V1}/workers/link"): DEVICE,
    ("POST", f"{V1}/workers/port"): DEVICE,
    ("GET", f"{V1}/workers/{{node_id}}/probe-targets"): DEVICE,
    ("POST", f"{V1}/workers/{{node_id}}/reachable"): DEVICE,
    ("GET", f"{V1}/workers/{{node_id}}/assignment"): DEVICE,
    ("POST", f"{V1}/workers/{{node_id}}/detach"): DEVICE,
    ("POST", f"{V1}/devices/{{device_id}}/pair"): DEVICE,
    ("GET", f"{V1}/verify/work"): DEVICE,
    # ── a job, from the machines running it ──
    ("POST", f"{V1}/jobs/{{job_id}}/progress"): DEVICE,
    ("POST", f"{V1}/jobs/{{job_id}}/eval"): DEVICE,
    ("POST", f"{V1}/jobs/{{job_id}}/eval/failed"): DEVICE,
    ("GET", f"{V1}/jobs/{{job_id}}/eval/adapter"): DEVICE,
    ("GET", f"{V1}/jobs/{{job_id}}/requests"): DEVICE,
    ("POST", f"{V1}/jobs/{{job_id}}/adapter"): DEVICE,
    ("GET", f"{V1}/jobs/{{job_id}}/adapters/{{adapter_id}}"): DEVICE,
    ("POST", f"{V1}/jobs/{{job_id}}/sync/{{outer_step}}"): DEVICE,
    ("GET", f"{V1}/jobs/{{job_id}}/sync/{{outer_step}}"): DEVICE,
    ("POST", f"{V1}/jobs/{{job_id}}/sync/{{outer_step}}/manifest"): DEVICE,
    ("GET", f"{V1}/jobs/{{job_id}}/sync/{{outer_step}}/plan"): DEVICE,
    ("POST", f"{V1}/jobs/{{job_id}}/sync/{{outer_step}}/fallback"): DEVICE,
    ("POST", f"{V1}/jobs/{{job_id}}/sync/{{outer_step}}/share"): DEVICE,
    ("GET", f"{V1}/jobs/{{job_id}}/sync/{{outer_step}}/served"): DEVICE,
    ("GET", f"{V1}/jobs/{{job_id}}/resume"): DEVICE,
    ("POST", f"{V1}/jobs/{{job_id}}/commitments"): DEVICE,
    ("GET", f"{V1}/jobs/{{job_id}}/challenges"): DEVICE,
    ("POST", f"{V1}/jobs/{{job_id}}/verdict"): DEVICE,
    ("GET", f"{V1}/datasets/{{dataset_id}}"): DEVICE,
    ("GET", f"{V1}/replica"): DEVICE,
    ("GET", f"{V1}/replica/files"): DEVICE,
    ("GET", f"{V1}/replica/roster"): DEVICE,
    ("GET", f"{V1}/replica/files/{{job_id}}/{{name}}"): DEVICE,
    ("GET", f"{V1}/replica/datasets/{{dataset_id}}"): DEVICE,
    ("GET", f"{V1}/corpora/{{name}}"): DEVICE,
    ("GET", f"{V1}/corpora/{{name}}/span"): DEVICE,
    ("PUT", f"{V1}/corpora/{{name}}"): DEVICE,
    ("DELETE", f"{V1}/corpora/{{name}}"): DEVICE,
    # ── the pool's owner ──
    ("DELETE", f"{V1}/workers/{{node_id}}"): OWNER,
    ("POST", f"{V1}/jobs"): OWNER,
    ("DELETE", f"{V1}/jobs/{{job_id}}"): OWNER,
    ("POST", f"{V1}/keys"): OWNER,
    ("GET", f"{V1}/keys"): OWNER,
    ("DELETE", f"{V1}/keys/{{key_id}}"): OWNER,
    ("POST", f"{V1}/dispatcher/tick"): OWNER,
    ("GET", f"{V1}/jobs/{{job_id}}/adapter"): OWNER,
    ("GET", f"{V1}/jobs/{{job_id}}/adapter/config"): OWNER,
    ("POST", f"{V1}/datasets"): OWNER,
    ("GET", f"{V1}/datasets"): OWNER,
    ("POST", f"{V1}/invites"): OWNER,
    ("POST", f"{V1}/devices/{{device_id}}/name"): OWNER,
    ("POST", f"{V1}/devices/{{device_id}}/tier"): OWNER,
    ("POST", f"{V1}/devices/{{device_id}}/refuse"): OWNER,
    ("DELETE", f"{V1}/devices/{{device_id}}/refuse"): OWNER,
    # ── a person with a key ──
    ("POST", "/v1/chat/completions"): PERSON,
    ("GET", "/v1/models"): PERSON,
    # ── the campus model mirror, which every worker fetches its model from ──
    ("GET", "/mirror/api/models/{org}/{model}"): DEVICE,
    ("GET", "/mirror/{org}/{model}/resolve/main/{filename}"): DEVICE,
    ("GET", "/mirror/status"): DEVICE,
    # ── read by a page before anybody has signed in ──
    ("GET", "/health"): ANYONE,
    ("GET", f"{V1}/health"): ANYONE,
    ("GET", f"{V1}/pool"): ANYONE,
    ("GET", f"{V1}/pool/claim"): ANYONE,
    # Signed bytes, trusted for the signature the asker checks.
    ("GET", f"{V1}/release/{{name}}"): ANYONE,
    ("GET", f"{V1}/runtime/{{name}}"): ANYONE,
    ("GET", f"{V1}/endpoints"): ANYONE,
    ("GET", f"{V1}/events"): ANYONE,
    ("GET", f"{V1}/metrics"): ANYONE,
    ("GET", f"{V1}/metrics/prometheus"): ANYONE,
    ("GET", f"{V1}/workers"): ANYONE,
    ("GET", f"{V1}/workers/links"): ANYONE,
    ("GET", f"{V1}/sessions"): ANYONE,
    ("GET", f"{V1}/dispatcher"): ANYONE,
    ("GET", f"{V1}/jobs"): ANYONE,
    ("GET", f"{V1}/jobs/{{job_id}}"): ANYONE,
    ("GET", f"{V1}/jobs/{{job_id}}/eval"): ANYONE,
    ("GET", f"{V1}/jobs/{{job_id}}/credits"): ANYONE,
    ("GET", f"{V1}/jobs/{{job_id}}/participants"): ANYONE,
    ("GET", f"{V1}/credits"): ANYONE,
    ("GET", f"{V1}/credits/{{node_id}}"): ANYONE,
    ("GET", f"{V1}/devices"): ANYONE,
    ("GET", f"{V1}/devices/{{device_id}}"): ANYONE,
    ("GET", f"{V1}/devices/{{device_id}}/sessions"): ANYONE,
    ("GET", f"{V1}/devices/{{device_id}}/credits"): ANYONE,
}

# The call in a handler that makes it its owner's.
CHECK = {DEVICE: "verify_worker", OWNER: "require_operator"}
CALL = re.compile(r"\b(verify_worker|require_operator)\(")


@pytest.fixture(autouse=True)
def _secured(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    monkeypatch.delenv("DSCP_POOL_VERSION", raising=False)
    from daemon.api import auth
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    auth.configure(SECRET, OPERATOR)
    yield
    auth.configure("", "")
    reset_state()


def routes() -> dict[tuple[str, str], Any]:
    """Every route the coordinator serves, with the function that answers it."""
    from fastapi.routing import APIRoute

    from daemon.api import mirror, openai, orchestrator
    from daemon.coordinator import create_app

    found: dict[tuple[str, str], Any] = {}
    app = create_app()
    for prefix, held in ((V1, orchestrator.router.routes), ("", openai.router.routes),
                         ("/mirror", mirror.mirror_router.routes), ("", app.routes)):
        for route in held:
            if not isinstance(route, APIRoute):
                continue
            for method in route.methods:
                found[(method, prefix + route.path_format)] = route.endpoint
    # What the app really answers, whatever the routers above were walked as.
    served = {(m.upper(), p) for p, methods in app.openapi()["paths"].items() for m in methods}
    assert served <= set(found), f"served but not walked: {sorted(served - set(found))}"
    return {key: fn for key, fn in found.items() if key in served}


def test_every_route_is_in_the_table_and_the_table_names_no_other():
    found = set(routes())
    undeclared = sorted(found - set(OWNERS))
    assert not undeclared, (
        f"{undeclared} has no owner. Say who may call it in OWNERS, in this change."
    )
    assert not sorted(set(OWNERS) - found), "the table names routes that are gone"


def test_a_handler_calls_the_check_its_row_names_and_no_other():
    for key, endpoint in routes().items():
        called = set(CALL.findall(inspect.getsource(endpoint)))
        want = {CHECK[OWNERS[key]]} if OWNERS[key] in CHECK else set()
        assert called == want, f"{key} is the {OWNERS[key]}'s and calls {sorted(called) or 'nothing'}"


def _dummy(schema: dict[str, Any], spec: dict[str, Any]) -> Any:
    """A value the route's own validation takes, so the answer is about who asked."""
    if "$ref" in schema:
        return _dummy(spec["components"]["schemas"][schema["$ref"].rsplit("/", 1)[1]], spec)
    for many in ("anyOf", "oneOf", "allOf"):
        if many in schema:
            return _dummy(schema[many][0], spec)
    kind = schema.get("type")
    if kind == "object":
        return {
            name: _dummy(schema["properties"][name], spec) for name in schema.get("required", [])
        }
    if kind == "integer":
        return int(schema.get("minimum", schema.get("exclusiveMinimum", 0) + 1))
    if kind == "number":
        return float(schema.get("minimum", 1))
    if kind == "boolean":
        return False
    if kind == "array":
        return [_dummy(schema.get("items", {}), spec)] * schema.get("minItems", 0)
    return "ab" * max(1, schema.get("minLength", 0))


async def _ask(client, spec, method: str, path: str, token: str) -> int:
    op = spec["paths"][path][method.lower()]
    query = {
        p["name"]: _dummy(p["schema"], spec)
        for p in op.get("parameters", []) if p["in"] == "query" and p.get("required")
    }
    kwargs: dict[str, Any] = {"params": query}
    body = op.get("requestBody", {}).get("content", {})
    if "application/json" in body:
        kwargs["json"] = _dummy(body["application/json"]["schema"], spec)
    elif body:
        kwargs["content"] = b"\x00" * 16
    if token:
        kwargs["headers"] = {"authorization": f"Bearer {token}"}
    r = await client.request(method, re.sub(r"\{(\w+)\}", "1", path), **kwargs)
    return r.status_code


async def test_no_credential_and_the_wrong_one_are_both_turned_away():
    from daemon.coordinator import create_app

    app = create_app()
    spec = app.openapi()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        device = (await client.post(f"{V1}/workers/register", json={
            "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0,
        }, headers={"authorization": f"Bearer {SECRET}"})).json()["token"]

        for (method, path), owner in sorted(OWNERS.items()):
            if owner in (DEVICE, OWNER, PERSON):
                bare = await _ask(client, spec, method, path, "")
                assert bare == 401, f"{method} {path} answered {bare} to nobody"
            if owner in (OWNER, PERSON):
                # A machine in the pool is not its owner, and not a person with a key.
                got = await _ask(client, spec, method, path, device)
                assert got == 401, f"{method} {path} answered {got} to a worker's token"
            if owner == DEVICE:
                # The owner's token is not a machine. (It is a person: whoever
                # runs the pool may talk to the model it serves.)
                got = await _ask(client, spec, method, path, OPERATOR)
                assert got == 401, f"{method} {path} answered {got} to the owner's token"
            if owner == ANYONE and "{" not in path and path != f"{V1}/events":
                got = await _ask(client, spec, method, path, "")
                assert got == 200, f"{method} {path} answered {got} to a page nobody signed in to"
