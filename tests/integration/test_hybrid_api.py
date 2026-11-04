"""Wire + Wi-Fi through the orchestrator's own surface.

Two laptops joined by a cable and both on Wi-Fi: register with every interface,
be told who to probe, report the cable, and receive a link whose first
candidate is the cable. The unit tests cover each rule; this covers that the
rules are actually reachable over HTTP, which is where the single-address bug
lived - the solver had link measurements and nothing ever sent one.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"

A_CABLE, B_CABLE = "fe80::a", "fe80::b"
A_AIR, B_AIR = "192.168.1.10", "192.168.1.11"


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    yield
    reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


async def register(client, node_id: str, cable: str, air: str, vram: float = 8.0):
    return await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": 1, "vram_free_gb": vram, "vram_total_gb": vram,
        "tflops": 12.7, "gpu_name": "RTX 3060", "host": air,
        "endpoints": [
            {"addr": cable, "kind": "wired", "iface": "enp3s0", "mbps": 1000},
            {"addr": air, "kind": "wireless", "iface": "wlp4s0"},
        ],
    })


async def test_every_interface_is_advertised_and_shown(client):
    r = await register(client, "a", A_CABLE, A_AIR)
    assert r.status_code == 200, r.text
    assert "probe_token" in r.json()
    w = (await client.get("/api/v1/workers")).json()["workers"][0]
    assert [(e["addr"], e["kind"]) for e in w["endpoints"]] == [
        (A_CABLE, "wired"), (A_AIR, "wireless"),
    ]


async def test_an_endpoint_with_a_zone_is_refused(client):
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "a", "tier": 1, "vram_free_gb": 8.0,
        "endpoints": [{"addr": "fe80::a%3", "kind": "wired"}],
    })
    assert r.status_code == 422


async def test_an_idle_worker_is_told_who_to_probe_and_how(client):
    await register(client, "a", A_CABLE, A_AIR)
    await register(client, "b", B_CABLE, B_AIR)
    body = (await client.get("/api/v1/workers/a/probe-targets")).json()
    (t,) = body["targets"]
    assert t["node_id"] == "b"
    assert t["probe_port"] == 47599
    assert t["candidates"][0] == {
        "addr": B_CABLE, "port": 47599, "kind": "wired", "link_local": True,
    }


async def test_measured_links_outlive_a_coordinator_restart(client, tmp_path):
    """Machines probe only while idle, and links were kept in memory alone: after
    the pilot's coordinator restarted at 17:42 on 2026-11-03 with both machines
    training, every link read unmeasured for the rest of the run. Kept with their
    time, they come back with their age, and only then go stale."""
    import time

    from daemon.api.orchestrator import reset_state
    from daemon.node.workers import LINK_KEPT_S

    db = str(tmp_path / "orch.db")
    reset_state(db)
    await register(client, "a", A_CABLE, A_AIR)
    await register(client, "b", B_CABLE, B_AIR)
    for src, dst, addr in (("a", "b", B_CABLE), ("b", "a", A_CABLE)):
        r = await client.post("/api/v1/workers/link", json={
            "src": src, "dst": dst, "mb_s": 112.4, "via_addr": addr, "via_kind": "wired",
            "port": 47600,
        })
        assert r.status_code == 200, r.text

    reset_state(db)
    links = (await client.get("/api/v1/workers/links")).json()
    assert links["islands"] == [["a", "b"]], "the cable is known again with nobody probing"
    assert {(x["src"], x["dst"], x["mb_s"], x["kind"]) for x in links["links"]} == {
        ("a", "b", 112.4, "wired"), ("b", "a", 112.4, "wired"),
    }

    # One measured longer ago than a link is kept is not brought back.
    from daemon.api import orchestrator

    assert orchestrator._store is not None
    orchestrator._store.save_link("a", "b", 3.0, addr=B_AIR, kind="wireless", port=None,
                                  at=time.time() - LINK_KEPT_S - 60)
    reset_state(db)
    assert {(x["src"], x["dst"]) for x in (await client.get("/api/v1/workers/links")).json()["links"]} \
        == {("b", "a")}


async def test_a_probe_through_the_cable_makes_an_island_and_leads_the_link(client):
    # Two 12 GB machines: an 8B model at bfloat16 needs both, so there is a
    # boundary for the cable to carry.
    await register(client, "a", A_CABLE, A_AIR, vram=12.0)
    await register(client, "b", B_CABLE, B_AIR, vram=12.0)
    for src, dst, addr in (("a", "b", B_CABLE), ("b", "a", A_CABLE)):
        r = await client.post("/api/v1/workers/link", json={
            "src": src, "dst": dst, "mb_s": 112.4, "via_addr": addr, "via_kind": "wired",
        })
        assert r.status_code == 200, r.text

    links = (await client.get("/api/v1/workers/links")).json()
    assert links["islands"] == [["a", "b"]]
    assert {x["kind"] for x in links["links"]} == {"wired"}
    # Measured recently, so neither is offered for probing again.
    assert (await client.get("/api/v1/workers/a/probe-targets")).json()["targets"] == []

    r = await client.post("/api/v1/jobs", json={
        "model_name": "Qwen3-8B",
        "config": json.loads((CONFIGS / "qwen3-8b.json").read_text()),
        "seq_len": 256, "dtype": "bfloat16",
    })
    assert r.status_code == 200, r.text

    ends = []
    for n in ("a", "b"):
        a = (await client.get(f"/api/v1/workers/{n}/assignment")).json()
        if a["assigned"]:
            ends.extend(x for x in (a["upstream"], a["downstream"]) if x)
    dialler = next(e for e in ends if e["dial"])
    first = dialler["candidates"][0]
    assert first["kind"] == "wired" and first["link_local"]
    assert first["addr"] in (A_CABLE, B_CABLE)
    # And the legacy string an older worker reads is the Wi-Fi address, the one
    # it can dial without a zone.
    assert dialler["dial"].rsplit(":", 1)[0] in (A_AIR, B_AIR)


async def test_an_unknown_path_kind_is_refused(client):
    await register(client, "a", A_CABLE, A_AIR)
    r = await client.post("/api/v1/workers/link", json={
        "src": "a", "dst": "b", "mb_s": 10, "via_kind": "carrier-pigeon",
    })
    assert r.status_code == 422


async def test_a_probe_over_the_registered_route_is_recorded(client):
    # `route` is the kind `dial_candidates` gives a registered address that is
    # not among the worker's endpoints; a probe that reached it reports it back.
    await register(client, "a", A_CABLE, A_AIR)
    await register(client, "b", B_CABLE, B_AIR)
    r = await client.post("/api/v1/workers/link", json={
        "src": "a", "dst": "b", "mb_s": 10, "via_addr": "127.0.0.1", "via_kind": "route",
    })
    assert r.status_code == 200, r.text


async def test_the_orchestrator_names_its_addresses_for_the_heavy_path(client):
    """A worker on a cable to the orchestrator keeps whichever of these it
    reaches through its wired interface, and compares `instance` to be sure it
    found this orchestrator rather than another one on the same wire."""
    body = (await client.get("/api/v1/endpoints")).json()
    assert len(body["instance"]) == 32
    assert "127.0.0.1" not in body["addrs"] and "::1" not in body["addrs"]
    assert all("%" not in a for a in body["addrs"])
