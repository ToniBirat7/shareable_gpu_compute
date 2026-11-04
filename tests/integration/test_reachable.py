"""A machine asks the pool to dial it back (Sprint O, the reachability self-test).

A firewall that drops incoming connections is invisible from inside the machine
and looks to every other machine like a dead peer. The machine listens and
asks; the coordinator dials the address the request came from and says what
answered; a closed answer makes that machine the end of each link that dials.
"""

from __future__ import annotations

import socket

import httpx
import pytest

from daemon.scheduler.topology import carries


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


async def enrol(client, node_id: str):
    return await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
        "tflops": 12.7, "gpu_name": "RTX 3060", "host": "10.0.0.9",
    })


async def worker(client, node_id: str) -> dict:
    listed = (await client.get("/api/v1/workers")).json()["workers"]
    return next(w for w in listed if w["node_id"] == node_id)


async def test_a_listening_port_is_reached_and_a_closed_one_is_said_to_be(client, monkeypatch):
    from daemon.api import orchestrator

    monkeypatch.setattr(orchestrator, "REACH_TIMEOUT_S", 0.5)
    await enrol(client, "lab0")
    await enrol(client, "lab1")
    assert (await worker(client, "lab0"))["dialable"] is None

    # The test client's requests come from 127.0.0.1, so that is what is dialled.
    with socket.socket() as listening:
        listening.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listening.bind(("127.0.0.1", 47599))
        listening.listen()
        r = await client.post("/api/v1/workers/lab0/reachable", json={"ports": [47599, 47600]})
    assert r.status_code == 200, r.text
    assert r.json() == {"address": "127.0.0.1", "ports": {"47599": True, "47600": False}}
    assert (await worker(client, "lab0"))["dialable"] is False

    # Closed to the coordinator is closed to every peer that has not measured
    # the port itself, on every port a boundary could listen on - and says
    # nothing about the other direction.
    ports = orchestrator._registry.ports()
    assert not carries(ports, "lab1", "lab0", 47600)
    assert not carries(ports, "lab1", "lab0", 47607)
    assert carries(ports, "lab0", "lab1", 47600)

    # A peer that got through knows better than the coordinator's guess.
    await client.post("/api/v1/workers/port",
                      json={"src": "lab1", "dst": "lab0", "port": 47601, "ok": True})
    ports = orchestrator._registry.ports()
    assert carries(ports, "lab1", "lab0", 47601) and not carries(ports, "lab1", "lab0", 47600)

    # The firewall opened: the next test clears it.
    with socket.socket() as listening:
        listening.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listening.bind(("127.0.0.1", 47600))
        listening.listen()
        r = await client.post("/api/v1/workers/lab0/reachable", json={"ports": [47600]})
    assert r.json()["ports"] == {"47600": True}
    assert (await worker(client, "lab0"))["dialable"] is True
    assert carries(orchestrator._registry.ports(), "lab1", "lab0", 47600)


async def test_a_probe_that_found_no_path_closes_the_pair_until_one_is_measured(client):
    """A failed link probe was printed and dropped, and a pair never measured is
    assumed usable, so two laptops on Wi-Fi with client isolation were planned
    across a boundary that could never connect (S11). Said, it is closed in that
    direction on every port a boundary could use, and only in that one."""
    from daemon.api import orchestrator

    await enrol(client, "lab0")
    await enrol(client, "lab1")
    await client.post("/api/v1/workers/port",
                      json={"src": "lab0", "dst": "lab1", "port": 47603, "ok": True})
    r = await client.post("/api/v1/workers/unreached", json={"src": "lab0", "dst": "lab1"})
    assert r.status_code == 200, r.text
    ports = orchestrator._registry.ports()
    assert not carries(ports, "lab0", "lab1", 47600)
    assert not carries(ports, "lab0", "lab1", 47619)
    # A port a stage measured open is not overruled by a probe that found none.
    assert carries(ports, "lab0", "lab1", 47603)
    assert carries(ports, "lab1", "lab0", 47600)
    assert (await client.post("/api/v1/workers/unreached",
                              json={"src": "lab0", "dst": "nobody"})).status_code == 404

    # A later probe that gets through opens it again.
    r = await client.post("/api/v1/workers/link",
                          json={"src": "lab0", "dst": "lab1", "mb_s": 12.0})
    assert r.status_code == 200, r.text
    assert carries(orchestrator._registry.ports(), "lab0", "lab1", 47600)


async def test_only_this_programs_ports_are_dialled_and_only_for_a_known_machine(client):
    """Anything else is a port scanner lent to whoever holds a worker's token."""
    await enrol(client, "lab0")
    for ports in ([22], [47599, 8000], [], [47599] * 5):
        r = await client.post("/api/v1/workers/lab0/reachable", json={"ports": ports})
        assert r.status_code == 422, (ports, r.text)
    # No address in the body to be dialled instead of the caller's own.
    r = await client.post("/api/v1/workers/lab0/reachable",
                          json={"ports": [47620], "address": "10.0.0.1", "host": "10.0.0.1"})
    assert r.status_code == 200 and r.json()["address"] == "127.0.0.1"
    assert (await client.post("/api/v1/workers/nobody/reachable",
                              json={"ports": [47599]})).status_code == 404


async def test_a_second_cards_block_of_ports_is_dialled_and_only_its_own(client):
    """O15: card 1 registers 47630, so 47629 to 47650 are its ports and the first card's are not."""
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "lab0-gpu1", "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
        "tflops": 12.7, "gpu_name": "RTX 3060", "host": "10.0.0.9", "port": 47630,
    })
    assert r.status_code == 200, r.text
    for ports in ([47629, 47630], [47650]):
        r = await client.post("/api/v1/workers/lab0-gpu1/reachable", json={"ports": ports})
        assert r.status_code == 200, (ports, r.text)
    for ports in ([47599], [47600], [47651]):
        r = await client.post("/api/v1/workers/lab0-gpu1/reachable", json={"ports": ports})
        assert r.status_code == 422, (ports, r.text)


def test_a_machine_open_at_one_address_is_one_a_peer_can_dial():
    """A peer is handed every address and tries them in turn, so the firewall
    that closes the Wi-Fi and leaves the cable has not closed the machine."""
    from daemon.node.workers import WorkerRegistry, WorkerReport

    reg = WorkerRegistry()
    for name in ("lab0", "lab1"):
        reg.register(WorkerReport(node_id=name, tier=1, vram_free_gb=8.0, vram_total_gb=8.0,
                                  tflops=12.7, port=47600))
    reg.set_dialable("lab0", {47599: False, 47600: False}, "10.0.1.5")
    assert reg.dialable_of("lab0") is False
    reg.set_dialable("lab0", {47599: True, 47600: True}, "10.0.0.5", first=False)
    assert reg.dialable_of("lab0") is True
    assert carries(reg.ports(), "lab1", "lab0", 47600)

    # The next round starts over: the cable was pulled, and only Wi-Fi asks.
    reg.set_dialable("lab0", {47599: False, 47600: False}, "10.0.1.5")
    assert reg.dialable_of("lab0") is False
    assert not carries(reg.ports(), "lab1", "lab0", 47600)
