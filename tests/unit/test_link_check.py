"""Tests for `scripts/ops/link_check.py`, the two-laptop cable check.

It is one standalone file so it can be handed to a laptop that has never seen
this repository, which means it carries its own copy of the data-plane frame.
The first thing pinned here is that the copy is the frame: a check that proves
some other format crosses a cable proves nothing about DSCP's.

Then that it finds the cable over the paths it is given, and that a session
measures and verifies end to end, on loopback.
"""

from __future__ import annotations

import importlib.util
import socket
import sys
import threading
from pathlib import Path

import pytest

from daemon.net import wire

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def lc():
    spec = importlib.util.spec_from_file_location(
        "link_check", REPO / "scripts" / "ops" / "link_check.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["link_check"] = mod     # dataclasses resolve their module by name
    spec.loader.exec_module(mod)
    return mod


# ───────────────────────── the frame is the data plane's ─────────────────────────


def test_the_header_and_kinds_are_the_wire_formats(lc):
    assert lc.HEADER.format == wire._HEADER.format
    assert (lc.KIND_JSON, lc.KIND_RAW) == (wire.KIND_JSON, wire.KIND_RAW)
    assert lc.checksum(4, b"payload") == wire._checksum(4, b"payload")


def test_a_frame_it_sends_is_one_the_data_plane_reads(lc):
    a, b = socket.socketpair()
    with a, b:
        lc.send_frame(a, lc.KIND_RAW, b"x" * 70_000)       # past the join threshold
        lc.send_json(a, {"op": "end"})
        assert wire.recv_frame(b) == (wire.KIND_RAW, bytearray(b"x" * 70_000))
        kind, payload = wire.recv_frame(b)
        assert kind == wire.KIND_JSON and payload == b'{"op": "end"}'


def test_a_frame_the_data_plane_sends_is_one_it_reads(lc):
    a, b = socket.socketpair()
    with a, b:
        wire.send_frame(a, wire.KIND_RAW, b"activation")
        kind, view, ok = lc.Reader(b).frame()
        assert (kind, bytes(view), ok) == (wire.KIND_RAW, b"activation", True)


def test_a_damaged_frame_is_counted_not_trusted(lc):
    a, b = socket.socketpair()
    with a, b:
        good = lc.checksum(lc.KIND_RAW, b"activation")
        lc.send_frame(a, lc.KIND_RAW, b"activatiom", crc=good)
        _, _, ok = lc.Reader(b).frame()
        assert ok is False


# ───────────────────────── finding the cable ─────────────────────────


def _ifaces(lc):
    return [lc.Iface(2, "enp3s0", "wired", 1000, True),
            lc.Iface(3, "wlp4s0", "wireless", None, True)]


def test_a_reply_through_the_wired_port_is_the_cable_and_its_ipv4_is_wi_fi(lc, monkeypatch):
    monkeypatch.setattr(lc, "egress_interface", lambda ip: "wlp4s0")
    reply = {"name": "friend", "os": "Windows", "ipv4": "192.168.1.20",
             "iface": {"name": "ethernet_32769", "kind": "wired", "speed": None}}
    paths = lc.plan_paths(_ifaces(lc), [(reply, ("fe80::1", 47598, 0, 2))], [])
    assert [(p.medium, p.host, p.scope) for p in paths] == [
        ("cable", "fe80::1", 2), ("wifi", "192.168.1.20", 0)]
    assert paths[0].remote["host"] == "friend"


def test_the_same_address_found_twice_is_measured_once(lc, monkeypatch):
    monkeypatch.setattr(lc, "egress_interface", lambda ip: "wlp4s0")
    reply = {"ipv4": "192.168.1.20"}
    found = [(reply, ("192.168.1.20", 47598)), (dict(reply), ("fe80::1", 47598, 0, 2))]
    assert [p.host for p in lc.plan_paths(_ifaces(lc), found, [])].count("192.168.1.20") == 1


def test_wi_fi_link_local_is_used_only_when_there_is_no_routed_address(lc):
    found = [({"name": "friend"}, ("fe80::9", 47598, 0, 3))]
    [p] = lc.plan_paths(_ifaces(lc), found, [])
    assert (p.medium, p.host) == ("wifi", "fe80::9")


def test_a_peer_typed_by_hand_takes_its_zone_by_name(lc):
    [p] = lc.plan_paths(_ifaces(lc), [], ["fe80::1%enp3s0"])
    assert (p.medium, p.host, p.scope) == ("cable", "fe80::1", 2)


# ───────────────────────── a session, end to end ─────────────────────────


def test_a_session_measures_and_verifies_both_directions(lc):
    stop = threading.Event()
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    t = threading.Thread(target=lc.serve, args=(port, stop, lambda *_: None, False),
                         daemon=True)
    t.start()
    try:
        route = lc.Route(label="loopback", medium="other", host="127.0.0.1")
        for _ in range(50):
            result = lc.measure(route, port, 0.2, say=lambda *_: None)
            if result["ok"] or "Refused" not in result.get("error", ""):
                break
            threading.Event().wait(0.05)
        assert result["ok"], result
        assert result["intact"]
        assert result["upload"]["bytes"] == result["upload"]["received"] > 0
        assert result["download"]["bytes"] == result["download"]["sent"] > 0
        assert result["rtt_small"]["samples"] == lc.PINGS_SMALL
    finally:
        stop.set()
        t.join(2)


# ───────────────────────── what the first real cable taught ─────────────────────────


def _result(lc, mb_s: float, speed: int | None):
    r = {"upload": {"mb_s": mb_s}, "download": {"mb_s": mb_s}, "speed_after": speed}
    return lc.Route(label="cable", medium="cable", host="fe80::1", local="enp3s0", result=r)


def test_a_rate_the_reported_speed_cannot_carry_calls_the_speed_stale(lc):
    """2026-09-24: both ends said 100 Mb/s while 58 MB/s (464 Mb/s) crossed.
    Blaming the cable there would send someone to buy one they do not need."""
    note = lc.speed_note(_result(lc, 58.0, 100))
    assert "stale" in note and "ethtool enp3s0" in note
    assert "Cat5e" not in note


def test_a_slow_link_that_matches_its_speed_is_called_slow(lc):
    assert "Cat5e" in lc.speed_note(_result(lc, 11.5, 100))
    assert "%" in lc.speed_note(_result(lc, 40.0, 1000))


def test_a_cable_address_that_is_not_ready_says_what_to_run(lc):
    route = lc.Route(label="cable", medium="cable", host="fe80::1", local="enp43s0")
    text = lc._explain(OSError(99, "Cannot assign requested address"), route)
    assert "nmcli con up dscp-cable" in text and "enp43s0" in text


def test_serve_will_not_stream_for_longer_than_its_cap(lc, monkeypatch):
    """A stranger on the Wi-Fi asking for a day of download gets seconds."""
    monkeypatch.setattr(lc, "SERVE_MAX_SECONDS", 0.2)
    srv = socket.create_server(("127.0.0.1", 0))    # TCP: the session sets TCP options
    b = socket.create_connection(srv.getsockname())
    a, _ = srv.accept()
    srv.close()
    t = threading.Thread(target=lc._serve_session, args=(a, "peer", lambda *_: None),
                         daemon=True)
    t.start()
    with b:
        b.settimeout(10)
        r = lc.Reader(b)
        lc.send_json(b, {"magic": lc.MAGIC})
        r.json()
        lc.send_json(b, {"op": "source", "seconds": 86_400, "size": 1 << 30})
        frames = 0
        while True:
            kind, view, _ = r.frame()
            if kind == lc.KIND_JSON:
                break
            assert len(view) <= lc.BULK
            frames += 1
        lc.send_json(b, {"op": "bye"})
    t.join(5)
    assert not t.is_alive() and frames > 0
