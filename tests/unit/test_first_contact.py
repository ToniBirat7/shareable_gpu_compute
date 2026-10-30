"""The first-contact multicast packets carry no authority."""

from __future__ import annotations

import struct

from daemon.first_contact import CABLE_QUERY, CABLE_REPLY, mdns_response


def _query(name: str, qtype: int = 12) -> bytes:
    body = b"".join(bytes((len(part),)) + part.encode("ascii") for part in name.split(".")) + b"\0"
    return b"\x12\x34\0\0\0\1\0\0\0\0\0\0" + body + struct.pack("!HH", qtype, 0x8001)


def test_cable_discovery_has_a_fixed_nonsecret_message() -> None:
    assert CABLE_QUERY == b"DSCP-DISCOVER/1 cable"
    assert CABLE_REPLY == b"DSCP-COORDINATOR/1"
    assert b"GPU-" not in CABLE_QUERY


def test_mdns_answers_only_the_dscp_ptr_and_advertises_the_listener_port() -> None:
    answer = mdns_response(_query("_dscp._tcp.local"), 47615)
    assert answer is not None
    assert answer[:2] == b"\x12\x34"
    assert struct.unpack_from("!H", answer, 6)[0] == 1
    def name(value: str) -> bytes:
        return b"".join(bytes((len(part),)) + part.encode() for part in value.split(".")) + b"\0"

    srv = struct.pack("!HHH", 0, 0, 47615) + name("dscp-coordinator.local")
    assert answer.endswith(srv)
    assert mdns_response(_query("_other._tcp.local"), 47615) is None
    assert mdns_response(_query("_dscp._tcp.local", qtype=1), 47615) is None
