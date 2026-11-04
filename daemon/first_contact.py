"""Small DNS-SD responder for DSCP's optional first-contact rungs."""

from __future__ import annotations

import asyncio
import os
import socket
import struct

from daemon.utils.logging import get_logger

log = get_logger(__name__)

CABLE_QUERY = b"DSCP-DISCOVER/1 cable"
CABLE_REPLY = b"DSCP-COORDINATOR/1"
SERVICE = "_dscp._tcp.local"
DISCOVERY_PORT = 47615
# RFC 6762's own port, so the pool is a service any mDNS browser can see.
MDNS_PORT = 5353
MDNS_GROUP4 = "224.0.0.251"


def _encode_name(name: str) -> bytes:
    return b"".join(bytes((len(part),)) + part.encode("ascii") for part in name.split(".")) + b"\0"


def _decode_name(packet: bytes, offset: int) -> tuple[str, int] | None:
    labels: list[str] = []
    end: int | None = None
    seen: set[int] = set()
    while offset < len(packet):
        size = packet[offset]
        if size & 0xC0 == 0xC0:
            if offset + 1 >= len(packet):
                return None
            pointer = ((size & 0x3F) << 8) | packet[offset + 1]
            if pointer in seen:
                return None
            seen.add(pointer)
            end = offset + 2 if end is None else end
            offset = pointer
            continue
        offset += 1
        if size == 0:
            return ".".join(labels).lower(), end or offset
        if size > 63 or offset + size > len(packet):
            return None
        try:
            labels.append(packet[offset : offset + size].decode("ascii"))
        except UnicodeDecodeError:
            return None
        offset += size
    return None


def mdns_response(packet: bytes, port: int) -> bytes | None:
    """Answer only a PTR question for the DSCP service, with its listener port."""
    if len(packet) < 17 or packet[2] & 0x80 or struct.unpack_from("!H", packet, 4)[0] != 1:
        return None
    decoded = _decode_name(packet, 12)
    if decoded is None:
        return None
    name, end = decoded
    if name != SERVICE or end + 4 > len(packet):
        return None
    qtype, qclass = struct.unpack_from("!HH", packet, end)
    if qtype != 12 or qclass & 0x7FFF != 1:
        return None
    question_end = end + 4
    instance = "dscp._dscp._tcp.local"
    host = "dscp-coordinator.local"
    ptr = _encode_name(instance)
    srv = struct.pack("!HHH", 0, 0, port) + _encode_name(host)
    answer = b"\xc0\x0c" + struct.pack("!HHIH", 12, 1, 120, len(ptr)) + ptr
    additional = _encode_name(instance) + struct.pack("!HHIH", 33, 1, 120, len(srv)) + srv
    header = packet[:2] + struct.pack("!HHHHH", 0x8400, 1, 1, 0, 1)
    return header + packet[12:question_end] + answer + additional


class _Responder(asyncio.DatagramProtocol):
    def __init__(self, port: int):
        self.port = port
        self.transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, address: tuple[object, ...]) -> None:
        if self.transport is None:
            return
        if data == CABLE_QUERY:
            self.transport.sendto(f"{CABLE_REPLY.decode()} {self.port}".encode(), address)
            return
        answer = mdns_response(data, self.port)
        if answer is not None:
            self.transport.sendto(answer, address)


def open_sockets(port: int) -> list[socket.socket]:
    """One receiver per interface and group, bound to the group itself.

    Bound to the group with the interface as its scope, a socket receives only
    that group's datagrams arriving on that interface: a cable query on a
    non-wired interface, or one sent unicast, reaches nothing. (Bound to the
    interface's own address instead, it received no multicast at all.)
    """
    wired = {index for index, _ in _interfaces("DSCP_DISCOVERY_WIRED_IFACES")}
    local = {index for index, _ in _interfaces("DSCP_DISCOVERY_IFACES")}
    plan = [("ff02::1", port, i) for i in sorted(wired)] + [("ff02::fb", MDNS_PORT, i) for i in sorted(local)]
    result: list[socket.socket] = []
    for group, group_port, index in plan:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        try:
            # Shared with avahi or another responder on 5353, as mDNS expects.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind((group, group_port, 0, index))
            membership = struct.pack("@16sI", socket.inet_pton(socket.AF_INET6, group), index)
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_JOIN_GROUP, membership)
            sock.setblocking(False)
            result.append(sock)
        except OSError as exc:
            # Said, not swallowed: a responder that could not bind beside avahi
            # is a rung that silently finds nothing (S16).
            log.warning("first contact not answered here", group=group, port=group_port,
                        interface=index, error=str(exc))
            sock.close()
    if (v4 := _open_v4(_interfaces("DSCP_DISCOVERY_IFACES4", socket.AF_INET))) is not None:
        result.append(v4)
    return result


def _open_v4(interfaces: list[tuple[int, str]]) -> socket.socket | None:
    """mDNS over IPv4 (S16), for a network with IPv6 off or an access point
    that forwards only IPv4 multicast. One socket in the group on every
    interface named: bound to the group, it hears nothing else, and one
    socket answers a query once however many interfaces it joined on.
    """
    if not interfaces:
        return None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((MDNS_GROUP4, MDNS_PORT))
    except OSError as exc:
        log.warning("first contact not answered over IPv4", port=MDNS_PORT, error=str(exc))
        sock.close()
        return None
    joined = 0
    for index, address in interfaces:
        try:
            # ip_mreq, the group and the interface's address: the form every
            # platform takes, where Linux's ip_mreqn with the index is its own.
            membership = socket.inet_aton(MDNS_GROUP4) + socket.inet_aton(address)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
            joined += 1
        except OSError as exc:
            log.warning("first contact not answered over IPv4", interface=index, error=str(exc))
    if not joined:
        sock.close()
        return None
    sock.setblocking(False)
    return sock


def _interfaces(variable: str, family: int = socket.AF_INET6) -> list[tuple[int, str]]:
    result: list[tuple[int, str]] = []
    for part in os.environ.get(variable, "").split(","):
        try:
            raw_index, address = part.split("=", 1)
            index = int(raw_index)
            socket.inet_pton(family, address)
        except (ValueError, OSError):
            continue
        if index > 0 and (index, address) not in result:
            result.append((index, address))
    return result


async def serve(sockets: list[socket.socket], port: int) -> None:
    if not sockets:
        return
    loop = asyncio.get_running_loop()
    transports: list[asyncio.DatagramTransport] = []
    for sock in sockets:
        try:
            transport, _ = await loop.create_datagram_endpoint(lambda: _Responder(port), sock=sock)
            transports.append(transport)
        except OSError:
            sock.close()
    if not transports:
        return
    try:
        await asyncio.Event().wait()
    finally:
        for transport in transports:
            transport.close()
