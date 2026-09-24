#!/usr/bin/env python3
"""Prove a cable between two laptops carries data, and measure it against Wi-Fi.

One file, standard library only, Python 3.8+, on Windows, macOS or Linux, so it
can be handed to anyone's laptop on a USB stick. Nothing to configure: plug a
cable into both machines, keep both on Wi-Fi, and run

    laptop A:   python3 link_check.py serve
    laptop B:   python3 link_check.py test

B finds A on every path it can - the cable by IPv6 link-local multicast (D28:
a bare cable has no DHCP, and every OS gives it a `fe80::` address anyway), and
Wi-Fi through the address A reports for its default route - then measures each
path the same way:

- **integrity**: every frame is DSCP's own data-plane frame (`!QBI`: length,
  kind, CRC-32 over kind and payload, as `daemon/net/wire.py` writes it), and
  the receiver checks every CRC and that nothing was lost;
- **latency**: round trips of a 64-byte message and of a 4 KB one, the size of
  one inference hop (one position's activation for a ~2B model in bf16);
- **throughput**: seconds of 1 MiB frames each way, the shape of pipeline
  activations and gradients.

It prints the comparison, what it means for DSCP's traffic, and writes the whole
result as JSON next to where it ran. `check` prints what this machine has and
what might block it, without talking to anyone.

The DSCP data plane itself is tested by `scripts/ops/cable_compare.py`, which
needs the worker on both machines; this needs only Python, which is why it is
the first thing to run. `scripts/spikes/spike1_netcheck.py` is its ancestor:
Wi-Fi only, one path, an address typed by hand.

Ports: TCP and UDP 47598 on the machine running `serve`, and UDP 47598 on the
one running `test` if it has an inbound firewall (Linux with ufw does; Windows
and macOS allow a reply to their own discovery). `docs/reference/CABLE_TEST.md`
is the step-by-step guide.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import select
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

# Flushed, so `serve` shows each session as it happens even when its output is
# redirected to a file.
say_ = partial(print, flush=True)

PORT = 47598
# A link-scope group of our own. ff02::1 (all nodes) is joined implicitly and
# some stacks refuse to join it again; a private group is joined explicitly and
# behaves the same everywhere.
GROUP = "ff02::d5c9"
MAGIC = "dscp-link-check/1"

# daemon/net/wire.py's frame: 8-byte length, 1-byte kind, CRC-32 over the kind
# and the payload. tests/unit/test_link_check.py holds the two in lockstep.
HEADER = struct.Struct("!QBI")
KIND_JSON = 2
KIND_RAW = 4
# The data plane allows 256 MB; this tool only ever sends 1 MiB frames, and a
# listener on a shared Wi-Fi should not let a stranger make it allocate more.
MAX_FRAME = 16 * 1024 * 1024
# How long `serve` will stream for one request. Uncapped, one request from
# anyone on the network could keep this laptop transmitting indefinitely.
SERVE_MAX_SECONDS = 30.0
# Below this a header and its payload go in one send, so a small message is one
# packet rather than two - the difference is most of a small round trip.
JOIN_BELOW = 64 * 1024

BULK = 1 << 20      # one throughput frame
SMALL = 64          # a control-sized message
HOP = 4096          # one inference hop
PINGS_SMALL = 400
PINGS_HOP = 200

CONNECT_TIMEOUT_S = 8.0
DISCOVER_S = 3.0

# What the numbers mean for DSCP, in bytes: shown beside every measured path.
WORKLOADS = [
    ("one training activation (4 MiB, a 1B model's micro-batch)", 4 * 1024 * 1024),
    ("SmolLM2-360M weights in bf16 (a checkpoint or a stage's share)", 362_000_000 * 2),
    ("SmolLM2-360M outer-sync shard in fp32 (G > 1, every outer step)", 362_000_000 * 4),
]


# ─────────────────────────── this machine ───────────────────────────


@dataclass
class Iface:
    index: int
    name: str
    kind: str                    # wired | wireless | loopback | virtual
    speed: int | None = None     # Mb/s, where the OS says
    carrier: bool | None = None  # cable detected, where the OS says

    def describe(self) -> str:
        bits = [self.kind]
        if self.speed:
            bits.append(f"{self.speed} Mb/s")
        if self.carrier is not None:
            bits.append("link up" if self.carrier else "no link")
        return f"{self.name} ({', '.join(bits)})"


def _forced_wired() -> set[str]:
    """`DSCP_WIRED_IFACES`, as the worker reads it: a USB adapter with an odd
    name, or a veth standing in for a cable in a test."""
    return {n.strip() for n in os.environ.get("DSCP_WIRED_IFACES", "").split(",") if n.strip()}


def _mac_wifi_devices() -> set[str]:
    try:
        out = subprocess.run(["networksetup", "-listallhardwareports"], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    wifi, port = set(), ""
    for line in out.splitlines():
        if line.startswith("Hardware Port:"):
            port = line.split(":", 1)[1].strip()
        elif line.startswith("Device:") and port in ("Wi-Fi", "AirPort"):
            wifi.add(line.split(":", 1)[1].strip())
    return wifi


def _kind(name: str, mac_wifi: set[str], forced: set[str]) -> str:
    if name in forced:
        return "wired"
    low = name.lower()
    if sys.platform.startswith("linux"):
        base = Path("/sys/class/net") / name
        if name == "lo":
            return "loopback"
        if (base / "wireless").exists() or (base / "phy80211").exists():
            return "wireless"
        # A physical device, USB and Thunderbolt adapters included. Bridges,
        # veths, docker, tailscale and VPNs have no `device`.
        return "wired" if (base / "device").exists() else "virtual"
    if sys.platform == "win32":
        # Windows names interfaces by type: ethernet_32769, wireless_32768.
        for prefix, kind in (("loopback", "loopback"), ("wireless", "wireless"),
                             ("ethernet", "wired")):
            if low.startswith(prefix):
                return kind
        return "virtual"
    if sys.platform == "darwin":
        if low.startswith("lo"):
            return "loopback"
        if name in mac_wifi:
            return "wireless"
        # en* that is not Wi-Fi is Ethernet or a USB/Thunderbolt adapter;
        # bridge0 is the Thunderbolt Bridge, which is a cable too.
        return "wired" if low.startswith(("en", "bridge")) else "virtual"
    return "wired" if low.startswith(("en", "eth")) else "virtual"


def _linux_link(name: str) -> tuple[int | None, bool | None]:
    if not sys.platform.startswith("linux"):
        return None, None
    base = Path("/sys/class/net") / name
    speed: int | None = None
    carrier: bool | None = None
    with contextlib.suppress(OSError, ValueError):
        s = int((base / "speed").read_text().strip())
        speed = s if s > 0 else None
    try:
        carrier = (base / "carrier").read_text().strip() == "1"
    except OSError:
        carrier = False      # reading carrier fails exactly when the link is down
    return speed, carrier


def interfaces() -> list[Iface]:
    try:
        pairs = socket.if_nameindex()
    except OSError:
        pairs = []
    mac_wifi = _mac_wifi_devices() if sys.platform == "darwin" else set()
    forced = _forced_wired()
    out = []
    for index, name in pairs:
        speed, carrier = _linux_link(name)
        out.append(Iface(index, name, _kind(name, mac_wifi, forced), speed, carrier))
    return out


def link_local_addresses() -> list[tuple[str, str]]:
    """(interface, fe80:: address) for this machine: what to type into `--peer`
    on the other side when discovery is blocked."""
    found: list[tuple[str, str]] = []
    if sys.platform.startswith("linux"):
        with contextlib.suppress(OSError):
            for line in Path("/proc/net/if_inet6").read_text().splitlines():
                raw, _idx, _plen, scope, _flags, name = line.split()[:6]
                if scope == "20":
                    addr = ":".join(raw[i:i + 4] for i in range(0, 32, 4))
                    found.append((name, socket.inet_ntop(
                        socket.AF_INET6, socket.inet_pton(socket.AF_INET6, addr))))
    elif sys.platform == "darwin":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            out = subprocess.run(["ifconfig"], capture_output=True, text=True,
                                 timeout=5).stdout
            name = ""
            for line in out.splitlines():
                if line and not line[0].isspace():
                    name = line.split(":", 1)[0]
                elif line.strip().startswith("inet6 fe80:"):
                    found.append((name, line.split()[1].split("%")[0]))
    else:
        names = dict(_safe_nameindex())
        with contextlib.suppress(OSError):
            for *_, sa in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET6):
                host = str(sa[0]).split("%")[0]
                if host.lower().startswith("fe80:"):
                    found.append((names.get(int(sa[3]), str(sa[3])), host))
    return sorted(set(found))


def _safe_nameindex() -> list[tuple[int, str]]:
    try:
        return socket.if_nameindex()
    except OSError:
        return []


def default_ipv4() -> str | None:
    """The address this machine's default route leaves from - its Wi-Fi address
    while a bare cable, which has no gateway, is plugged in. Connecting a UDP
    socket sends nothing; it only asks the routing table."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))
        return str(s.getsockname()[0])
    except OSError:
        return None
    finally:
        s.close()


def egress_interface(ip: str) -> str | None:
    """Which local interface reaches `ip`, where the OS will say without admin."""
    try:
        if sys.platform.startswith("linux"):
            out = subprocess.run(["ip", "-o", "route", "get", ip], capture_output=True,
                                 text=True, timeout=5).stdout.split()
            return out[out.index("dev") + 1] if "dev" in out else None
        if sys.platform == "darwin":
            out = subprocess.run(["route", "-n", "get", ip], capture_output=True, text=True,
                                 timeout=5).stdout
            for line in out.splitlines():
                if line.strip().startswith("interface:"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
    return None


# ─────────────────────────── framing ───────────────────────────


def checksum(kind: int, payload: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(payload, zlib.crc32(bytes([kind])))


def send_frame(sock: socket.socket, kind: int, payload: bytes | memoryview,
               crc: int | None = None) -> None:
    head = HEADER.pack(len(payload), kind, checksum(kind, payload) if crc is None else crc)
    if len(payload) < JOIN_BELOW:
        sock.sendall(head + payload)
    else:
        sock.sendall(head)
        sock.sendall(payload)


def send_json(sock: socket.socket, obj: dict[str, Any]) -> None:
    send_frame(sock, KIND_JSON, json.dumps(obj).encode())


class Reader:
    """Reads frames into one reused buffer; a payload is a view of it."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.head = bytearray(HEADER.size)
        self.buf = bytearray(BULK)

    def _fill(self, view: memoryview) -> None:
        got = 0
        while got < len(view):
            n = self.sock.recv_into(view[got:])
            if n == 0:
                raise ConnectionError("the other laptop closed the connection")
            got += n

    def frame(self) -> tuple[int, memoryview, bool]:
        """(kind, payload, CRC matched). A mismatch is counted by the caller,
        not raised: counting corrupt frames is the point of the exercise."""
        self._fill(memoryview(self.head))
        size, kind, crc = HEADER.unpack(self.head)
        if size > MAX_FRAME:
            raise ConnectionError(f"a {size} byte frame is not one this tool sends")
        if size > len(self.buf):
            self.buf = bytearray(size)
        view = memoryview(self.buf)[:size]
        self._fill(view)
        return kind, view, checksum(kind, view) == crc

    def json(self) -> dict[str, Any]:
        kind, view, ok = self.frame()
        if kind != KIND_JSON or not ok:
            raise ConnectionError("expected a control message and got something else")
        return dict(json.loads(bytes(view)))


def _tune(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


# ─────────────────────────── serve ───────────────────────────


def _serve_session(conn: socket.socket, peer: str, say: Any) -> None:
    _tune(conn)
    conn.settimeout(120)
    r = Reader(conn)
    hello = r.json()
    if hello.get("magic") != MAGIC:
        return
    send_json(conn, {"magic": MAGIC, "name": socket.gethostname(), "os": platform.platform()})
    say(f"  {hello.get('name', '?')} connected from {peer}")
    payload = b""
    while True:
        kind, view, ok = r.frame()
        if kind == KIND_RAW:
            # Echo, for the round trips. Sent back as received, CRC and all, so
            # a frame corrupted on the way in is caught on the way back.
            send_frame(conn, KIND_RAW, view)
            continue
        msg = json.loads(bytes(view))
        op = msg.get("op")
        if op == "sink":
            first, got, frames, corrupt = 0.0, 0, 0, 0
            while True:
                kind, view, ok = r.frame()
                if kind == KIND_JSON:
                    break
                if not first:
                    first = time.perf_counter()
                got += len(view)
                frames += 1
                corrupt += 0 if ok else 1
            send_json(conn, {"bytes": got, "frames": frames, "corrupt": corrupt,
                             "seconds": time.perf_counter() - first if first else 0.0})
        elif op == "source":
            size = max(1, min(int(msg.get("size", BULK)), BULK))
            if len(payload) != size:
                payload = os.urandom(size)
            crc = checksum(KIND_RAW, payload)
            deadline = time.perf_counter() + min(float(msg.get("seconds", 5)), SERVE_MAX_SECONDS)
            sent = frames = 0
            while time.perf_counter() < deadline:
                send_frame(conn, KIND_RAW, payload, crc)
                sent += size
                frames += 1
            send_json(conn, {"bytes": sent, "frames": frames})
        elif op == "bye":
            for line in msg.get("summary", []):
                say(f"  {line}")
            return


def _answer_discovery(socks: list[socket.socket], stop: threading.Event, port: int,
                      say: Any) -> None:
    by_index = {i.index: i for i in interfaces()}
    joined_at = 0.0
    while not stop.is_set():
        if time.monotonic() - joined_at > 2.0:
            # Again every couple of seconds: a cable plugged in after `serve`
            # started is a new interface, or an old one that just got its
            # address, and has to be joined then.
            by_index = {i.index: i for i in interfaces()}
            for i in by_index.values():
                if i.kind != "loopback":
                    _join(socks[0], i.index)
            joined_at = time.monotonic()
        ready, _, _ = select.select(socks, [], [], 0.5)
        for s in ready:
            try:
                data, addr = s.recvfrom(4096)
                msg = json.loads(data)
            except (OSError, ValueError):
                continue
            if not isinstance(msg, dict) or msg.get("magic") != MAGIC or msg.get("op") != "who":
                continue
            arrived = by_index.get(int(addr[3])) if len(addr) == 4 else None
            reply = {
                "magic": MAGIC, "op": "here", "nonce": msg.get("nonce"),
                "name": socket.gethostname(), "os": platform.system(), "port": port,
                "ipv4": default_ipv4(), "ssid": wifi_ssid(),
                "iface": ({"name": arrived.name, "kind": arrived.kind, "speed": arrived.speed}
                          if arrived else None),
            }
            with contextlib.suppress(OSError):
                s.sendto(json.dumps(reply).encode(), addr)


def _join(s6: socket.socket, index: int) -> None:
    opt = getattr(socket, "IPV6_JOIN_GROUP", getattr(socket, "IPV6_ADD_MEMBERSHIP", None))
    if opt is None:
        return
    mreq = socket.inet_pton(socket.AF_INET6, GROUP) + struct.pack("@I", index)
    with contextlib.suppress(OSError):     # already joined, or no address yet
        s6.setsockopt(socket.IPPROTO_IPV6, opt, mreq)


def _udp_pair(port: int) -> tuple[socket.socket, socket.socket]:
    """One IPv6 socket for the cable and one IPv4 for broadcast, on one port.
    The IPv6 one is v6-only, or it would claim the IPv4 port too."""
    s6 = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    s6.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    s4 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s4.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s4.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    for s, host in ((s6, "::"), (s4, "0.0.0.0")):
        try:
            s.bind((host, port))
        except OSError:
            s.bind((host, 0))
    return s6, s4


def listen_tcp(port: int) -> socket.socket:
    if socket.has_dualstack_ipv6():
        return socket.create_server(("::", port), family=socket.AF_INET6,
                                    dualstack_ipv6=True)
    return socket.create_server(("0.0.0.0", port))


def serve(port: int, stop: threading.Event | None = None, say: Any = say_,
          discovery: bool = True) -> None:
    stop = stop or threading.Event()
    srv = listen_tcp(port)
    srv.settimeout(0.5)
    if discovery:
        s6, s4 = _udp_pair(port)
        threading.Thread(target=_answer_discovery, args=([s6, s4], stop, port, say),
                         daemon=True).start()
    say(f"\nListening on TCP and UDP {port}. On the other laptop run:\n"
        f"    python3 link_check.py test\n")
    while not stop.is_set():
        try:
            conn, addr = srv.accept()
        except socket.timeout:  # noqa: UP041 - not TimeoutError before 3.10
            continue
        threading.Thread(target=_session_guarded, args=(conn, addr, say), daemon=True).start()
    srv.close()


def _session_guarded(conn: socket.socket, addr: Any, say: Any) -> None:
    peer = str(addr[0])
    try:
        _serve_session(conn, peer, say)
    except (OSError, ConnectionError, ValueError) as exc:
        say(f"  session from {peer} ended: {exc}")
    finally:
        conn.close()


# ─────────────────────────── test ───────────────────────────


@dataclass
class Route:
    label: str          # what the path is, for people
    medium: str         # cable | wifi | other
    host: str
    scope: int = 0
    local: str = ""     # our interface, where known
    remote: dict[str, Any] | None = None
    result: dict[str, Any] = field(default_factory=dict)

    def sockaddr(self, port: int) -> tuple[Any, ...]:
        if ":" in self.host:
            return (self.host, port, 0, self.scope)
        return (self.host, port)


def discover(ifaces: list[Iface], port: int, wait_s: float = DISCOVER_S
             ) -> list[tuple[dict[str, Any], tuple[Any, ...]]]:
    """Ask every interface who is there. Returns (reply, address it came from)."""
    nonce = os.urandom(8).hex()
    query = json.dumps({"magic": MAGIC, "op": "who", "nonce": nonce}).encode()
    s6, s4 = _udp_pair(port)
    replies: dict[tuple[Any, ...], dict[str, Any]] = {}
    end = time.monotonic() + wait_s
    next_send = 0.0
    try:
        while time.monotonic() < end:
            if time.monotonic() >= next_send:
                for i in ifaces:
                    if i.kind == "loopback":
                        continue
                    with contextlib.suppress(OSError):
                        s6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_MULTICAST_IF, i.index)
                        s6.sendto(query, (GROUP, port, 0, i.index))
                with contextlib.suppress(OSError):
                    s4.sendto(query, ("255.255.255.255", port))
                next_send = time.monotonic() + 0.5
            ready, _, _ = select.select([s6, s4], [], [], 0.1)
            for s in ready:
                try:
                    data, addr = s.recvfrom(4096)
                    msg = json.loads(data)
                except (OSError, ValueError):
                    continue
                if isinstance(msg, dict) and msg.get("magic") == MAGIC \
                        and msg.get("nonce") == nonce and msg.get("op") == "here":
                    key = (str(addr[0]).split("%")[0], addr[3] if len(addr) == 4 else 0)
                    replies[key] = {**msg, "_addr": addr}
    finally:
        s6.close()
        s4.close()
    return [(r, r.pop("_addr")) for r in replies.values()]


def plan_paths(ifaces: list[Iface], found: list[tuple[dict[str, Any], tuple[Any, ...]]],
               manual: list[str]) -> list[Route]:
    by_index = {i.index: i for i in ifaces}
    by_name = {i.name: i for i in ifaces}
    paths: list[Route] = []
    wireless_ll: list[Route] = []
    ipv4s: list[tuple[str, dict[str, Any] | None]] = []
    for reply, addr in found:
        host = str(addr[0]).split("%")[0]
        if len(addr) == 4:
            mine = by_index.get(int(addr[3]))
            if mine is None:
                continue
            p = Route(label=f"cable via {mine.describe()}", medium="cable", host=host,
                      scope=int(addr[3]), local=mine.name,
                      remote={"host": reply.get("name"), "os": reply.get("os"),
                              **(reply.get("iface") or {})})
            if mine.kind == "wired":
                paths.append(p)
            elif mine.kind == "wireless":
                p.label, p.medium = f"Wi-Fi via {mine.name} (IPv6 link-local)", "wifi"
                wireless_ll.append(p)
        else:
            ipv4s.append((host, None))
        if reply.get("ipv4"):
            ipv4s.append((str(reply["ipv4"]), None))
    seen: set[str] = set()
    for ip, _ in ipv4s:
        if ip in seen:
            continue
        seen.add(ip)
        dev = egress_interface(ip)
        kind = by_name[dev].kind if dev in by_name else ""
        if ip.startswith("169.254.") or kind == "wired":
            medium, label = "cable", f"cable via {dev or '?'} (IPv4 {ip})"
        elif kind == "wireless":
            medium, label = "wifi", f"Wi-Fi via {dev} (IPv4 {ip})"
        else:
            medium, label = "wifi", f"default route, IPv4 {ip} (usually Wi-Fi)"
        paths.append(Route(label=label, medium=medium, host=ip, local=dev or ""))
    if not any(p.medium == "wifi" for p in paths):
        paths.extend(wireless_ll)
    for spec in manual:
        host, _, zone = spec.partition("%")
        scope = 0
        if zone:
            scope = int(zone) if zone.isdigit() else (by_name[zone].index if zone in by_name else 0)
        mine = by_index.get(scope)
        medium = "cable" if (mine and mine.kind == "wired") or host.startswith("169.254.") \
            else "other"
        paths.append(Route(label=f"{spec} (given with --peer)", medium=medium, host=host,
                           scope=scope, local=mine.name if mine else ""))
    return paths


def _rtt(sock: socket.socket, r: Reader, size: int, count: int) -> dict[str, float]:
    payload = os.urandom(size)
    crc = checksum(KIND_RAW, payload)
    samples = []
    bad = 0
    for i in range(count + 20):
        t0 = time.perf_counter()
        send_frame(sock, KIND_RAW, payload, crc)
        kind, view, ok = r.frame()
        dt = time.perf_counter() - t0
        if kind != KIND_RAW or len(view) != size:
            raise ConnectionError("the echo came back as something else")
        bad += 0 if ok and bytes(view) == payload else 1
        if i >= 20:                        # the first few warm the path up
            samples.append(dt * 1000)
    q = statistics.quantiles(samples, n=100)
    return {"p50_ms": round(statistics.median(samples), 3), "p90_ms": round(q[89], 3),
            "p99_ms": round(q[98], 3), "max_ms": round(max(samples), 3),
            "samples": len(samples), "corrupt": bad}


def _upload(sock: socket.socket, r: Reader, seconds: float) -> dict[str, Any]:
    payload = os.urandom(BULK)
    crc = checksum(KIND_RAW, payload)
    send_json(sock, {"op": "sink"})
    sent = frames = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        send_frame(sock, KIND_RAW, payload, crc)
        sent += BULK
        frames += 1
    send_json(sock, {"op": "end"})
    theirs = r.json()
    elapsed = time.perf_counter() - t0
    return {"mb_s": round(sent / elapsed / 1e6, 2), "bytes": sent, "frames": frames,
            "seconds": round(elapsed, 3), "received": theirs.get("bytes"),
            "corrupt": theirs.get("corrupt"),
            "intact": theirs.get("bytes") == sent and theirs.get("frames") == frames
            and theirs.get("corrupt") == 0}


def _download(sock: socket.socket, r: Reader, seconds: float) -> dict[str, Any]:
    send_json(sock, {"op": "source", "seconds": seconds, "size": BULK})
    got = frames = corrupt = 0
    t0 = time.perf_counter()
    while True:
        kind, view, ok = r.frame()
        if kind == KIND_JSON:
            theirs = dict(json.loads(bytes(view)))
            break
        got += len(view)
        frames += 1
        corrupt += 0 if ok else 1
    elapsed = time.perf_counter() - t0
    return {"mb_s": round(got / elapsed / 1e6, 2), "bytes": got, "frames": frames,
            "seconds": round(elapsed, 3), "sent": theirs.get("bytes"), "corrupt": corrupt,
            "intact": theirs.get("bytes") == got and theirs.get("frames") == frames
            and corrupt == 0}


def link_counters(name: str) -> dict[str, int]:
    """The kernel's error and drop counters for one interface (Linux only).
    A cable that carries every byte intact can still be dropping and resending
    frames underneath TCP, and this is where that shows."""
    out: dict[str, int] = {}
    if not (sys.platform.startswith("linux") and name):
        return out
    base = Path("/sys/class/net") / name / "statistics"
    for key in ("rx_errors", "tx_errors", "rx_dropped", "tx_dropped", "rx_crc_errors"):
        with contextlib.suppress(OSError, ValueError):
            out[key] = int((base / key).read_text())
    return out


_EADDRNOTAVAIL = {99, 49, 10049}     # Linux, macOS/BSD, Windows


def _explain(exc: Exception, path: Route) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, OSError) and exc.errno in _EADDRNOTAVAIL and path.host.startswith("fe80"):
        text += (f" -> this laptop's own address on {path.local or 'the cable'} is not usable "
                 "yet. On Linux, NetworkManager is usually still trying DHCP on it: run "
                 "`nmcli con up dscp-cable` (guide, level 1 step 3) and test again.")
    elif isinstance(exc, OSError) and (isinstance(exc, TimeoutError) or "timed out" in str(exc)):
        text += (" -> nothing answered. The other laptop's firewall, `serve` not running, "
                 "or (over Wi-Fi) the access point keeping laptops apart.")
    return text


def measure(path: Route, port: int, seconds: float, say: Any = say_) -> dict[str, Any]:
    before = link_counters(path.local)
    result = _measure(path, port, seconds, say)
    after = link_counters(path.local)
    if result.get("ok") and before and after:
        result["link_errors"] = {k: after[k] - before[k] for k in before if k in after}
        _speed, _ = _linux_link(path.local)
        result["speed_after"] = _speed
    return result


def _measure(path: Route, port: int, seconds: float, say: Any) -> dict[str, Any]:
    family = socket.AF_INET6 if ":" in path.host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.settimeout(CONNECT_TIMEOUT_S)
    try:
        sock.connect(path.sockaddr(port))
        _tune(sock)
        sock.settimeout(max(60.0, seconds * 6))
        r = Reader(sock)
        send_json(sock, {"magic": MAGIC, "name": socket.gethostname()})
        them = r.json()
        say(f"    connected to {them.get('name')}; round trips ...")
        small = _rtt(sock, r, SMALL, PINGS_SMALL)
        hop = _rtt(sock, r, HOP, PINGS_HOP)
        say(f"    {small['p50_ms']} ms per small round trip; upload for {seconds:g} s ...")
        up = _upload(sock, r, seconds)
        say(f"    upload {up['mb_s']} MB/s; download for {seconds:g} s ...")
        down = _download(sock, r, seconds)
        say(f"    download {down['mb_s']} MB/s")
        result = {"ok": True, "peer": them.get("name"), "rtt_small": small, "rtt_hop": hop,
                  "upload": up, "download": down,
                  "intact": up["intact"] and down["intact"]
                  and small["corrupt"] == 0 and hop["corrupt"] == 0}
        send_json(sock, {"op": "bye", "summary": [
            f"{path.label}: {up['mb_s']} MB/s up, {down['mb_s']} MB/s down, "
            f"{small['p50_ms']} ms round trip, "
            + ("data intact" if result["intact"] else "DATA DAMAGED OR LOST")]})
        return result
    except (OSError, ConnectionError, ValueError) as exc:
        return {"ok": False, "error": _explain(exc, path)}
    finally:
        sock.close()


def _secs(n_bytes: int, mb_s: float) -> str:
    s = n_bytes / (mb_s * 1e6)
    return f"{s * 1000:.0f} ms" if s < 1 else f"{s:.1f} s"


def report(paths: list[Route], say: Any = say_) -> list[str]:
    """Print the verdict. Returns the lines, which also go into the JSON."""
    lines: list[str] = []

    def out(line: str = "") -> None:
        lines.append(line)
        say(line)

    done = [p for p in paths if p.result.get("ok")]
    out("\n=== results ===")
    out(f"{'path':<56} {'round trip':>11} {'4 KB hop':>9} {'upload':>11} {'download':>11}  data")
    for p in paths:
        r = p.result
        if not r.get("ok"):
            out(f"{p.label[:56]:<56} failed: {r.get('error', 'not run')}")
            continue
        out(f"{p.label[:56]:<56} {r['rtt_small']['p50_ms']:>8.2f} ms {r['rtt_hop']['p50_ms']:>6.2f} ms"
            f" {r['upload']['mb_s']:>7.1f} MB/s {r['download']['mb_s']:>7.1f} MB/s"
            f"  {'intact' if r['intact'] else 'DAMAGED'}")
    cable = [p for p in done if p.medium == "cable"]
    wifi = [p for p in done if p.medium == "wifi"]
    other = [p for p in done if p.medium == "other"]
    out()
    if cable:
        best = max(cable, key=lambda p: p.result["upload"]["mb_s"] + p.result["download"]["mb_s"])
        r = best.result
        moved = (r["upload"]["bytes"] + r["download"]["bytes"]) / 1e6
        out(f"CABLE WORKS: {moved:.0f} MB crossed {best.local or 'the cable'} both ways, "
            + ("every frame's CRC matched and nothing was lost."
               if r["intact"] else "BUT SOME FRAMES WERE DAMAGED OR LOST - see the guide."))
        errs = {k: v for k, v in (r.get("link_errors") or {}).items() if v}
        if r.get("link_errors") is not None:
            out("  link error counters during the test: "
                + (", ".join(f"{k} +{v}" for k, v in errs.items()) if errs else "all zero"))
        remote = best.remote or {}
        if remote.get("host"):
            out(f"  the other end is {remote['host']} ({remote.get('os', '?')}), on its "
                f"{remote.get('name', '?')} ({remote.get('kind', '?')}"
                + (f", {remote['speed']} Mb/s" if remote.get("speed") else "") + ")")
    else:
        out("NO CABLE PATH WAS MEASURED. See `python3 link_check.py check` and the guide.")
    if cable and wifi:
        c = max(cable, key=lambda p: p.result["upload"]["mb_s"])
        w = max(wifi, key=lambda p: p.result["upload"]["mb_s"])
        cr, wr = c.result, w.result
        up = cr["upload"]["mb_s"] / max(wr["upload"]["mb_s"], 1e-9)
        down = cr["download"]["mb_s"] / max(wr["download"]["mb_s"], 1e-9)
        lat = wr["rtt_hop"]["p50_ms"] / max(cr["rtt_hop"]["p50_ms"], 1e-9)
        tail = wr["rtt_hop"]["p99_ms"] / max(cr["rtt_hop"]["p99_ms"], 1e-9)
        out(f"CABLE vs WI-FI: {up:.1f}x the upload, {down:.1f}x the download, "
            f"{lat:.1f}x lower round trip ({tail:.1f}x lower at the 99th percentile).")
    elif cable:
        out("No Wi-Fi path was measured, so there is nothing to compare against: see "
            "'Wi-Fi did not answer' in the guide.")
    if done:
        out("\nWhat that means for DSCP's traffic (average of both directions):")
        for name, n in WORKLOADS:
            cells = []
            for label, group in (("cable", cable), ("Wi-Fi", wifi), ("--peer", other)):
                if group:
                    r = max(group, key=lambda p: p.result["upload"]["mb_s"]).result
                    rate = (r["upload"]["mb_s"] + r["download"]["mb_s"]) / 2
                    cells.append(f"{label} {_secs(n, rate)}")
            out(f"  {name}: {', '.join(cells)}")
        for label, group in (("cable", cable), ("Wi-Fi", wifi), ("--peer", other)):
            if group:
                r = max(group, key=lambda p: p.result["upload"]["mb_s"]).result
                out(f"  one inference hop over {label}: {r['rtt_hop']['p50_ms']:.2f} ms "
                    f"(99th percentile {r['rtt_hop']['p99_ms']:.2f} ms)")
        for p in cable:
            out("  " + speed_note(p))
    return lines


def speed_note(p: Route) -> str:
    """What the carried rate says about the link, against what the OS claims.

    The claim can be stale: on 2026-09-24 both ends of a real cable reported
    100 Mb/s while 292 MB crossed in 5 s, which is 464 Mb/s. Bytes counted at
    the far end are the measurement; the reported speed is only a hint.
    """
    r = p.result
    carried = (r["upload"]["mb_s"] + r["download"]["mb_s"]) / 2 * 8
    speed = r.get("speed_after") or next(
        (i.speed for i in interfaces() if i.name == p.local), None)
    if not speed:
        return (f"note: {p.local or 'the cable'} carried {carried:.0f} Mb/s; this OS does not "
                "report the negotiated speed.")
    if carried > speed * 1.05:
        return (f"note: {p.local} reports {speed} Mb/s but carried {carried:.0f} Mb/s, which "
                "that speed cannot. The reported figure is stale; ask the driver with "
                f"`ethtool {p.local}` (see 'Link speed' in the guide).")
    if carried < 0.6 * speed:
        return (f"note: {p.local} negotiated {speed} Mb/s and carried {carried:.0f} Mb/s, "
                f"{100 * carried / speed:.0f}% of it; see 'Slower than the link speed' in the guide.")
    if speed < 1000:
        return (f"note: {p.local} negotiated only {speed} Mb/s and carried about that. A gigabit "
                "port on both ends and a Cat5e or better cable should give 1000.")
    return f"note: {p.local} negotiated {speed} Mb/s and carried {carried:.0f} Mb/s of it."


def run_test(args: argparse.Namespace) -> int:
    ifaces = interfaces()
    print(describe_machine(ifaces))
    found = []
    if not args.no_discovery:
        print(f"\nLooking for the other laptop on every interface ({DISCOVER_S:g} s) ...")
        found = discover(ifaces, args.port)
    for reply, addr in found:
        where = str(addr[0]).split("%")[0]
        via = next((i.name for i in ifaces if len(addr) == 4 and i.index == addr[3]), "IPv4")
        print(f"  found {reply.get('name')} ({reply.get('os')}) at {where} via {via}")
    mine_ssid = wifi_ssid()
    theirs = {str(rep.get("ssid")) for rep, _ in found if rep.get("ssid")}
    if mine_ssid and theirs and mine_ssid not in theirs:
        print(f"  NOTE: this laptop is on Wi-Fi '{mine_ssid}' and the other on "
              f"'{', '.join(sorted(theirs))}'. For the comparison, join the same one: two "
              "networks (or two bands of one router) may not route between their clients.")
    paths = plan_paths(ifaces, found, args.peer or [])
    if not paths:
        print("\nNothing answered and no --peer was given.")
        print(hints(ifaces))
        return 2
    print(f"\nMeasuring {len(paths)} path(s), about {2 * args.seconds + 3:.0f} s each:")
    for p in paths:
        print(f"  {p.label}")
        p.result = measure(p, args.port, args.seconds)
        if not p.result["ok"]:
            # Once more: Wi-Fi drops a connection attempt now and then, and a
            # cable port NetworkManager is still bringing up settles in seconds.
            print(f"    failed: {p.result['error']}\n    trying once more in 3 s ...")
            time.sleep(3)
            p.result = measure(p, args.port, args.seconds)
            if not p.result["ok"]:
                print(f"    failed again: {p.result['error']}")
    lines = report(paths)
    if not any(p.medium == "cable" and p.result.get("ok") for p in paths):
        print(hints(ifaces))
    out = Path(args.out or f"link-check-{socket.gethostname()}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    out.write_text(json.dumps({
        "tool": MAGIC, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(), "os": platform.platform(),
        "python": platform.python_version(), "seconds": args.seconds,
        "interfaces": [vars(i) for i in ifaces],
        "paths": [vars(p) for p in paths],
        "summary": lines,
    }, indent=2))
    print(f"\nFull result: {out.resolve()}")
    ok_cable = any(p.medium == "cable" and p.result.get("ok") and p.result.get("intact")
                   for p in paths)
    return 0 if ok_cable else 1


# ─────────────────────────── check ───────────────────────────


def describe_machine(ifaces: list[Iface]) -> str:
    lines = [f"This machine: {socket.gethostname()}, {platform.platform()}, "
             f"Python {platform.python_version()}"]
    for kind in ("wired", "wireless"):
        these = [i for i in ifaces if i.kind == kind]
        lines.append(f"  {kind:<9}: " + (", ".join(i.describe() for i in these) or "none"))
    lines.append(f"  Wi-Fi network: {wifi_ssid() or 'unknown'}")
    lines.append(f"  default route leaves from: {default_ipv4() or 'nowhere (no Wi-Fi?)'}")
    ll = [f"{addr}%{name}" for name, addr in link_local_addresses()
          if any(i.name == name and i.kind in ("wired", "wireless") for i in ifaces)]
    lines.append("  link-local addresses: " + (", ".join(ll) or "none on a wired or Wi-Fi port"))
    return "\n".join(lines)


def wifi_ssid() -> str | None:
    """The Wi-Fi network this laptop is on, where the OS says without admin.
    Two laptops on differently named networks - even two bands of one router -
    may not reach each other, and nothing else on screen would show it."""
    try:
        if sys.platform.startswith("linux"):
            out = subprocess.run(["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"],
                                 capture_output=True, text=True, timeout=5).stdout
            for line in out.splitlines():
                if line.startswith("yes:"):
                    return line[4:].replace("\\:", ":") or None
        elif sys.platform == "win32":
            out = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True,
                                 text=True, timeout=5).stdout
            for line in out.splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "SSID":
                    return value.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def networkmanager_state(ifaces: list[Iface]) -> list[str]:
    """What NetworkManager is doing with each wired port, on Linux.

    A port still on the default DHCP profile keeps retrying and resets its
    link-local address between attempts; that is exactly what made the first
    real cable test fail with "Cannot assign requested address". And a profile
    added twice under one name (an Enter pressed early) leaves one without the
    link-local settings, which `nmcli con up dscp-cable` may then pick."""
    if not sys.platform.startswith("linux"):
        return []
    try:
        dev = subprocess.run(["nmcli", "-t", "-f", "DEVICE,STATE,CONNECTION", "device"],
                             capture_output=True, text=True, timeout=5).stdout
        cons = subprocess.run(["nmcli", "-t", "-f", "NAME,UUID", "con", "show"],
                              capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    out: list[str] = []
    wired = {i.name for i in ifaces if i.kind == "wired"}
    for line in dev.splitlines():
        parts = line.split(":")
        if len(parts) < 3 or parts[0] not in wired:
            continue
        name, state, con = parts[0], parts[1], ":".join(parts[2:])
        out.append(f"  NetworkManager: {name} is {state or '?'}"
                   + (f" on '{con}'" if con else ""))
        if con and con != "dscp-cable" and "connected" not in state.replace("disconnected", ""):
            out.append(f"    -> it is still trying '{con}'. Run: nmcli con up dscp-cable")
        elif con and con != "dscp-cable":
            out.append(f"    -> '{con}' is active, not dscp-cable. For a bare cable run: "
                       "nmcli con up dscp-cable")
    dupes = [ln.split(":")[1] for ln in cons.splitlines() if ln.startswith("dscp-cable:")]
    if len(dupes) > 1:
        out.append(f"  NetworkManager: {len(dupes)} profiles are named dscp-cable. Delete them "
                   "all and add one: " + "; ".join(f"nmcli con delete {u}" for u in dupes))
    return out


def hints(ifaces: list[Iface]) -> str:
    wired = [i for i in ifaces if i.kind == "wired"]
    ll_names = {name for name, _ in link_local_addresses()}
    out = ["", "What to check:"]
    out.extend(networkmanager_state(ifaces))
    if not wired:
        out.append("  - No wired port found. A USB or Thunderbolt Ethernet adapter counts once "
                   "plugged in; if yours is named oddly, set DSCP_WIRED_IFACES=<name>.")
    for i in wired:
        if i.carrier is False:
            out.append(f"  - {i.name}: no link. Both ends plugged in, both laptops awake, "
                       "port lights on? Try the cable in another port or another cable.")
        elif sys.platform.startswith("linux") and i.name not in ll_names:
            out.append(f"  - {i.name} has a link but no fe80:: address. On NetworkManager, once:\n"
                       f"      nmcli con add type ethernet ifname {i.name} con-name dscp-cable "
                       f"connection.autoconnect no connection.permissions user:$USER "
                       f"ipv4.method link-local ipv6.method link-local\n"
                       f"    then, with the cable in: nmcli con up dscp-cable")
    out.append("  - Is `python3 link_check.py serve` running on the other laptop?")
    out.append(firewall_hint())
    out.append("  - Discovery blocked? Type the address `serve` printed: "
               "python3 link_check.py test --peer fe80::...%<your port>")
    return "\n".join(out)


def firewall_hint() -> str:
    if sys.platform.startswith("linux"):
        return ("  - Firewall (Linux, ufw), only on the ports the test uses:\n"
                "      sudo ufw allow in on <cable port> to any port 47598 comment 'dscp link check'\n"
                "      sudo ufw allow in on <Wi-Fi port> from <other laptop's Wi-Fi address> "
                "to any port 47598 comment 'dscp link check'\n"
                "    Remove afterwards: sudo ufw status numbered, then sudo ufw delete <number>.")
    if sys.platform == "win32":
        return ("  - Firewall (Windows): when Windows asks about Python, tick BOTH Private and "
                "Public - a cable with no router is a Public 'Unidentified network'.")
    if sys.platform == "darwin":
        return "  - Firewall (macOS): click Allow when macOS asks about Python."
    return "  - Firewall: allow TCP and UDP 47598 in."


def run_check(_args: argparse.Namespace) -> int:
    ifaces = interfaces()
    print(describe_machine(ifaces))
    print(hints(ifaces))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="what this machine has, and what might block it")
    s = sub.add_parser("serve", help="wait for the other laptop (run this first)")
    t = sub.add_parser("test", help="find the other laptop and measure every path")
    for p in (s, t):
        p.add_argument("--port", type=int, default=PORT)
    t.add_argument("--seconds", type=float, default=5.0, help="per direction, per path")
    t.add_argument("--peer", action="append",
                   help="an address to test as well (repeatable): 192.168.1.20 or fe80::1%%eth0")
    t.add_argument("--no-discovery", action="store_true", help="only test --peer addresses")
    t.add_argument("--out", help="where to write the JSON result")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        return run_check(args)
    if args.cmd == "serve":
        say_(describe_machine(interfaces()))
        say_(firewall_hint())
        try:
            serve(args.port)
        except KeyboardInterrupt:
            print("\nstopped")
        return 0
    return run_test(args)


if __name__ == "__main__":
    sys.exit(main())
