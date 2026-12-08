"""What a worker says about its network interfaces, and the order a peer tries them.

The orchestrator used to know one address per worker: whichever one that
worker's kernel picked to reach the orchestrator. On a laptop with a cable and
Wi-Fi that is the Wi-Fi address, so a pipeline whose two stages sat either end
of a cable sent every activation through the air beside it.

A worker now advertises every interface that could carry the data plane,
labelled by what it is. The orchestrator turns the listening end's list into an
ordered list of candidates for the dialling end, and `daemon/net/paths.py` tries
them in that order. The ordering is here because it is a policy - cable first,
measured best path before guessed ones, the address that has always worked kept
- and a policy belongs where it can be tested without two machines.

What is **not** here: which interface on the *dialling* machine a link-local
address is reached through. That is a zone index local to the dialler, and only
the dialler's supervisor can supply it.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Literal

Kind = Literal["wired", "wireless", "tunnel", "other"]
KINDS: tuple[str, ...] = ("wired", "wireless", "tunnel", "other")
# What a measured link may say it went over: an advertised kind, or `route`,
# which `dial_candidates` itself gives a worker's registered address when that
# address is not among its endpoints (127.0.0.1 with the orchestrator on the
# same machine). Refusing it threw away every probe such a pool measured.
LINK_KINDS: tuple[str, ...] = (*KINDS, "route")

# A cable first; an interface we could not classify next, because it is more
# often a USB Ethernet adapter than anything slower; Wi-Fi after; an overlay
# such as Tailscale last, because it is Wi-Fi with encryption and a relay on top.
_RANK = {"wired": 0, "other": 1, "wireless": 2, "tunnel": 3}

# Enough for a cable, Wi-Fi, a tunnel and both families of each. A worker that
# reports more is reporting Docker bridges, which carry nothing a peer can use.
MAX_ENDPOINTS = 16
MAX_CANDIDATES = 8


@dataclass(frozen=True)
class Endpoint:
    """One address on one interface of a worker."""

    addr: str
    kind: str = "other"
    iface: str = ""
    # Negotiated link speed in megabits, as the OS reports it. Zero is unknown,
    # which is what Wi-Fi usually says and what a VM always says.
    mbps: int = 0

    def __post_init__(self) -> None:
        # Checked before parsing: `ipaddress` accepts `fe80::1%3`, and a zone is
        # an interface index on the machine that sent it - meaningless anywhere
        # else, and wrong on the dialler if it happened to parse.
        if "%" in self.addr:
            raise ValueError(f"{self.addr}: an advertised address carries no zone")
        ip = ipaddress.ip_address(self.addr)
        if self.kind not in KINDS:
            raise ValueError(f"endpoint kind must be one of {KINDS}, got {self.kind!r}")
        if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
            raise ValueError(f"{self.addr} is not an address a peer can reach")

    @property
    def link_local(self) -> bool:
        return ipaddress.ip_address(self.addr).is_link_local


@dataclass(frozen=True)
class DialCandidate:
    """One entry in the list a dialling stage tries, in order."""

    addr: str
    port: int
    kind: str
    link_local: bool

    def as_dict(self) -> dict[str, object]:
        return {"addr": self.addr, "port": self.port, "kind": self.kind,
                "link_local": self.link_local}


def parse_endpoints(raw: list[dict[str, object]]) -> tuple[Endpoint, ...]:
    """Validate what a worker sent. Raises `ValueError` on the first bad entry.

    Refused whole rather than filtered, because a worker sending a malformed
    address is a worker with a bug, and quietly planning around half its list
    would hide it.
    """
    if len(raw) > MAX_ENDPOINTS:
        raise ValueError(f"at most {MAX_ENDPOINTS} endpoints, got {len(raw)}")
    out: list[Endpoint] = []
    seen: set[str] = set()
    for item in raw:
        ep = Endpoint(
            addr=str(item.get("addr", "")),
            kind=str(item.get("kind", "other")),
            iface=str(item.get("iface", ""))[:64],
            mbps=max(0, int(item.get("mbps", 0) or 0)),  # type: ignore[call-overload]
        )
        if ep.addr not in seen:
            seen.add(ep.addr)
            out.append(ep)
    return tuple(out)


def dial_candidates(
    endpoints: tuple[Endpoint, ...],
    host: str,
    port: int,
    measured_addr: str = "",
) -> list[DialCandidate]:
    """The listening worker's addresses, in the order its peer should try them.

    By kind first (D43, amending D28's order):

    1. Wired addresses, link-local before routed: a bare cable between two
       laptops has only link-local, and on a switch both work equally. A
       cable answers in microseconds or not at all, so trying it first costs
       nothing when it is unplugged.
    2. Direct addresses: the registered `host` (what this worker's kernel uses
       to reach the orchestrator, known to route) when it is not a tunnel,
       then the rest by kind. A peer on the same Wi-Fi is reached over the
       air, not through WireGuard over the same radio (D101); where AP
       isolation drops it, that costs one connect deadline.
    3. Tunnels last, the host first among them when it is one.

    The address a probe from this dialler actually reached goes first within
    its own kind, and never ahead of another kind: a path measured while the
    cable was down must not outrank the cable once it is back (D103).

    Deduplicated by address, so the host appearing among the endpoints is tried
    once, at the earlier of its two positions.
    """
    by_addr = {e.addr: e for e in endpoints}

    def cand(addr: str, kind: str | None = None) -> DialCandidate | None:
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return None
        ep = by_addr.get(addr)
        return DialCandidate(
            addr=addr, port=port,
            kind=kind or (ep.kind if ep is not None else "other"),
            link_local=ip.is_link_local,
        )

    def tier(kind: str) -> int:
        return 0 if kind == "wired" else 2 if kind == "tunnel" else 1

    host_c = cand(host, None if host in by_addr else "route") if host else None
    ordered: list[DialCandidate | None] = [
        cand(e.addr) for e in sorted(
            (e for e in endpoints if e.kind == "wired"),
            key=lambda e: (not e.link_local, -e.mbps),
        )
    ]
    if host_c is not None and host_c.kind != "tunnel":
        ordered.append(host_c)
    ordered.extend(
        cand(e.addr) for e in sorted(endpoints, key=lambda e: _RANK.get(e.kind, 9))
        if e.kind not in ("wired", "tunnel")
    )
    if host_c is not None and host_c.kind == "tunnel":
        ordered.append(host_c)
    ordered.extend(cand(e.addr) for e in endpoints if e.kind == "tunnel")
    if measured_addr:
        measured = cand(measured_addr)
        if measured is not None:
            # First within its own tier, in front of the first candidate of it.
            want = tier(measured.kind)
            at = next(
                (i for i, c in enumerate(ordered) if c is not None and tier(c.kind) >= want),
                len(ordered),
            )
            ordered.insert(at, measured)

    out: list[DialCandidate] = []
    seen: set[str] = set()
    for c in ordered:
        if c is None or c.addr in seen:
            continue
        seen.add(c.addr)
        out.append(c)
    return out[:MAX_CANDIDATES]


def dial_spec(candidates: list[DialCandidate]) -> str:
    """The legacy one-address form: the first routable candidate, as `host:port`.

    What an older worker reads from `dial`. A link-local address cannot be it,
    because without the dialler's zone it is not dialable, so this skips them.
    """
    for c in candidates:
        if not c.link_local:
            # Unbracketed even for IPv6: the old trainer splits on the last
            # colon, which is exactly what this string was before candidates.
            return f"{c.addr}:{c.port}"
    return ""
