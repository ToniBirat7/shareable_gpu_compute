"""Which of a peer's addresses to use, and proving the right peer answered.

A machine with a cable and Wi-Fi is two paths to the same peer, and until this
module a stage only ever knew one of them: the address its peer's kernel picked
for reaching the orchestrator, which is the Wi-Fi one. A cable plugged in beside
it carried nothing.

So a link is now a **list of candidates in preference order**, built by the
orchestrator from what each worker advertises, and the dialling end tries them
in order. The cable comes first because the orchestrator puts it first; this
module only has to try them honestly and stop at the first one that proves to be
the stage the plan named.

Three rules, each of which a simpler version broke:

- **Sequential, not raced.** Happy Eyeballs opens several connections at once
  and keeps the winner. Against a listener that accepts exactly one peer, the
  listener may keep the loser, and the two ends then disagree about which socket
  is the link. A wired candidate either answers in well under a millisecond or
  not at all, so trying it first with a short deadline costs nothing when it is
  absent and wins outright when it is present.
- **Mutual handshake.** The dialler proves it holds the job token, and the
  listener now answers with the same proof. A link-local address is only
  meaningful on one wire, and on a switch full of lab machines the wrong one
  can answer; without the reply the dialler would find out on its first
  activation, as a stage failure.
- **A stranger does not end the listener.** The listener used to accept one
  connection, and a wrong token killed the stage. That made any host able to
  reach the port a way to stop a job, and it made a dialler that abandoned a
  half-open candidate indistinguishable from an attack. Now a connection that
  fails the handshake is closed and the listener waits for the next.

IPv6 link-local is the zero-configuration path. Two laptops joined by a bare
cable get an `fe80::` address on that interface on Windows, macOS and Linux
without a DHCP server, but the address means nothing without the *zone*: the
interface index on the dialling machine that the cable is plugged into. Only
the dialler knows that, so a candidate carries `scope` as a number local to the
process that dials it, and the orchestrator never sees one.
"""

from __future__ import annotations

import contextlib
import errno
import ipaddress
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass

from daemon.net.wire import NotOurPeer, Seal, WireError, harden, hello_dial, hello_listen

# How long a candidate gets to accept a TCP connection. Short for a cable: it
# is one hop, and a peer that is there answers in microseconds, so a long
# deadline only delays falling back to Wi-Fi when the cable is unplugged.
CONNECT_WIRED_S = 2.0
CONNECT_OTHER_S = 5.0

# How long the dialler waits for the listener's half of the handshake, and how
# long the listener waits for the dialler's. The listener's is shorter so that a
# stranger holding a connection open cannot outlast a real peer's patience.
ACK_TIMEOUT_S = 20.0
HELLO_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class Candidate:
    """One address a peer might be reached at.

    `label` says what the path is (`wired:enp3s0`, `wireless`, `route`) and is
    for reporting only: the order of the list is the preference, not the label.
    `scope` is the IPv6 zone, an interface index on *this* machine.
    """

    host: str
    port: int
    label: str = ""
    scope: int = 0

    @property
    def family(self) -> socket.AddressFamily:
        return socket.AF_INET6 if ":" in self.host else socket.AF_INET

    @property
    def link_local(self) -> bool:
        return self.host.lower().startswith("fe80:") or self.host.startswith("169.254.")

    @property
    def wired(self) -> bool:
        return self.label.startswith("wired")

    def sockaddr(self) -> tuple[str, int] | tuple[str, int, int, int]:
        if self.family == socket.AF_INET6:
            return (self.host, self.port, 0, self.scope)
        return (self.host, self.port)

    def __str__(self) -> str:
        if self.family == socket.AF_INET6:
            zone = f"%{self.scope}" if self.scope else ""
            return f"[{self.host}{zone}]:{self.port}"
        return f"{self.host}:{self.port}"


def _scope_of(zone: str) -> int:
    """A zone as written after `%`: an index, or an interface name."""
    if not zone:
        return 0
    if zone.isdigit():
        return int(zone)
    try:
        return socket.if_nametoindex(zone)
    except OSError as exc:
        raise ValueError(f"no interface named {zone!r} on this machine") from exc


def parse_candidate(item: str) -> Candidate:
    """`[label=]host:port`, with IPv6 in brackets and an optional `%zone`."""
    label, sep, rest = item.strip().partition("=")
    if not sep:
        label, rest = "", label
    if rest.startswith("["):
        inner, _, tail = rest[1:].partition("]")
        if not tail.startswith(":"):
            raise ValueError(f"{item!r}: an IPv6 candidate is [address]:port")
        host, _, zone = inner.partition("%")
        port_s = tail[1:]
    else:
        # The legacy form, `host:port` split on the last colon - which is also
        # how an unbracketed IPv6 `dial` from an older orchestrator reads.
        host, _, port_s = rest.rpartition(":")
        host, _, zone = host.partition("%")
        if ":" in host:
            try:
                ipaddress.IPv6Address(host)
            except ValueError as exc:
                raise ValueError(f"{item!r}: not an IPv6 address and port") from exc
    if not host or not port_s.isdigit():
        raise ValueError(f"{item!r} is not host:port")
    return Candidate(host=host, port=int(port_s), label=label, scope=_scope_of(zone))


def parse_candidates(spec: str) -> list[Candidate]:
    """A comma-separated list, in preference order. A single `host:port` is a
    list of one, which is what every orchestrator before this one sends."""
    out = [parse_candidate(p) for p in spec.split(",") if p.strip()]
    if not out:
        raise ValueError("no candidates to dial")
    return out


def _connect(c: Candidate) -> socket.socket:
    timeout = CONNECT_WIRED_S if (c.wired or c.link_local) else CONNECT_OTHER_S
    s = socket.socket(c.family, socket.SOCK_STREAM)
    try:
        s.settimeout(timeout)
        s.connect(c.sockaddr())
    except BaseException:
        s.close()
        raise
    return s


def dial(
    candidates: list[Candidate],
    token: str = "",
    who: str = "",
    timeout_s: float = 180.0,
    note: Callable[[str], None] = lambda _m: None,
) -> tuple[socket.socket, Candidate, Seal | None]:
    """Connect to the first candidate that proves to be the peer.

    The third value is what seals the link (`wire.Seal`), or `None` where there
    is no token or an end has no cipher.

    Retries the whole list until `timeout_s`, because stages start at different
    times and a cold CUDA init takes tens of seconds: a refused connection early
    on is an ordinary start-up race, not a verdict on the path.

    With a token the listener must answer the handshake, which is what makes a
    wrong machine on a shared wire a skipped candidate rather than a failed
    stage. Without one the first TCP connection wins, which is all an
    unauthenticated pool could ever have checked.
    """
    deadline = time.monotonic() + timeout_s
    failures: dict[str, str] = {}
    while True:
        refused: list[Candidate] = []
        for c in candidates:
            try:
                s = _connect(c)
            except OSError as exc:
                failures[str(c)] = str(exc) or type(exc).__name__
                refused.append(c)
                continue
            # A path preferred over this one was refused moments ago, in this
            # round. A listener that answers here now listens there too (one
            # socket takes every address), so the stages started between the
            # two tries: the preferred path is asked once more before this one
            # is taken, or the whole job runs over Wi-Fi beside a cable.
            for better in refused:
                try:
                    preferred = _connect(better)
                except OSError:
                    continue
                with contextlib.suppress(OSError):
                    s.close()
                s, c = preferred, better
                break
            try:
                # A connect deadline is not a data deadline: the first step on
                # a cold machine can outlast any sane connect timeout. `harden`
                # is what makes a blackholed link fail anyway.
                s.settimeout(None)
                harden(s)
                seal = None
                if token:
                    # Within the dial's own deadline: a wrong host answering a
                    # candidate held `dial` past `timeout_s` (wire review, 2026-11-08).
                    peer, seal = hello_dial(s, token, who, timeout=max(
                        1.0, min(ACK_TIMEOUT_S, deadline - time.monotonic())))
                    note(f"  connected to {c} ({c.label or 'unlabelled'}), peer {peer}, "
                         f"{'sealed' if seal else 'in the clear'}")
                else:
                    note(f"  connected to {c} ({c.label or 'unlabelled'})")
                return s, c, seal
            except (WireError, OSError) as exc:
                failures[str(c)] = f"handshake: {exc}"
                with contextlib.suppress(OSError):
                    s.close()
        left = deadline - time.monotonic()
        if left <= 0:
            tried = "; ".join(f"{k}: {v}" for k, v in failures.items())
            raise ConnectionError(
                f"no candidate answered within {timeout_s:.0f}s ({tried})"
            )
        time.sleep(min(1.0, left))


# How long a stage waits for its port to come free. Its own supervisor's
# dial-back check holds the data port for a few seconds every ten minutes, and
# a stage that starts in that window failed its job on EADDRINUSE (W8).
LISTEN_WAIT_S = 30.0


def listen(port: int, wait_s: float = LISTEN_WAIT_S) -> socket.socket:
    """A listening socket on every address family this machine has.

    Dual-stack where it can be, so one socket takes an IPv4 peer over Wi-Fi and
    an IPv6 link-local one over a cable. `create_server` also gets
    `SO_REUSEADDR` right per platform: on Windows it lets a second process bind
    the same port, which is not what it means anywhere else. A port in use is
    asked for again for `wait_s`, then refused as it was.
    """
    deadline = time.monotonic() + wait_s
    while True:
        try:
            if socket.has_dualstack_ipv6():
                return socket.create_server(("", port), family=socket.AF_INET6, dualstack_ipv6=True)
            return socket.create_server(("", port))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                raise
            time.sleep(0.25)


# Handshakes a listener runs at once. Past it a connection is closed unread:
# the real peer's dial tries again, and a stranger holding this many open is
# one the kernel's own limits were going to meet anyway.
MAX_HANDSHAKES = 32


def accept_peer(
    srv: socket.socket,
    token: str = "",
    who: str = "",
    note: Callable[[str], None] = lambda _m: None,
) -> tuple[socket.socket, str, Seal | None]:
    """Accept until a connection proves it is the peer. Returns it, its address
    and what seals the link.

    Each connection's handshake runs on its own thread. One at a time, a
    stranger that connected first and said nothing held the listener for its
    whole deadline, and the real peer's dial gave up meanwhile (wire review,
    2026-11-08).

    Closes `srv` once it has one: a boundary has exactly one peer, and a port
    left listening afterwards is a port a stranger can hold open.
    """
    import threading

    if not token:
        try:
            conn, addr = srv.accept()
        finally:
            srv.close()
        harden(conn)
        note(f"  peer connected from {addr[0]} (unauthenticated: no job token)")
        return conn, str(addr[0]), None

    lock = threading.Lock()
    won: list[tuple[socket.socket, str, Seal | None, str]] = []
    shaking = threading.Semaphore(MAX_HANDSHAKES)

    def shake(conn: socket.socket, host: str) -> None:
        try:
            peer, seal = hello_listen(conn, token, who, timeout=HELLO_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - anything a stranger's bytes raise
            reason = exc if isinstance(exc, NotOurPeer) else f"{type(exc).__name__}: {exc}"
            note(f"  refused a connection from {host}: {reason}")
            with contextlib.suppress(OSError):
                conn.close()
            return
        finally:
            shaking.release()
        with lock:
            if not won:
                won.append((conn, host, seal, peer))
                return
        with contextlib.suppress(OSError):
            conn.close()

    try:
        srv.settimeout(0.2)
        while True:
            with lock:
                if won:
                    break
            try:
                conn, addr = srv.accept()
            except TimeoutError:
                continue
            conn.settimeout(None)
            harden(conn)
            host = str(addr[0])
            if not shaking.acquire(blocking=False):
                note(f"  refused a connection from {host}: {MAX_HANDSHAKES} handshakes already open")
                with contextlib.suppress(OSError):
                    conn.close()
                continue
            threading.Thread(target=shake, args=(conn, host), daemon=True,
                             name=f"handshake-{host}").start()
    finally:
        srv.close()
    conn, host, seal, peer = won[0]
    note(f"  peer {peer} connected from {host} and proved it holds the job, "
         f"{'sealed' if seal else 'in the clear'}")
    return conn, host, seal
