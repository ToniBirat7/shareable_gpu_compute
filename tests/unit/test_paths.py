"""Choosing among a peer's addresses, and proving the right peer answered.

Real sockets on loopback throughout. The properties under test are about what
the kernel does with a refused port, a half-open connection and a dual-stack
listener, and a mock would only restate what the code assumes about those.
"""

from __future__ import annotations

import socket
import threading

import pytest

from daemon.net import paths
from daemon.net.wire import hello_dial, hello_listen, job_token

TOKEN = job_token("pool-secret", "job1", 0)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _serve(srv: socket.socket, token: str, out: dict) -> threading.Thread:
    def run() -> None:
        try:
            out["conn"], out["peer"], out["seal"] = paths.accept_peer(srv, token, "listener")
        except BaseException as exc:  # noqa: BLE001 - reported to the test
            out["error"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


# ───────────────────────── parsing ─────────────────────────


def test_a_single_host_port_is_a_list_of_one():
    """What every orchestrator before this one sends must still dial."""
    (c,) = paths.parse_candidates("10.0.0.5:47600")
    assert (c.host, c.port, c.label, c.scope) == ("10.0.0.5", 47600, "", 0)
    assert c.family == socket.AF_INET


def test_an_ipv6_link_local_candidate_keeps_its_zone_and_its_label():
    (c,) = paths.parse_candidates("wired:enp3s0=[fe80::1a2b:3c4d%7]:47600")
    assert c.host == "fe80::1a2b:3c4d"
    assert c.scope == 7
    assert c.label == "wired:enp3s0"
    assert c.link_local and c.wired
    assert c.sockaddr() == ("fe80::1a2b:3c4d", 47600, 0, 7)
    assert str(c) == "[fe80::1a2b:3c4d%7]:47600"


def test_order_is_preserved_because_order_is_the_preference():
    cands = paths.parse_candidates(
        "wired:eth0=[fe80::1%2]:47600,wireless=192.168.1.9:47600,route=10.8.0.2:47600"
    )
    assert [c.label for c in cands] == ["wired:eth0", "wireless", "route"]


def test_the_legacy_unbracketed_ipv6_form_still_parses():
    """What `dial` has always carried for an IPv6 host, split on the last colon."""
    (c,) = paths.parse_candidates("2001:db8::5:47600")
    assert (c.host, c.port) == ("2001:db8::5", 47600)


@pytest.mark.parametrize("bad", ["", "nohost", "fe80::zz:47600", "[fe80::1]47600", "h:port"])
def test_a_malformed_candidate_is_refused_rather_than_guessed(bad):
    with pytest.raises(ValueError):
        paths.parse_candidates(bad)


def test_a_zone_named_after_an_interface_resolves_on_this_machine():
    name = socket.if_nameindex()[0][1]
    (c,) = paths.parse_candidates(f"[fe80::1%{name}]:1")
    assert c.scope == socket.if_nametoindex(name)


# ───────────────────────── dialling ─────────────────────────


def test_a_dead_candidate_falls_through_to_the_next():
    """The cable unplugged: its candidate is refused and Wi-Fi carries the job."""
    srv = paths.listen(0)
    port = srv.getsockname()[1]
    out: dict = {}
    t = _serve(srv, TOKEN, out)
    dead = _free_port()
    cands = paths.parse_candidates(
        f"wired:eth0=127.0.0.1:{dead},wireless=127.0.0.1:{port}"
    )
    s, via, _ = paths.dial(cands, TOKEN, "dialler", timeout_s=10)
    t.join(5)
    assert via.label == "wireless"
    assert "error" not in out
    s.close()
    out["conn"].close()


def test_the_first_candidate_wins_when_it_works():
    srv = paths.listen(0)
    port = srv.getsockname()[1]
    out: dict = {}
    t = _serve(srv, TOKEN, out)
    cands = paths.parse_candidates(
        f"wired:eth0=127.0.0.1:{port},wireless=127.0.0.1:{_free_port()}"
    )
    s, via, _ = paths.dial(cands, TOKEN, "dialler", timeout_s=10)
    t.join(5)
    assert via.label == "wired:eth0"
    s.close()
    out["conn"].close()


def test_a_cable_refused_only_because_the_peer_was_starting_still_carries_the_job(monkeypatch):
    """Round 7: the cable was refused, the listener came up, and Wi-Fi answered
    a moment later in the same round; the whole job ran over Wi-Fi."""
    srv = paths.listen(0)
    port = srv.getsockname()[1]
    out: dict = {}
    t = _serve(srv, TOKEN, out)
    real, first = paths._connect, []

    def starting(c):
        if c.label == "wired:eth0" and not first:
            first.append(c)
            raise ConnectionRefusedError("not listening yet")
        return real(c)

    monkeypatch.setattr(paths, "_connect", starting)
    cands = paths.parse_candidates(f"wired:eth0=127.0.0.1:{port},other=127.0.0.2:{port}")
    s, via, _ = paths.dial(cands, TOKEN, "dialler", timeout_s=10)
    t.join(5)
    assert first and via.label == "wired:eth0"
    # The listener took the job on the cable's address, not the other one.
    assert "error" not in out and out["conn"].getsockname()[0].endswith("127.0.0.1")
    s.close()
    out["conn"].close()


def test_a_listener_that_is_not_the_peer_is_skipped():
    """A link-local address on a switch full of lab machines can be answered by
    the wrong one. Its reply fails the handshake, and the next candidate is the
    right machine - rather than the first activation failing the stage."""
    wrong = socket.create_server(("127.0.0.1", 0))

    def impostor() -> None:
        conn, _ = wrong.accept()
        try:
            hello_listen(conn, job_token("pool-secret", "another-job", 0), "impostor", timeout=5)
        except Exception:  # noqa: BLE001 - refusing is the point
            pass
        finally:
            conn.close()

    threading.Thread(target=impostor, daemon=True).start()

    srv = paths.listen(0)
    out: dict = {}
    t = _serve(srv, TOKEN, out)
    cands = paths.parse_candidates(
        f"wired=127.0.0.1:{wrong.getsockname()[1]},wireless=127.0.0.1:{srv.getsockname()[1]}"
    )
    s, via, _ = paths.dial(cands, TOKEN, "dialler", timeout_s=10)
    t.join(5)
    assert via.label == "wireless"
    s.close()
    out["conn"].close()
    wrong.close()


def test_nothing_answering_is_an_error_that_names_every_path_tried():
    cands = paths.parse_candidates(
        f"wired=127.0.0.1:{_free_port()},wireless=127.0.0.1:{_free_port()}"
    )
    with pytest.raises(ConnectionError, match="wired|127.0.0.1") as exc:
        paths.dial(cands, TOKEN, "d", timeout_s=0.1)
    assert str(exc.value).count("127.0.0.1") == 2


def test_a_peer_that_starts_late_is_still_reached():
    """Stages start at different times; a refusal early on is a start-up race."""
    port = _free_port()
    out: dict = {}

    def late() -> None:
        import time

        time.sleep(1.5)
        srv = paths.listen(port)
        _serve(srv, TOKEN, out).join(10)

    threading.Thread(target=late, daemon=True).start()
    s, via, _ = paths.dial(paths.parse_candidates(f"127.0.0.1:{port}"), TOKEN, "d", timeout_s=15)
    assert via.port == port
    s.close()


# ───────────────────────── listening ─────────────────────────


def test_a_stage_waits_a_moment_for_a_port_its_own_machine_is_holding():
    """The supervisor's dial-back check holds the data port for seconds at a
    time, and a stage starting then failed its job on EADDRINUSE (W8)."""
    import time

    port = _free_port()
    held = socket.create_server(("", port))
    threading.Timer(1.0, held.close).start()
    began = time.monotonic()
    srv = paths.listen(port)
    assert time.monotonic() - began >= 0.9
    srv.close()

    # Held for longer than a stage waits: said, not waited on forever.
    held = socket.create_server(("", port))
    try:
        with pytest.raises(OSError):
            paths.listen(port, wait_s=0.5)
    finally:
        held.close()


def test_a_stranger_no_longer_ends_the_stage():
    """It used to: a wrong token raised, and the stage exited. So any host able
    to reach the port could stop a job, and a dialler abandoning a half-open
    candidate looked exactly like an attack."""
    srv = paths.listen(0)
    port = srv.getsockname()[1]
    out: dict = {}
    t = _serve(srv, TOKEN, out)

    stranger = socket.create_connection(("127.0.0.1", port))
    with pytest.raises(Exception, match="not a stage of this job"):
        hello_dial(stranger, job_token("pool-secret", "not-this-job", 0), "stranger", timeout=5)
    # And one that connects and says nothing before going away.
    silent = socket.create_connection(("127.0.0.1", port))
    silent.close()

    s, _, _ = paths.dial(paths.parse_candidates(f"127.0.0.1:{port}"), TOKEN, "real", timeout_s=10)
    t.join(10)
    assert "error" not in out
    assert out["conn"] is not None
    s.close()
    out["conn"].close()
    stranger.close()


def test_the_listener_proves_itself_back():
    """Mutual: the dialler checks the listener holds the token too."""
    srv = paths.listen(0)
    port = srv.getsockname()[1]
    out: dict = {}
    t = _serve(srv, TOKEN, out)
    s = socket.create_connection(("127.0.0.1", port))
    assert hello_dial(s, TOKEN, "dialler", timeout=5)[0] == "listener"
    t.join(5)
    s.close()
    out["conn"].close()


@pytest.mark.skipif(not socket.has_dualstack_ipv6(), reason="no dual-stack sockets here")
def test_one_listener_takes_ipv4_and_ipv6_peers():
    """A cable's link-local path is IPv6 and Wi-Fi's is usually IPv4. The same
    listener has to take whichever the dialler's first working candidate is."""
    for host in ("127.0.0.1", "::1"):
        srv = paths.listen(0)
        port = srv.getsockname()[1]
        out: dict = {}
        t = _serve(srv, TOKEN, out)
        spec = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        s, _, _ = paths.dial(paths.parse_candidates(spec), TOKEN, "d", timeout_s=10)
        t.join(5)
        assert "error" not in out, out.get("error")
        s.close()
        out["conn"].close()


def test_an_open_pool_takes_the_first_connection_as_before():
    srv = paths.listen(0)
    port = srv.getsockname()[1]
    out: dict = {}
    t = _serve(srv, "", out)
    s, _, _ = paths.dial(paths.parse_candidates(f"127.0.0.1:{port}"), "", "d", timeout_s=10)
    t.join(5)
    assert out["conn"] is not None
    s.close()
    out["conn"].close()


def test_a_stranger_holding_a_connection_does_not_keep_the_peer_out(monkeypatch):
    """Connections were shaken hands with one at a time, so a stranger that
    connected first and said nothing held the listener for its whole
    handshake deadline, and the real peer's dial gave up meanwhile (wire
    review, 2026-11-08)."""
    monkeypatch.setattr(paths, "HELLO_TIMEOUT_S", 30.0)
    srv = paths.listen(0)
    port = srv.getsockname()[1]
    out: dict = {}
    t = _serve(srv, TOKEN, out)
    stranger = socket.create_connection(("127.0.0.1", port))

    s, _, _ = paths.dial(paths.parse_candidates(f"127.0.0.1:{port}"), TOKEN, "real", timeout_s=3)
    t.join(5)
    assert "error" not in out, out
    assert out["peer"].endswith("127.0.0.1")
    s.close()
    out["conn"].close()
    stranger.close()
