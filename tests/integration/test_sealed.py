"""The control plane over TLS, checked against the pool's own key (4.15).

A machine that joined holds the pool's id, and the id is the hash of the pool's
public key. So the coordinator's certificate is that key signed by itself, and
checking it is one comparison: no authority, no name, no date. These are the
coordinator's half - the certificate, the listener, and saying where it is.
The half that refuses anybody else's key is `worker/src/pin.rs`.
"""

from __future__ import annotations

import asyncio
import socket
import ssl

from fastapi import FastAPI

from daemon.models import identity
from daemon.models.pool import Pool, parse_link


def a_pool() -> Pool:
    return Pool(bytes(range(32)), name="physics lab", port=47615)


def key_in(der: bytes) -> bytes:
    from cryptography import x509

    return x509.load_der_x509_certificate(der).public_key().public_bytes_raw()


def test_the_certificate_is_the_pools_key_signed_by_itself():
    from cryptography import x509

    pool = a_pool()
    pem, key = pool.certificate()
    cert = x509.load_pem_x509_certificate(pem)
    assert identity.device_id(cert.public_key().public_bytes_raw()) == pool.pool_id
    # Signed by the key it is for, which is what the handshake then proves.
    cert.public_key().verify(cert.signature, cert.tbs_certificate_bytes)
    assert b"PRIVATE KEY" in key and b"PRIVATE KEY" not in pem


def test_the_fixture_the_worker_checks_itself_against_is_this_pools():
    """`worker/src/pin.rs` tests its verifier on a certificate made here. If
    the two ever disagree about how a key hashes to an id, that test is the
    one that would pass on a stale file."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "worker"
    der = bytes.fromhex((root / "pin.selftest.hex").read_text().strip())
    assert identity.device_id(key_in(der)) == (root / "pin.selftest.id").read_text().strip()
    assert a_pool().pool_id == (root / "pin.selftest.id").read_text().strip()


def test_a_sealed_pool_says_where_in_its_link_and_an_open_one_says_nothing():
    pool = a_pool()
    plain = pool.link("inv1.9.2.abc", ["192.168.10.5"])
    assert ",s=" not in plain
    pool.sealed_port = 47616
    link = pool.link("inv1.9.2.abc", ["192.168.10.5", "2001:db8::7"])
    assert link.endswith(",t=inv1.9.2.abc,s=47616")
    # What reads a link from before this reads this one the same.
    assert parse_link(link) == {
        "pool_id": pool.pool_id, "port": 47615,
        "addrs": ["192.168.10.5", "2001:db8::7"], "token": "inv1.9.2.abc",
    }


async def test_the_sealed_port_serves_the_same_app_on_the_pools_key():
    from daemon.coordinator import sealed

    app = FastAPI()

    @app.get("/hello")
    def hello() -> dict[str, str]:
        return {"said": "sealed"}

    pool = a_pool()
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    second = sealed(app, pool, "127.0.0.1", port)
    assert second is not None and pool.sealed_port == port
    server, sock = second
    serving = asyncio.create_task(server.serve(sockets=[sock]))

    def ask() -> tuple[bytes, bytes, str | None]:
        client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        client.check_hostname = False
        client.verify_mode = ssl.CERT_NONE
        with client.wrap_socket(socket.create_connection(("127.0.0.1", port), timeout=5)) as s:
            der = s.getpeercert(binary_form=True)
            s.sendall(b"GET /hello HTTP/1.1\r\nHost: pool\r\nConnection: close\r\n\r\n")
            body = b""
            while chunk := s.recv(4096):
                body += chunk
            return der or b"", body, s.version()

    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.05)
        der, body, version = await asyncio.to_thread(ask)
    finally:
        server.should_exit = True
        await serving
    assert identity.device_id(key_in(der)) == pool.pool_id
    assert body.endswith(b'{"said":"sealed"}') and version in ("TLSv1.3", "TLSv1.2")


def test_a_port_that_cannot_be_had_leaves_the_pool_plain_and_running(capsys):
    from daemon.coordinator import sealed

    pool = a_pool()
    with socket.create_server(("127.0.0.1", 0)) as taken:
        assert sealed(FastAPI(), pool, "127.0.0.1", taken.getsockname()[1]) is None
    assert pool.sealed_port == 0
    assert "sealed: no" in capsys.readouterr().out
    # And so its link sends nobody to a port nothing answers on.
    assert ",s=" not in pool.link("inv1.9.2.abc", ["192.168.10.5"])
