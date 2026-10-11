"""The page over HTTPS on a certificate the pool's owner supplies (4.15, Sprint T).

A third listener beside the plain one and the pool-keyed one. What matters is
that a good certificate is served and checked by a client that trusts it, that
a bad one costs the page its HTTPS and never the pool its life, and that the
names it answers for are written where `coordinator link` reads them.
"""

from __future__ import annotations

import asyncio
import datetime
import ipaddress
import json
import socket
import ssl
import threading

import httpx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from fastapi import FastAPI

from daemon.coordinator import owned, page_names


def make(path, names=("pool.campus.example",), common=None, ip=False):
    """A self-signed certificate and its key, written beside each other."""
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common or names[0])])
    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (
        x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
    )
    if names:
        alt = [x509.DNSName(n) for n in names]
        if ip:  # so a test can connect to the loopback and still have the name checked
            alt.append(x509.IPAddress(ipaddress.ip_address("127.0.0.1")))
        builder = builder.add_extension(x509.SubjectAlternativeName(alt), critical=False)
    cert = builder.sign(key, hashes.SHA256())
    pem = cert.public_bytes(serialization.Encoding.PEM)
    cert_path, key_path = path / "page-cert.pem", path / "page-key.pem"
    cert_path.write_bytes(pem)
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return cert_path, key_path


def app():
    app = FastAPI()
    app.get("/health")(lambda: {"ok": True})
    return app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_names_are_the_alternative_names_else_the_common_name(tmp_path):
    cert, _ = make(tmp_path, names=("a.example", "b.example"))
    assert page_names(cert.read_bytes()) == ["a.example", "b.example"]
    cert, _ = make(tmp_path, names=(), common="only.example")
    assert page_names(cert.read_bytes()) == ["only.example"]


def test_a_good_certificate_is_served_and_its_names_are_recorded(tmp_path):
    cert, key = make(tmp_path, ip=True)
    port = free_port()
    got = owned(app(), "127.0.0.1", port, cert, key, tmp_path)
    assert got is not None
    server, sock = got
    thread = threading.Thread(target=lambda: asyncio.run(server.serve(sockets=[sock])), daemon=True)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive()
        # Trusting this certificate and no other, as a browser trusts a campus CA.
        r = httpx.get(f"https://127.0.0.1:{port}/health", verify=ssl.create_default_context(cafile=str(cert)))
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert r.json() == {"ok": True}
    note = json.loads((tmp_path / "coordinator" / "page.json").read_text())
    assert note == {"port": port, "names": ["pool.campus.example"]}


def test_a_bad_certificate_costs_the_page_its_https_and_the_pool_nothing(tmp_path):
    good, key = make(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    _, wrong_key = make(other)
    junk = tmp_path / "junk.pem"
    junk.write_text("not a certificate")
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    held.listen()
    for cert, k, port in (
        (junk, key, free_port()),                      # not a PEM
        (good, wrong_key, free_port()),                # a key that is not its key
        (tmp_path / "missing.pem", key, free_port()),  # no such file
        (good, key, held.getsockname()[1]),            # a port somebody holds
    ):
        assert owned(app(), "127.0.0.1", port, cert, k, tmp_path) is None
        assert not (tmp_path / "coordinator" / "page.json").exists()
    held.close()
