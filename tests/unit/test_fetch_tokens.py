"""Which token the model fetcher sends where, and what a gated model says (T13).

A fake Hub on a real socket, because what matters is the headers `urllib`
actually puts on the wire, redirects included.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from daemon.models import fetch

WEIGHTS = b"\x22" * 4096
REPO = "org/tiny"


@pytest.fixture
def hub(monkeypatch):
    """`(base, seen, gated)`: seen is `[(path, authorization)]` per request."""
    seen: list[tuple[str, str]] = []
    gated = {"on": False, "siblings": [], "blob": WEIGHTS}

    class Hub(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            seen.append((self.path, self.headers.get("authorization", "")))
            if gated["on"]:
                body = b'{"error": "Access to model org/tiny is restricted."}'
                self.send_response(401)
            elif self.path.startswith(f"/api/models/{REPO}"):
                body = json.dumps({"id": REPO, "sha": "a" * 40, "siblings": [{
                    "rfilename": "model.safetensors", "size": len(WEIGHTS),
                    "lfs": {"sha256": hashlib.sha256(WEIGHTS).hexdigest(), "size": len(WEIGHTS)},
                }, *gated["siblings"]]}).encode()
                self.send_response(200)
            elif "/resolve/" in self.path:
                # As the Hub does: the bytes come from elsewhere, by a signed URL.
                self.send_response(302)
                self.send_header("location", "/cdn/signed-blob")
                self.send_header("content-length", "0")
                self.end_headers()
                return
            else:
                body = gated["blob"]
                self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(fetch, "HUB", base)
    monkeypatch.delenv("DSCP_MODEL_MIRROR", raising=False)
    monkeypatch.setattr("daemon.models.cache.DISK_FLOOR", 0.0)
    yield base, seen, gated
    server.shutdown()


def test_the_hub_gets_its_own_token_and_never_the_pools(hub, tmp_path, monkeypatch):
    """`DSCP_MIRROR_TOKEN` went to whatever base was set, the Hub included when
    no mirror was, and no `HF_TOKEN` was ever sent, so a gated model could not
    be fetched at all."""
    _, seen, _ = hub
    monkeypatch.setenv("DSCP_MIRROR_TOKEN", "the-pools-own")
    monkeypatch.setenv("HF_TOKEN", "hf_person")
    assert fetch.fetch(REPO, tmp_path, name="tiny")["verified"] is True
    sent = dict(seen)
    assert all("the-pools-own" not in a for _, a in seen), seen
    assert sent[f"/api/models/{REPO}?blobs=true"] == "Bearer hf_person"
    assert sent[f"/{REPO}/resolve/{'a' * 40}/model.safetensors"] == "Bearer hf_person"
    # Not carried to where the Hub redirects for the bytes.
    assert sent["/cdn/signed-blob"] == ""


def test_a_gated_model_says_what_to_do_not_a_raw_401(hub, tmp_path, monkeypatch):
    _, _, gated = hub
    gated["on"] = True
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(fetch.FetchError) as caught:
        fetch.fetch(REPO, tmp_path, name="tiny")
    said = str(caught.value)
    assert "gated" in said and "HF_TOKEN" in said and REPO in said, said


def test_a_gated_model_is_written_where_the_agent_reads_it(hub, tmp_path, monkeypatch):
    """`model-gated` reached the terminal and not the agent's status (T13b):
    the fetcher's output is a service log there. It writes the catalogue's
    entry to `--problem-file`, which the agent raises."""
    import sys

    from daemon.problems import CATALOGUE

    _, _, gated = hub
    gated["on"] = True
    monkeypatch.delenv("HF_TOKEN", raising=False)
    said = tmp_path / "fetch.problem"
    monkeypatch.setattr(sys, "argv", ["fetch", REPO, str(tmp_path), "--name", "tiny",
                                      "--problem-file", str(said)])
    assert fetch.main() == 1
    got = json.loads(said.read_text())
    assert got["code"] == "model-gated" and got["kind"] == CATALOGUE["model-gated"]["kind"]
    assert REPO in got["sentence"] and "HF_TOKEN" in got["remedy"]


def test_every_file_comes_from_the_commit_the_listing_named(hub, tmp_path):
    """Fetched from `main`, a repository that moved between the listing and a
    file handed over a config or a tokeniser of another revision, which is
    checked by size alone (T13b). The commit is kept beside the weights."""
    _, seen, _ = hub
    fetch.fetch(REPO, tmp_path, name="tiny")
    got = [p for p, _ in seen if "/resolve/" in p]
    assert got == [f"/{REPO}/resolve/{'a' * 40}/model.safetensors"], got
    assert json.loads((tmp_path / "tiny" / fetch.MANIFEST).read_text())["revision"] == "a" * 40


@pytest.mark.parametrize("name", ["../escaped.json", "a/../../escaped.json", "/abs/escaped.json",
                                  "C:/escaped.json", "a\\..\\escaped.json", "./x.json", "a//b.json"])
def test_a_listing_cannot_name_a_file_outside_the_models_folder(hub, tmp_path, name):
    """`model_dir / f.name` took the listing's name as given, and with
    `DSCP_ORCHESTRATOR` set the listing is the coordinator's plain-http mirror:
    `../../pool.json` rewrote the pool's addresses (trust review, 2026-11-08)."""
    _, seen, gated = hub
    gated["siblings"] = [{"rfilename": name, "size": 2}]
    root = tmp_path / "home" / "models"
    with pytest.raises(fetch.FetchError, match="outside"):
        fetch.fetch(REPO, root, name="tiny")
    assert not [p for p, _ in seen if "/resolve/" in p], seen
    assert not list(tmp_path.rglob("escaped.json"))


def test_a_file_is_not_written_past_its_listed_size(hub, tmp_path):
    """Nothing bounded a download but the server stopping, so a mirror could
    fill a laptop's disk (trust review, 2026-11-08)."""
    _, _, gated = hub
    gated["blob"] = WEIGHTS * 64
    with pytest.raises(fetch.FetchError, match="expected"):
        fetch.fetch(REPO, tmp_path, name="tiny")
    assert not [p for p in tmp_path.rglob("*") if p.is_file() and p.stat().st_size > len(WEIGHTS)]


def test_a_listing_that_gives_no_size_is_refused(hub, tmp_path):
    _, _, gated = hub
    gated["siblings"] = [{"rfilename": "config.json"}]
    with pytest.raises(fetch.FetchError, match="size"):
        fetch.fetch(REPO, tmp_path, name="tiny")
