"""The coordinator builds a job's corpus itself when it can (N5).

A worker that builds a corpus spends the start of its job tokenising, and every
other machine in the job spends it waiting for that worker. The coordinator
already holds an uploaded dataset, so when it also has the tokeniser it builds
the corpus at submission, in a process of its own, and machines that ask in the
meantime are told to wait for it - never to build.

The builder here is a stand-in that speaks the real one's protocol (a name on
the first line, a file under the scratch directory); `tests/unit/test_prepare.py`
covers the real one's half.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

KEY = "0123456789abcdef0123456789abcdef"
URL = f"/api/v1/corpora/{KEY}.bin"
BODY = b"ids!" * 1000

# Says the name, holds for a moment as a tokeniser would, then builds or fails.
BUILDER = """
import json, pathlib, sys, time
scratch, key, outcome = sys.argv[1:4]
print(json.dumps({"key": key}), flush=True)
# Held until the test has asked once. A sleep here was a race the test lost
# whenever the suite was busy: the build had failed before anybody asked.
for _ in range(400):
    if pathlib.Path(scratch, "go").exists():
        break
    time.sleep(0.025)
pathlib.Path(scratch, "go").unlink(missing_ok=True)
if outcome == "fails":
    print(json.dumps({"error": "no documents"}), flush=True)
    raise SystemExit(1)
pathlib.Path(scratch, key + ".bin").write_bytes(b"ids!" * 1000)
print(json.dumps({"built": key + ".bin"}), flush=True)
"""


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch, tmp_path):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state(str(tmp_path / "orch.db"))
    yield
    reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def start(monkeypatch, outcome: str) -> None:
    from daemon.api import corpus

    monkeypatch.setattr(corpus, "_corpus_builder",
        lambda job, scratch: [sys.executable, "-c", BUILDER, str(scratch), KEY, outcome],
    )
    assert corpus._build_corpus_here(SimpleNamespace(job_id="job1"))  # type: ignore[arg-type]


async def asked(client, node: str) -> httpx.Response:
    return await client.get(URL, params={"node_id": node})


def release() -> None:
    """Let the builder go on. Until this it has said its name and nothing else."""
    from daemon.api import orchestrator as api

    scratch = api._dataset_dir() / "corpora-building" / "job1"
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "go").touch()


async def settled(client, node: str) -> httpx.Response:
    """Let the build finish, and ask until the answer is something other than `wait`."""
    release()
    for _ in range(200):
        r = await asked(client, node)
        if r.status_code == 200 or r.json()["state"] != "wait":
            return r
        await asyncio.sleep(0.05)
    raise AssertionError("still told to wait after ten seconds")


async def test_a_machine_that_asks_during_the_build_waits_and_then_fetches(client, monkeypatch):
    from daemon.api import corpus
    from daemon.api import orchestrator as api

    start(monkeypatch, "builds")
    # At once, before the builder has even said the name: wait, never build.
    r = await asked(client, "lab0")
    assert (r.status_code, r.json()) == (202, {"state": "wait", "builder": corpus.COORDINATOR})

    r = await settled(client, "lab0")
    assert r.status_code == 200 and r.content == BODY
    assert r.headers["x-dscp-sha256"] == hashlib.sha256(BODY).hexdigest()
    # Nothing is left of the build, and nothing is left claimed.
    for _ in range(100):
        if not (api._dataset_dir() / "corpora-building" / "job1").exists():
            break
        await asyncio.sleep(0.05)
    assert not (api._dataset_dir() / "corpora-building" / "job1").exists()
    assert corpus._corpus_claims == {} and corpus._corpus_pending == 0


async def test_a_build_that_fails_here_hands_the_work_to_the_next_machine(client, monkeypatch):
    from daemon.api import corpus

    start(monkeypatch, "fails")
    assert (await asked(client, "lab0")).json()["state"] == "wait"
    r = await settled(client, "lab0")
    assert (r.status_code, r.json()) == (202, {"state": "build", "builder": "lab0"})
    assert not corpus._corpus_path(f"{KEY}.bin").exists()
    assert corpus._corpus_pending == 0


async def test_a_corpus_a_machine_is_already_building_is_left_to_it(client, monkeypatch):
    from daemon.api import corpus

    assert (await asked(client, "lab0")).json() == {"state": "build", "builder": "lab0"}
    start(monkeypatch, "builds")
    for _ in range(200):
        if corpus._corpus_pending == 0:
            break
        await asyncio.sleep(0.05)
    assert corpus._corpus_claims[f"{KEY}.bin"][0] == "lab0"
    assert (await asked(client, "lab1")).json() == {"state": "wait", "builder": "lab0"}
    await asyncio.sleep(0.6)
    assert not corpus._corpus_path(f"{KEY}.bin").exists(), "built beside the machine that had it"


def test_what_this_machine_cannot_build_is_left_to_a_worker(tmp_path, monkeypatch):
    """An upload, a tokeniser on this machine, and a Python that can tokenise:
    all three, or a worker builds it as before."""
    from daemon.api import corpus

    monkeypatch.setenv("DSCP_HOME", str(tmp_path))
    scratch = tmp_path / "scratch"

    def job(source="file:abc.jsonl", model="SmolLM2-135M"):
        return SimpleNamespace(
            job_id="j", model_name=model, seq_len=512,
            dataset=json.dumps({"source": source}) if source else "",
        )

    # No tokeniser here.
    assert corpus._corpus_builder(job(), scratch) is None
    (tmp_path / "models" / "SmolLM2-135M").mkdir(parents=True)
    (tmp_path / "models" / "SmolLM2-135M" / "tokenizer.json").write_text("{}")

    monkeypatch.setattr(corpus, "_python_with_transformers", lambda home: "/some/python3")
    command = corpus._corpus_builder(job(), scratch)
    assert command is not None
    assert command[:3] == ["/some/python3", "-m", "daemon.data.build"]
    assert command[command.index("--width") + 1] == "513"
    assert command[command.index("--model-dir") + 1] == str(tmp_path / "models" / "SmolLM2-135M")

    # Not an upload: the documents are not on this machine.
    assert corpus._corpus_builder(job(source="hf:HuggingFaceFW/fineweb-edu"), scratch) is None
    assert corpus._corpus_builder(job(source=""), scratch) is None
    # A Hub id finds the copy kept under its basename, as a worker does (U19).
    command = corpus._corpus_builder(job(model="HuggingFaceTB/SmolLM2-135M"), scratch)
    assert command is not None
    assert command[command.index("--model-dir") + 1] == str(tmp_path / "models" / "SmolLM2-135M")
    # A name that is a path out of `models/` is not looked up.
    assert corpus._corpus_builder(job(model="../SmolLM2-135M"), scratch) is None
    assert corpus._corpus_builder(job(model="a/b/SmolLM2-135M"), scratch) is None
    assert corpus._corpus_builder(job(model="/SmolLM2-135M"), scratch) is None
    # No Python here that can tokenise.
    monkeypatch.setattr(corpus, "_python_with_transformers", lambda home: None)
    assert corpus._corpus_builder(job(), scratch) is None


def test_the_training_runtime_is_used_when_this_python_cannot_tokenise(tmp_path, monkeypatch):
    from daemon.api import corpus

    monkeypatch.setattr(corpus.importlib.util, "find_spec", lambda name: None)
    assert corpus._python_with_transformers(tmp_path) is None
    for name in (".staging-123", "py312"):
        (tmp_path / "runtime" / name / "bin").mkdir(parents=True)
        (tmp_path / "runtime" / name / "bin" / "python3").write_text("")
    # Never the one still being staged, which sorts first.
    assert corpus._python_with_transformers(tmp_path) == str(
        tmp_path / "runtime" / "py312" / "bin" / "python3"
    )


async def test_a_claim_that_has_lapsed_is_forgotten(client, monkeypatch):
    """One entry per name a worker asked for, kept after it lapsed (D15)."""
    from daemon.api import corpus

    monkeypatch.setattr(corpus, "CORPUS_CLAIM_S", 0.0)
    for i in range(50):
        r = await client.get(URL.replace(KEY, f"{i:032x}"), params={"node_id": "lab0"})
        assert r.json()["state"] == "build"
    assert len(corpus._corpus_claims) <= 1


@pytest.mark.parametrize("says_its_name", [False, True])
async def test_a_build_here_that_hangs_does_not_hold_the_corpus_for_good(
    client, monkeypatch, says_its_name,
):
    """The coordinator's own builder had no deadline. Hung before it said its
    corpus, every unclaimed corpus answered "wait"; hung after, its claim never
    lapsed and nobody could build that corpus at all (D22)."""
    from daemon.api import corpus

    monkeypatch.setattr(corpus, "CORPUS_NAME_S", 0.5)
    monkeypatch.setattr(corpus, "CORPUS_BUILD_S", 1.5)
    hang = ("import json, time; "
            + (f"print(json.dumps({{'key': '{KEY}'}}), flush=True); " if says_its_name else "")
            + "time.sleep(120)")
    monkeypatch.setattr(corpus, "_corpus_builder", lambda job, scratch: [sys.executable, "-c", hang])
    assert corpus._build_corpus_here(SimpleNamespace(job_id="job1"))  # type: ignore[arg-type]
    assert (await asked(client, "lab0")).json()["state"] == "wait"
    for _ in range(100):
        r = await asked(client, "lab0")
        if r.json()["state"] == "build":
            break
        await asyncio.sleep(0.05)
    assert r.json()["state"] == "build", "the hung build still holds the corpus"
    assert corpus._corpus_pending == 0
