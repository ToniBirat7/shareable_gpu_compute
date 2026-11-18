"""What a Tier 2 laptop that joined by invitation cannot reach (review, 2026-11-08).

It holds its own worker token and nothing else. Each of these was a route that
checked the token was a worker's and stopped there: a spot-check verdict that
zeroes another stage's pay (D16), a private job's dataset, corpus and weights
(D12, D2), and the shared corpus every group trains on.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.asyncio

SECRET = "enrol-me-please"
OPERATOR = "operator-only"
CORPUS = "0123456789abcdef0123456789abcdef.bin"
OTHER = "fedcba9876543210fedcba9876543210.bin"
CONFIG = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / "smollm2-135m.json"


@pytest.fixture(autouse=True)
def _secured(monkeypatch, tmp_path):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api import auth
    from daemon.api import orchestrator as orch
    from daemon.config import get_settings
    from daemon.models import pool as pools

    get_settings.cache_clear()
    orch.reset_state()
    orch.start(str(tmp_path / "o.db"))
    orch.configure_pool(pools.Pool.ephemeral("physics lab", 47615))
    auth.configure(SECRET, OPERATOR)
    monkeypatch.setattr(pools, "dialable_addresses", lambda first="": ["192.168.10.5"])
    yield
    auth.configure("", "")
    orch.stop()
    orch.configure_pool(None)
    orch.reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def bearer(token: str) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


async def lab(client, node_id: str = "lab0") -> str:
    """A lab machine, registered with the pool's secret."""
    r = await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": 1, "vram_free_gb": 8.0, "vram_total_gb": 8.0,
    }, headers=bearer(SECRET))
    assert r.status_code == 200, r.text
    return str(r.json()["token"])


async def laptop(client, node_id: str = "laptop") -> str:
    """A student's laptop, joined by a Tier 2 invitation and claiming Tier 1."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from daemon.models.pool import parse_link

    got = (await client.post("/api/v1/invites", json={"tier": 2},
                             headers=bearer(OPERATOR))).json()
    pub = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    enrolled = await client.post("/api/v1/devices/enrol", json={
        "public_key": pub.hex(), "node_id": node_id, "tier": 1,
        "gpu_name": "RTX 3060", "vram_total_mb": 6144,
    }, headers=bearer(str(parse_link(got["link"])["token"])))
    assert enrolled.status_code == 200, enrolled.text
    token = str(enrolled.json()["token"])
    r = await client.post("/api/v1/workers/register", json={
        "node_id": node_id, "tier": 1, "vram_free_gb": 5.0, "vram_total_gb": 6.0,
        "device_id": enrolled.json()["device_id"],
    }, headers=bearer(token))
    assert r.status_code == 200 and r.json()["tier"] == 2, r.text
    return token


async def private_job(client) -> tuple[str, str]:
    """A private job reading an uploaded dataset: its id and the dataset's."""
    up = await client.post("/api/v1/datasets", content=b'{"text": "secret"}\n',
                           headers=bearer(OPERATOR))
    assert up.status_code == 200, up.text
    r = await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": json.loads(CONFIG.read_text()),
        "seq_len": 256, "dtype": "bfloat16", "dataset_privacy": "private",
        "dataset": {"source": up.json()["source"], "format": "text"},
    }, headers=bearer(OPERATOR))
    assert r.status_code == 200 and r.json()["tier1_only"] is True, r.text
    return str(r.json()["job_id"]), str(up.json()["dataset_id"])


async def public_job(client) -> str:
    r = await client.post("/api/v1/jobs", json={
        "model_name": "SmolLM2-135M", "config": json.loads(CONFIG.read_text()),
        "seq_len": 256, "dtype": "bfloat16",
    }, headers=bearer(OPERATOR))
    assert r.status_code == 200, r.text
    return str(r.json()["job_id"])


async def test_a_laptop_cannot_rule_on_another_stage_spot_check(client):
    """D16 was enforced where the work is handed out and not where the
    verdict comes back, so a laptop failed `lab0`'s check and `meter` zeroed
    lab0's pay for the job."""
    await lab(client)
    token = await laptop(client)
    job = await public_job(client)
    r = await client.post(f"/api/v1/jobs/{job}/verdict?node_id=laptop", json={
        "node_id": "lab0", "step": 20, "microbatch": 0, "count": 256, "norm": 0,
        "at_indices": [0], "top_magnitudes": [0],
    }, headers=bearer(token))
    assert r.status_code == 403, r.text
    assert (await client.get("/api/v1/verify/work", headers=bearer(token))).status_code == 403
    # The same work by job: a stage seeing which of its claims are queued for
    # checking can replace them first (accounting review, 2026-11-08).
    r = await client.get(f"/api/v1/jobs/{job}/challenges", headers=bearer(token))
    assert r.status_code == 403, r.text


async def test_a_private_jobs_dataset_goes_to_lab_machines_only(client):
    lab_token = await lab(client)
    token = await laptop(client)
    _, dataset = await private_job(client)

    assert (await client.get(f"/api/v1/datasets/{dataset}", headers=bearer(token))).status_code == 403
    got = await client.get(f"/api/v1/datasets/{dataset}", headers=bearer(lab_token))
    assert got.status_code == 200 and b"secret" in got.content

    # The copy a stand-in coordinator takes (D37): a laptop may be one, and is
    # told it holds no private job's files.
    listed = (await client.get("/api/v1/replica/files?node_id=laptop", headers=bearer(token))).json()
    assert not [f for f in listed["files"] if dataset in f["path"]], listed
    r = await client.get(f"/api/v1/replica/datasets/{dataset}?node_id=laptop", headers=bearer(token))
    assert r.status_code == 404
    listed = (await client.get("/api/v1/replica/files?node_id=lab0", headers=bearer(lab_token))).json()
    assert [f for f in listed["files"] if dataset in f["path"]], listed


async def test_a_checkpoint_goes_to_the_jobs_stages_and_tier_1_verifiers(client):
    """`/resume` took any worker token and an unbound `node_id`: a laptop
    holding no stage fetched a private job's frozen weights, and could name
    another stage to be sent that stage's own moments."""
    lab_token = await lab(client)
    # Planned onto lab0 before the laptop is in the pool, so it holds no stage.
    public = await public_job(client)
    token = await laptop(client)
    private, _ = await private_job(client)

    for job in (private, public):
        r = await client.get(f"/api/v1/jobs/{job}/resume?node_id=laptop", headers=bearer(token))
        assert r.status_code == 403, (job, r.text)
    r = await client.get(f"/api/v1/jobs/{public}/resume?node_id=lab0", headers=bearer(token))
    assert r.status_code == 403, "the node named is the token's"
    # A Tier 1 verifier passes the gate, and is told there is nothing yet.
    r = await client.get(f"/api/v1/jobs/{public}/resume?node_id=lab0", headers=bearer(lab_token))
    assert r.status_code in (404, 409), r.text


async def test_a_laptop_cannot_choose_the_corpus_every_group_trains_on(client):
    """The first upload stays for good and nothing checks its bytes against
    the name, so a laptop's upload was every later group's training data."""
    lab_token = await lab(client)
    token = await laptop(client)
    job = await public_job(client)

    r = await client.put(f"/api/v1/corpora/{CORPUS}?node_id=laptop", content=b"POISON" * 100,
                         headers=bearer(token))
    assert r.status_code == 403, r.text
    # Told to build and holding no claim: a lab machine is not made to wait on
    # a build it will never be handed.
    told = await client.get(f"/api/v1/corpora/{OTHER}?node_id=laptop", headers=bearer(token))
    assert told.json()["state"] == "build"
    told = await client.get(f"/api/v1/corpora/{OTHER}?node_id=lab0", headers=bearer(lab_token))
    assert told.json()["state"] == "build", told.json()

    r = await client.put(f"/api/v1/corpora/{CORPUS}?node_id=lab0&job_id={job}", content=b"\0" * 600,
                         headers=bearer(lab_token))
    assert r.status_code == 200 and r.json()["stored"] is True, r.text


async def test_a_private_jobs_corpus_is_marked_before_it_can_be_asked_for(client):
    lab_token = await lab(client)
    token = await laptop(client)
    job, _ = await private_job(client)

    r = await client.put(f"/api/v1/corpora/{CORPUS}?node_id=lab0&job_id={job}", content=b"\0" * 600,
                         headers=bearer(lab_token))
    assert r.status_code == 200, r.text
    assert (await client.get(f"/api/v1/corpora/{CORPUS}?node_id=laptop", headers=bearer(token))).status_code == 403
    span = await client.get(f"/api/v1/corpora/{CORPUS}/span?node_id=laptop&width=2&start=0&end=1",
                            headers=bearer(token))
    assert span.status_code == 403
    assert (await client.get(f"/api/v1/corpora/{CORPUS}?node_id=lab0", headers=bearer(lab_token))).status_code == 200

    # And it stays marked across a coordinator restart: a stage reports it once.
    from daemon.api import orchestrator as orch

    assert orch._store is not None
    rows = [j["row"] for j in orch._store.load_jobs() if j["row"]["job_id"] == job]
    assert [r["corpus_name"] for r in rows] == [CORPUS]


async def test_a_corpus_a_running_job_reads_is_not_trimmed_for_another(client, monkeypatch):
    """`trim` kept only the corpus it had just been handed: with the cache over
    its cap, a second job's corpus arriving deleted the first's while the first
    was still reading spans from it (data review, 2026-11-08)."""
    from daemon.api import corpus
    from daemon.api import orchestrator as orch

    monkeypatch.setenv("DSCP_MAX_DATASETS_GB", "0.0000008")   # 800 bytes
    lab_token = await lab(client)
    first, second = await public_job(client), await public_job(client)
    for job, name in ((first, CORPUS), (second, OTHER)):
        r = await client.put(f"/api/v1/corpora/{name}?node_id=lab0&job_id={job}",
                             content=b"\0" * 600, headers=bearer(lab_token))
        assert r.status_code == 200, r.text
    assert orch._jobs.get(first).corpus_name == CORPUS
    assert corpus._corpus_path(CORPUS).exists(), "the first job's corpus went"
    assert corpus._corpus_path(OTHER).exists()


async def test_what_a_laptop_says_about_itself_is_bounded_and_printable(client):
    """gpu_name, runtime, host and compute_capability had no limit: a laptop
    registered a 2,000,045-character gpu_name of terminal escapes, kept in a
    session row at every registration and shown by `/workers` to anyone (UI
    review, 2026-11-08)."""
    from daemon.api import orchestrator as orch

    await lab(client)
    token = await laptop(client)
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "laptop", "tier": 2, "vram_free_gb": 5.0, "vram_total_gb": 6.0,
        "gpu_name": "x" * 2_000_000,
    }, headers=bearer(token))
    assert r.status_code == 422, r.text[:200]
    r = await client.post("/api/v1/workers/register", json={
        "node_id": "laptop", "tier": 2, "vram_free_gb": 5.0, "vram_total_gb": 6.0,
        "gpu_name": "RTX\x1b[2J 3060\x07",
    }, headers=bearer(token))
    assert r.status_code == 200, r.text
    listed = (await client.get("/api/v1/workers")).json()["workers"]
    assert [w["gpu_name"] for w in listed if w["node_id"] == "laptop"] == ["RTX[2J 3060"]

    # And what its stage says went wrong, which becomes the job's reason.
    job = await public_job(client)
    stage = next(iter(orch._jobs.get(job).progress.stages))
    orch._jobs.get(job).progress.accept(stage, {"event": "error", "error": "\x1b[2J" + "e" * 10_000})
    said = orch._jobs.get(job).progress.stages[stage].error
    assert "\x1b" not in said and len(said) <= 2000


async def test_each_boundary_has_a_key_only_its_two_ends_are_given(client):
    """Every stage was sent the pool's data-plane key and derived its link
    token from it, so any enrolled laptop, holding a stage of any job, could
    derive every other job's tokens and be a private job's peer (D79, wire
    review, 2026-11-08)."""
    from daemon.api import auth

    tokens: dict[str, str] = {}
    for i in range(2):
        r = await client.post("/api/v1/workers/register", json={
            "node_id": f"lab{i}", "tier": 1, "vram_free_gb": 12.0, "vram_total_gb": 12.0,
            "tflops": 12.7, "gpu_name": "RTX 3060", "host": f"10.0.0.{i + 1}",
        }, headers=bearer(SECRET))
        assert r.status_code == 200, r.text
        tokens[f"lab{i}"] = r.json()["token"]
    config = json.loads((CONFIG.parent / "qwen3-8b.json").read_text())
    r = await client.post("/api/v1/jobs", json={
        "model_name": "Qwen3-8B", "config": config, "seq_len": 256, "dtype": "bfloat16",
    }, headers=bearer(OPERATOR))
    assert r.status_code == 200 and r.json()["plan"]["stages_per_group"] == 2, r.text
    got = {n: (await client.get(f"/api/v1/workers/{n}/assignment", headers=bearer(t))).json()
           for n, t in tokens.items()}
    first, second = sorted(got.values(), key=lambda a: a["stage_index"])
    assert first["link_down"] and first["link_down"] == second["link_up"]
    assert not first["link_up"] and not second["link_down"]
    pool_key = auth.data_plane_secret()
    assert pool_key and all(pool_key not in json.dumps(a) for a in got.values())


async def test_a_machine_in_no_job_cannot_name_its_corpus(client):
    """A `corpus` event was folded before the membership check and the first
    name wins: a laptop named a private job's corpus, and the real one was
    never marked private (input review, 2026-11-09)."""
    lab_token = await lab(client)
    token = await laptop(client)
    job, _ = await private_job(client)
    r = await client.post(f"/api/v1/jobs/{job}/progress", json={
        "node_id": "laptop",
        "events": [{"event": "corpus", "corpus": OTHER, "windows": 5, "seed": 7}],
    }, headers=bearer(token))
    assert r.status_code == 409, r.text
    from daemon.api import orchestrator as orch

    held = orch._jobs.get(job)
    assert (held.corpus_name, held.corpus_windows) == ("", 0)
    # The job's own first stage does name it.
    r = await client.post(f"/api/v1/jobs/{job}/progress", json={
        "node_id": "lab0",
        "events": [{"event": "corpus", "corpus": CORPUS, "windows": 600, "seed": 1234}],
    }, headers=bearer(lab_token))
    assert r.status_code == 200, r.text
    assert (held.corpus_name, held.corpus_windows) == (CORPUS, 600)


async def test_a_machine_in_no_job_cannot_touch_its_peer_exchange(client):
    """A laptop in no job ended any job's peer exchange, its 1 MB reason
    stored and sent to every member, and `share` read a body of up to 4 GiB
    before asking whose it was (input review, 2026-11-09)."""
    await lab(client)
    job = await public_job(client)  # planned onto lab0 before the laptop is here
    token = await laptop(client)
    base = f"/api/v1/jobs/{job}/sync/3"
    for method, path, kw in (
        ("post", "/fallback", {"json": {"reason": "x"}}),
        ("get", "/plan", {}),
        ("get", "/served", {}),
        ("post", "/manifest", {"json": {"tensors": {}}}),
        ("post", "/share", {"content": b"\0" * 1024}),
    ):
        r = await getattr(client, method)(f"{base}{path}?node_id=laptop", headers=bearer(token), **kw)
        assert r.status_code == 403, (path, r.status_code, r.text)


@pytest.mark.parametrize(("said", "counted"), [
    ({"tokens": 10**15, "prompt_tokens": 10**15}, None),
    ({"tokens": -50, "prompt_tokens": -9}, (0, 0)),
    ({"tokens": 2**70, "prompt_tokens": "lots"}, None),
    ({"tokens": 12, "prompt_tokens": 7}, (7, 12)),
])
async def test_a_first_stages_token_count_is_held_to_the_request(monkeypatch, said, counted):
    """A first stage's counts were charged to the asker's key as sent: 10^15
    spent a day's quota, a negative refunded it, 2^63 failed the write (input
    review, 2026-11-09)."""
    import asyncio

    from daemon.api import orchestrator as orch
    from daemon.scheduler.serving import Ask

    got = []
    monkeypatch.setattr(orch._keys, "spend", lambda who, p, c, hold=None: got.append((p, c)))
    payload = {"messages": [{"role": "user", "content": "hello there"}], "max_tokens": 64}
    ask = Ask(id="r1", job_id="j", payload=payload, loop=asyncio.get_running_loop(), person="k1")
    orch._count_usage(ask, {"event": "answered", **said})
    prompt, completion = got[0]
    assert 0 <= completion <= 64 and 0 <= prompt <= len(json.dumps(payload).encode())
    if counted is not None:
        assert (prompt, completion) == counted


async def test_an_adapter_at_a_negative_step_is_refused(client):
    """Each negative step left a file no row names, up to 4 GiB each, and `a`
    at step -5 and `a-` at step 5 were one file name (input review,
    2026-11-09)."""
    lab_token = await lab(client)
    job = await public_job(client)
    for step in (-2, -5):
        r = await client.post(f"/api/v1/jobs/{job}/adapter?node_id=lab0&step={step}",
                              content=b"\0" * 64, headers=bearer(lab_token))
        assert r.status_code == 422, (step, r.status_code)
    from daemon.api import orchestrator as orch

    folder = orch._shard_dir(job)
    assert not folder.exists() or not list(folder.iterdir())


async def test_one_stage_cannot_set_the_artefacts_lora_config(client, tmp_path):
    """The artefact's PEFT config was the first row's query: a stage named
    `0aa` beside `lab0` set rank 1, alpha a million and `lm_head` for every
    stage's layers (input review, 2026-11-09). The rank and targets are now
    the file's and the alpha the job's."""
    from tests.integration.test_orchestrator_api import lora_shard

    lab_token = await lab(client)
    job = await public_job(client)
    r = await client.post(f"/api/v1/jobs/{job}/adapter",
                          params={"node_id": "lab0", "rank": 1, "alpha": 10**6, "targets": "lm_head"},
                          content=lora_shard(range(0, 2)),  # rank 2 over q_proj and v_proj
                          headers=bearer(lab_token))
    assert r.status_code == 200, r.text
    from daemon.api import orchestrator as orch

    cfg = orch._jobs.adapter_config(orch._jobs.get(job))
    assert (cfg["r"], cfg["lora_alpha"], sorted(cfg["target_modules"])) == (2, 16, ["q_proj", "v_proj"])
    r = await client.post(f"/api/v1/jobs/{job}/adapter", params={"node_id": "lab0"},
                          content=b"not a safetensors file", headers=bearer(lab_token))
    assert r.status_code == 422, r.text
