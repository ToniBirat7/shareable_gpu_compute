"""The spot-check round trip, and what reaches the ledger (#33, D14).

`test_commit.py` covers the arithmetic. This covers the part that only exists
once several machines and a credit ledger are involved: who may commit, who may
rule, which claims are worth challenging at all, and what a failed check does to
what a node earned.

The design being tested is TOPLOC's: a stage commits to what it computed, the
orchestrator samples a few claims, somebody else recomputes them. Sampling is
the orchestrator's - a verifier that chose its own targets could agree to check
only its friends - and the *judgement* is the orchestrator's too, because a
verifier that returned a verdict rather than a tensor could condemn a stage that
did its work.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from daemon.accounting.commit import commit, evidence_from

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures" / "configs"
SPLIT_SLUG = "qwen3-8b"
SPLIT_NAME = "Qwen3-8B"
SPLIT_SEQ = 256


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setenv("DSCP_LOAD_MODEL", "0")
    from daemon.api.orchestrator import reset_state
    from daemon.config import get_settings

    get_settings.cache_clear()
    reset_state()
    yield
    reset_state()


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


def activation(n: int = 256, seed: int = 1) -> list[float]:
    import random

    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def claim_for(flat: list[float], step: int = 20, microbatch: int = 0) -> dict:
    got = commit(
        flat, job_id="", node_id="", step=step, microbatch=microbatch,
        layer_start=0, layer_end=12, dtype="float32",
    ).as_json()
    got.pop("job_id")
    got.pop("node_id")
    return got


async def planned(client, tmp_path, nodes: int = 8):
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orch.db"))
    for i in range(nodes):
        await client.post("/api/v1/workers/register", json={
            "node_id": f"lab{i}", "tier": 1, "vram_free_gb": 8.0,
            "vram_total_gb": 8.0, "tflops": 12.7,
        })
    return (await client.post("/api/v1/jobs", json={
        "model_name": SPLIT_NAME,
        "config": json.loads((CONFIGS / f"{SPLIT_SLUG}.json").read_text()),
        "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
    })).json()


def evidence(flat: list[float], step: int = 20, microbatch: int = 0) -> dict:
    """What a verifier reports: not the tensor, which would be ~20 MB of JSON
    for a real activation, but the four things the three checks need."""
    claim = commit(
        flat, job_id="", node_id="", step=step, microbatch=microbatch,
        layer_start=0, layer_end=12, dtype="float32",
    )
    return evidence_from(claim, flat).as_json()


def some_stage(job) -> str:
    return sorted(s["node_id"] for s in job["progress"]["stages"])[0]


# ─────────────────────────── committing ───────────────────────────


async def test_a_stage_commits_to_what_it_computed(client, tmp_path):
    job = await planned(client, tmp_path)
    node = some_stage(job)
    r = await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
        json=claim_for(activation()),
    )
    assert r.status_code == 200
    assert r.json()["k"] == 32


async def test_a_node_that_holds_no_stage_cannot_commit(client, tmp_path):
    job = await planned(client, tmp_path)
    await client.post("/api/v1/workers/register", json={
        "node_id": "outsider", "tier": 2, "vram_free_gb": 8.0,
        "vram_total_gb": 8.0, "tflops": 12.7,
    })
    r = await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": "outsider"},
        json=claim_for(activation()),
    )
    assert r.status_code == 409
    assert "not a stage" in r.text


async def test_a_malformed_commitment_is_refused(client, tmp_path):
    job = await planned(client, tmp_path)
    node = some_stage(job)
    bad = claim_for(activation())
    bad["indices"] = [0, 0]         # the same position twice
    bad["values"] = [1.0, 1.0]
    r = await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node}, json=bad,
    )
    assert r.status_code == 422


async def test_resending_the_same_commitment_is_not_a_second_claim(client, tmp_path):
    """A worker that retries a failed POST resends what it already sent."""
    from daemon.api.orchestrator import get_queue

    job = await planned(client, tmp_path)
    node = some_stage(job)
    body = claim_for(activation())
    for _ in range(3):
        await client.post(
            f"/api/v1/jobs/{job['job_id']}/commitments",
            params={"node_id": node}, json=body,
        )
    results = get_queue().spot_check_results(get_queue().get(job["job_id"]))
    assert results[node]["claimed"] == 1


# ─────────────────────────── challenging ───────────────────────────


async def test_a_claim_at_a_step_nobody_can_reconstruct_is_not_challenged(
    client, tmp_path
):
    """The constraint that shapes this whole feature, and it is a real one
    rather than a simplification.

    A LoRA adapter changes every step, so recomputing step 7 needs the weights
    as they were at step 7 - and the pool keeps a checkpoint every 20 steps, not
    one per step. A commitment nobody can reconstruct is a claim nobody can
    check, so it is not offered as a challenge. It is also not counted against
    the node: unverifiable is not the same as failed.
    """
    job = await planned(client, tmp_path)
    node = some_stage(job)
    await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
        json=claim_for(activation(), step=7),
    )
    r = await client.get(f"/api/v1/jobs/{job['job_id']}/challenges")
    assert r.status_code == 200
    assert r.json()["challenges"] == [], "there is no checkpoint at step 7"


async def test_a_claim_backed_by_a_checkpoint_is_challenged(client, tmp_path):
    from daemon.api.orchestrator import get_store

    job = await planned(client, tmp_path)
    node = some_stage(job)
    # A frozen checkpoint, as a recovery would leave: written when step 19
    # was done, so it holds the weights step 20 ran on (T18).
    get_store().put_resume(job["job_id"], b"\x00" * 8, step=19, at=1.0)
    await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
        json=claim_for(activation(), step=20),
    )

    got = (await client.get(f"/api/v1/jobs/{job['job_id']}/challenges")).json()
    assert len(got["challenges"]) == 1
    one = got["challenges"][0]
    assert one["node_id"] == node
    assert one["step"] == 20
    # And it says which weights to load, rather than leaving a verifier to use
    # "the current adapter", which is a different model from the one that
    # produced the claim.
    assert one["weights_at"] == 19
    assert one["layers"] == [0, 12]


@pytest.mark.parametrize("frozen, step", [
    (19, 25),   # the weights moved five times since the checkpoint
    (20, 20),   # the checkpoint after step 20 is not what step 20 ran on
])
async def test_a_claim_is_challenged_only_against_the_weights_it_ran_on(
    client, tmp_path, frozen, step,
):
    """D20. A checkpoint before the claimed step is not the weights the claim
    was made with unless it is the step just before: recomputed on any other,
    an honest stage's activation differs, the check fails, and its credit is
    refused. Not challenged is not evidence; a wrong challenge condemns."""
    from daemon.api.orchestrator import get_store

    job = await planned(client, tmp_path)
    node = some_stage(job)
    get_store().put_resume(job["job_id"], b"\x00" * 8, step=frozen, at=1.0)
    await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
        json=claim_for(activation(), step=step),
    )
    got = (await client.get(f"/api/v1/jobs/{job['job_id']}/challenges")).json()
    assert got["challenges"] == [], got


async def test_a_challenge_carries_indices_and_not_values(client, tmp_path):
    """A verifier handed the committed values could echo them back and pass
    everything without computing anything - the cheapest possible way to be a
    useless verifier."""
    from daemon.api.orchestrator import get_store

    job = await planned(client, tmp_path)
    node = some_stage(job)
    get_store().put_resume(job["job_id"], b"\x00" * 8, step=19, at=1.0)
    body = claim_for(activation(), step=20)
    await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
        json=body,
    )
    one = (await client.get(
        f"/api/v1/jobs/{job['job_id']}/challenges"
    )).json()["challenges"][0]

    assert one["indices"] == body["indices"]
    assert "values" not in one
    assert "norm" not in one, "the claim's norm is check 3's answer, not its question"


async def test_a_challenge_sends_a_parsed_dataset_or_nothing(client, tmp_path):
    """The same shape an assignment uses. Handing the raw string across would
    send `--dataset ""` to a verifier, which then parses an empty spec instead
    of rebuilding the batches the claimant actually trained on - and the
    disagreement would be reported as the claimant's fault."""
    from daemon.api.orchestrator import get_store

    job = await planned(client, tmp_path)
    node = some_stage(job)
    get_store().put_resume(job["job_id"], b"\x00" * 8, step=19, at=1.0)
    await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
        json=claim_for(activation(), step=20),
    )
    one = (await client.get(
        f"/api/v1/jobs/{job['job_id']}/challenges"
    )).json()["challenges"][0]
    assert one["dataset"] is None, "an empty spec must be null, never an empty string"


async def test_a_challenge_names_the_windows_the_claim_trained_on(client, tmp_path):
    """A leased stage trains the windows it was handed (D25), which a verifier
    rebuilding the stream from the step reads differently, and then condemns
    honest work (D20, `netns_chaos.py` 9). A claim names its windows and the
    corpus they are from, and the challenge passes them on."""
    from daemon.api.orchestrator import get_store

    job = await planned(client, tmp_path)
    node = some_stage(job)
    get_store().put_resume(job["job_id"], b"\x00" * 8, step=19, at=1.0)
    body = {**claim_for(activation(), step=20), "windows": [4017, 12, 999],
            "corpus": "0123456789abcdef0123456789abcdef.bin", "width": 513}
    r = await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node}, json=body,
    )
    assert r.status_code == 200, r.text
    one = (await client.get(f"/api/v1/jobs/{job['job_id']}/challenges")).json()["challenges"][0]
    assert one["windows"] == [4017, 12, 999]
    assert (one["corpus"], one["width"]) == ("0123456789abcdef0123456789abcdef.bin", 513)


@pytest.mark.parametrize("bad", [
    {"windows": [-1]}, {"windows": list(range(5000))},
    {"windows": [1], "corpus": "../orchestrator.db", "width": 513},
    {"windows": [1], "corpus": "a.bin", "width": 1},
])
async def test_a_claims_windows_are_checked_at_the_door(client, tmp_path, bad):
    job = await planned(client, tmp_path)
    r = await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": some_stage(job)},
        json={**claim_for(activation(), step=20), "corpus": "a.bin", "width": 513, **bad},
    )
    assert r.status_code == 422, r.text


async def test_verification_work_is_tier_one_only(client, tmp_path):
    """D16 applied to verification: a verdict decides whether somebody is paid,
    so it comes from a machine an administrator controls - not from a volunteer
    laptop that could be the very node being checked."""
    from daemon.api import auth
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orch.db"))
    auth.configure("enrol-me", "operator-only")
    try:
        laptop = (await client.post("/api/v1/workers/register", json={
            "node_id": "laptop", "tier": 2, "vram_free_gb": 8.0,
            "vram_total_gb": 8.0, "tflops": 12.7,
        }, headers={"authorization": "Bearer enrol-me"})).json()["token"]
        anchor = (await client.post("/api/v1/workers/register", json={
            "node_id": "lab0", "tier": 1, "vram_free_gb": 8.0,
            "vram_total_gb": 8.0, "tflops": 12.7,
        }, headers={"authorization": "Bearer enrol-me"})).json()["token"]

        assert (await client.get("/api/v1/verify/work", headers={
            "authorization": f"Bearer {laptop}"
        })).status_code == 403
        assert (await client.get("/api/v1/verify/work", headers={
            "authorization": f"Bearer {anchor}"
        })).status_code == 200
    finally:
        auth.configure("", "")


async def test_sampling_is_stable_for_a_seed(client, tmp_path):
    """So a verifier that retries gets the same question, and so this is
    testable at all."""
    from daemon.api.orchestrator import get_store

    job = await planned(client, tmp_path)
    get_store().put_resume(job["job_id"], b"\x00" * 8, step=19, at=1.0)
    for node in sorted(s["node_id"] for s in job["progress"]["stages"]):
        for mb in range(3):
            await client.post(
                f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
                json=claim_for(activation(), step=20, microbatch=mb),
            )
    first = (await client.get(
        f"/api/v1/jobs/{job['job_id']}/challenges", params={"limit": 2, "seed": 5}
    )).json()
    again = (await client.get(
        f"/api/v1/jobs/{job['job_id']}/challenges", params={"limit": 2, "seed": 5}
    )).json()
    assert first == again
    assert len(first["challenges"]) == 2, "sampled, not exhaustive"


# ─────────────────────────── ruling ───────────────────────────


async def test_an_honest_recomputation_passes(client, tmp_path):
    from daemon.api.orchestrator import get_store

    job = await planned(client, tmp_path)
    node = some_stage(job)
    other = sorted(s["node_id"] for s in job["progress"]["stages"])[1]
    get_store().put_resume(job["job_id"], b"\x00" * 8, step=19, at=1.0)
    flat = activation()
    await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
        json=claim_for(flat, step=20),
    )

    r = await client.post(f"/api/v1/jobs/{job['job_id']}/verdict", json={
        "node_id": node, "step": 20, "microbatch": 0, **evidence(flat),
    })
    assert r.status_code == 200, r.text
    assert r.json()["ok"] is True
    assert other  # the verifier would be another machine on a secured pool


async def test_a_dishonest_claim_is_caught(client, tmp_path):
    from daemon.api.orchestrator import get_store

    job = await planned(client, tmp_path)
    node = some_stage(job)
    get_store().put_resume(job["job_id"], b"\x00" * 8, step=19, at=1.0)
    await client.post(
        f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
        json=claim_for(activation(seed=1), step=20),
    )

    r = await client.post(f"/api/v1/jobs/{job['job_id']}/verdict", json={
        "node_id": node, "step": 20, "microbatch": 0,
        **evidence(activation(seed=2)),
    })
    assert r.status_code == 200
    assert r.json()["ok"] is False


async def test_a_verdict_on_a_claim_nobody_made_is_a_404(client, tmp_path):
    """Not a pass. A verifier that could rule on claims that do not exist could
    manufacture a clean record for a node that never committed to anything."""
    job = await planned(client, tmp_path)
    r = await client.post(f"/api/v1/jobs/{job['job_id']}/verdict", json={
        "node_id": some_stage(job), "step": 99, "microbatch": 0,
        **evidence(activation()),
    })
    assert r.status_code == 404


async def test_a_stage_cannot_rule_on_its_own_commitment(client, tmp_path):
    """Marking your own homework. Only reachable on a pool with a secret set -
    an open pool has no identities to compare, which is one more reason its
    "verified" is worth less."""
    from daemon.api import auth
    from daemon.api.orchestrator import get_store, reset_state

    reset_state(str(tmp_path / "orch.db"))
    auth.configure("enrol-me", "operator-only")
    try:
        tokens = {}
        for i in range(8):
            r = await client.post("/api/v1/workers/register", json={
                "node_id": f"lab{i}", "tier": 1, "vram_free_gb": 8.0,
                "vram_total_gb": 8.0, "tflops": 12.7,
            }, headers={"authorization": "Bearer enrol-me"})
            tokens[f"lab{i}"] = r.json()["token"]
        job = (await client.post("/api/v1/jobs", json={
            "model_name": SPLIT_NAME,
            "config": json.loads((CONFIGS / f"{SPLIT_SLUG}.json").read_text()),
            "seq_len": SPLIT_SEQ, "dtype": "bfloat16",
        }, headers={"authorization": "Bearer operator-only"})).json()

        node = some_stage(job)
        get_store().put_resume(job["job_id"], b"\x00" * 8, step=19, at=1.0)
        flat = activation()
        await client.post(
            f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
            json=claim_for(flat, step=20),
            headers={"authorization": f"Bearer {tokens[node]}"},
        )

        mine = await client.post(f"/api/v1/jobs/{job['job_id']}/verdict", json={
            "node_id": node, "step": 20, "microbatch": 0, **evidence(flat),
        }, headers={"authorization": f"Bearer {tokens[node]}"})
        assert mine.status_code == 403

        # Somebody else may.
        other = next(n for n in tokens if n != node)
        theirs = await client.post(f"/api/v1/jobs/{job['job_id']}/verdict", json={
            "node_id": node, "step": 20, "microbatch": 0, **evidence(flat),
        }, headers={"authorization": f"Bearer {tokens[other]}"})
        assert theirs.status_code == 200

        # And a stage cannot commit as another stage.
        forged = await client.post(
            f"/api/v1/jobs/{job['job_id']}/commitments", params={"node_id": node},
            json=claim_for(flat, step=20, microbatch=1),
            headers={"authorization": f"Bearer {tokens[other]}"},
        )
        assert forged.status_code == 403
    finally:
        auth.configure("", "")


# ─────────────────────── what reaches the ledger ───────────────────────


def test_unchecked_work_is_not_marked_verified_by_default():
    """The distinction the whole feature rests on. A ledger that marks
    unexamined work verified is the ledger D14 already had."""
    from daemon.accounting.credits import spot_checked

    assert spot_checked({"lab0": {"claimed": 4, "checked": 0, "passed": 0}}) == {
        "lab0": None
    }
    assert spot_checked({"lab0": {"claimed": 4, "checked": 2, "passed": 2}}) == {
        "lab0": True
    }
    assert spot_checked({"lab0": {"claimed": 4, "checked": 2, "passed": 1}}) == {
        "lab0": False
    }
    assert spot_checked(None) == {}


def test_a_failed_spot_check_marks_the_entry_unverified():
    """And a passed one does not rescue a stage whose step count disagreed with
    its group - both have to hold, and the arithmetic is the stronger claim."""
    from daemon.accounting.credits import spot_checked

    failed = spot_checked({"lab0": {"claimed": 1, "checked": 1, "passed": 0}})
    assert failed["lab0"] is False
    # `meter` marks an entry verified only when the counts agreed *and* the
    # arithmetic did not fail; this is the second half of that condition.
    assert (True and failed.get("lab0") is not False) is False
    assert (True and spot_checked({}).get("lab0") is not False) is True


# ─────────────────────────── producing ───────────────────────────


async def test_stage_zero_of_a_lora_job_is_told_to_commit_and_no_other_is(client, tmp_path):
    """D20. Nothing passed `--commit-every`, so no claim was ever made and the
    spot-check this file tests had nothing to check. Stage 0 only: a verifier
    recomputes from the embedding, and a later stage's input is its upstream
    neighbour's output."""
    job = await planned(client, tmp_path)
    stages = [s["node_id"] for s in job["plan"]["assignments"][0]["stages"]]
    assert len(stages) > 1, stages
    told = {}
    for node in stages:
        a = (await client.get(f"/api/v1/workers/{node}/assignment")).json()
        assert a["assigned"], a
        told[a["stage_index"]] = a["commit_every"]
    # The step after the checkpoint a recovery freezes, which is what a claim
    # in a job that does not sync can be checked against.
    assert told[0] == 20
    assert all(every == 0 for i, every in told.items() if i), told


def test_only_a_claim_a_verifier_can_rebuild_is_asked_for():
    """A full-weight stage rebuilt as base model plus adapter is a different
    model, whose honest work would fail; a served model trains nothing; a job
    that syncs is checked at its boundaries."""
    from types import SimpleNamespace

    from daemon.scheduler.jobs import _commit_every

    def job(**kw):
        return SimpleNamespace(**{"mode": "lora", "generate": "", "sync_every": 0, **kw})

    assert _commit_every(job(), 0) == 20
    assert _commit_every(job(sync_every=10), 0) == 10
    assert _commit_every(job(), 1) == 0
    assert _commit_every(job(mode="pretrain"), 0) == 0
    assert _commit_every(job(generate='{"serve": true}'), 0) == 0
