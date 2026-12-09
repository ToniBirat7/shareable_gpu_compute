"""A peer outer sync, over the real HTTP surface (`docs/design/PEER_SYNC.md`).

The members are scripted: each sends a manifest, reads its plan, computes its
share with the function a real worker runs (`diloco.mean_share_to`), and posts
it. What is under test is the orchestrator's half: when a step may go peer to
peer, that it commits the same weights the hub would have, and that every doubt
and every failure lands on the hub, where the ordinary barrier takes over.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from daemon.models import diloco
from daemon.models.diloco import to_floats
from tests.integration.test_sync import (
    _clean_state,  # noqa: F401 - the autouse fixture, shared
    planned_job,
    stages_by_group,
    upload,
    weights,
)


@pytest.fixture
async def client():
    from daemon.coordinator import create_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as c:
        yield c


async def wire_everyone(client, nodes: list[str], mb_s: float = 110.0) -> None:
    for a in nodes:
        for b in nodes:
            if a != b:
                r = await client.post("/api/v1/workers/link",
                                      json={"src": a, "dst": b, "mb_s": mb_s})
                assert r.status_code == 200, r.text


async def peer_job(client, tmp_path, wired: bool = True):
    job = await planned_job(client, tmp_path, extra={"sync_path": "auto"})
    groups = stages_by_group(job)
    assert len(groups) >= 2
    nodes = [n for stages in groups.values() for n, _ in stages]
    if wired:
        await wire_everyone(client, nodes)
    return job, groups


async def hub_step(client, job_id, groups, step: int, values: dict[int, float]) -> None:
    """Every stage uploads as always, and the step closes."""
    for g, stages in groups.items():
        for node, layers in stages:
            r = await upload(client, job_id, node, step, values[g], layers)
            assert r.status_code == 200, r.text


def files(tmp_path: Path, groups, step: int, values: dict[int, float]) -> dict[str, Path]:
    """Each member's sync file, as its trainer wrote it."""
    out = {}
    for g, stages in groups.items():
        for node, layers in stages:
            p = tmp_path / f"{node}-{step}.safetensors"
            p.write_bytes(weights(layers, values[g]))
            out[node] = p
    return out


def manifest(path: Path) -> dict[str, int]:
    from daemon.models.merger import read_header

    return {e.name: e.nbytes for e in read_header(path)[0]}


async def send_manifests(client, job_id, own: dict[str, Path], step: int) -> list[dict]:
    out = []
    for node, path in own.items():
        r = await client.post(f"/api/v1/jobs/{job_id}/sync/{step}/manifest",
                              params={"node_id": node}, json={"tensors": manifest(path)})
        assert r.status_code == 200, r.text
        out.append(r.json())
    return out


async def plans(client, job_id, nodes, step: int) -> dict[str, dict]:
    out = {}
    for node in nodes:
        r = await client.get(f"/api/v1/jobs/{job_id}/sync/{step}/plan", params={"node_id": node})
        assert r.status_code == 200, r.text
        out[node] = r.json()
    return out


async def exchange(client, job_id, own, views, step: int, tmp_path: Path) -> list[dict]:
    """What each member's supervisor does once it has its plan."""
    answers = []
    for node, view in views.items():
        peers = [m["node"] for m in view["members"]]
        mine = view["owners"][view["me"]]
        share = tmp_path / f"share-{node}.safetensors"
        diloco.mean_share_to([own[p] for p in peers], mine, share)
        r = await client.post(f"/api/v1/jobs/{job_id}/sync/{step}/share",
                              params={"node_id": node}, content=share.read_bytes())
        assert r.status_code == 200, r.text
        answers.append(r.json())
    return answers


async def global_value(client, job_id, node, step: int) -> set[float]:
    r = await client.get(f"/api/v1/jobs/{job_id}/sync/{step}", params={"node_id": node})
    assert r.status_code == 200, r.text
    from daemon.models.adapter import read

    tensors, _ = read(r.content)
    return {v for t in tensors for v in to_floats(t.data, t.dtype)}


async def test_a_wired_island_syncs_among_itself_and_commits_the_hubs_answer(client, tmp_path):
    job, groups = await peer_job(client, tmp_path)
    jid = job["job_id"]
    values = {g: float(1 + 2 * g) for g in groups}
    mean = sum(values.values()) / len(values)

    # The first step seeds the global weights, which only the hub does.
    own0 = files(tmp_path, groups, 0, values)
    first = await send_manifests(client, jid, dict(list(own0.items())[:1]), 0)
    assert first[0]["path"] == "hub" and "seeds" in first[0]["reason"]
    await hub_step(client, jid, groups, 0, values)

    own = files(tmp_path, groups, 1, values)
    nodes = list(own)
    answers = await send_manifests(client, jid, own, 1)
    assert {a["path"] for a in answers} == {"peer"}
    views = await plans(client, jid, nodes, 1)
    assert {v["path"] for v in views.values()} == {"peer"}
    # Each member's view: its stage's replicas in group order, itself among
    # them, and every tensor of the stage owned exactly once.
    for node, v in views.items():
        assert v["members"][v["me"]]["node"] == node
        owned = [n for run in v["owners"] for n in run]
        assert sorted(owned) == sorted(manifest(own[node]))

    # Waiting for the shares is a barrier too: nobody is condemned for it.
    r = await client.get(f"/api/v1/jobs/{jid}/sync/1/served", params={"node_id": nodes[0]})
    assert r.status_code == 202

    answers = await exchange(client, jid, own, views, 1, tmp_path)
    assert [a["closed"] for a in answers] == [False] * (len(answers) - 1) + [True]
    assert answers[-1]["path"] == "peer"
    r = await client.get(f"/api/v1/jobs/{jid}/sync/1/served", params={"node_id": nodes[0]})
    assert r.status_code == 200 and r.json()["outer_step"] == 2
    assert "rate" in r.json()

    # What the record holds is the mean, as the hub would have made it.
    assert await global_value(client, jid, nodes[0], 1) == {mean}
    job_now = (await client.get(f"/api/v1/jobs/{jid}")).json()
    assert job_now["sync"]["outer_step"] == 2


async def test_a_pool_that_is_not_one_island_uses_the_hub(client, tmp_path):
    job, groups = await peer_job(client, tmp_path, wired=False)
    jid = job["job_id"]
    values = {g: 1.0 for g in groups}
    await hub_step(client, jid, groups, 0, values)
    answers = await send_manifests(client, jid, files(tmp_path, groups, 1, values), 1)
    assert {a["path"] for a in answers} == {"hub"}
    assert "wired island" in answers[0]["reason"]


async def test_a_job_that_did_not_ask_uses_the_hub(client, tmp_path):
    job = await planned_job(client, tmp_path)
    groups = stages_by_group(job)
    await wire_everyone(client, [n for s in groups.values() for n, _ in s])
    await hub_step(client, job["job_id"], groups, 0, {g: 1.0 for g in groups})
    answers = await send_manifests(
        client, job["job_id"], files(tmp_path, groups, 1, {g: 1.0 for g in groups}), 1)
    assert {a["reason"] for a in answers} == {"the job syncs through the hub"}


async def test_a_failed_exchange_sends_every_member_to_the_hub(client, tmp_path):
    job, groups = await peer_job(client, tmp_path)
    jid = job["job_id"]
    values = {g: float(1 + g) for g in groups}
    await hub_step(client, jid, groups, 0, values)
    own = files(tmp_path, groups, 1, values)
    await send_manifests(client, jid, own, 1)
    views = await plans(client, jid, list(own), 1)

    # One owner shares, then another cannot reach a peer.
    first = next(iter(views))
    await exchange(client, jid, own, {first: views[first]}, 1, tmp_path)
    r = await client.post(f"/api/v1/jobs/{jid}/sync/1/fallback",
                          params={"node_id": list(own)[-1]}, json={"reason": "peer timed out"})
    assert r.json() == {"path": "hub"}

    # Everyone, including the one that already shared, is told to upload.
    for node in own:
        r = await client.get(f"/api/v1/jobs/{jid}/sync/1/served", params={"node_id": node})
        assert r.json()["path"] == "hub"
        assert "peer timed out" in r.json()["reason"]
    r = await client.post(f"/api/v1/jobs/{jid}/sync/1/share", params={"node_id": first},
                          content=own[first].read_bytes())
    assert r.status_code == 409

    # And the ordinary barrier closes it.
    await hub_step(client, jid, groups, 1, values)
    mean = sum(values.values()) / len(values)
    assert await global_value(client, jid, list(own)[0], 1) == {mean}


async def test_a_group_that_never_arrives_sends_the_step_to_the_hub(client, tmp_path, monkeypatch):
    from daemon.scheduler import sync_rounds

    job, groups = await peer_job(client, tmp_path)
    jid = job["job_id"]
    values = {g: 1.0 for g in groups}
    await hub_step(client, jid, groups, 0, values)
    own = files(tmp_path, groups, 1, values)
    present = dict(list(own.items())[:-1])
    await send_manifests(client, jid, present, 1)
    node = next(iter(present))
    r = await client.get(f"/api/v1/jobs/{jid}/sync/1/plan", params={"node_id": node})
    assert r.status_code == 202 and r.json()["waiting_for"] == [list(own)[-1]]

    monkeypatch.setattr(sync_rounds, "SYNC_DEADLINE_S", -1.0)
    r = await client.get(f"/api/v1/jobs/{jid}/sync/1/plan", params={"node_id": node})
    assert r.status_code == 200 and r.json()["path"] == "hub"
    assert "did not arrive" in r.json()["reason"]


async def test_a_restarted_orchestrator_tells_every_member_to_use_the_hub(client, tmp_path):
    job, groups = await peer_job(client, tmp_path)
    jid = job["job_id"]
    await hub_step(client, jid, groups, 0, {g: 1.0 for g in groups})
    from daemon.api import orchestrator

    orchestrator._jobs.get(jid).peer_steps.clear()   # what a restart leaves
    node = stages_by_group(job)[0][0][0]
    r = await client.get(f"/api/v1/jobs/{jid}/sync/1/plan", params={"node_id": node})
    assert r.json()["path"] == "hub"
    r = await client.get(f"/api/v1/jobs/{jid}/sync/1/served", params={"node_id": node})
    assert r.json()["path"] == "hub"


@pytest.mark.parametrize("path", ["hub", "auto"])
async def test_sync_path_is_kept_across_a_restart(client, tmp_path, path):
    job = await planned_job(client, tmp_path, extra={"sync_path": path})
    assert job["sync_path"] == path
    from daemon.api.orchestrator import reset_state

    reset_state(str(tmp_path / "orch.db"))
    r = await client.get(f"/api/v1/jobs/{job['job_id']}")
    assert r.json()["sync_path"] == path


def test_a_manifest_is_names_and_byte_counts(tmp_path):
    p = tmp_path / "w.safetensors"
    p.write_bytes(weights(range(2), 1.0))
    got = manifest(p)
    assert len(got) == 4 and set(got.values()) == {8}
    assert json.loads(json.dumps(got)) == got


async def test_after_a_missing_group_times_out_the_survivors_all_count(client, tmp_path):
    """The 2026-09-30 drill: a group left the switch before step 2's barrier,
    the step fell back after the deadline, and the first survivor's upload
    closed it alone. The group that never sent a manifest is dropped at once;
    every group that did is waited for."""
    from daemon.api import orchestrator
    from daemon.scheduler import jobs

    job, groups = await peer_job(client, tmp_path)
    jid = job["job_id"]
    values = {g: float(1 + 2 * g) for g in groups}
    await hub_step(client, jid, groups, 0, values)
    own = files(tmp_path, groups, 1, values)
    gone = max(groups)
    present = {n: p for n, p in own.items()
               if n not in {x for x, _ in groups[gone]}}
    await send_manifests(client, jid, present, 1)
    orchestrator._jobs.get(jid).peer_steps[1].began -= jobs.SYNC_DEADLINE_S + 1
    node = next(iter(present))
    r = await client.get(f"/api/v1/jobs/{jid}/sync/1/plan", params={"node_id": node})
    assert r.json()["path"] == "hub"

    survivors = [g for g in groups if g != gone]
    answers = []
    for g in survivors:
        for n, layers in groups[g]:
            answers.append((await upload(client, jid, n, 1, values[g], layers)).json())
    assert [a["closed"] for a in answers] == [False] * (len(answers) - 1) + [True], answers
    assert answers[-1]["groups"] == survivors
    mean = sum(values[g] for g in survivors) / len(survivors)
    assert await global_value(client, jid, node, 1) == {mean}


async def test_a_member_that_goes_to_the_hub_takes_the_step_there_for_everyone(client, tmp_path):
    """Its manifest refused (a 401 after a takeover, a cut), a member uploads
    to the hub. The peers kept waiting on a plan while the hub's deadline ran
    from that upload, and the step closed over that group alone (review,
    2026-11-08)."""
    job, groups = await peer_job(client, tmp_path)
    jid = job["job_id"]
    values = {g: float(1 + g) for g in groups}
    await hub_step(client, jid, groups, 0, values)
    own = files(tmp_path, groups, 1, values)
    last = max(groups)
    members = {n for n, _ in groups[last]}
    await send_manifests(client, jid, {n: p for n, p in own.items() if n not in members}, 1)
    for node, layers in groups[last]:
        assert (await upload(client, jid, node, 1, values[last], layers)).status_code == 200
    first = next(n for n in own if n not in members)
    r = await client.get(f"/api/v1/jobs/{jid}/sync/1/plan", params={"node_id": first})
    assert r.status_code == 200 and r.json()["path"] == "hub", r.text
    await hub_step(client, jid, {g: s for g, s in groups.items() if g != last}, 1, values)
    mean = sum(values.values()) / len(values)
    assert await global_value(client, jid, first, 1) == {mean}


async def test_a_wake_forgets_the_exchange_from_before_the_sleep(client, tmp_path):
    """Kept, it held `sync_open` true and, hours old, closed the morning's
    step over whichever group got there first (review, 2026-11-08)."""
    from daemon.api import orchestrator

    job, groups = await peer_job(client, tmp_path)
    jid = job["job_id"]
    values = {g: 1.0 for g in groups}
    await hub_step(client, jid, groups, 0, values)
    own = files(tmp_path, groups, 1, values)
    await send_manifests(client, jid, dict(list(own.items())[:1]), 1)
    held = orchestrator._jobs.get(jid)
    assert held.peer_steps
    orchestrator._jobs.forget_open_sync(held)
    assert held.peer_steps == {}
    assert not orchestrator._jobs.sync_open(held)


async def test_a_step_that_falls_back_leaves_no_share_behind(client, tmp_path):
    from daemon.api import orchestrator

    job, groups = await peer_job(client, tmp_path)
    jid = job["job_id"]
    values = {g: float(1 + g) for g in groups}
    await hub_step(client, jid, groups, 0, values)
    own = files(tmp_path, groups, 1, values)
    await send_manifests(client, jid, own, 1)
    views = await plans(client, jid, list(own), 1)
    first = next(iter(views))
    await exchange(client, jid, own, {first: views[first]}, 1, tmp_path)
    shares = list(orchestrator._jobs.get(jid).peer_steps[1].shares.values())
    assert shares and all(p.exists() for p in shares)
    await client.post(f"/api/v1/jobs/{jid}/sync/1/fallback",
                      params={"node_id": list(own)[-1]}, json={"reason": "peer timed out"})
    assert not [p for p in shares if p.exists()]


async def test_a_share_sent_again_leaves_the_one_taken_alone(client, tmp_path):
    """Written over and then removed as refused, it was the file the closer
    was stitching, and a finished exchange went to the hub (review,
    2026-11-08)."""
    from daemon.api import orchestrator

    job, groups = await peer_job(client, tmp_path)
    jid = job["job_id"]
    values = {g: float(1 + g) for g in groups}
    await hub_step(client, jid, groups, 0, values)
    own = files(tmp_path, groups, 1, values)
    await send_manifests(client, jid, own, 1)
    views = await plans(client, jid, list(own), 1)
    first = next(iter(views))
    await exchange(client, jid, own, {first: views[first]}, 1, tmp_path)
    taken = orchestrator._jobs.get(jid).peer_steps[1].shares[first]
    before = taken.read_bytes()
    r = await client.post(f"/api/v1/jobs/{jid}/sync/1/share", params={"node_id": first},
                          content=b"\0" * 64)
    assert r.status_code == 200 and r.json()["closed"] is False, r.text
    assert taken.read_bytes() == before
    answers = await exchange(client, jid, own, {n: v for n, v in views.items() if n != first}, 1, tmp_path)
    assert answers[-1]["closed"] is True
    r = await client.post(f"/api/v1/jobs/{jid}/sync/1/share", params={"node_id": first},
                          content=before)
    assert r.status_code == 200 and r.json()["closed"] is True, r.text
