"""Tests for elastic group admission (D17) and lease renewal (D25).

Defends:
1. Dynamic group admission at outer-sync boundary without restarting existing groups.
2. Lease renewal at outer-sync boundary: completing old leases and issuing fresh ones.
3. Reclaiming expired leases on timeout so abandoned ranges return to free.
4. Trainer online lease updates via companion lease JSON and WindowSource.
"""

from __future__ import annotations

import json
from array import array
from unittest.mock import MagicMock

import pytest

from daemon.data.leases import DEFAULT_LEASE_TIMEOUT_S, Ledger
from daemon.models.adapter import Tensor, write
from daemon.models.diloco import from_floats
from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import (
    DEFAULT_SYNC_EVERY,
    JobQueue,
    JobState,
    accept_sync,
)
from daemon.scheduler.topology import ModelProfile
from daemon.store.sqlite import Store

GB = 1_000_000_000


def model(layers: int = 8, layer_gb: float = 1.2) -> ModelProfile:
    n = int(layer_gb * GB)
    return ModelProfile(
        name="test-model", hidden_size=2048,
        per_layer_bytes=tuple([n] * layers), per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0, lm_head_bytes=0,
    )


def beat(reg: WorkerRegistry, ids: list[str], upto: float, start: float = 0.0) -> None:
    t = start
    while t < upto:
        t += 30.0
        for n in ids:
            reg.heartbeat(n, at=t)


def pool(n: int, upto: float = 300.0) -> tuple[WorkerRegistry, list[str]]:
    reg = WorkerRegistry()
    ids = [f"lab{i}" for i in range(n)]
    for i, node in enumerate(ids):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{10 + i}"),
            at=0.0,
        )
    beat(reg, ids, upto)
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, 25.0)
    return reg, ids


def adapter_bytes(layers: range) -> bytes:
    return write([
        Tensor(
            name=f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight",
            dtype="F32", shape=(1, 2),
            data=from_floats(array("f", [1.0, 1.0]), "F32"),
        )
        for i in layers for ab in ("A", "B")
    ])


@pytest.fixture
def running_two_groups(tmp_path):
    """A 2-group job with 4 nodes, plus 2 spare nodes registered after planning."""
    reg, ids = pool(4)
    store = Store(tmp_path / "test.db")
    q = JobQueue(reg, store)
    job = q.plan(q.submit("test-job", model()), now=300.0)
    assert job.state is JobState.PLANNED
    assert job.plan.num_groups == 2
    assert job.sync_every == DEFAULT_SYNC_EVERY

    # Seed the ledger so leases are tracked
    job.corpus_windows = 10000
    led = Ledger(total=10000)
    q._save_ledger(job, led)

    # Register 2 spare nodes after planning
    spares = ["spare0", "spare1"]
    for i, node in enumerate(spares):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{50 + i}"),
            at=300.0,
        )
    everyone = ids + spares
    for a in everyone:
        for b in everyone:
            if a != b:
                reg.record_link(a, b, 25.0)
    beat(reg, everyone, upto=420.0, start=300.0)

    held = {s.node_id: s.bytes_required for g in job.plan.groups for s in g.stages}
    for node, taken in held.items():
        report = reg.report(node)
        assert report is not None
        reg.heartbeat(node, vram_free_gb=report.vram_free_gb - taken / 1e9, at=420.0)

    # Initial progress and lease for groups 0 and 1
    for node in list(job.progress.stages):
        q.record_progress(job, node, [
            {"event": "ready", "microbatches": 1, "tokens_per_step": 512},
            {"event": "step", "step": 20, "loss": 1.5},
        ])
    q.lease_for(job, 0, job.plan.groups[0].stages[0].node_id, at=420.0)
    q.lease_for(job, 1, job.plan.groups[1].stages[0].node_id, at=420.0)

    return q, job, reg, spares, store


def test_dynamic_group_admission_g2_to_g3(running_two_groups):
    """Admit a 3rd group mid-run when spares appear, with zero disruption to groups 0 and 1."""
    q, job, reg, spares, _ = running_two_groups

    assert len(job.plan.groups) == 2
    assert job.group_resume.get(2) is None

    # Admit new group
    ok, why = q.try_admit_group(job, now=420.0)
    assert ok, f"admission failed: {why}"
    assert len(job.plan.groups) == 3
    assert job.plan.groups[2].group_id == 2
    assert set(s.node_id for s in job.plan.groups[2].stages) == set(spares)

    # Group 2 resume step is set to current sync boundary
    expected_resume = q.sync_step(job) * job.sync_every
    assert job.group_resume[2] == expected_resume

    # Check that Group 2 was issued an initial lease
    led = q.ledger_for(job)
    g2_leases = [lease for lease in led.outstanding.values() if lease.group_id == 2]
    assert len(g2_leases) == 1
    assert g2_leases[0].start >= 0
    assert g2_leases[0].end > g2_leases[0].start

    # Second try fails because spares are now committed
    ok2, why2 = q.try_admit_group(job, now=420.0)
    assert not ok2
    assert "spare" in why2.lower() or "fits" in why2.lower()


def test_outer_sync_closes_renews_leases_and_admits_waiting_group(running_two_groups):
    """Closing an outer sync renews completed group leases and admits waiting spares (D17, D25)."""
    q, job, reg, spares, _ = running_two_groups

    # Both groups submit weights for outer step 0
    for group_id, nodes in q.groups(job).items():
        for node in nodes:
            span = next(
                (s.layer_start, s.layer_end)
                for g in job.plan.groups if g.group_id == group_id
                for s in g.stages if s.node_id == node
            )
            accept_sync(q, job, node, adapter_bytes(range(*span)), 0, at=420.0)

    assert q.sync_step(job) == 1
    # Check that Group 2 was admitted during outer step closure
    assert len(job.plan.groups) == 3
    assert job.group_resume[2] == 1 * job.sync_every

    # Check that leases for group 0, group 1, and group 2 are all outstanding
    led = q.ledger_for(job)
    held_groups = {lease.group_id for lease in led.outstanding.values()}
    assert held_groups == {0, 1, 2}

    # Verify no overlapping spans among live leases
    spans = sorted((ls.start, ls.end) for ls in led.outstanding.values())
    for (s1, e1), (s2, e2) in zip(spans, spans[1:], strict=False):
        assert e1 <= s2, f"overlapping leases: [{s1}, {e1}) and [{s2}, {e2})"


def test_reclaim_leases_on_timeout(running_two_groups):
    """Silent/expired group leases are reclaimed back to free."""
    q, job, reg, spares, _ = running_two_groups

    led = q.ledger_for(job)
    assert len(led.outstanding) == 2

    # Advance clock past lease timeout
    now = 420.0 + DEFAULT_LEASE_TIMEOUT_S + 10.0
    reclaimed = q.reclaim_leases(job, at=now)
    assert len(reclaimed) == 2

    # After reclaim, outstanding leases are empty and positions are back in free
    led_after = q.ledger_for(job)
    assert len(led_after.outstanding) == 0
    assert len(led_after.free) >= 2


def test_window_source_and_batches_online_lease_update():
    """WindowSource and Batches update span dynamically without restarting."""
    pytest.importorskip("torch", reason="requires torch; run with ./scripts/ops/test.sh --torch")
    from worker.trainer import Batches, WindowSource

    class FakeCorpus:
        def window(self, wid: int, width: int):
            return [wid] * width, None

    spec = MagicMock()
    spec.seed = 42
    spec.holdout = 0.0

    ws = WindowSource(
        corpus=FakeCorpus(),
        total=1000,
        width=16,
        seed=42,
        lo=0,
        hi=100,
        base_epoch=0,
        offset=0,
    )
    batches = Batches(ws, count=20, batch=2, held_out=lambda *_: False, spec=spec, width_of_span=100)

    # Read first 2 batches (4 windows) from initial lease [0, 100)
    b0 = batches[0]
    b1 = batches[1]
    assert len(b0) == 2
    assert len(b1) == 2
    assert batches._read == 4

    # Now simulate outer sync renewing lease to [100, 200)
    batches.update_lease(start=100, end=200, epoch=0)

    # Read batch 2 from new lease
    b2 = batches[2]
    assert len(b2) == 2
    assert batches._read == 6
    # Check that windows produced came from the new lease span [100, 200)
    from daemon.data.schedule import permute
    assert b2[0].ids[0] == permute(100, 1000, 42, 0)
    assert b2[1].ids[0] == permute(101, 1000, 42, 0)


def test_outer_sync_companion_lease(tmp_path):
    """outer_sync reads companion lease json and updates args and batches."""
    pytest.importorskip("torch", reason="requires torch; run with ./scripts/ops/test.sh --torch")
    from worker.trainer import outer_sync

    adapter_out = tmp_path / "adapter.safetensors"
    theirs = tmp_path / "adapter.global-0.safetensors"
    theirs.write_bytes(b"dummy")

    lease_path = tmp_path / "adapter.global-0.lease.json"
    lease_path.write_text(json.dumps({
        "span_start": 2500,
        "span_end": 5000,
        "span_epoch": 1,
    }))

    mock_batches = MagicMock()
    args = MagicMock()
    args.job_id = "j1"
    args.stage_idx = 0
    args.adapter_out = str(adapter_out)
    args.model_dir = str(tmp_path)
    args.layer_start = 0
    args.layer_end = 4
    args.sync_timeout = 5.0
    args.span_start = 0
    args.span_end = 2500
    args.span_epoch = 0

    mock_model = MagicMock()
    mock_opt = MagicMock()

    # Monkeypatch save_adapter and load_adapter
    import worker.trainer as trainer_mod
    orig_save = trainer_mod.save_adapter
    orig_load = trainer_mod.load_adapter
    try:
        trainer_mod.save_adapter = lambda *_: (1, 10)
        trainer_mod.load_adapter = lambda *_: 1

        ok = outer_sync(args, mock_model, mock_opt, 0, batches=mock_batches)
        assert ok
        # Check args updated
        assert args.span_start == 2500
        assert args.span_end == 5000
        assert args.span_epoch == 1
        # Check batches updated
        mock_batches.update_lease.assert_called_once_with(2500, 5000, 1)
        # Check companion lease deleted
        assert not lease_path.exists()
    finally:
        trainer_mod.save_adapter = orig_save
        trainer_mod.load_adapter = orig_load
