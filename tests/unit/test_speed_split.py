"""A pipeline split by speed as well as memory (D100, D111, decided as D43).

The recorded case: SmolLM2-1.7B LoRA, 24 layers, on an RTX 3060 at 0.11 s per
layer a step and a GTX 1650 Ti at 2.06. Split by memory, the fast card idled
98% of the run; on the fast card alone the job ran 3.3 times faster.
"""

from __future__ import annotations

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import JobQueue
from daemon.scheduler.topology import ModelProfile, Peer, _split_by_speed, solve
from daemon.store.sqlite import Store

GB = 1_000_000_000
FAST, SLOW = 0.11, 2.06


def smollm(layers: int = 24, layer_gb: float = 0.3) -> ModelProfile:
    return ModelProfile(
        name="smollm2-1.7b", hidden_size=2048,
        per_layer_bytes=tuple([int(layer_gb * GB)] * layers),
        per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0, lm_head_bytes=0,
    )


def pair(fast_gb: float = 12.0, slow_gb: float = 4.0) -> list[Peer]:
    # Two laptops, as on the night: no Tier 1 machine anchors a group.
    return [Peer("node-a", 2, fast_gb, 0.0), Peer("node-b", 2, slow_gb, 0.0)]


def layers(plan) -> dict[str, int]:
    return {s.node_id: s.num_layers for g in plan.groups for s in g.stages}


def test_the_slowest_stage_is_made_as_fast_as_it_can_be():
    assert _split_by_speed(24, [FAST, SLOW], lambda i, lo, hi: True) == [23, 1]
    # Memory caps the fast card at 20 layers: the slow one takes the rest.
    assert _split_by_speed(24, [FAST, SLOW], lambda i, lo, hi: i == 1 or hi - lo <= 20) == [20, 4]
    # Equal machines share equally, and a pinned first stage keeps its pin.
    assert _split_by_speed(24, [1.0, 1.0], lambda i, lo, hi: True) == [12, 12]
    assert _split_by_speed(24, [1.0, 1.0], lambda i, lo, hi: True, pinned_first_k=4) == [4, 20]
    assert _split_by_speed(24, [1.0, 1.0], lambda i, lo, hi: False) is None


def test_unmeasured_machines_plan_as_before():
    plan = solve(pair(), {}, smollm())
    assert plan.stages_per_group == 2
    assert layers(plan)["node-b"] > 1      # weighted by memory


def test_a_pipeline_that_must_split_is_split_by_speed():
    # The fast card cannot hold the model alone, so both are needed.
    plan = solve(pair(fast_gb=6.0), {}, smollm(), speeds={"node-a": FAST, "node-b": SLOW})
    assert plan.stages_per_group == 2
    got = layers(plan)
    assert got["node-b"] < 24 - got["node-a"] + 1
    assert got["node-a"] * FAST < 24 * FAST       # shares the work
    assert max(got["node-a"] * FAST, got["node-b"] * SLOW) < 12 * SLOW


def test_a_machine_that_slows_the_run_is_left_out():
    """D111: the fast card alone beats any split that waits on the slow one."""
    plan = solve(pair(), {}, smollm(), speeds={"node-a": FAST, "node-b": SLOW})
    assert plan.stages_per_group == 1 and len(plan.groups) == 1
    assert layers(plan) == {"node-a": 24}
    assert plan.unassigned == ("node-b",)
    assert any("leaving out node-b" in w and "D111" in w for w in plan.warnings)


def test_a_pipeline_of_equals_is_kept_when_it_is_faster():
    """With four micro-batches two equal stages step in 5/8 of one machine's time."""
    plan = solve(pair(slow_gb=6.0), {}, smollm(), speeds={"node-a": 1.0, "node-b": 1.0},
                 microbatches=4)
    assert plan.stages_per_group == 2
    assert layers(plan) == {"node-a": 12, "node-b": 12}


def done(steps: int, compute_s: float) -> dict[str, object]:
    return {"event": "done", "steps": steps, "account": {"compute_s": compute_s}}


def test_a_finished_stage_leaves_its_speed_for_the_next_plan(tmp_path):
    store = Store(tmp_path / "o.db")
    reg = WorkerRegistry()
    for node, tier, vram in (("node-a", 1, 6.0), ("node-b", 1, 4.0)):
        reg.register(WorkerReport(node_id=node, tier=tier, vram_free_gb=vram, tflops=0.0), at=0.0)
        for i in range(10):
            reg.heartbeat(node, at=30.0 * (i + 1))
    q = JobQueue(reg, store)
    job = q.plan(q.submit("smollm2-1.7b", smollm(), mode="lora", batch=1, seq_len=128), now=300.0)
    assert job.plan is not None and job.plan.stages_per_group == 2, job.reason
    tokens = 128
    for stage in (s for g in job.plan.groups for s in g.stages):
        rate = FAST if stage.node_id == "node-a" else SLOW
        q.record_progress(job, stage.node_id, [
            {"event": "ready", "tokens_per_step": tokens},
            done(10, rate * stage.num_layers * 10),
        ])
    got = q.speeds(job)
    assert abs(got["node-a"] - FAST) < 1e-9 and abs(got["node-b"] - SLOW) < 1e-9
    # Kept across a restart.
    again = JobQueue(reg, store)
    assert again.speeds(job) == got
    # And by model: another model's plan has none.
    other = q.submit("another", smollm(), mode="lora", batch=1, seq_len=128)
    assert q.speeds(other) == {}


def test_a_stage_still_training_leaves_its_speed_after_three_settled_steps(tmp_path):
    """A pool's first run of a model, cancelled before its end, still teaches
    the next plan: settled steps carry the account (D38) one step in ten."""
    store = Store(tmp_path / "o.db")
    reg = WorkerRegistry()
    for node, tier, vram in (("node-a", 1, 6.0), ("node-b", 1, 4.0)):
        reg.register(WorkerReport(node_id=node, tier=tier, vram_free_gb=vram, tflops=0.0), at=0.0)
        for i in range(10):
            reg.heartbeat(node, at=30.0 * (i + 1))
    q = JobQueue(reg, store)
    job = q.plan(q.submit("smollm2-1.7b", smollm(), mode="lora", batch=1, seq_len=128), now=300.0)
    assert job.plan is not None and job.plan.stages_per_group == 2, job.reason
    tokens = 128
    stages = [s for g in job.plan.groups for s in g.stages]
    for stage in stages:
        q.record_progress(job, stage.node_id, [{"event": "ready", "tokens_per_step": tokens}])

    def steps(at: list[int]) -> None:
        for stage in stages:
            ms = (FAST if stage.node_id == "node-a" else SLOW) * stage.num_layers * 1000
            q.record_progress(job, stage.node_id, [
                # Only the settled step says where its time went.
                {"event": "step", "step": s, "ms": ms * 1.5,
                 **({"account": {"compute": ms, "wait": ms / 2}} if s % 10 == 1 else {})}
                for s in at
            ])

    steps(list(range(0, 20)))
    assert q.speeds(job) == {}                   # two settled steps: not yet
    steps(list(range(20, 25)))
    got = q.speeds(job)
    assert abs(got["node-a"] - FAST) < 1e-9 and abs(got["node-b"] - SLOW) < 1e-9
    q.cancel(job)
    assert JobQueue(reg, store).speeds(job) == got
