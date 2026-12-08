"""Tests for job progress: the loss curve, the per-stage view, and job state.

Three things are worth pinning here.

A loss curve has to survive a long run without eating memory and without losing
the part that matters. Cropping to a recent window would throw away the steep
early descent, which is the only part anyone looks at.

A worker retrying a failed POST resends events it already sent. That must not
draw the same step twice or walk a finished job backwards.

And job state has to follow the reports rather than lead them. Nothing
dispatches, so a plan nobody picks up is still just a plan.
"""

from __future__ import annotations

import pytest

from daemon.node.workers import WorkerRegistry, WorkerReport
from daemon.scheduler.jobs import JobQueue, JobState
from daemon.scheduler.progress import JobProgress, LossSeries
from daemon.scheduler.topology import ModelProfile

GB = 1_000_000_000


# ───────────────────────── the curve ─────────────────────────


def test_a_short_run_keeps_every_point():
    s = LossSeries(capacity=512)
    for i in range(100):
        s.add(i, 1.0 - i / 200)
    assert len(s.points) == 100
    assert s.stride == 1


def test_a_long_run_is_thinned_not_cropped():
    """The steep early descent is the interesting part. A recent-window buffer
    would drop exactly that, so the curve halves its resolution instead."""
    s = LossSeries(capacity=64)
    for i in range(10_000):
        s.add(i, 1.0 / (i + 1))
    assert len(s.points) <= 64
    assert s.points[0][0] == 0, "step 0 must survive any amount of thinning"
    assert s.points[-1][0] >= 9_000, "and so must the recent end"
    assert s.stride > 1


def test_thinning_is_bounded_in_memory_however_long_the_run():
    s = LossSeries(capacity=32)
    for i in range(1_000_000):
        s.add(i, 0.5)
    assert len(s.points) <= 32


def test_a_thinned_curve_keeps_at_least_half_its_capacity():
    """Otherwise a halving right after a fill leaves a chart with a handful of
    points and a user concludes the run stopped."""
    for total in (65, 130, 260, 1030):
        s = LossSeries(capacity=64)
        for i in range(total):
            s.add(i, 1.0)
        assert len(s.points) >= 32, (total, len(s.points))


def test_a_resent_step_is_not_drawn_twice():
    s = LossSeries()
    assert s.add(4, 0.9) is True
    assert s.add(4, 0.9) is False
    assert s.add(3, 0.95) is False
    assert len(s.points) == 1


def test_a_series_needs_room_for_two_points():
    with pytest.raises(ValueError):
        LossSeries(capacity=1)


# ───────────────────────── the stage view ─────────────────────────


def two_stages() -> JobProgress:
    p = JobProgress()
    p.track("lab0", 0, 0)
    p.track("lab1", 0, 1)
    return p


def test_a_tracked_stage_starts_as_assigned_not_as_running():
    p = two_stages()
    assert [s.state for s in p.stages.values()] == ["assigned", "assigned"]
    assert p.started is False


def test_an_untracked_node_cannot_report():
    """Otherwise any worker can invent progress for a job it was not given."""
    p = two_stages()
    with pytest.raises(KeyError):
        p.accept("stranger", {"event": "step", "step": 0})


def test_only_the_stage_that_computes_a_loss_contributes_to_the_curve():
    p = two_stages()
    p.accept("lab0", {"event": "step", "step": 0, "ms": 12.0})
    p.accept("lab1", {"event": "step", "step": 0, "ms": 14.0, "loss": 1.09})
    assert p.losses[0].points == [(0, 1.09)]
    assert p.stages["lab0"].step == 0


def test_each_data_parallel_group_gets_its_own_curve():
    """Two groups train on different data. Merging them draws a zigzag between
    two curves that are both fine."""
    p = JobProgress()
    p.track("a", 0, 0)
    p.track("b", 1, 0)
    p.accept("a", {"event": "step", "step": 0, "loss": 1.0})
    p.accept("b", {"event": "step", "step": 0, "loss": 2.0})
    assert p.losses[0].points == [(0, 1.0)]
    assert p.losses[1].points == [(0, 2.0)]


def test_group_throughput_uses_completed_pipeline_steps_and_smooths_an_outlier():
    p = JobProgress()
    p.track("head", 0, 0)
    p.track("tail", 0, 1)
    p.track("idle", 1, 0)
    p.accept("tail", {"event": "ready", "tokens_per_step": 128})

    assert p.as_json(16)["groups"] == {
        "0": {"throughput": None}, "1": {"throughput": None},
    }
    p.accept("head", {"event": "step", "step": 0, "ms": 50})
    assert p.as_json(16)["groups"]["0"]["throughput"] is None
    p.accept("tail", {"event": "step", "step": 0, "ms": 100})
    expected = {"steps_s": 10.0, "samples_s": 80.0, "tokens_s": 1280.0}
    assert p.as_json(16)["groups"]["0"]["throughput"] == expected

    for step in range(1, 9):
        p.accept("head", {"event": "step", "step": step, "ms": 50})
        p.accept("tail", {
            "event": "step", "step": step, "ms": 1000 if step == 8 else 100,
        })
    assert p.as_json(16)["groups"]["0"]["throughput"] == expected
    assert p.as_json(16)["groups"]["1"]["throughput"] is None
    assert p.accept("tail", {"event": "step", "step": 8, "ms": 1000}) is False


def test_group_throughput_counts_extra_updates_as_extra_samples():
    p = JobProgress()
    p.track("solo", 0, 0)
    p.accept("solo", {"event": "ready", "tokens_per_step": 128})
    p.accept("solo", {"event": "step", "step": 0, "ms": 100, "updates": 2})
    assert p.group_throughput(16)["0"] == {
        "steps_s": 10.0, "samples_s": 160.0, "tokens_s": 2560.0,
    }


def test_group_throughput_keeps_each_steps_updates_with_its_own_time():
    """D35 alternating: one update in 100 ms, then two in 200 ms. Every step
    trains at 10 updates a second; a median step rate times the mean updates
    said 14.4 (review of 2026-10-14)."""
    p = JobProgress()
    p.track("solo", 0, 0)
    p.accept("solo", {"event": "ready", "tokens_per_step": 128})
    for step in range(9):
        two = step % 2 == 1
        p.accept("solo", {"event": "step", "step": step, "ms": 200 if two else 100,
                          "updates": 2 if two else 1})
    assert p.group_throughput(16)["0"]["tokens_s"] == 1280.0


def test_a_timing_that_divides_to_infinity_is_no_rate():
    """Strict JSON refuses infinity, and the job's page would go with it."""
    p = JobProgress()
    p.track("solo", 0, 0)
    p.accept("solo", {"event": "ready", "tokens_per_step": 128})
    p.accept("solo", {"event": "step", "step": 0, "ms": 1e-320})
    assert p.group_throughput(16)["0"] is None


def test_group_throughput_uses_the_head_when_it_is_slower_than_the_tail():
    p = two_stages()
    p.accept("lab1", {"event": "ready", "tokens_per_step": 128})
    p.accept("lab0", {"event": "step", "step": 0, "ms": 200})
    p.accept("lab1", {"event": "step", "step": 0, "ms": 100})
    assert p.group_throughput(16)["0"] == {
        "steps_s": 5.0, "samples_s": 40.0, "tokens_s": 640.0,
    }


def test_an_unknown_event_kind_is_ignored_rather_than_refused():
    """A worker one version ahead must not cost us the steps around its new
    event. The applied count is what makes the skew visible."""
    p = two_stages()
    assert p.accept("lab0", {"event": "checkpointed", "path": "x"}) is False
    assert p.stages["lab0"].state == "assigned"


def test_a_running_stage_reports_what_its_links_have_carried():
    """The traffic column said "-" for a whole run and filled in only at
    `done`: 50 minutes of Yi-1.5-6B-Chat moved 1 GB each way over the cable
    and the dashboard showed nothing moving (2026-11-09)."""
    p = two_stages()
    p.accept("lab1", {"event": "step", "step": 0, "ms": 10.0, "bytes_sent": 300, "bytes_received": 400})
    s = p.stages["lab1"]
    assert (s.bytes_sent, s.bytes_received) == (300, 400)
    p.accept("lab1", {"event": "step", "step": 1, "ms": 10.0})
    assert (s.bytes_sent, s.bytes_received) == (300, 400)


def test_a_completed_run_reports_its_totals():
    p = two_stages()
    p.accept("lab1", {
        "event": "done", "steps": 24, "wall_s": 14.9, "peak_vram_mb": 984.5,
        "bytes_sent": 100, "bytes_received": 200,
    })
    s = p.stages["lab1"]
    assert (s.steps, s.wall_s, s.peak_vram_mb) == (24, 14.9, 984.5)
    assert s.finished is True


def test_a_finished_stage_says_where_its_time_went():
    """D38: the account reaches the job's report, and only as what it is."""
    p = two_stages()
    p.accept("lab1", {
        "event": "done", "steps": 24, "wall_s": 14.9,
        "account": {
            "compute_s": 9.5, "codec_s": 0.4, "wire_s": 1.1, "wait_s": 3.2,
            "disk_s": 0.5, "eval_s": 0.1, "wall_s": 14.9, "unaccounted_s": 0.1,
            # From a worker, and stored: nothing but these names and finite numbers.
            "note": "x" * 10_000, "compute": float("nan"), "wire": True,
        },
    })
    account = p.stages["lab1"].as_json()["account"]
    assert account["compute_s"] == 9.5 and account["wait_s"] == 3.2
    assert set(account) == {
        "compute_s", "codec_s", "wire_s", "wait_s", "disk_s", "eval_s",
        "wall_s", "unaccounted_s",
    }
    # A trainer with the account off sends none, and that is an empty one.
    p.accept("lab0", {"event": "done", "steps": 24, "account": None})
    assert p.stages["lab0"].as_json()["account"] == {}


def test_the_done_event_fills_a_curve_a_late_supervisor_missed():
    """The done event carries the full curve. A supervisor that attached late
    still ends up with one."""
    p = JobProgress()
    p.track("solo", 0, 0)
    p.accept("solo", {"event": "done", "steps": 3, "losses": [1.0, 0.7, 0.4]})
    assert [v for _, v in p.losses[0].points] == [1.0, 0.7, 0.4]


def test_a_job_is_complete_only_when_every_stage_says_so():
    """The stage holding the head finishes while the others still flush
    gradients. Settling there would settle before the work was done."""
    p = two_stages()
    p.accept("lab1", {"event": "done", "steps": 24})
    assert p.complete is False
    p.accept("lab0", {"event": "done", "steps": 24})
    assert p.complete is True


def test_any_stage_erroring_fails_the_job():
    p = two_stages()
    p.accept("lab0", {"event": "error", "error": "RuntimeError: out of memory"})
    assert p.failed is True
    assert "out of memory" in p.stages["lab0"].error


# ───────────────────────── job state ─────────────────────────


def model(layers: int = 16, layer_gb: float = 0.2) -> ModelProfile:
    n = int(layer_gb * GB)
    return ModelProfile(
        name="test-model",
        hidden_size=2048,
        per_layer_bytes=tuple([n] * layers),
        per_layer_kv_bytes=tuple([0] * layers),
        embedding_bytes=0,
        lm_head_bytes=0,
    )


def planned_job():
    reg = WorkerRegistry()
    ids = [f"lab{i}" for i in range(4)]
    for i, node in enumerate(ids):
        reg.register(
            WorkerReport(node_id=node, tier=1, vram_free_gb=8.0, tflops=12.7,
                         host=f"192.168.10.{10 + i}"),
            at=0.0,
        )
    for a in ids:
        for b in ids:
            if a != b:
                reg.record_link(a, b, 25.0)
    t = 0.0
    for _ in range(10):
        t += 30.0
        for node in ids:
            reg.heartbeat(node, at=t)
    q = JobQueue(reg)
    job = q.plan(q.submit("m", model()), now=t)
    assert job.state is JobState.PLANNED
    return q, job


def stage_ids(job) -> list[str]:
    return [s.node_id for s in job.progress.stages.values()]


def test_planning_names_the_stages_before_any_of_them_speaks():
    """A cold start spends a minute loading weights. Without this the dashboard
    shows an empty job and a slow start looks like a dead one."""
    _, job = planned_job()
    assert job.progress.stages
    assert all(s.state == "assigned" for s in job.progress.stages.values())


def test_a_plan_nobody_picks_up_stays_planned():
    """Nothing dispatches. Calling it running because it was planned would be
    the orchestrator reporting its own intent as fact."""
    _, job = planned_job()
    assert job.state is JobState.PLANNED


def test_the_first_forwarded_step_moves_the_job_to_running():
    q, job = planned_job()
    q.record_progress(job, stage_ids(job)[0], [{"event": "step", "step": 0, "ms": 9.0}])
    assert job.state is JobState.RUNNING


def test_a_job_is_done_when_every_stage_is():
    q, job = planned_job()
    nodes = stage_ids(job)
    for n in nodes[:-1]:
        q.record_progress(job, n, [{"event": "done", "steps": 4}])
        assert job.state is not JobState.DONE
    q.record_progress(job, nodes[-1], [{"event": "done", "steps": 4}])
    assert job.state is JobState.DONE


def test_failure_is_terminal_even_if_another_stage_finishes_after_it():
    """A stage that had already flushed reports done a moment later. It must not
    walk a failed job back to complete."""
    q, job = planned_job()
    nodes = stage_ids(job)
    # After a step: a group that fails before its first one is dropped instead
    # while another trains (D114), which is not what this is about.
    q.record_progress(job, nodes[0], [{"event": "step", "step": 0}])
    q.record_progress(job, nodes[0], [{"event": "error", "error": "boom"}])
    assert job.state is JobState.FAILED
    for n in nodes[1:]:
        q.record_progress(job, n, [{"event": "done", "steps": 4}])
    assert job.state is JobState.FAILED


def test_a_finished_job_is_not_handed_out_again():
    """Otherwise a worker that polls after its trainer exits relaunches the same
    stage forever."""
    q, job = planned_job()
    nodes = stage_ids(job)
    assert q.assignment_for(nodes[0], q.registry) is not None
    for n in nodes:
        q.record_progress(job, n, [{"event": "done", "steps": 4}])
    assert q.assignment_for(nodes[0], q.registry) is None


def test_a_running_job_still_answers_a_stage_that_asks_again():
    """A trainer that died can rejoin a job the others are still working on."""
    q, job = planned_job()
    nodes = stage_ids(job)
    q.record_progress(job, nodes[0], [{"event": "step", "step": 0}])
    assert q.assignment_for(nodes[1], q.registry) is not None


def test_resent_events_are_counted_out_rather_than_applied_twice():
    q, job = planned_job()
    node = stage_ids(job)[0]
    batch = [{"event": "step", "step": 0}, {"event": "step", "step": 1}]
    assert q.record_progress(job, node, batch) == 2
    assert q.record_progress(job, node, batch) == 0
    assert job.progress.stages[node].step == 1


# ───────────────── held-out loss, kept apart from training ─────────────────


def test_the_held_out_curve_is_a_separate_series():
    """A training curve falling while this one flattens is memorisation, and
    that is the whole question. One merged series would hide it."""
    p = JobProgress()
    p.track("n0", group_id=0, stage_index=0)

    p.accept("n0", {"event": "step", "step": 9, "loss": 0.8})
    p.accept("n0", {"event": "eval", "step": 9, "loss": 1.4})
    p.accept("n0", {"event": "step", "step": 19, "loss": 0.4})
    p.accept("n0", {"event": "eval", "step": 19, "loss": 1.5})

    assert [pt for pt in p.losses[0].points] == [(9, 0.8), (19, 0.4)]
    assert [pt for pt in p.eval_losses[0].points] == [(9, 1.4), (19, 1.5)]


def test_an_evaluation_at_a_step_already_trained_is_still_recorded():
    """The eval for step N arrives after the step event for N, so gating it on
    `step > last_step` the way training events are gated would reject every one."""
    p = JobProgress()
    p.track("n0", group_id=0, stage_index=0)

    assert p.accept("n0", {"event": "step", "step": 5, "loss": 0.9}) is True
    assert p.accept("n0", {"event": "eval", "step": 5, "loss": 1.2}) is True
    assert p.eval_losses[0].points == [(5, 1.2)]


def test_an_evaluation_without_a_loss_changes_nothing():
    p = JobProgress()
    p.track("n0", group_id=0, stage_index=0)
    assert p.accept("n0", {"event": "eval", "step": 3}) is False
    assert not p.eval_losses


def test_both_curves_survive_a_replan():
    """A recovered job must not look like a new one, and the held-out curve is
    the only record that the first attempt was learning."""
    p = JobProgress()
    p.track("n0", group_id=0, stage_index=0)
    p.accept("n0", {"event": "step", "step": 4, "loss": 0.7})
    p.accept("n0", {"event": "eval", "step": 4, "loss": 1.1})

    restored = JobProgress.restore(
        [], {0: p.losses[0].points}, {0: p.eval_losses[0].points}
    )
    assert restored.losses[0].points == [(4, 0.7)]
    assert restored.eval_losses[0].points == [(4, 1.1)]


def test_both_curves_appear_in_the_json():
    p = JobProgress()
    p.track("n0", group_id=0, stage_index=0)
    p.accept("n0", {"event": "step", "step": 1, "loss": 0.5})
    p.accept("n0", {"event": "eval", "step": 1, "loss": 0.9})

    out = p.as_json()
    assert out["losses"]["0"]["points"][0]["loss"] == 0.5
    assert out["eval_losses"]["0"]["points"][0]["loss"] == 0.9


# ───────────────────────── which link carried it ─────────────────────────


def _two_stage() -> JobProgress:
    p = JobProgress()
    p.track("a", group_id=0, stage_index=0)
    p.track("b", group_id=0, stage_index=1)
    return p


def test_a_link_over_the_cable_is_recorded_from_both_ends():
    """Stage 1 dialled stage 0 through its wired port; stage 0 saw a link-local
    peer. Either alone says the bytes crossed a cable, and the boundary says so."""
    p = _two_stage()
    assert p.accept("b", {"event": "path", "side": "upstream", "role": "dial",
                          "peer": "[fe80::1%3]:47600", "via": "wired:enp3s0",
                          "link_local": True, "sealed": True})
    assert p.accept("a", {"event": "path", "side": "downstream", "role": "listen",
                          "peer": "fe80::2%3", "link_local": True, "sealed": True})
    assert p.stages["b"].links["upstream"]["via"] == "wired:enp3s0"
    [b] = p.as_json()["boundaries"]
    assert b == {"group": 0, "boundary": 0, "nodes": {"upstream": "a", "downstream": "b"},
                 "via": "wired:enp3s0", "cable": True, "sealed": True}


def test_a_boundary_is_sealed_only_while_no_end_says_it_is_not():
    """Both ends know whether their link is sealed (4.15). A stage from before
    the cipher says nothing, which is the same as saying no."""
    p = _two_stage()
    p.accept("b", {"event": "path", "side": "upstream", "role": "dial",
                   "peer": "10.0.0.2:47600", "via": "route", "sealed": True})
    assert p.boundaries()[0]["sealed"] is True
    p.accept("a", {"event": "path", "side": "downstream", "role": "listen", "peer": "10.0.0.3"})
    assert p.boundaries()[0]["sealed"] is False


def test_a_link_over_wi_fi_is_not_called_a_cable():
    p = _two_stage()
    p.accept("b", {"event": "path", "side": "upstream", "role": "dial",
                   "peer": "192.168.1.20:47600", "via": "route", "link_local": False})
    p.accept("a", {"event": "path", "side": "downstream", "role": "listen",
                   "peer": "192.168.1.21", "link_local": False})
    assert p.boundaries()[0]["cable"] is False


def test_a_dialler_naming_a_wired_candidate_is_a_cable_without_link_local():
    """Two machines on a switch with DHCP: routed addresses, still a cable."""
    p = _two_stage()
    p.accept("b", {"event": "path", "side": "upstream", "role": "dial",
                   "peer": "10.0.0.2:47600", "via": "wired:eth0", "link_local": False})
    assert p.boundaries()[0]["cable"] is True


def test_a_resent_path_event_changes_nothing_and_a_bad_side_is_ignored():
    p = _two_stage()
    ev = {"event": "path", "side": "upstream", "role": "dial", "peer": "x", "via": "route"}
    assert p.accept("b", ev)
    assert not p.accept("b", dict(ev))
    assert not p.accept("b", {"event": "path", "side": "sideways", "peer": "x"})
    assert set(p.stages["b"].links) == {"upstream"}


def test_a_path_field_from_a_worker_is_bounded():
    p = _two_stage()
    p.accept("b", {"event": "path", "side": "upstream", "peer": "x" * 10_000,
                   "extra": "not kept"})
    link = p.stages["b"].links["upstream"]
    assert len(link["peer"]) <= 128
    assert "extra" not in link


def _two_stage_group() -> JobProgress:
    p = JobProgress()
    p.track("first", group_id=0, stage_index=0)
    p.track("last", group_id=0, stage_index=1)
    return p


def test_only_the_stage_that_computes_the_loss_draws_the_curve():
    """The curve is the group's, and one stage reporting step 2^61 froze it:
    every real loss after was a resend (input review, 2026-11-09). Only the
    last stage holds the head and computes a loss."""
    p = _two_stage_group()
    assert p.accept("first", {"event": "step", "step": 2**61, "loss": 0.0, "ms": 1})
    assert p.accept("last", {"event": "step", "step": 5, "loss": 3.2, "ms": 1})
    assert p.losses[0].points == [(5, 3.2)]
    p.accept("first", {"event": "done", "steps": 9, "losses": [0.0] * 9, "first_step": 6})
    assert p.losses[0].points == [(5, 3.2)]


def test_a_done_events_curve_is_bounded():
    """2.5 million losses in one `done` held the shared lock 1.3 s, and could be
    sent again at will (input review, 2026-11-09)."""
    from daemon.scheduler import progress

    p = _two_stage_group()
    p.accept("last", {"event": "done", "steps": 9, "first_step": 0,
                      "losses": [1.0] * (progress.DONE_LOSSES_MAX + 10)})
    assert p.losses[0].last_step == progress.DONE_LOSSES_MAX - 1
