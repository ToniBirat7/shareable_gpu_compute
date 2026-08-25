"""The loop that watches jobs and reacts, so nothing waits forever.

Step 4 of the lifecycle in `docs/design/ARCHITECTURE.md` §4 is Stage, and this is
what stands between Plan and it. Until now planning happened once, at submission,
against whoever happened to be online at that second, and nothing ever looked at
a job again. Two things followed from that, both bad:

- A job admitted on Tier 1 but planned onto a thin pool kept its thin plan even
  after ten laptops joined.
- A job whose stage died stayed `running` forever, because `running` was only
  ever set by a report arriving and nothing was watching for one that did not.

So the dispatcher does three things, and deliberately not a fourth.

**It plans what can now be planned.** A job that D16 admitted against Tier 1 is
re-planned as the pool grows. This is not queuing in hope, which D16 forbids: the
job was already proved to fit the anchor set, and the wider pool is acceleration.

**It re-plans a job that lost a worker before anyone picked it up.** Safe exactly
while no assignment has been fetched. Once one has, the plan is binding: that
worker is already loading weights, which takes a cold minute and reports nothing,
and re-planning from under it would leave it computing layers that no one will
send activations to.

**It fails a job that has gone quiet.** Not recovers. D13 puts recovery on warm
standbys with shards already paged in, and there are none, so a stage that dies
ends the run. Saying so beats a dashboard showing `running` for a job whose
machine went home hours ago.

What it does not do is dispatch in the push sense. Workers poll (D9: the
orchestrator does not hold a connection open to every laptop on campus), so this
loop shapes what a poll will find rather than sending anything anywhere.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from daemon.node.workers import WorkerRegistry
from daemon.scheduler.jobs import Job, JobQueue, JobState, assignments_for_plan

# A running job silent for this long has lost a stage. Steps are tens to hundreds
# of milliseconds and the supervisor flushes every two seconds, so two minutes is
# roughly sixty missed reports: far past a Wi-Fi spike, far short of impatience.
STALL_AFTER_S = 120.0

# A worker that fetched an assignment and has said nothing since is loading
# weights. Spike 6 measured a cold `import torch` plus CUDA context at about
# 55 s from a slow disk, and a larger model is more, so this is generous on
# purpose: the cost of being wrong is killing a job that was about to start.
START_WITHIN_S = 600.0

# How often to look. Nothing here is urgent; the expensive mistake is acting on
# a node that was merely slow.
INTERVAL_S = 10.0


@dataclass
class DispatchReport:
    """What one pass did. Returned rather than logged so it can be tested."""

    planned: list[str] = field(default_factory=list)
    replanned: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)

    @property
    def acted(self) -> bool:
        return bool(self.planned or self.replanned or self.failed)


class Dispatcher:
    """One pass is `tick()`. `start()` runs it forever on a thread."""

    def __init__(
        self,
        registry: WorkerRegistry,
        queue: JobQueue,
        *,
        interval_s: float = INTERVAL_S,
        stall_after_s: float = STALL_AFTER_S,
        start_within_s: float = START_WITHIN_S,
    ):
        self.registry = registry
        self.queue = queue
        self.interval_s = interval_s
        self.stall_after_s = stall_after_s
        self.start_within_s = start_within_s
        self.ticks = 0
        self.last_report = DispatchReport()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ───────────────────────── one pass ─────────────────────────

    def tick(self, now: float | None = None) -> DispatchReport:
        t = time.monotonic() if now is None else now
        report = DispatchReport()
        live = {p.node_id for p in self.registry.dispatchable_peers(t)}

        for job in self.queue.all():
            if job.state in (JobState.REJECTED, JobState.DONE, JobState.FAILED):
                continue

            if job.state in (JobState.QUEUED, JobState.ADMITTED):
                # Admission may still refuse it, and that is a real answer, not
                # a reason to keep the job around hoping for volunteers (D16).
                if self.queue.plan(job, now=t).state is JobState.PLANNED:
                    report.planned.append(job.job_id)
                continue

            if job.state is JobState.PLANNED:
                self._tend_planned(job, live, t, report)
                continue

            if job.state is JobState.RUNNING:
                self._tend_running(job, t, report)

        self.ticks += 1
        self.last_report = report
        return report

    def _tend_planned(
        self, job: Job, live: set[str], t: float, report: DispatchReport
    ) -> None:
        assigned = {a.node_id for a in assignments_for_plan(job, self.registry)}
        missing = assigned - live

        if job.handed_out_at is not None:
            # Binding. Nobody may move it now; the only question left is whether
            # whoever took it is ever going to say anything.
            if t - job.handed_out_at > self.start_within_s:
                self._fail(
                    job, report,
                    f"no stage reported within {self.start_within_s:.0f}s of being assigned",
                )
            return

        if not missing:
            return
        # Nothing has been fetched, so the plan is still just an intention and
        # replacing it costs nothing.
        self.queue.plan(job, now=t)
        if job.state is JobState.PLANNED:
            report.replanned.append(job.job_id)
        else:
            report.failed.append((job.job_id, job.reason))

    def _tend_running(self, job: Job, t: float, report: DispatchReport) -> None:
        last = job.last_report_at
        if last is None:
            # Running with no timestamp means restored from storage before its
            # first report landed. Start the clock rather than judge it.
            job.last_report_at = t
            return
        if t - last > self.stall_after_s:
            quiet = sorted(
                s.node_id for s in job.progress.stages.values() if s.state != "done"
            )
            self._fail(
                job, report,
                f"no progress for {self.stall_after_s:.0f}s; "
                f"stage(s) {', '.join(quiet) or 'unknown'} stopped reporting",
            )

    def _fail(self, job: Job, report: DispatchReport, reason: str) -> None:
        # Through the queue rather than by assignment, so the store hears about
        # it and D14 settlement runs for whatever the stages did complete.
        self.queue.mark_failed(job, reason)
        report.failed.append((job.job_id, reason))

    # ───────────────────────── the loop ─────────────────────────

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="dscp-dispatcher", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - a bad tick must not end the loop
                # One malformed job must not stop the orchestrator noticing that
                # every other job has died.
                print(f"dispatcher tick failed: {type(exc).__name__}: {exc}", flush=True)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 1.0)
            self._thread = None
