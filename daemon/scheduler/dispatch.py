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

**It recovers a job that lost a machine, if it can.** D13 puts recovery ahead of
detection: a standby has to page in a weight shard either way, so detecting in
two seconds rather than ten changes nothing. What matters is that the work
already done is not thrown away.

So a running job whose machine stops answering is re-planned onto whoever is
left and **resumed from the last checkpoint every stage reached**, rather than
failed. A closed laptop lid costs the steps since that checkpoint instead of the
whole run, which is the difference between a pool of student laptops being
usable and being a lottery.

Two honest limits, both of which are why this is a restart rather than the live
re-stitch D13 imagines. The pipeline's sockets are established at launch, so
replacing a stage means every stage restarts, not just the replaced one. And the
checkpoint carries LoRA weights but not the optimiser's moments, so a resumed
run's trajectory differs slightly from an uninterrupted one while Adam rebuilds
its estimates: measured at 1.941 against 1.899 three steps after a resume.

It still fails when it cannot recover: no replacement machine, or no checkpoint
every stage reached. Saying so beats a dashboard showing `running` for a job
whose machine went home hours ago.

What it does not do is dispatch in the push sense. Workers poll (D9: the
orchestrator does not hold a connection open to every laptop on campus), so this
loop shapes what a poll will find rather than sending anything anywhere.
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from daemon.node.workers import WorkerRegistry
from daemon.scheduler.assignments import assignments_for_plan
from daemon.scheduler.failure import NodeHealth
from daemon.scheduler.jobs import SYNC_DEADLINE_S, Job, JobQueue, JobState
from daemon.scheduler.outer import settle_freezes
from daemon.utils.locking import guarded
from daemon.utils.logging import audit, get_logger
from daemon.utils.plural import counted, listed

log = get_logger(__name__)

# A running job silent for this long has lost a stage. Steps are tens to hundreds
# of milliseconds and the supervisor flushes every two seconds, so two minutes is
# roughly sixty missed reports: far past a Wi-Fi spike, far short of impatience.
STALL_AFTER_S = 120.0

# How long a machine may sit yielded before the dispatcher treats it as gone.
#
# A yield is D18 working, not a failure: the worker stepped aside and will come
# back on its own. Its `RELEASE_HOLD` is 60 s, and the guard has to see the
# signal clear for that whole time before releasing, so anything shorter than 60
# here would condemn a machine that is already on its way back. Twice that gives
# one full clear-and-release cycle plus room for the heartbeat that reports it.
#
# Bounded rather than unbounded, because a guard that never clears - a laptop
# that stays hot, a card another process took - has to end the job eventually,
# and the ordinary stall clock cannot: it is reset by whichever groups are still
# reporting, so on a G>1 job it never fires while one group runs.
YIELD_GRACE_S = 120.0

# A worker that fetched an assignment and has said nothing since is loading
# weights. Spike 6 measured a cold `import torch` plus CUDA context at about
# 55 s from a slow disk, and a larger model is more, so this is generous on
# purpose: the cost of being wrong is killing a job that was about to start.
START_WITHIN_S = 600.0

# How long before the dispatcher first sees a stage an ask still counts as its
# machine collecting it. An idle agent asks every 5 s and a pass runs every 10,
# so a machine that took its stage asked at most a few seconds either side of
# the pass that first saw it; one that asked an hour before did not (D27).
ASKED_SLACK_S = 60.0

# How often to look. Nothing here is urgent; the expensive mistake is acting on
# a node that was merely slow.
INTERVAL_S = 10.0

# How often ended jobs' files are looked at again (D119): a rejected or failed
# job's week runs out, and an upload that landed after its job ended is swept.
RECLAIM_EVERY_S = 600.0

# How close together departures have to be before they are one departure.
#
# D23. Machines fail independently, so the chance of K of them failing inside a
# minute is the product of K small numbers and is negligible for K above one or
# two. People, on the other hand, leave together, because a class ends. So a
# majority of a job's machines going quiet inside this window is evidence about
# the room rather than about the hardware, and the two want opposite remedies:
# a crash wants re-planning onto whoever is left, an evacuation wants waiting.
#
# Sixty seconds is a compromise between the physics and the heartbeat interval:
# a worker heartbeats every 30 s and the detector needs a couple of misses, so
# anything much shorter cannot observe two machines leaving together at all.
EVACUATION_WINDOW_S = 60.0

# How long a job waits in `DRAINING` before it gives up on the room emptying.
#
# Draining is a guess, and this is what it costs to be wrong. If the machines
# that left are really gone and the survivors are really staying, waiting this
# long delays an ordinary recovery by that much and nothing else - the survivors
# keep training throughout. The same budget as `START_WITHIN_S` on purpose: it
# is already this project's answer to "how long is a silence still innocent".
EVACUATION_PATIENCE_S = 600.0

# How long the orchestrator trusts its own answer about its own network.
#
# The probe is cheap but it is not free, and the question it answers does not
# change fast. Long enough that a pool of jobs all condemning at once costs one
# probe, short enough that a link coming back is noticed within a couple of
# passes.
CANARY_TTL_S = 30.0

# How many times a job may be recovered before it is allowed to fail.
#
# Bounded because a pool that keeps losing machines is telling you something,
# and a job that restarts forever burns the pool's GPUs making the same small
# amount of progress over and over. Three is enough to ride out a couple of
# laptops closing and few enough to notice.
MAX_RESTARTS = 3
# A served model is moved every time a machine holding it leaves, which over a
# week kept warm is far more than three times. Only recoveries this close
# together count towards the cap for it: that is a placement that keeps dying,
# not a pool where laptops come and go (I3).
SERVE_SETTLE_S = 600.0


@dataclass
class DispatchReport:
    """What one pass did. Returned rather than logged so it can be tested."""

    planned: list[str] = field(default_factory=list)
    replanned: list[str] = field(default_factory=list)
    recovered: list[tuple[str, str]] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    # Groups rewound after a loss spike (D21 step 3), as (job_id, detail). Kept
    # apart from `recovered`: nothing broke, and a run that conflated the two
    # would report a healthy pool as failing hardware.
    rolled_back: list[tuple[str, str]] = field(default_factory=list)
    # D23. Jobs put to sleep because the room emptied, and jobs woken because it
    # filled again. Kept apart from `failed` and `recovered` for the reason the
    # states exist at all: neither is a fault, and a pool that reported a
    # perfectly ordinary five o'clock as three failures would teach whoever
    # reads it to stop believing the report.
    hibernated: list[tuple[str, str]] = field(default_factory=list)
    woke: list[tuple[str, str]] = field(default_factory=list)
    draining: list[tuple[str, str]] = field(default_factory=list)

    @property
    def acted(self) -> bool:
        return bool(
            self.planned or self.replanned or self.recovered
            or self.failed or self.rolled_back
            or self.hibernated or self.woke or self.draining
        )


# How long a machine the open outer step is still waiting for may be silent
# before it is condemned rather than waited out: three missed heartbeats.
BARRIER_QUIET_S = 90.0

# How long a machine a job names has, from this dispatcher's first pass, to
# come back to it before it counts as quiet since that pass. A coordinator that
# restarted, or that took the pool over (D37), has never watched the old
# machines answer, and "only a machine this dispatcher has watched answer can
# stop answering" left a machine that never came back owed by every outer step
# for good: the takeover rehearsal's steps 4 and 5 waited on the old
# coordinator's own group until the trainers gave up on them. Four heartbeats,
# so a machine that restarts with it or follows a takeover is back first.
ABSENT_AFTER_START_S = 120.0

# How long a machine may be silent at a sync boundary and still be read as
# waiting there: the trainer's own `--sync-timeout` default, past which even the
# trainer has stopped waiting.
BOUNDARY_GRACE_S = 600.0


def _at_a_sync_boundary(
    job: Job, quiet_since: dict[str, float] | None = None, now: float = 0.0,
) -> bool:
    """Is any stage parked at an outer-sync boundary, mid-exchange?

    `sync_open` covers the *barrier* - somebody has arrived and somebody has
    not - and goes false the instant the last group arrives. That is one moment
    too early: what follows is the averaging and then a slice served to every
    stage, which is the busiest the orchestrator gets and, on a machine that is
    also a worker, the most likely to be late with a heartbeat.

    Measured: both groups reached step 149 of a `sync_every` of 150, the step
    closed correctly, and node-a was dropped **while fetching its averaged
    slice** - it asked and was told `409 node-a is not a stage of job ...`. The
    re-plan that removed it then failed outright, because the only machine left
    was mid-training and reported 1.80 GB free against the 2.21 GB the model
    needs, so the job was rejected with both its stages alive and one of them
    holding a completed outer step.

    A stage that has just finished interval `k` sits at step `k * sync_every - 1`
    until it has the averaged weights, so that is the whole window and it closes
    by itself the moment the stage reports again. Read off the plan's own
    progress, so it costs no lock and no store read - the thing `sync_open` had
    to be rewritten for.

    **Bounded, twice** (the 2026-09-30 cable-pull drill): a machine that
    vanished at a boundary never reports again, so its last step sits there
    forever and this stayed true for good. The job was never finished and the
    machine never condemned, with the other groups done. So a finished stage is
    not parked anywhere, and a machine silent at a boundary for longer than
    `BOUNDARY_GRACE_S` is gone rather than waiting.
    """
    if job.sync_every <= 0:
        return False
    quiet = quiet_since or {}
    return any(
        sp.step > 0 and (sp.step + 1) % job.sync_every == 0 and sp.state != "done"
        and not (sp.node_id in quiet and now - quiet[sp.node_id] > BOUNDARY_GRACE_S)
        for sp in job.progress.stages.values()
    )


def default_gateway() -> str | None:
    """This machine's default route, or None if it has none or cannot say.

    Linux only, by reading `/proc/net/route`, because that is what the pool runs
    on and because a subprocess per probe is not something to put in a loop that
    fires every ten seconds. Returning None disables the canary rather than
    failing it: an orchestrator that cannot find its gateway must not decide on
    that basis that the network is down.
    """
    try:
        with open("/proc/net/route") as fh:
            next(fh)                                  # header
            for line in fh:
                parts = line.split()
                if len(parts) > 2 and parts[1] == "00000000":
                    raw = int(parts[2], 16)
                    return ".".join(
                        str((raw >> shift) & 0xFF) for shift in (0, 8, 16, 24)
                    )
    except (OSError, ValueError, StopIteration):
        return None
    return None


def network_is_up(addr: str | None) -> bool:
    """Does this machine still have a usable route to its own gateway?

    D23's canary. Four separate paths in this project have mistaken "the
    orchestrator was busy" for "the machine is dead". Losing the local link is
    the same error with a worse blast radius: every heartbeat stops arriving at
    once, and the orchestrator concludes that every machine in the department
    died in the same second.

    **This proves absence, never presence.** A UDP `connect` sends no packet; it
    only asks the kernel to install a route, and it fails immediately when the
    interface is down or there is no route to the gateway. So a False here is
    hard evidence that this machine cannot talk to anyone, and a True means only
    that nothing is obviously wrong locally. That asymmetry is deliberate and it
    is what makes the check safe to put in front of every condemnation: it can
    stop the orchestrator acting on a silence it caused, and it can never
    manufacture a reason to keep a dead job alive.

    Rejected: a TCP connect to the gateway. It is the stronger test and it fails
    on the commonest campus configuration - a gateway that silently drops rather
    than sending RST answers a probe with a timeout, which is indistinguishable
    here from a cable falling out. That would have suppressed condemnation
    permanently on exactly the network this is written for. It also costs a
    timeout per probe, where this costs nothing.

    With no address, this answers True. A canary that cannot see is not evidence
    of a fire.
    """
    if not addr:
        return True
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((addr, 9))            # discard; no packet leaves the host
        return True
    except OSError:
        return False
    finally:
        sock.close()


class Dispatcher:
    """One pass is `tick()`. `start()` runs it forever on a thread."""

    def __init__(
        self,
        registry: WorkerRegistry,
        queue: JobQueue,
        *,
        interval_s: float = INTERVAL_S,
        stall_after_s: float = STALL_AFTER_S,
        yield_grace_s: float = YIELD_GRACE_S,
        start_within_s: float = START_WITHIN_S,
        max_restarts: int = MAX_RESTARTS,
        gateway: str | None = None,
    ):
        self.registry = registry
        self.queue = queue
        # The registry's lock, shared with the queue. One pass reads liveness,
        # decides, and mutates jobs; holding it for the whole pass is what makes
        # that a decision rather than three separate ones. The critical section
        # is the solver at worst, which is milliseconds.
        self.lock = registry.lock
        self.interval_s = interval_s
        self.stall_after_s = stall_after_s
        self.yield_grace_s = yield_grace_s
        self.start_within_s = start_within_s
        self.max_restarts = max_restarts
        # The address the canary probes, resolved once. A machine with no
        # default route gets None, which disables the check: an orchestrator
        # that cannot find its gateway must not conclude from that that the
        # network is down.
        self.gateway = gateway if gateway is not None else default_gateway()
        # Machines this dispatcher has actually watched answer. A restored job
        # names stages that were alive under the previous process, and absence
        # from a registry that has never seen anyone is not evidence they died.
        self._seen_live: set[str] = set()
        # When each served model was last placed again, by this dispatcher's
        # clock. Lost with the process, which only starts the count over.
        self.served_recovered_at: dict[str, float] = {}
        # When this dispatcher first looked (`ABSENT_AFTER_START_S`).
        self._first_tick: float | None = None
        # When ended jobs' files were last swept, on the wall clock (`RECLAIM_EVERY_S`).
        self._reclaimed_at = 0.0
        # node_id -> when it was first seen yielded, cleared when it comes back.
        self._yielded_since: dict[str, float] = {}
        # node_id -> when it stopped being dispatchable, cleared when it returns.
        # This is what makes an evacuation observable: without it, "half the
        # room went quiet at once" and "half the room went quiet over an hour"
        # look identical on the tick that notices.
        self._quiet_since: dict[str, float] = {}
        # job_id -> when a majority of its machines were first seen to have gone.
        # Kept after `DRAINING` gives up, so a job that waited out its patience
        # and went back to ordinary recovery does not immediately decide it is
        # being evacuated again. Cleared when the quiet majority ends.
        self._evacuating: dict[str, float] = {}
        # The last answer about the orchestrator's own network, and when.
        self._canary: tuple[float, bool] | None = None
        # (job_id, node_id) -> when this dispatcher first saw that stage given
        # and not yet heard from (`_hold_out_the_uncollected`).
        self._assigned_since: dict[tuple[str, str], float] = {}
        # What the detector last said about each machine, so a change of opinion
        # is logged once instead of on every pass. D13's middle state exists to
        # be acted on, and until now nothing recorded that it had ever fired.
        self._health: dict[str, NodeHealth] = {}
        self.ticks = 0
        # Both on the monotonic clock. `/health` needs to distinguish a loop
        # that is running from one that is running and stuck, and a thread being
        # alive says only the first. `started_at` stands in before the first
        # tick so a freshly booted orchestrator is not called wedged.
        self.started_at: float | None = None
        self.last_tick_at: float | None = None
        self.last_report = DispatchReport()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Called with each report **after `tick` returns**, so a subscriber
        # fan-out happens with the shared lock released. `tick` is `@guarded`;
        # a callback invoked inside it would hold that lock across whatever the
        # listener does, which for the event hub is every connected browser.
        self.on_tick: Any = None

    def check_network(self) -> bool:
        """Overridable seam. A test cannot be made to lose its own network."""
        return network_is_up(self.gateway)

    def is_running(self) -> bool:
        """Whether the background loop is up. Not the same as having work."""
        return self._thread is not None

    def seconds_since_tick(self, now: float | None = None) -> float | None:
        """How long since a pass finished, counting from start-up before the first.

        None when the loop was never started, which is the ordinary state under
        test and in any process that drives `tick()` by hand.
        """
        mark = self.last_tick_at if self.last_tick_at is not None else self.started_at
        if mark is None:
            return None
        return (time.monotonic() if now is None else now) - mark

    def is_wedged(self, now: float | None = None) -> bool:
        """Running, but not getting round the loop.

        Three intervals: one missed pass is a slow store or a long solve, three
        in a row is a thread that is not coming back. A loop that was never
        started is not wedged - it is not claiming to run.
        """
        if not self.is_running():
            return False
        since = self.seconds_since_tick(now)
        return since is not None and since > 3 * self.interval_s

    # ───────────────────────── one pass ─────────────────────────

    def tick(self, now: float | None = None) -> DispatchReport:
        """One pass, then the merges its freezes left, with the lock not held.

        A freeze in the pass only links the shards it chose; merging a 1-2B
        checkpoint there held the lock every heartbeat needs for most of a
        minute (`settle_freezes`).
        """
        report = self._pass(now)
        settle_freezes(self.queue)
        wall = time.time()
        if wall - self._reclaimed_at >= RECLAIM_EVERY_S:
            self._reclaimed_at = wall
            try:
                self.queue.reclaim_ended(wall)
            except Exception:  # noqa: BLE001 - a sweep is not worth a pass
                log.error("could not sweep ended jobs' files", exc_info=True)
        return report

    @guarded
    def _pass(self, now: float | None = None) -> DispatchReport:
        t = time.monotonic() if now is None else now
        report = DispatchReport()
        self._note_health(t)
        self._hold_out_the_uncollected(t)
        live = {p.node_id for p in self.registry.dispatchable_peers(t)}
        self._seen_live |= live
        if self._first_tick is None:
            self._first_tick = t
        elif t - self._first_tick > ABSENT_AFTER_START_S:
            # A machine a job names that never came back to this process went
            # quiet, as far as anyone here can know, when this process started.
            for j in self.queue.all():
                if j.state in (JobState.RUNNING, JobState.DRAINING):
                    for node in set(j.progress.stages) - self._seen_live:
                        self._seen_live.add(node)
                        self._quiet_since.setdefault(node, self._first_tick)
        # A machine that stepped aside under D18 has not died, and the detector
        # reports that distinctly. Held separately so `_tend_running` can give it
        # its grace instead of condemning it on the next tick.
        yielded = {
            v.report.node_id
            for v in self.registry.snapshot(t)
            if v.health is NodeHealth.YIELDED
        }
        for node in yielded:
            self._yielded_since.setdefault(node, t)
        for node in list(self._yielded_since):
            if node not in yielded:
                del self._yielded_since[node]
        excused = {
            node for node in yielded
            if t - self._yielded_since[node] <= self.yield_grace_s
        }
        # Stages belonging to groups excused from the active outer step (Sprint D)
        for j in self.queue.all():
            if j.state is JobState.RUNNING and j.excused_groups:
                for gid in j.excused_groups:
                    for nid, sp in j.progress.stages.items():
                        if sp.group_id == gid:
                            excused.add(nid)
        # When each machine stopped being dispatchable. Without this, "half the
        # room went quiet at once" and "half the room went quiet over an hour"
        # are the same observation on the tick that notices, and only the first
        # of them is a class ending.
        for node in self._seen_live - live:
            self._quiet_since.setdefault(node, t)
        for node in live:
            self._quiet_since.pop(node, None)

        for job in self.queue.all():
            # One job that raises is that job's problem: unguarded, every job
            # after it in the list went untended on every pass, no stall
            # found and no wake (review, 2026-11-08).
            try:
                self._tend(job, live, t, report, excused)
            except Exception:  # noqa: BLE001 - logged, and the others are tended
                log.error("a job could not be tended", job_id=job.job_id, exc_info=True)

        self.ticks += 1
        self.last_tick_at = time.monotonic()
        self.last_report = report
        if report.acted:
            log.info(
                "dispatcher acted",
                tick=self.ticks,
                planned=report.planned, replanned=report.replanned,
                recovered=[j for j, _ in report.recovered],
                rolled_back=[j for j, _ in report.rolled_back],
                failed=[j for j, _ in report.failed],
                hibernated=[j for j, _ in report.hibernated],
                woke=[j for j, _ in report.woke],
                draining=[j for j, _ in report.draining],
                live=len(live),
            )
        return report

    def _note_health(self, t: float) -> None:
        """Log D13's opinion of a machine when, and only when, it changes."""
        seen: set[str] = set()
        for view in self.registry.snapshot(t):
            node_id = view.report.node_id
            seen.add(node_id)
            if self._health.get(node_id) is view.health:
                continue
            was = self._health.get(node_id)
            self._health[node_id] = view.health
            if was is None and view.health is NodeHealth.HEALTHY:
                continue    # joining is not a transition
            log.info(
                "node health changed",
                node_id=node_id, was=was.value if was else "unknown",
                now=view.health.value, phi=round(view.phi, 2),
                quiet_for_s=round(view.seconds_since_heartbeat, 1),
                tier=view.report.tier,
            )
            self._note_session(view, was, t)
        for node_id in self._health.keys() - seen:
            del self._health[node_id]

    def _note_session(self, view: Any, was: NodeHealth | None, t: float) -> None:
        """Keep the attendance record honest across a departure nobody announced.

        A worker that says goodbye closes its own session, and that is the
        common case worth having. This is the other one: a lid closing, a power
        cut, a Wi-Fi drop. Left alone the session stays open and runs to the
        present forever, and the duty cycle - the one number this whole table
        exists to measure - reads 100% for a pool that went home at five.

        Closed at `draining` and not at `suspect`, because suspect is D13
        saying "possibly", and a machine that comes back from it never left.
        Reopened on the way back for the same reason it is closed here: a node
        that recovers without re-registering would otherwise be attached and
        unrecorded, and the error would be in the other direction.
        """
        store = getattr(self.queue, "store", None)
        if store is None:
            return
        node_id = view.report.node_id
        gone = (NodeHealth.DRAINING, NodeHealth.UNKNOWN)
        try:
            if view.health in gone and was not in gone:
                store.close_session(node_id, time.time(), "timed_out")
            elif view.health is NodeHealth.HEALTHY and was in gone:
                store.open_session(
                    node_id, time.time(),
                    tier=view.report.tier, gpu_name=view.report.gpu_name,
                )
        except Exception as exc:  # noqa: BLE001 - attendance is not worth a tick
            log.warning(
                "could not record the session change",
                node_id=node_id, why=f"{type(exc).__name__}: {exc}",
            )

    def _tend(
        self, job: Job, live: set[str], t: float, report: DispatchReport, excused: set[str],
    ) -> None:
        """One job's part of a pass."""
        if job.state in (JobState.REJECTED, JobState.DONE, JobState.FAILED):
            return

        if job.state in (JobState.QUEUED, JobState.ADMITTED):
            # Admission may still refuse it, and that is a real answer, not
            # a reason to keep the job around hoping for volunteers (D16).
            if self.queue.plan(job, now=t).state is JobState.PLANNED:
                report.planned.append(job.job_id)
            return

        if job.state is JobState.PLANNED:
            self._tend_planned(job, live, t, report)
            return

        if job.state is JobState.HIBERNATING:
            # The only state with no clock in it. Nothing here can fail a
            # job, spend a restart, or condemn a machine; the one question
            # is whether the pool can hold it again yet.
            self._tend_hibernating(job, live, t, report)
            return

        if job.state is JobState.DRAINING:
            self._tend_draining(job, live, t, report, excused)
            return

        if job.state is JobState.RUNNING:
            self._tend_running(job, live, t, report, excused)

    def _tend_planned(
        self, job: Job, live: set[str], t: float, report: DispatchReport
    ) -> None:
        assigned = {a.node_id for a in assignments_for_plan(job, self.registry)}
        missing = assigned - live

        # A stage can report an error before it reports a step, and until now
        # nothing looked: `record_progress` leaves an errored job alone while a
        # checkpoint exists, deliberately, and the dispatcher only reads errors
        # on a job it thinks is running. So the job sat `planned` with a dead
        # stage forever. Reachable before D23 and easy to reach after it, since
        # waking puts a job back into exactly this state.
        broken = sorted(
            s.node_id for s in job.progress.stages.values() if s.state == "error"
        )
        if broken:
            first = next(
                (s.error for s in job.progress.stages.values() if s.state == "error"), ""
            )
            why = f"{', '.join(broken)} reported an error before starting: {first}"
            if not self._recover(
                job, t, report, why, avoid=set(broken),
                # A served model never steps, so it is never "trained"; it has
                # its own path, which has nothing to wait with.
                untrained=(
                    not job.serves and not job.progress.trained
                    and job.progress.machines_at_fault
                ),
            ):
                self._fail(job, report, why)
            return

        if job.handed_out_at is not None:
            # Binding. Nobody may move it now; the only question left is whether
            # whoever took it is ever going to say anything.
            if t - job.handed_out_at > self.start_within_s and self._network_ok(t):
                if not live:
                    # Nothing is answering anywhere. A plan nobody picked up
                    # because there is nobody is a job waiting for morning, not
                    # a job that failed to start (D23).
                    self._hibernate(
                        job, t, report, "no machine in the pool is answering",
                    )
                    return
                self._fail(
                    job, report,
                    f"no stage reported within {self.start_within_s:.0f}s of being assigned",
                )
            return

        if not missing:
            return
        if not live:
            # A re-plan against an empty pool can only reject the job, and it
            # did: found on hardware, a job submitted while the one machine was
            # between heartbeats went from `planned` to `rejected` in forty
            # seconds. The same D23 mistake as the running path, one branch
            # over - the pool's absence is not a verdict on the job.
            self._hibernate(job, t, report, "no machine in the pool is answering")
            return
        # Nothing has been fetched, so the plan is still just an intention and
        # replacing it costs nothing.
        self.queue.plan(job, now=t)
        if job.state is JobState.PLANNED:
            report.replanned.append(job.job_id)
        elif job.state is JobState.ADMITTED:
            # What it needs another job holds (BACKLOG D25): asleep, it is
            # placed by the morning path once they are free.
            self._hibernate(job, t, report, job.reason)
        else:
            report.failed.append((job.job_id, job.reason))

    def _hold_out_the_uncollected(self, t: float) -> None:
        """Leave out of every plan a machine given a stage it never asked for.

        A plan nobody fetched has no clock (`handed_out_at` is set by the
        fetch), and a machine that never asks is one whose agent is blocked:
        on the pilot, 2026-11-04, node-c's trainer hung in the driver, its
        heartbeats went on, and the coordinator gave it a new group at eleven
        boundaries in a row and then a plan it waited on for 8 h 17 min
        (BACKLOG D27). Held out, it is not live: the plan is made again
        without it, or the job sleeps, and its group is dropped. It is back the
        moment it asks, which an agent does as soon as whatever held it ends.

        Only a stage never heard from, on a machine that has not asked since
        the stage appeared: one that took its stage and is loading is the start
        clock's, however long a model takes to arrive.
        """
        waiting: set[tuple[str, str]] = set()
        for job in self.queue.all():
            if job.state not in (JobState.PLANNED, JobState.RUNNING, JobState.DRAINING):
                continue
            for node, sp in job.progress.stages.items():
                if sp.state != "assigned":
                    continue
                key = (job.job_id, node)
                waiting.add(key)
                since = self._assigned_since.setdefault(key, t)
                asked = self.registry.asked_at(node)
                if asked is not None and asked >= since - ASKED_SLACK_S:
                    continue
                if t - since > self.start_within_s and not self.registry.held_out(node):
                    self.registry.hold_out(
                        node,
                        f"{node} answers but has not asked for its stage of job "
                        f"{job.job_id} in {self.start_within_s:.0f}s; its agent may "
                        "be held by a trainer that will not stop",
                    )
        for key in [k for k in self._assigned_since if k not in waiting]:
            del self._assigned_since[key]

    def _tend_running(
        self, job: Job, live: set[str], t: float, report: DispatchReport,
        excused: set[str] | None = None,
    ) -> None:
        # Ask the detector about this job's own machines first. D13 exists to
        # answer "is this node gone", and waiting two minutes for a report that
        # is never coming ignores an answer already sitting in the registry.
        # It is also the only signal that works when the rest of the pipeline
        # keeps reporting: a stage that dies stalls its peers eventually, but
        # "eventually" is not a detector.
        # Only a machine this dispatcher has watched answer can be said to have
        # stopped answering. Workers are never told the orchestrator restarted:
        # they heartbeat on their own clock and learn from the 409 that follows,
        # so for a whole heartbeat interval after a restart the registry is
        # empty and every restored job looks abandoned. This check runs before
        # any grace period, so the job was failed and settled about ten seconds
        # after boot, and `JobQueue._restore`'s claim that runs continue across a
        # restart was false.
        #
        # A job whose machines never come back is not left hanging: the stall
        # path below is the backstop, and its reason - nothing has reported - is
        # the more accurate one anyway.
        # A stage that said it failed is the fastest signal there is, and it
        # arrives with a reason attached. Waiting for the stall clock would
        # spend two minutes rediscovering something already reported, and
        # waiting for the detector would never work at all: the machine is fine,
        # it is the trainer on it that died.
        # A loss spike first, because it is the one condition here where nothing
        # is broken. The machines are answering and the stages are healthy; the
        # arithmetic has gone wrong. Checking it after the failure paths would
        # mean a job that spiked *and* lost a machine got the machine's remedy
        # and kept the divergence.
        # Reclaim any leases that timed out while their holder was silent (D25).
        # Gives the positions back to `free` before the cursor moves on.
        # On the wall clock, as the leases are stamped; `t` is monotonic (T11).
        self.queue.reclaim_leases(job)

        if self._roll_back_spikes(job, t, report):
            return

        broken = sorted(
            s.node_id for s in job.progress.stages.values()
            if s.state == "error" and s.group_id not in job.excused_groups
        )
        if broken:
            first = next(
                (s.error for s in job.progress.stages.values() if s.state == "error"), ""
            )
            why = f"{', '.join(broken)} reported an error: {first}" if first else (
                f"{', '.join(broken)} reported an error"
            )
            # Without excluding it the solver hands the job straight back to
            # the machine it just died on, `after == before`, and `_recover`
            # refuses on the grounds that nothing changed - which is true, and
            # is why an errored stage has to take its machine out of the running
            # rather than merely announce itself.
            if self._recover_groups(job, t, report, why, set(broken)):
                return
            # A stage that lost its link on a machine that still answers is a
            # pool to wait for, as a silent trainer's is: a cable pulled for
            # 90 s under a pipeline closed node-b's channel while it heartbeat
            # on over Wi-Fi, and the re-plan without it rejected the job
            # (2026-11-09). Any other error is the job's or the machine's, and
            # a job error waits for nothing (I22).
            answering = set(broken) <= live and all(
                job.progress.stages[n].fault == "link" for n in broken)
            if not self._recover(job, t, report, why, avoid=set(broken), silent=answering):
                self._fail(job, report, why)
            return

        gone = sorted(
            (set(job.progress.stages) & self._seen_live - live) - (excused or set())
        )
        # Not while an outer step is open. The same reasoning the stall clock
        # already uses: during a barrier the orchestrator is deliberately busy -
        # it is streaming a shard per group in and a slice per stage back out,
        # 2.9 GB at 360M across two groups - and a heartbeat it was too busy to
        # service is not evidence that the machine sending it died.
        #
        # Measured: both groups reached step 149, the step closed correctly
        # (outer 1, drift 0), and node-a was dropped *during the averaging*. It
        # came back for its averaged slice and got `409 node-a is not a stage of
        # job ...`, because by then the re-plan had removed it. The sync had
        # worked; the pool tore itself down afterwards.
        #
        # A machine that really did die during a barrier is still caught, by the
        # stall clock below - which allows `start_within_s` while a barrier is
        # open, the same budget the trainer's own `--sync-timeout` uses before it
        # gives up and trains on.
        if gone and (self.queue.sync_open(job) or _at_a_sync_boundary(job, self._quiet_since, t)):
            # The shield is for silence. A machine that said goodbye is not a
            # heartbeat the orchestrator was too busy to hear.
            #
            # Nor is a machine the open step is still *waiting for*, once it
            # has been silent past `BARRIER_QUIET_S`: nothing is averaged until
            # it arrives, so the orchestrator is not busy on its account, and
            # every other group idles until the barrier's deadline gives up on
            # it. The 2026-09-30 rehearsal measured a closed lid holding the
            # room for 616 s that way, two deadlines in a row.
            owed = self.queue.owed_to_open_step(job)
            spared = [
                n for n in gone
                if not self.registry.said_goodbye(n)
                and not (n in owed and t - self._quiet_since.get(n, t) > BARRIER_QUIET_S)
            ]
            if spared:
                log.info(
                    "not condemning a machine while the outer step is open",
                    job_id=job.job_id, quiet=spared,
                )
            gone = [n for n in gone if n not in spared]
        if gone:
            # Two questions before anybody is condemned, and this is the first
            # moment either is worth asking. Is the orchestrator itself off the
            # network, and is this a machine that died or a room that emptied?
            # (D23) Both are placed here rather than at the top of the pass so
            # a pool with nothing wrong never probes and never guesses.
            if not self._network_ok(t):
                return
            if self._room(job, live, t, report, excused or set()):
                return
            why = f"{', '.join(gone)} stopped answering"
            if self._recover_groups(job, t, report, why, set(gone)):
                return
            if not self._recover(job, t, report, why):
                self._fail(job, report, why)
            return

        last = job.last_report_at
        if last is None:
            # Running with no timestamp means restored from storage before its
            # first report landed. Start the clock rather than judge it.
            job.last_report_at = t
            return
        # A stage that has said `ready` and not yet `connected` is still
        # starting: it is blocked in accept or dial waiting for a peer that is
        # loading. Loading is silent, and it is the longest silence in a normal
        # run - an 8 GB model off a slow disk takes minutes, well past 120 s -
        # so measuring it against the stall clock fails jobs for starting up.
        # Twice, on this pool, while both stages went on to train correctly to
        # the last step.
        #
        # `start_within_s` is the budget for a job that has been handed out and
        # not begun, which is exactly what this is, so use that until every
        # stage has connected.
        starting = any(sp.state == "ready" for sp in job.progress.stages.values())
        # And a stage waiting at a DiLoCo barrier is silent for the same reason
        # a loading one is: it is blocked on a peer, deliberately, and nothing
        # is wrong. The trainer gives the barrier `--sync-timeout` - 600 s -
        # before it gives up and trains on with its own weights, so a 120 s
        # stall clock condemns the job first. The first outer sync that ever
        # actually ran on this pool was failed this way, with all three groups
        # healthy and holding at step 19.
        # The same window the liveness check uses, and for the same reason: the
        # barrier closing is one moment too early. What follows it - averaging,
        # then a slice served to every stage - is silent from the job's point of
        # view and is the busiest the orchestrator gets. Measured: both stages
        # parked at step 299 of a `sync_every` of 150 for four minutes while the
        # exchange ran, the 120 s stall clock fired, and the re-plan found `no
        # peers offered` because the orchestrator had been too busy to service
        # anyone's heartbeat - including its own machine's.
        waiting = self.queue.sync_open(job) or _at_a_sync_boundary(job, self._quiet_since, t)
        budget = self.start_within_s if (starting or waiting) else self.stall_after_s
        if t - last <= budget:
            return

        if not self._network_ok(t):
            return
        if self._room(job, live, t, report, excused or set()):
            return

        # Every machine is still answering, so this is a trainer that died
        # without taking its supervisor with it. Same remedy, different cause,
        # and the reason says which so an operator is not sent to check a
        # network that is fine.
        quiet = sorted(
            s.node_id for s in job.progress.stages.values() if s.state != "done"
        )
        why = (
            f"every machine is answering but no stage has reported for "
            f"{budget:.0f}s; {listed('stage', quiet or ['unknown'])} "
            "stopped reporting"
        )
        # A stall names every stage that has not finished, which on a healthy
        # G>1 job is most of them - so there is no single group to blame and the
        # whole-job path is the honest remedy.
        #
        # **Without the machines whose trainers went quiet.** They answer, so
        # what is stuck is the trainer, and a re-plan onto them is the same
        # arrangement again: on one machine the solver could only return it,
        # recovery was refused, and the job was failed with a checkpoint ten
        # steps back (chaos scenario 11, 2026-11-07). Each is held out until its
        # agent asks for work again, which it does once it has stopped the
        # trainer (D27, D28); with nobody else to hold the job it sleeps.
        # Only when every quiet stage's machine answers: one that is gone
        # leaves the stages behind it blocked on it, quiet and healthy, and
        # those are what the re-plan should use.
        stuck = set(quiet) if quiet and all(n in live for n in quiet) else set()
        for node in sorted(stuck):
            self.registry.hold_out(
                node, f"{node} answers, but its trainer for job {job.job_id} has said "
                f"nothing for {budget:.0f}s; it is left out until its agent asks again",
            )
        if not self._recover(job, t, report, why, avoid=stuck, silent=bool(stuck)):
            self._fail(job, report, why)

    # ───────────────────────── D23: the room, not the machines ─────────────────────────

    def _network_ok(self, t: float) -> bool:
        """Does the orchestrator still have a network? Cached, and asked lazily.

        Only the condemnation paths ask, so a pool with nothing wrong never
        probes at all. When something does look wrong, every job in the pass
        shares one answer.
        """
        if self._canary is not None and t - self._canary[0] <= CANARY_TTL_S:
            return self._canary[1]
        ok = self.check_network()
        self._canary = (t, ok)
        if not ok:
            log.error(
                "the orchestrator cannot reach its own gateway; condemning nobody",
                gateway=self.gateway,
            )
        return ok

    def _left_together(self, quiet: set[str], t: float) -> bool:
        """Did these machines go quiet at about the same moment?

        The whole distinction between an evacuation and a run of bad luck. A
        machine this dispatcher never watched go quiet cannot be part of the
        answer, so an unknown mark makes this False rather than assuming.
        """
        marks = [self._quiet_since.get(node) for node in quiet]
        if not marks or any(m is None for m in marks):
            return False
        known = [m for m in marks if m is not None]
        return max(known) - min(known) <= EVACUATION_WINDOW_S

    def _room(
        self, job: Job, live: set[str], t: float, report: DispatchReport,
        excused: set[str],
    ) -> bool:
        """Is this a machine that died, or a room that emptied? Returns whether
        it acted.

        Runs before every condemnation path, because the remedies are opposite:
        a fault wants re-planning onto whoever is left, and an evacuation wants
        waiting. Getting it wrong in one direction delays a recovery by a few
        minutes; getting it wrong in the other ends a run that had nothing wrong
        with it, at five o'clock, every day.
        """
        # The room is whoever is still in the job. A stage of an excused group
        # is spared condemnation, which is all `excused` means for it: its
        # machine has already gone. Counted as present, it kept this from ever
        # seeing the last machine leave, and a room that said goodbye one group
        # at a time was rejected by the stall clock instead of put to sleep
        # (the 2026-10-01 rehearsal).
        written_off = {
            n for n, sp in job.progress.stages.items()
            if sp.group_id in job.excused_groups
        }
        participants = set(job.progress.stages) - written_off
        if not participants:
            return False
        excused = excused - written_off
        # An outer step is the orchestrator being deliberately busy, and during
        # one every machine can look gone. The same guard the condemnation paths
        # already carry, for the same measured reason.
        #
        # **But busy has a duration, and this shield had none.** Both halves of
        # it are permanent once the room is gone: `sync_open` stays true while a
        # group that will never upload is outstanding, and
        # `_at_a_sync_boundary` reads a step count that only a report can move.
        # So a room emptying *mid-interval* - which is how a room empties, since
        # nobody waits for a boundary to close a laptop - left `_room` declining
        # on every tick until the stall budget ran out, and the job was
        # **rejected**. D23 exists to stop exactly that, and the shield meant to
        # protect a barrier was what reached the opposite outcome.
        #
        # Measured: three workers killed at step 59 with outer step 2 open. Ten
        # minutes of "not condemning a machine while the outer step is open",
        # then `every machine is answering but no stage has reported for 600s` -
        # with `live=0` in the same log line - and the job rejected instead of
        # hibernated.
        #
        # `last_report_at` is the discriminator, on the dispatcher's own
        # monotonic clock: while anything at all has reported inside the whole
        # barrier deadline an exchange could plausibly be in flight, and past it
        # nothing is in flight and an empty pool is an empty pool.
        # Not when every one of them said goodbye: that is a room that told us
        # it emptied, and the 2026-09-30 rehearsal waited ten minutes to
        # hibernate a pool whose three machines had each detached, because the
        # night fell on a sync boundary.
        everyone_left = all(self.registry.said_goodbye(n) for n in participants)
        if not everyone_left and (
                self.queue.sync_open(job) or _at_a_sync_boundary(job, self._quiet_since, t)):
            last = job.last_report_at
            if last is None or t - last <= SYNC_DEADLINE_S:
                if live or excused:
                    return False
                # An exchange could still be in flight, so this is not yet a
                # room that emptied; and with nobody in the pool answering it
                # is not a machine that died either, the answer the caller
                # takes from `False`, which re-plans onto an empty pool and can
                # only reject. It is a wait until the deadline says which. The
                # pilot week's third evening (2026-11-03): node-c said goodbye,
                # node-a was stopped mid-upload without one, was condemned as
                # owed to the open step, and the week's job was rejected.
                if last is not None:
                    return True

        here = participants & (live | excused)
        if here:
            quiet = (participants & self._seen_live) - here
            if len(quiet) * 2 > len(participants) and self._left_together(quiet, t):
                return self._start_draining(job, quiet, t, report)
            self._evacuating.pop(job.job_id, None)
            return False

        # Nobody at all is dispatchable, anywhere. Whatever is wrong, it is not
        # this job: there is no pool, so no job could run and none should die
        # for it. This is also the state an orchestrator restarted at three in
        # the morning finds itself in, and before this it failed every restored
        # job about ten seconds after boot.
        if not live and not excused:
            return self._hibernate(
                job, t, report, "no machine in the pool is answering",
            )
        # This job's own machines are gone but others are present. That is an
        # ordinary loss with somewhere to put the work, and `_recover` handles
        # it - unless they left together, in which case the ones still here are
        # probably leaving too and spending a restart now wastes it.
        quiet = participants & self._seen_live
        if quiet and self._left_together(quiet, t):
            return self._start_draining(job, quiet, t, report)
        return False

    def _start_draining(
        self, job: Job, quiet: set[str], t: float, report: DispatchReport
    ) -> bool:
        """Hold. More than half of this job's machines went at once.

        Returns False once the wait has gone on longer than it is worth, which
        hands the job back to the ordinary paths in the same pass. The mark is
        kept after that so a job which waited out its patience does not decide
        on the very next tick that it is being evacuated all over again.
        """
        began = self._evacuating.setdefault(job.job_id, t)
        if t - began > EVACUATION_PATIENCE_S:
            if job.state is JobState.DRAINING:
                job.state = JobState.RUNNING
                self.queue._persist(job)          # noqa: SLF001 - same package
            return False
        if job.state is JobState.DRAINING:
            return True                            # already holding
        job.state = JobState.DRAINING
        job.reason = (
            f"{len(quiet)} of {len(job.progress.stages)} machines went quiet "
            f"within {EVACUATION_WINDOW_S:.0f}s of each other, which is a room "
            f"emptying rather than that many machines failing; waiting"
        )
        self.queue._persist(job, progress=True)    # noqa: SLF001 - same package
        report.draining.append((job.job_id, job.reason))
        log.warning(
            "job draining: the room is emptying",
            job_id=job.job_id, quiet=sorted(quiet),
            of=len(job.progress.stages), patience_s=EVACUATION_PATIENCE_S,
        )
        return True

    def _tend_draining(
        self, job: Job, live: set[str], t: float, report: DispatchReport,
        excused: set[str] | None = None,
    ) -> None:
        """Waiting to see whether the rest of the room goes too."""
        participants = set(job.progress.stages)
        here = participants & (live | (excused or set()))
        if not here:
            self._hibernate(job, t, report, "the last machine left while draining")
            return

        quiet = (participants & self._seen_live) - here
        if len(quiet) * 2 <= len(participants):
            # Enough came back that this is not an evacuation after all.
            job.state = JobState.RUNNING
            job.reason = "enough machines came back; still training"
            job.last_report_at = t
            self._evacuating.pop(job.job_id, None)
            self.queue._persist(job)               # noqa: SLF001 - same package
            log.info("job no longer draining", job_id=job.job_id, here=sorted(here))
            return

        began = self._evacuating.get(job.job_id, t)
        if t - began > EVACUATION_PATIENCE_S:
            # The survivors are staying. Treat the loss as ordinary after all,
            # in this same pass, so nothing waits another interval for it.
            log.warning(
                "waited out the drain; treating the loss as an ordinary failure",
                job_id=job.job_id, waited_s=round(t - began, 1),
            )
            job.state = JobState.RUNNING
            self.queue._persist(job)               # noqa: SLF001 - same package
            self._tend_running(job, live, t, report, excused)

    def _hibernate(
        self, job: Job, t: float, report: DispatchReport, why: str
    ) -> bool:
        """Put the job down for the night. Always returns True.

        The checkpoint is frozen here rather than on waking, for the same reason
        `_recover` freezes before it re-plans: once the job is planned onto a
        different set of machines the shards belong to a stage set that no
        longer exists, and there is nothing left to assemble a resume point out
        of. Freezing now is also the honest meaning of the state - the run is
        put away, not merely paused.

        Nothing here spends a restart. Losing the room is not a fault of the
        job's, and a run that hibernates every night for a fortnight would
        otherwise exhaust a budget of three on its second evening.
        """
        step = self.queue.freeze_checkpoint(job, at=t)
        if step >= 0:
            job.resume_step = step
        job.state = JobState.HIBERNATING
        job.asleep_since = time.time()
        job.reason = (
            f"{why}; hibernating at step {step}" if step >= 0
            else f"{why}; hibernating with nothing checkpointed yet"
        )
        # Both clocks off. A monotonic reading kept across a night would fire
        # every timer in the dispatcher the moment the job woke.
        job.handed_out_at = None
        job.last_report_at = None
        self._evacuating.pop(job.job_id, None)
        self.queue._persist(job, progress=True)    # noqa: SLF001 - same package
        report.hibernated.append((job.job_id, job.reason))
        log.warning(
            "job hibernating", job_id=job.job_id, why=why,
            resume_step=job.resume_step, restarts=job.restarts,
        )
        return True

    def _tend_hibernating(
        self, job: Job, live: set[str], t: float, report: DispatchReport
    ) -> None:
        """Wake it if the pool can hold it. Nothing in here runs a clock."""
        if not live:
            return
        before = set(job.progress.stages)
        # Soft: at eight in the morning one laptop is on and the job wants five.
        # "Not yet" must not be recorded as "never", which is what a rejection
        # would mean - and a rejection settles the job, so a night's work would
        # be paid out and closed because somebody arrived early.
        replanned = self.queue.plan(job, now=t, soft=True)
        if replanned.state is not JobState.PLANNED:
            job.state = JobState.HIBERNATING
            return
        after = set(job.progress.stages)
        if after != before:
            # Safe only because `_hibernate` froze the resume point before this
            # could ever run. These shards belong to last night's arrangement.
            self.queue.clear_shards(job)
        else:
            self.queue.forget_open_sync(job)
        job.handed_out_at = None
        job.last_report_at = None
        job.reason = (
            f"woke on {counted(len(after), 'machine')} and resumes from step "
            f"{job.resume_step}"
        )
        self.queue._persist(job, progress=True)    # noqa: SLF001 - same package
        report.woke.append((job.job_id, job.reason))
        log.warning(
            "job woke", job_id=job.job_id, resume_step=job.resume_step,
            nodes=sorted(after), was=sorted(before), restarts=job.restarts,
        )

    def _roll_back_spikes(
        self, job: Job, t: float, report: DispatchReport
    ) -> bool:
        """Rewind any group that reported a loss spike. Returns whether it did.

        `rollback_spiked_groups` decides and records; this makes it happen. The
        two are separate because a running trainer does not re-read its
        assignment - setting `group_resume` alone would change nothing until the
        stage next died - so the group has to be re-planned for the new resume
        point and skip to reach it.

        The group keeps its machines. Nothing is wrong with them, which is the
        difference from `_recover_groups` - that one must avoid the machine that
        just failed, and `replan_group` refuses to reuse machines already in the
        job for exactly that reason. Here the stages are told to restart in
        place: `JobQueue.restart_at` puts the new resume step on the progress
        response, the supervisor stops the trainer the way it does for a cancel,
        and the agent loop then asks for an assignment carrying the rewound
        resume point and the skip.
        """
        decided = self.queue.rollback_spiked_groups(job)
        if not decided:
            return False

        acted = [
            f"group {d['group']} rewound to step {d['rewound_to']} after a loss "
            f"spike at {d['spike_step']} ({d['reason']}), skipping "
            f"{d['skip_steps']} steps"
            for d in decided
        ]

        job.state = JobState.RUNNING
        job.last_report_at = t
        job.reason = "; ".join(acted)
        for line in acted:
            report.rolled_back.append((job.job_id, line))
        log.warning("rolled back after a loss spike", job_id=job.job_id, acted=acted)
        return True

    def _recover_groups(
        self, job: Job, t: float, report: DispatchReport, why: str, broken: set[str]
    ) -> bool:
        """Replace the groups that lost a machine, and leave the rest training (#32).

        Returns whether this handled the failure. `False` means fall through to
        the whole-job path, which is still the right answer in every case this
        one cannot cover.

        Three things have to hold, and none of them is a technicality:

        - **Outer sync has to be on and to have happened at least once.** It is
          what gives a replacement group somewhere to rejoin from: the global
          weights at the last boundary are the state every group agrees on, and
          without them a fresh group would start from the base model and drag
          the average back toward it at the next sync.
        - **Some group has to be healthy.** Replacing the only group is a
          whole-job restart wearing a different name, and the whole-job path
          already does that correctly, including freezing a checkpoint.
        - **The replacement has to actually be different machines.** Handing the
          group back to the machine it just died on loses the interval again.
        """
        if job.sync_every <= 0:
            return False
        outer = self.queue.sync_step(job)
        healthy = self.queue.healthy_groups(job, broken)
        if not healthy:
            return False

        hurt = sorted({
            g for g in (self.queue.group_of(job, n) for n in broken) if g is not None
        })
        if not hurt:
            return False

        replaced: list[str] = []
        refused: list[str] = []

        # If outer sync has completed at least once, try to replan onto spare machines.
        # If outer == 0, there are no averaged global weights for a replacement to load yet,
        # so replacement cannot rejoin mid-interval.
        if outer > 0:
            resume_step = outer * job.sync_every
            for group_id in hurt:
                attempts = job.group_restarts.get(group_id, 0)
                if attempts >= self.max_restarts:
                    refused.append(f"group {group_id} has been replaced {attempts} times")
                    continue
                ok, detail = self.queue.replan_group(
                    job, group_id, avoid=broken, resume_step=resume_step, now=t
                )
                (replaced if ok else refused).append(detail)

        # Sprint D (Phase 3): If any group could not be replaced (or outer == 0),
        # excuse it from the active outer step rather than re-planning the job.
        # Its lease is returned whole to Ledger.free immediately (D25), and surviving
        # groups continue training with zero restarts.
        excused_groups: list[int] = []
        if not replaced:
            for group_id in hurt:
                if self.queue.excuse_group(job, group_id, why=why):
                    excused_groups.append(group_id)

        if not replaced and not excused_groups:
            log.warning(
                "no group could be replaced or excused",
                job_id=job.job_id, groups=hurt, why=why, refused=refused,
            )
            return False

        # Everyone else may already have finished: a group lost in the last
        # interval leaves no outer close to drop it at, and the job would wait
        # for it until the stall clock restarted the whole thing.
        if excused_groups and self.queue.finish_if_the_rest_are_done(job):
            report.recovered.append((job.job_id, job.reason))
            return True

        # The job never stopped. The healthy groups have been training
        # throughout, and their next outer step simply closes without the group
        # that is excused or being rebuilt.
        job.state = JobState.RUNNING
        job.last_report_at = t
        if replaced:
            job.reason = (
                f"{listed('group', hurt)} replaced after {why}; "
                f"{listed('group', healthy)} kept training"
            )
        else:
            job.reason = (
                f"{listed('group', excused_groups)} excused after {why}; "
                f"{listed('group', healthy)} kept training"
            )
        self.queue._persist(job, progress=True)  # noqa: SLF001 - same package
        audit().info(
            "group recovered or excused without stopping the job",
            job_id=job.job_id, groups=hurt, healthy=healthy,
            replaced=replaced, excused=excused_groups, why=why,
        )
        log.warning(
            "group recovered or excused",
            job_id=job.job_id, groups=hurt, healthy=healthy,
            why=why, detail=replaced or [f"excused group {g}" for g in excused_groups],
        )
        report.recovered.append((job.job_id, job.reason))
        return True

    def _recover(
        self, job: Job, t: float, report: DispatchReport, why: str,
        avoid: set[str] | None = None, untrained: bool = False, silent: bool = False,
    ) -> bool:
        """Re-plan onto whoever is left and resume. Returns whether it could.

        Refuses without a checkpoint every stage reached. Re-planning without one
        would silently restart the run from zero under a job that says it has
        been training for an hour, which is worse than failing: the failure is at
        least visible. A served model is the exception: it holds nothing a new
        placement cannot load again, so it starts from its base weights (I3).

        `untrained` is a plan no stage has stepped on, broken by its machines
        rather than by the job (`machines_at_fault`), which is the other
        exception: the resume point it was handed is still exact, so it needs no
        freeze, and a pool with nothing else to hold it is a pool to wait for,
        not a verdict (D23). The pilot's week ended the other way on
        2026-11-05: it woke onto a card that needed a reset, had no new shards
        to freeze, and was failed.

        `silent` is a stall whose machines still answer, left out in `avoid`
        and held out by the caller, or a stage that lost its link on a machine
        that still answers: nothing else holding the job is again a pool to
        wait for, at the checkpoint just frozen.
        """
        if job.serves:
            last = self.served_recovered_at.get(job.job_id)
            if last is None or t - last > SERVE_SETTLE_S:
                job.restarts = 0
        if job.restarts >= self.max_restarts:
            log.warning(
                "recovery refused: restart cap reached",
                job_id=job.job_id, restarts=job.restarts,
                max_restarts=self.max_restarts, why=why,
            )
            return False
        # Frozen before anything moves. Once the job is re-planned the shards
        # belong to a stage set that no longer exists, and the replacement has
        # not uploaded anything, so there would be nothing left to assemble a
        # resume point out of. Found live: a replacement fetched its checkpoint,
        # got a 409, and started the job again from zero.
        step = -1 if job.serves else self.queue.freeze_checkpoint(job, at=t)
        if step < 0 and untrained:
            step = job.resume_step
        elif step < 0 and not job.serves:
            log.warning(
                "recovery refused: no checkpoint every stage reached",
                job_id=job.job_id, why=why,
                stages=sorted(job.progress.stages),
            )
            return False

        before = set(job.progress.stages)
        was = job.resume_step
        every = job.checkpoint_every

        # The resume point is set **before** the job becomes assignable, not
        # after. `plan()` makes it PLANNED, and workers poll every few seconds:
        # anyone fetching in the window between that and this assignment gets an
        # assignment saying "start from scratch" and quietly retrains from zero.
        # Caught live, by a replacement that took over at step 0 of a job the
        # orchestrator had already resumed at step 99.
        job.resume_step = step
        job.state = JobState.ADMITTED     # eligible to be planned again
        job.handed_out_at = None
        job.last_report_at = None
        replanned = self.queue.plan(job, now=t, avoid=avoid, soft=untrained or silent)
        if (untrained or silent) and replanned.state is not JobState.PLANNED:
            # The machines it broke on are left out, and nothing else holds it
            # yet. They are not left out of tomorrow's plan: a machine whose
            # card is fixed comes back, and one whose card is not steps aside
            # itself (the worker's `gpu-fault`).
            return self._hibernate(
                job, t, report, f"{why}; nothing else in the pool can hold it yet",
            )
        if replanned.state is JobState.ADMITTED:
            # Not a refusal: it fits once machines another job holds are free
            # (BACKLOG D25). The resume point is frozen, so it sleeps on it.
            return self._hibernate(job, t, report, replanned.reason)
        if replanned.state is not JobState.PLANNED:
            # Rejected: there is nothing left that can hold the job. It has
            # recorded the re-plan's reason, which for a stall is the useful
            # one; for a stage's error it hid the cause (I22: a 7B refused by
            # one stage was recorded as "the pool offers only 11.65 GB across
            # 1 peers"), so the record carries both.
            log.error(
                "recovery found nothing left that can hold the job",
                job_id=job.job_id, state=replanned.state.value,
                reason=replanned.reason, why=why,
            )
            if replanned.state is JobState.REJECTED and replanned.reason:
                self.queue.explain(job, f"{replanned.reason}, after {why}")
            # Recorded, not only logged. `True` here means "handled", which
            # stops `_tend_running` from also failing the job - and it used to
            # mean the report went back empty, so `GET /dispatcher` said nothing
            # had happened while the job went terminal underneath it. This
            # project has now found four separate places where the system's
            # account of itself was wrong; this was the fifth.
            report.failed.append(
                (job.job_id, replanned.reason or f"rejected after {why}")
            )
            return True
        after = set(job.progress.stages)
        if after == before:
            # The solver put it back on the same machines, including the quiet
            # one. Nothing has changed, so restarting would only lose the steps
            # since the checkpoint again, and again. Their trainers go on with
            # the interval they were given, which a stage fetching its
            # assignment again must be given too (T14b).
            job.resume_step = was
            job.checkpoint_every = every
            job.state = JobState.RUNNING
            log.warning(
                "recovery refused: the solver returned the same machines",
                job_id=job.job_id, nodes=sorted(after), why=why,
            )
            return False

        # Only now, with a new stage set confirmed, are the old shards safe to
        # drop: they belong to an arrangement that no longer exists and their
        # layer split may not match the new one.
        self.queue.clear_shards(job)
        job.restarts += 1
        if job.serves:
            self.served_recovered_at[job.job_id] = t
            job.reason = f"placed again after {why}"
        else:
            job.reason = (
                f"restarted from step {step} after {why}; "
                f"attempt {job.restarts} of {self.max_restarts}"
            )
        self.queue._persist(job, progress=True)  # noqa: SLF001 - same package
        log.warning(
            "job recovered",
            job_id=job.job_id, resume_step=step, attempt=job.restarts,
            max_restarts=self.max_restarts, why=why,
            was=sorted(before), now=sorted(after),
        )
        report.recovered.append((job.job_id, job.reason))
        return True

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
        self.started_at = time.monotonic()
        self._thread = threading.Thread(
            target=self._run, name="dscp-dispatcher", daemon=True
        )
        self._thread.start()
        log.info(
            "dispatcher started",
            interval_s=self.interval_s, stall_after_s=self.stall_after_s,
            start_within_s=self.start_within_s, max_restarts=self.max_restarts,
        )

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                report = self.tick()
                if self.on_tick is not None:
                    # Outside `tick`, and outside its lock. A listener that
                    # raises is a listener's problem: it must not be able to end
                    # the loop that notices machines dying.
                    try:
                        self.on_tick(report)
                    except Exception:  # noqa: BLE001 - cosmetic, never fatal
                        log.warning("a tick listener raised", exc_info=True)
            except Exception as exc:  # noqa: BLE001 - a bad tick must not end the loop
                # One malformed job must not stop the orchestrator noticing that
                # every other job has died. It used to go to stdout with no
                # level and no traceback, which under a systemd unit meant the
                # one event worth paging on was indistinguishable from a banner.
                log.error(
                    "dispatcher tick failed",
                    exc_info=True, tick=self.ticks, error=f"{type(exc).__name__}: {exc}",
                )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 1.0)
            self._thread = None
            log.info("dispatcher stopped", ticks=self.ticks)
