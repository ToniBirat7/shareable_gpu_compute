# Roadmap: five milestones, and the four decisions that were blocking them

Written 2026-08-30, after v0.2.0 closed. **All four decisions were answered the same day**; each
section below records what was chosen and what it costs.

> **2026-09-03.** D21 was added after this was written and changed what "done" means: the
> milestones below are about the pool running at all, and D21 is about the two workloads it runs.
> The first of those - from-scratch pre-training - now works end to end on three GPUs
> (`docs/reference/SESSION_LOG.md`), and getting there cost eighteen defects that only a live run could find.
> **What that says about this file:** a milestone marked closed here means the code was written and
> tested, not that it had ever executed. Nine of those eighteen defects were in code this file
> already called closed.
> **2026-09-04.** The second D21 claim - *several groups*, at a size where the orchestrator has
> real work to do - now holds end to end: **two data-parallel groups trained a 362M model from
> scratch on 127M tokens of FineWeb-Edu through three DiLoCo outer steps and finished with zero
> restarts**, their held-out losses 0.0044 apart across disjoint corpus spans. Nine defects to get
> there, and the shape changed again: last time a field crossed no boundary, this time **two
> numbers lived in different languages and neither mentioned the other** (reqwest pooling a
> connection for 90 s against uvicorn's 5 s keep-alive), and **a component asked a question by
> reading the answer** (`get_sync` loading 1.45 GB of weights to report `outer_step`).
>
> The recurring one is worth naming: **four separate paths treated a machine as dead because the
> orchestrator was busy.** A yield, a barrier, the averaging after it, and the slice download each
> had to be taught that deliberate silence is not death. See `docs/reference/SESSION_LOG.md`; three defects
> remain open and are named there.

> **2026-09-07. A requirement arrived that reorders everything below.**
> The pool is meant to be 10-20 student groups, present perhaps five hours a day, joining and
> leaving at will, on a run that spans days. That is a 21% duty cycle, which stretches a
> three-day model into roughly **fifteen calendar days** and makes departure the common case
> rather than the exception - measured here, **five of the last six multi-group runs ended
> because a machine stopped answering**, and exactly one ended by finishing its steps.
>
> DSCP survives a departure by **restarting** the job from the last outer sync. That is correct,
> it was proven on real hardware this week, and it is not elasticity. **D17 already decided that
> joining workers are admitted as a new group at an outer-sync boundary, and nothing implements
> it** - no code path increases `num_groups` on a running job. So a pool that grows cannot use
> the machines it gained.
>
> `design/ELASTIC_PARTICIPATION.md` is the research: what the gap is, what torchft, prime,
> HALoS and HeLoCo do about it, and a seven-phase breakdown. Six questions in it need answering
> before any of it is locked into `DECISIONS.md`.

> **2026-09-07, later the same day.** An outside architecture review of the same requirement
> (adjudicated in `research/EXTERNAL_REVIEW_2026-09-07.md`) found the thing our own research had
> missed: the requirement is not only churn, it is **hibernation**. Five hours a day of
> participation means **nineteen hours a day of an empty pool**, every day. Traced through the
> code, a running job survives that for **at most ten minutes**, and the way it dies loses the
> contributors' credits. The plan below is reordered around that.

## v2.0 - a department runs it for a week

The milestones above are about a pool that runs. This one is about a pool that runs **while
nobody is watching it**, across days, with people arriving and leaving.

Design: `design/ELASTIC_PARTICIPATION.md`. Adjudication of the outside review:
`research/EXTERNAL_REVIEW_2026-09-07.md`. Open questions and the experiment that settles each:
`research/RESEARCH_REGISTER.md`. The participant-facing half: `design/PARTICIPANT_SERVICE.md`.

> **2026-12-08.** Where it stands: the dry run's causes are fixed and merged, a Linux and a Windows laptop trained and served a 6B model together over a cable (2026-11-09), and the week has not been run again since the dry run; Stage 1 (five to ten devices) has not started.
> What blocks the next step is mostly the owner's decisions, each with a recommendation in [`research/OWNER_DECISIONS_2026-12.md`](research/OWNER_DECISIONS_2026-12.md); the working order is in [`RESUME.md`](RESUME.md).

### The one acceptance test for the whole milestone

**A job submitted on Monday morning is still training on Friday afternoon**, having been through
four nights of an empty pool and an arbitrary number of arrivals and departures, with no human
intervention and no restart of the run. Every phase below is a piece of that sentence.
How the week is run and judged: [`design/PILOT.md`](design/PILOT.md).
**Stage 0, the dry run, 2026-11-01 to 11-05: not passed** ([`spikes/PILOT_DRY_RUN_RESULTS.md`](spikes/PILOT_DRY_RUN_RESULTS.md)): it trained through three nights and 27 arrivals and was running at the end, and it was also rejected once (D24), failed once and restarted once (node-c's card), and grew by two leaks; its causes, W30, D27 and D28 among them, are fixed on `claude/backlog-4`, which merges once round 7 passes on the GPU (`reference/SESSION_LOG.md`, *Next session*); `claude/backlog-4` merged on 2026-11-07 after round 7 passed.
**Rehearsed in software** (2026-09-30, `scripts/ops/netns_pilot.py`): two compressed days on node-a, and PILOT's table all passes, after the rehearsal found eight defects that would each have failed the dry run (`reference/INCIDENTS.md`).
Extended on 2026-10-01 with machines that step aside rather than leave, which found two more (a room leaving a group at a time was rejected, and the orchestrator's memory grew with every admission); both fixed, all eleven checks pass.

### The phases, and what each is for

Named identically here and in `design/ELASTIC_PARTICIPATION.md` so the two cannot drift. That
document says *why* each is shaped as it is; this one says what is in it and in what order it is
built.

| phase | what it delivers | state |
|---|---|---|
| 0 | Instrumentation: sessions, per-group throughput, the real duty cycle | **partly done** (Sprint B): sessions and a measured duty cycle; per-group throughput deferred to Phase 4 |
| 1 | Grow a running job: admit a group at an outer-sync boundary (D17) | **done** (Sprint C, accepted 2026-09-08) |
| 2 | Survive an empty pool: `DRAINING`, `HIBERNATING`, and clocks that stop | **done** (Sprints A and B, accepted 2026-09-07) |
| 3 | Shrink without restarting: a departure excuses a group, it does not re-plan the job | **done** (Sprint D, accepted 2026-09-08) |
| 4 | Per-group `sync_every` from measured speed | **done** (Sprint I, D35, accepted 2026-09-29), as updates per step |
| 5 | Checkpoints that are complete and describe themselves | **done** (Sprint E, accepted 2026-09-08) |
| 6 | Staleness-corrected late merges | **done** (Sprint H, D33, accepted 2026-09-28) |
| 7 | The participant service: identity, sessions, history, the portal | **done** (Sprints F and G, accepted 2026-09-29) |
| 8 | Bandwidth: int8 pseudo-gradients, morning rehydration | int8 syncs **done** and the default (D34); morning rehydration open (O9) |

### The order they are actually built in

Phase order is not build order. Hibernation is worth more than elastic membership and costs less,
and two of the things in Sprint A are defects rather than features.

---

#### Sprint A - a job may sleep, and a dying job pays its debts

*Phase 2, plus two defects found while tracing it. The single highest-value work in the project.*

- [x] **Defect: a job rejected by recovery is never settled.** `_reject` does not call `settle()`;
      `mark_failed` and `cancel` both do. A run that completes 400 steps and then loses the room
      pays its contributors nothing, permanently. D14 correctness, fixable on its own merits.
- [x] **Defect: that rejection is silent.** `_recover` returns `True` after a failed re-plan, so
      nothing reaches `report.recovered` or `report.failed` and `GET /dispatcher` says nothing
      happened while the job's state changed underneath it.
- [x] **Defect: `Job.restarts` and `Job.resume_step` are not persisted.** No columns exist, so an
      orchestrator restart resets the restart budget to zero and the resume point to -1. Overnight
      is when an orchestrator restart is most likely.
- [x] Add `DRAINING` and `HIBERNATING` to `JobState`. No migration was needed: the state is
      stored as a string and `JobState(row["state"])` accepts the new values.
- [x] **Suspend every failure clock in `HIBERNATING`**: stall, start-within, phi-driven
      condemnation, and `restarts`. A job may sit there for weeks.
- [x] `HIBERNATING -> PLANNED` when a device attaches and `plan()` can solve. Entering it from
      hibernation is normal, not recovery: it must not burn a restart.
- [x] The correlated-departure detector: more than half the live stages, across groups, inside
      sixty seconds is an evacuation, not N crashes.
- [x] **The orchestrator network canary.** Probe the gateway before condemning anybody. This
      codebase has mistaken "I am the one who is disconnected" for "they are all dead" in four
      separate places. **It proves absence, never presence**: a UDP `connect` sends no packet and
      fails only when there is no route, so a `False` is hard evidence and a `True` means only that
      nothing is obviously wrong locally. A TCP probe was tried first and rejected - a gateway that
      drops rather than sending RST answers with a timeout, which is indistinguishable from a cable
      falling out, and would have suppressed condemnation permanently on exactly the network this
      is written for.
- [x] **Defect: no optimiser state is saved for a pre-training job, or for `adamw8bit` in any
      mode.** `save_optimizer` skips every module that is not a `LoRALinear` and then looks for
      exactly `exp_avg`/`exp_avg_sq`. Under `--mode pretrain` there are no `LoRALinear` modules, so
      it writes nothing; bitsandbytes keeps quantised `state1`/`state2` with an `absmax` and a
      `qmap`, so it writes nothing there either. It reports `optimizer_tensors=0` and no error.
      **This is in Sprint A rather than Sprint E because a nightly hibernate that resets Adam every
      morning is worse than not hibernating**, and because the 1000-step run this project recorded
      as a successful recovery resumed with a fresh optimiser and nothing said so.
- [x] Make an empty optimiser save an error rather than a number nobody reads. It distinguishes
      the two cases: an optimiser that has never stepped writes nothing and says so, and an
      optimiser with state that could not be represented raises.
- [x] Unit tests for each transition, and a dispatcher test that ticks a job through a simulated
      nineteen hours with an empty registry and asserts it is still `HIBERNATING`.

**Acceptance run: passed on node-a, 2026-09-07.** A 360M from-scratch job with `adamw8bit`, run
to step 85, worker killed with `SIGTERM` at step 85. The job stayed `running` through its grace,
went `hibernating` at its checkpoint of step 99 with `restarts: 0`, and sat there. The worker was
restarted; the job woke, re-planned, and **resumed at step 108, continuing to 294**, with
`restarts` still 0 throughout - waking is not a recovery. The supervisor's own account of it:

    resuming from step 99 (723674880 bytes)
    optimiser state restored (735972128 bytes)
    resumed 290 full-weight tensors from ...-resume.safetensors
    resumed Adam moments for 290 adapter tensors from ...-resume.optim.safetensors

**736 MB of 8-bit optimiser state restored, against nothing at all before today.** The nineteen
hours themselves are covered by the unit test that ticks an empty registry through them; what the
hardware adds is that every transition is real and that the resume actually resumes.

**Three round-trip defects that only the hardware found**, each invisible to the unit tests and
each fixed:
- `safetensors` returns `None` for a file with no `__metadata__`, and the orchestrator's merged
  resume copy is exactly that. The loader crashed.
- The merge dropped the optimiser's scalars, so the moments came back without their step count.
  Fixed in both merges, and it had to be both: **which one runs is decided by size**, so fixing
  only the in-memory one left the step counts surviving on small models and vanishing on large
  ones, which fails where nothing is watching.
- The step count was written as a float. bitsandbytes' kernel declares `int step` and refuses a
  float outright, on the first optimiser step after a resume. `torch.optim.AdamW` accepts either,
  which is why every unit test passed.

**Two more found while running it, both fixed:** a job whose pool vanished before anyone fetched
its plan was re-planned against an empty pool, which can only reject it - `planned` to `rejected`
in forty seconds. And a stage that reported an error while `planned` was acted on by nothing,
because `record_progress` leaves an errored job alone while a checkpoint exists and the dispatcher
only read errors on a job it thought was running.

**Fixed 2026-09-28: a rollback rewound to a step and restored nothing.** It recorded where to
rewind and froze no checkpoint, so a rewound stage was served an older frozen file, the latest
global weights, or a 409 and fresh weights; and with one checkpoint per stage there was rarely an
earlier one to choose. Stages now keep their previous checkpoint (`<kind>-prev`, files named by
step, at most two per stage on disk), the rollback freezes the one it chose, and `/resume` serves
nothing newer than the step the worker resumes at.

**Fixed 2026-09-24: a resumed run overshot its step target.** The trainer ran `args.steps`
iterations starting from `--start-step`, so a 200-step job resumed at 99 trained to 299. It now runs
what is left (`remaining_steps`), the schedule keeps the job's horizon, and the worker passes
`--start-step` even when the checkpoint fetch fails, so a group still agrees on the iteration count. Across a
fortnight of nightly resumes that is a different run from the one that was asked for, and the
cosine schedule floors out past its own horizon. It is not new and it is not D23's, but D23 makes
it happen every night instead of once a run.

**What the optimiser fix costs, stated because it is not free.** A pre-training stage now writes and
uploads optimiser state it previously did not. At 362M that is about **724 MB with `adamw8bit`**
(two 1-byte buffers per parameter) and **1.45 GB with plain `adamw` on bf16 weights** - which is past
`MAX_ADAPTER_BYTES`, so that combination uploads nothing, warns, and resumes with a fresh optimiser
exactly as before. It is one more reason `adamw8bit` is D21's default for anything large, and it
roughly doubles what a checkpointing run leaves in `~/.dscp/data/shards/`.

**Acceptance, on real hardware:** start a two-group run, kill every worker, leave it overnight,
start one worker in the morning, and watch the run continue from its last outer step, with
`restarts: 0`, every credit settled, and the optimiser moments it had at 17:00.

---

#### Sprint B - the pool says goodbye instead of vanishing

*Phase 2's producers, and the beginning of Phase 0.*

- [x] A `detach` message on the way out, with a reason. An explicit signal beats twenty seconds of
      phi-accrual inference. `POST /workers/{id}/detach`, idempotent, three-second timeout because
      it runs while the machine is on its way down.
- [x] A signal handler on the Rust supervisor. There was none: SIGTERM took the default
      disposition, so the process died without unwinding, the `Drop` that stops the trainer never
      ran, and the card was left held by an orphan. The handler sets a flag and nothing else; the
      progress thread stops the trainer, which is what unblocks the agent loop to say goodbye.
- [x] A `sessions` table, written on attach and on detach, keyed by `node_id` for now.
      Also closed when the detector condemns a machine and reopened when it comes back, because a
      lid closing announces nothing and a session left open reads as attendance that never
      happened.
- [x] The duty cycle on the dashboard, measured rather than assumed. `GET /sessions` computes
      hours per machine per day over a week, and the board says which of the two numbers it is
      showing: a figure presented as measured when it was assumed is worse than no figure.
- [x] Per-group throughput in job progress and the progress stream, with smoothed step, sample, and token rates on the dashboard (2026-10-14).

**Not built, with the reason.** *Linux logind `PrepareForSleep`, and Windows
`WM_POWERBROADCAST`.* Both need a D-Bus or Win32 event loop in a supervisor that is deliberately
blocking, and both mostly duplicate what SIGTERM already covers: systemd sends SIGTERM to user
services before suspend, and a lid closing on a laptop that is training is already D18's battery
or lid case. The gap they would close is a suspend that does *not* signal us, and nothing has
measured how often that happens. Revisit when a session log shows departures with no goodbye that
were not crashes - which is a question the `sessions` table can now answer.

**Not built: a 10% battery threshold.** D18's guard already yields on *any* discharge, which is
stronger, and a machine that has opted out with `DSCP_GUARD_BATTERY=0` has said it means it. A
second threshold under an opt-out is a setting that overrides a setting.

**Verified on hardware.** SIGTERM to the worker at 22:36:19.3; the pool was empty at 22:36:21.4.
**Two seconds against the ~150 it took the detector**, and the session closed with
`end_reason: shutdown`.

**Acceptance:** close a laptop lid mid-run and see `end_reason: shutdown` in `sessions` within a
second, rather than a phi-accrual condemnation twenty seconds later. And, after a week: a measured
duty cycle and session-length distribution, which is O10 and which every arithmetic claim in this
plan currently assumes.

---

#### Sprint C - finish growing a running job

*Phase 1. The lease ledger landed on 2026-09-07 and is wired to nothing.*

- [x] Give `JobQueue` a per-job `Ledger`, seeded from the `corpus` event's window count. The
      orchestrator has no other source for the total: it depends on the tokeniser and the window
      width, and only the worker has both - so a job has **no** ledger until a stage-0 worker
      reports, and a trainer with no lease derives its span from `groups` exactly as it always did.
      That fallback is what makes turning this on unable to break a running job.
- [x] Issue a lease at assignment and carry `span_start`, `span_end` and `span_epoch` in the
      assignment reply. Sized to one outer-sync interval, because that is exactly when membership
      is allowed to change (D17) and therefore the only moment a span can be replaced without
      restarting a trainer; a job with no outer sync has no such moment and leases the whole run.
      Generous by 25%, because a stage reads more positions than it trains on: held-out windows are
      stepped over, and a lease sized to the exact arithmetic runs short by whatever the dataset
      holds out.
- [x] Persist the ledger. One that forgets re-issues `[0, ...)` to the first asker after a restart
      and retrains the corpus from the beginning - worse than the derivation from `G` it replaces,
      which at least had the virtue of being stable across a restart.
- [x] `release_lease` gives a departing group's positions back, whole. **Its dispatcher caller is
      Sprint D**: today nothing drops a group without replacing it, and a replacement keeps its
      span because it resumes from the same checkpoint.
**Verified on hardware, and it exposed a limit worth naming.** A 135M run against a 347-window
corpus: the *first* assignment carried `span_start: -1` and the trainer derived its span from
`groups`, correctly, because the corpus size had not been reported yet - it comes from the worker,
and the worker is the thing being assigned. After a restart the re-assignment carried
`leased corpus positions [0, 347) of epoch 0` and the trainer reported `leased: true`.

So today **a lease only reaches a trainer on a re-assignment**: a recovery, a wake, a group
replacement. Those are where a changing pool actually needs it, and a first run has nothing to
disagree about yet. Worth fixing anyway, and cheaply: the corpus cache key is a pure function of
its inputs, so the window count for a dataset a previous job already built is knowable before
anyone is assigned. Until then the fallback is doing its job, which is the point of having one.

- [x] Renew the lease at each outer-sync boundary, and reclaim on timeout. The renewal rides the
      sync response as headers, the supervisor writes a companion file beside the weights, and the
      trainer picks it up where it applies the average. Proved on node-a:
      `outer sync 0: lease renewed to [40, 60) epoch 0`, in a running trainer, with no restart.
- [x] **A lazy batch stream in the trainer.** `need = args.steps * args.microbatches` materialised
      the whole run's batches before step 0, and it was why a span could not change without
      restarting the trainer. Measured for a 1000-step run at 4 micro-batches of 3 windows of 1025
      ids: **199 MB against 3.84 MB, 52x, and nothing built before the first step.** The 98 MB
      this file used to claim was the arithmetic for packed int64; a `Window` is tuples of Python
      ints, so the real cost was twice the estimate.

      Forward-only, deliberately: which windows a batch holds depends on how many held-out ones
      were skipped before it, so answering for an arbitrary index means scanning from the start,
      and rebuilding quietly would hand back a *different* batch under the same index. A short tail
      stays readable because reading a batch and then looking at it again is the natural thing to
      write. Reading past the plan raises `IndexError` rather than `SystemExit`, because the
      sequence protocol is what ends a `for` loop over it - without that, iterating a stream which
      wraps its span forever iterates forever, which hung the suite for twelve minutes.
- [x] Admission: a joining group asks for a lease like everybody else, and `G` goes up at a
      boundary.

**Acceptance: passed on node-a, 2026-09-08.** Two groups training a 135M model from scratch at
`sync_every 20`, a third machine started mid-run, and at the next boundary:

    admitted new group to running job  group_id=2 stages=["node-a3"] total_groups=3
      resume_step=40 lease={"group_id": 2, "start": 100, "end": 120, "epoch": 0}

`G` went **2 to 3 with `restarts: 0`**, and both existing groups kept stepping through it - step 39
before the boundary, 59 after. The newcomer's own log:

    assigned af95015b34d6 layers [0:30] as stage 0 of 1
    leased corpus positions [100, 120) of epoch 0
    resuming from step 40 (269060552 bytes)
    corpus: 694 windows (20 leased to group 2, positions [100, 120) of epoch 0)

It resumed from **269 MB of the current global weights**, not from scratch: `resume_checkpoint_path`
already prefers the averaged weights over any frozen checkpoint, which is exactly D17's "they
receive current weights plus outer momentum". The ledger afterwards:

    group 0: [60, 80)   group 1: [80, 100)   group 2: [100, 120)   free: []

Three disjoint spans, nothing overlapping and nothing unissued.

**The defect that made it impossible, and why every test missed it.** Admission reported
`no spare machines` at every boundary with three idle machines registered and dispatchable.
`accept_sync` stamps its `now` with `time.time()`, because a lease is timed in wall clock; the
registry runs entirely on `time.monotonic()`. Handing one to the other made every heartbeat look
about fifty years old, so phi saturated, every node read as draining, and `dispatchable_peers`
returned nothing. **It passed every unit test because a test picks one number and uses it for the
heartbeats and the lease alike** - the two clocks agree in a test and disagree everywhere else. The
fixture runs on the monotonic clock now, and a test hands admission a wall-clock reading on purpose.

That refusal was also silent: the reason was computed, returned and discarded. An admission that
never happens is indistinguishable from one that was never wired, which is the shape of half this
project's defects. It is logged when it changes now, and that is how the clock bug was found.

---

#### Sprint D - shrink without restarting

*Phase 3.*

- [x] A departure excuses a group from the current outer step rather than re-planning the job.
- [x] Drop a group only after it misses `N` consecutive outer steps.
- [x] Its outstanding lease returns to the ledger and is re-issued before the cursor advances.

**Acceptance:** kill one worker of three mid-interval.
The run continues, `G` drops to 2, and no surviving stage restarts.

**Accepted on hardware 2026-09-08**, three workers sharing one RTX 3060 through separate
`DSCP_HOME`s, SmolLM2-135M pre-training at `sync_every: 20`.
node-a3's supervisor was `SIGKILL`ed at step 59, mid-interval.
The barrier closed over groups 0 and 1 at its deadline, group 2 took one miss, missed the next
boundary too, and was dropped: `remaining_groups=2`, `restarts: 0`, both survivors at step 79 and
still training through all of it.
Its lease `[140, 160)` went back to `Ledger.free` and was re-issued to group 0 before the cursor
moved, and it was paid 0.006525 credits for the 40 microbatches it had run.

**Three defects had to be fixed before any of that could happen, and none were visible to a unit
test.** They are in `docs/reference/GOTCHAS.md`; in short: a barrier nobody would arrive at never
closed, so a group could never leave and the trainers quietly gave up on DiLoCo after 600 s; one
boundary could be closed twice, which double-counted a group's misses and advanced the leases over
positions nobody had read; and a machine that left a running job was never paid, because the rows
`meter` pays from are the rows `drop_group` deletes.

Also verified in `tests/unit/test_elastic_shrink.py`:
- Mid-interval silence excuses the departed node's group via `_recover_groups` with zero restarts.
- Outstanding lease is returned whole to `Ledger.free` immediately (D25).
- Outer sync barrier closes immediately over ready surviving groups without waiting for excused nodes.
- Surviving completed groups are re-issued the freed spans at sync renewal before the cursor advances.
- Dropping after `N` consecutive misses (default `N=2` or configurable `max_missed_syncs=1`) decrements `G` cleanly.
- Single survivor shrinking to `G=1` continues training and outer-syncing cleanly alone.
- A barrier whose straggler is gone closes on its own, and only once however many callers race for it.
- A dropped machine, and a replaced one, are both paid before their stage rows are deleted.

---

#### Sprint E - a checkpoint that is complete, and that outlives its topology

*Phase 5. Expanded after the outside review named a gap we had not.*

- [x] Persist the bitsandbytes state **quantised** - `state1`, `state2`, per-block `absmax`, the
      `qmap` codebook, `step` - rather than dequantising to fp32 and requantising on load, which
      accumulates drift across a week of nightly resumes.
      **Delivered by Sprint A**, which had to solve it to save anything at all: `save_optimizer`
      writes every tensor in the entry at its own dtype, so an 8-bit buffer stays 8 bits, and
      `load_optimizer` moves it between devices without casting - casting to the parameter's dtype
      is right for Adam's moments and destroys a quantised buffer.
      The step is a scalar in the metadata **with its Python type kept**, because bitsandbytes'
      kernel declares `int step` and refuses a float that `torch.optim.AdamW` accepts.
- [x] Key optimiser state by **canonical parameter path**, not by position in a parameter list. A
      checkpoint addressed by position cannot be reloaded onto a different stage split, which is
      exactly what a device returning to a different role needs.
      **Delivered by Sprint A.** `_optimizer_entries` keys by `model.named_parameters()` name and
      `load_optimizer` looks up only the parameters this stage owns, ignoring the rest - which is
      the same property that lets `load_weights` and `load_adapter` read a whole-model file at any
      stage split. Half of the resharding load is therefore already true for the tensors; what is
      missing is the index that says which shard holds what, and the acceptance that proves it.
- [x] **Warmup-Stable-Decay instead of cosine.** `lr_schedule` decays over `args.steps`, and under
      this requirement the length of a run is not knowable when it starts. WSD holds at the peak for
      as long as the run lasts and decays only once somebody decides where the end is, which makes
      every checkpoint in the stable phase a usable starting point.
      **The cosine schedule was not merely arbitrary across a hibernate - it was discontinuous at
      the resume.** `steps` is what one launch was told to run and the schedule is asked about the
      absolute step, so a 200-step job resumed at 99 asked for `progress = 99/200` on its first step
      back and reached the floor at step 200 with a third of the run left, flat there for all of it.
      `wsd` is the default; `cosine` stays for a run whose length really is known. Crosses all five
      boundaries with an integration test on the assignment reply.
- [x] Persist RNG state: torch CPU, CUDA Philox offset, Python, NumPy.
      Written on a checkpoint into `<stem>.rng.json` beside the shard, restored per generator so a
      `cuda` entry with nowhere to go does not cost the CPU state that is usable.
      **Read from this machine's own copy, never fetched**: a Philox offset belongs to the card that
      produced it, so this restores a same-machine resume - a nightly hibernate - and stays quiet
      rather than claiming a cross-machine one is continuous.
- [x] A manifest beside the shards: tensor names, global shapes, dtype, the byte range each shard
      holds, the step, and the plan that wrote it.
      `daemon/models/manifest.py`, written by `_freeze_streaming` from the table `merge_to` already
      works out on its way past - building it from anything else would be a second opinion about the
      file that was just written.
      It records what the safetensors headers **cannot** say: the step, the plan, and which machine
      contributed each tensor. The tensor table duplicates the header so a reader need not open a
      multi-gigabyte file to ask questions about it, and `disagreements()` is there so the
      duplication is checked rather than trusted.
      Not written on the in-memory fallback: `adapter.merge` returns bytes and warnings, no table,
      and that path does not put the merged file on disk at all.
- [x] Resharding load: any arrangement reconstructible from any other.
      `manifest.owns` is the whole rule, and `covers()` answers whether a proposed split reads every
      tensor exactly once - which turns "reconstructible" into something a test can assert rather
      than something to hope for.
      **`positional` now lives beside it and the trainer imports it**, so there is one copy of the
      rule that decides which end owns `model.norm`. Two copies that drifted is how that tensor was
      lost once already: never unfrozen, never written, loaded from the artefact at its `1.0`
      initialisation, in a model that loads perfectly and generates.

**Acceptance:** a shard set written at `G=3, P=1` loads at `G=2, P=2`, and a resume writes back
every tensor it read. **Not** bit-exactness against an uninterrupted run: Spike 8 measured CPU
against CUDA diverging 144x more than CPU against CPU, and a resumed run lands on different
hardware by design. State completeness is exact; loss is within D14's calibrated tolerance.

**Held in `tests/unit/test_checkpoint_resharding.py`**, which defends the two ways a split can be
wrong and still produce a model: a tensor no stage reads is lost at the next writeback *silently*,
because the file that results is complete for the layers it does have; a tensor two stages read
ends up in two shards, which `merger.plan` refuses - loudly, which is the better failure.
The day-two stages' shards are merged back and compared against the day-one tensor set, because a
split that loads once and cannot be resharded back has not solved this.

**Accepted on hardware 2026-09-08.** SmolLM2-135M pre-training with `adamw8bit`, three workers
sharing one RTX 3060 through separate `DSCP_HOME`s.

Day one ran `G=3, P=1` - each machine holding all thirty layers - to step 60, and froze a
checkpoint of **272 tensors and 272 optimiser parameters**, one group's, with a manifest that
disagreed with its own file about nothing.

Day two loaded that checkpoint at **`G=2, P=2`**: four trainers, two independent pipelines split
`[0, 15)` and `[15, 30)`, each stage reporting `resumed 137 full-weight tensors` and
`resumed Adam moments for 136 adapter tensors`, then training six steps as a real pipeline.

- Each stage **wrote back 136 tensors**, and no tensor was written by two stages.
- Each group **merged back to exactly 272**: nothing lost, nothing invented, no warnings.
- Both groups reconstruct the same tensor set, and their loss series differ - which is the two
  groups being data-parallel rather than duplicates.
- `lr` held at `0.001` across the resume, which is WSD's stable phase. Cosine would have been at
  its floor by step 60 of a run told `--steps 6`.

**Read overlap is not write overlap, and only the second matters.** Every stage holds the whole
model object, so each read 137 tensors - one more than it owns - while writing exactly its 136.
Reading a value twice costs nothing; writing it twice is what `merger.plan` refuses.

**What this did not test**: the planner arriving at `G=2, P=2` by itself. The day-two topology was
constructed rather than solved, because forcing a two-stage split needs a machine that cannot hold
the model and this pool's smallest card can. That is a planner question, and the checkpoint does
not have an opinion about it.

**And the run found a defect before it got that far**: the first attempt hibernated nothing. A room
that empties mid-interval was **rejected**, because the shield over an open outer step has no
duration and neither half of it can expire once the room is gone. See `reference/GOTCHAS.md`.

---

#### Sprint F - the participant service, back half

*Phase 7. `design/PARTICIPANT_SERVICE.md` is the spec.*

- [x] Ed25519 keypair on the device. **The key is the identity**; the hardware fingerprint is
      metadata bound to it, because anything a worker computes, a worker can forge.
      `worker/src/identity.rs` generates it on first run and `daemon/models/identity.py` derives
      `device_id = blake2b(public_key)` from it - derived, not assigned, so two orchestrators reach
      the same answer and a device can say who it is before anybody has heard of it.
      **The private half is a file with mode 0600, and that is not the OS keystore this asks for.**
      A keystore means gnome-keyring, DPAPI and the macOS Keychain, three platform integrations;
      until they exist the code says so rather than implying a protection it does not have.
- [x] The canonical fingerprint block, written out in full on both sides.
      Two implementations that disagreed would be two devices for one laptop, so the block *and the
      digests* are pinned on each side - text alone is not enough, since a blake2b differing in
      digest size would pass a text comparison and still split a laptop in two.
      **Half measured, 2026-09-09** (`dscp-worker identity`, findings in `research/RESEARCH_REGISTER.md`):
      the digest is stable across repeated runs on node-a and node-c, and `chassis_uuid` is empty on
      both because `/sys/class/dmi/id/product_uuid` is root-only and the worker is not root.
      The reboot, dock and driver-update steps need physical access and are still open.
- [x] Challenge-response resume, so a laptop waking on a different subnet is still itself.
      The worker resumes first and enrols second: a machine that has been here before proves its
      key rather than presenting the pool's shared secret, which is the difference between "this
      laptop is back" and "some machine that knows the password has appeared".
- [x] The pairing code (`GPU-7X2K`): the thing that makes device identity usable by a student.
      **The four characters are not the protection.** 32^4 is about a million, which is nothing to
      a machine; single use, a five-minute TTL and the rate limit are, which makes the rate limit
      load-bearing rather than a nicety.
- [x] `devices`, `session_jobs`, `pairings`; `device_id` on `sessions` and on `credit_entries`.
      Both new columns are nullable: "predates device identity" and "belongs to no device" are the
      same fact, and an empty string would make them look like a device called "".
      Credit is attributed from the session that was open **when the work happened**, not from
      whatever holds that `node_id` at settlement - which can be hours later, after the machine
      went home.
- [x] The ten new routes, all additive. `GET /workers` does not change shape.
      What the tests defend is mostly what a caller who does not hold the key cannot do: enrol as
      somebody else, resume as them, replay a nonce (spent whether or not the signature checks out,
      or single use is only single *success*), replay a signature made for another device, guess a
      code forty times running, or have a session credited to a device they do not hold.
- [x] `GET /events`, server-sent, replacing polling for live state.
      **Why it matters more than it looks**: the dashboard runs nine SWR pollers at 2-8 s each, so
      twenty students watching on phones is on the order of a hundred requests a second against the
      one coordinator - contending with the outer averaging, which is already the busiest the
      orchestrator gets and already makes it unreachable for a minute or two per boundary.
      **Shape**: an in-memory `EventHub` with a bounded queue per subscriber. A queue that fills is
      a client that stopped reading, and the subscriber is dropped rather than the coordinator's
      memory being spent on it - the same argument `auth.py` makes for not keeping a table of live
      credentials. Starlette's `StreamingResponse`; no WebSockets and no second process (D26).
      A `: ping` comment every 15 s, because a campus NAT and any reverse proxy will drop an idle
      connection, and `X-Accel-Buffering: no` or nginx buffers the stream into uselessness.
      Events: `job_progress`, `job_state`, `cluster`.
      **The trap, and it shaped the code**: publishing must never run under the shared lock.
      `accept_sync` is module-level for that reason, and a hub that fanned out inside
      `record_progress` while the lock was held would stall every heartbeat behind the slowest
      reader. So every publish is at a *call site*, after the locked work returned - and
      `Dispatcher.on_tick` exists so the loop's own publishes happen after `tick` releases it.
      `daemon/api/events.py` knows nothing about that lock and cannot take it.

      **A `device_state` event was dropped from the list.** A guard firing already arrives as a
      `cluster` event carrying every node's health, and a second event for the same fact is two
      sources for one thing - which is how the outer-step report and the barrier disagreed for a
      week. The portal reads health off `cluster`.

      Not yet measured against the polling it replaces: the claim that this reduces load is
      arithmetic, not an observation, until a browser is actually on it.

**Accepted on node-a, 2026-09-29**, with two workers holding their own keys: enrolment, challenge-response
resume across a worker restart and an orchestrator restart, a pairing code minted through
`pair.request` and claimed as typed (single use, 429 after ten attempts), `job_state` on `/events`,
credit and participation attributed to each device. It found four defects, all fixed
(`reference/INCIDENTS.md`): sessions after a device's first job bound to no device, `session_jobs`
never written, `job_state` missing for every transition a worker reports, and a failed job's other
stages training on. **Then across node-a and node-c** the same day, against the orchestrator on
node-c: node-a enrolled there under the device id it had locally (derived from the key, so two
orchestrators agree), resumed by signature after a restart, both machines paired (node-c's from a
browser on node-a, by keyboard), a two-group run earned each device 0.0522 verified credits with
both listed as participants, `job_state` said running then done, and a cancel stopped both
machines' trainers within 7 s. Across a reboot it was, 2026-09-29: node-a's worker resumed its device id after the machine
restarted (O5). Not covered: resuming from a different subnet, which needs a second network.

One limit is worth naming: the device-to-session
binding stops the naive claim and nothing stronger, because anyone holding the enrolment secret can
still register under another node's label. That is the pre-existing fact that `node_id` is not a
credential and is the whole reason this layer exists; a device that wants the strong guarantee
proves its key at `/devices/resume`.

---

#### Sprint G - the portal

*Phase 7, front half. The existing operator console stays exactly as it is.*

- [x] `/join`: install, pair, and the consent text about what the fingerprint records.
      Three steps - the install command, the code the terminal prints, an input masked for
      `GPU-XXXX` - and the consent as **plain text a student reads before they click**, not a
      policy document nobody opens. It has to say what is recorded and what is not: the GPU model,
      the core count and a hash of system identifiers; no MAC address, no file contents, and the
      hash goes nowhere but this orchestrator.
      `POST /pair/claim` on submit, `device_id` into `localStorage`, then `/me`.
- [x] `/me` and `/me/device?id=`: live state, the session timeline, lifetime totals.
      One dominant number, and a state chip that is never colour alone: `ACTIVE`, `IDLE`,
      `PAUSED` with the guard that fired ("on battery", "fullscreen"), `DISCONNECTED` with when.
      The timeline is **the span bar motif, unchanged** - it already means "who holds which layers"
      and means "which hours this device was attached" with no new component.
- [x] `/runs` and `/runs/view?job=`: public, identity-free, projector-ready. Progress in steps **and**
      in calendar days at the measured duty cycle.
      Already delivered with the run board; `metrics()` carries a `measured` flag and falls back to
      the assumption only when `sessions` has nothing to say.
      Both numbers, because they answer different questions: 4,180 of 12,000 steps is 34.8% and,
      at the duty cycle `sessions` actually measured rather than the 21% that was assumed, some
      number of days. The second is the one a supervisor asks about.
- [x] Hibernation rendered as a state, not as a failure: *"Hibernating since 17:04. 4,180 steps
      done, 12,000 to go. Resumes when a machine attaches."*
      `runState` calls it **Resting**, neutral and never red - a red card for the ordinary end of a
      working day teaches everyone the wrong thing about it.
      Amber and calm, never red. A red card for the ordinary end of a working day teaches people
      that the thing is broken every evening.
- [x] Accessibility to the same bar as the rest: both palettes contrast-checked, keyboard complete,
      no meaning carried by colour alone, readable at 320 px.
      **Walked with a keyboard in Chromium, 2026-09-29**: every Tab stop on `/join`, `/me`,
      `/me/device?id=`, `/runs` and `/runs/view?job=` shows a focus ring, the skip link comes first,
      and pairing works by keyboard alone (type the code, Enter, land on `/me`). The same pass found
      320 px **did** scroll sideways on six pages - a grid item will not shrink below what cannot
      wrap in it, and a URL inside an error pushed `/runs` out by 234 px - fixed once for every grid
      (`.grid > * { min-width: 0 }`); and the state chip said Working for any attached machine,
      idle or paused, so it now reads Working, Idle or Paused (with the guard) from a `live` field on
      `GET /devices/{id}`. Every state chip carries a word as well
      as a colour. The contrast audit is measured now, not eyeballed: `scripts/ops/contrast.py`
      parses both themes and computes WCAG ratios for the pairs the components render, found 17
      failures, and runs in `verify.sh`. The focus ring is on every interactive element rather than
      opt-in, and a skip link passes the rail. What is left is walking every page with a keyboard
      in a real browser, which has not been done.

**What looking at it in a browser found that types could not**: an install command truncated
mid-URL inside a scroller, a placeholder that read as a filled-in value, "Last seen 0h ago" for the
first fifty-nine minutes, and one real defect - **"Runs joined" counted runs the device had been
*paid* for**, so a run it joined and was excused from did not appear under a label that promised
it would.

---

#### Sprint H - the experiments, then the algorithm

*Phase 6, and it is gated.*

- [x] **O1 first**: outer momentum at `mu in {0, 0.5, 0.9}` on the real 362M FineWeb-Edu run.
      **Answered 2026-09-28: momentum hurts** - held-out 6.517, 6.557, 6.608, monotone, both gaps
      over twice the noise floor (`research/RESEARCH_REGISTER.md`). `mu = 0` stays, and the
      direction test below is taken against a rolling mean of recent pseudo-gradients.
      Was half measured. Run at 135M instead, because two groups of 362M do not fit one card. The
      `mu = 0` run is comparable and recorded; `mu = 0.5` and `0.9` remain, about an hour of GPU.
      D6 measured 0.9 worse than plain averaging **on one synthetic, data-limited problem** and set
      the default to 0. The entire staleness design is a function of the outer momentum vector, and
      at `mu = 0` the cosine test is undefined rather than merely uninformative.
- [x] **O2**: what an outer step costs at ten groups, simulated against the real endpoint.
      **Answered 2026-09-09**: 107.9 s at 362M and two groups, ~344 s extrapolated to ten, memory
      flat. The averaging loop is 97% of it and bytes are 2.9%.
- [x] Then, and only then: the hard staleness cutoff, the damping, and the direction test - built
      against whatever O1 says the momentum is worth. **Built 2026-09-28 (D33)**: a late group is
      folded into the next close at `w(s)/G`, refused past 4 steps or against `base - current`.
      A first version applied the delta on arrival; at `mu = 0` the next close erased it, and it
      raced the close (`reference/INCIDENTS.md`).
- [x] Inner-moment policy on re-seed (O4), scoped to re-seeding and never to an ordinary sync.
      Built: the trainer keeps Adam's moments unless the download says `x-dscp-reseed`.
- [x] **O4** (2026-09-28): keeping Adam's moments across a sync beat resetting them by 0.225
      held-out, twelve times the noise floor (`research/RESEARCH_REGISTER.md`).
- [x] **The phase's acceptance** (2026-09-28): one group's trainer stopped for two outer steps,
      its upload merged at the next close (`s = 2`, `w = 0.415`, cos 0.30), held-out 6.303
      against 6.313 for the same run with nobody late - inside the 0.0186 noise floor
      (`research/sprint-h-acceptance.json`). Needs `max_missed_syncs >= 3`.

---

#### Sprint I - speed and bandwidth

*Phases 4 and 8.*

- [x] **Proportional updates per step from measured throughput** (D35, 2026-09-29): updates per
      step rather than steps per interval, so nothing that counts in steps changes. Rates are set at
      every outer close; every stage reports its barrier wait (`sync_wait_s`,
      `scripts/ops/barrier_idle.py`). **On node-a and node-c, 2026-09-29:** node-c's wait fell from
      64.3 s to 23.3 s, but 12.5 s of it (15.7% of wall clock) was still beyond node-a's, against a
      10% criterion: per-update time missed node-a's dearer upload and eval. Rates now level each
      group's measured fixed cost too. **Accepted after that fix** (eea7fff): node-c's wait beyond
      node-a's fell from 55.2% of wall clock (rates off) to 0.0% at rate 3.32, held-out 2.5676 on both.
- [x] **int8 outer sync** (D34, 2026-09-28): `sync_codec: "int8"` sends each sync's upload and
      download as int8 blocks, 0.53 of bf16's bytes, streamed on the orchestrator. The weights
      themselves, not deltas: held-out 6.319 against 6.313 plain, inside the noise floor. The default since
      2026-09-29, once checkpoints stopped going ahead of the sync: a 135M pre-train over Wi-Fi 21% shorter.
      Was: int8 pseudo-gradients on the existing streaming path. Not a nicety: the adapter is 200 MB at
      `r=16` all-linear on a 32B base, and this campus measures 9.8-26.6 MB/s.
      **O2 changes the reason, not the item.** On the orchestrator's side the outer step is 97%
      interpreted averaging and 2.9% bytes, so int8 would not shorten it; what int8 still buys is
      the upload over campus Wi-Fi, which O2 did not measure because it ran on one machine.
- [x] **int8 at pipeline boundaries** (D32, 2026-09-24): `boundary_codec: "int8"` halves what a
      training boundary sends against bf16. Held-out loss within the noise floor at 3 and 6 stages
      (`scripts/ops/bench_boundary.py`); accepted in `netns_pair.py --scenario pipeline`. The default since O14 (2026-09-29).
- [x] **int8 on a pretrained base** (2026-09-28): per-token scales cost +0.028 held-out loss on
      SmolLM2-1.7B (massive activations), so the codec scales per 32 values; LoRA on SmolLM2-1.7B at
      nf4 then measured 2.3788 against 2.3787 plain, noise floor 0.0005, at 4 and 6 stages.
- [x] **Make int8 boundaries the default** (2026-09-29): timed over Wi-Fi between node-a and node-c,
      a two-stage pre-train fell from 1.1647 to 0.7150 s a step (38.6%); the API's default since eea7fff.
- [ ] Morning rehydration (O9): measure Tier 1 seeding over plain HTTP range requests before
      building anything that looks like a swarm.

---

#### Sprint J - wire + Wi-Fi

*Not a v2.0 phase. Proposed 2026-09-23 and gated on O11; built the same day at the user's direction, ahead of the hardware bench.*
Decision: D28, and D29 for the outer step. Design and verification: `design/HYBRID_NETWORK.md`. Analysis: `research/WIRED_LINKS.md`.

A cable gives each machine its own full-duplex port, where Wi-Fi shares one channel's airtime among every link.
On the arithmetic, that moves pre-training at 1-2B from a network-bound pipeline (18-49% of compute speed) to a compute-bound one.
It does not change what size of model the pool can train.

- [x] **Workers advertise every interface**, classified wired / wireless / tunnel / other, with IPv6 link-local as the zero-configuration path on a bare cable. Re-registered within one heartbeat when a cable comes or goes.
- [x] **A link is a list of candidates, cable first**, dialled in order with a mutual handshake; the listener is dual-stack and survives strangers.
- [x] **Workers measure their links** while idle, through a probe listener on 47599, and report which address carried it. The planner's link inputs are finally fed.
- [x] **Groups form inside an island**, falling back to capability balance when an island cannot hold the model. D28.
- [x] **The outer step's averaging leaves interpreted Python**: numpy, bit-identical, 107.9 s to 9.2 s at 362M and two groups. D29.
- [x] **Outer-sync shards and checkpoints ride the cable** to an orchestrator on a cabled machine, falling back on the first transport error.
- [x] **Inference across stages** (`mode: "generate"`), a KV cache per stage, answers in `progress.outputs`.
- [x] **Accepted in software**: `scripts/ops/netns_pair.py`, two namespaced machines and a link-local-only cable on node-a's GPU. Pre-train, fine-tune and inference over the cable, fallback to the LAN when it is pulled, split inference identical to one process, outer sync over the cable to an orchestrator on A. Eleven checks, all pass.
- [x] **The O11 procedure and its tools** (2026-09-24): `link_check.py` (the cable check, any OS), `cable_compare.py` (the same jobs over the cable and over Wi-Fi), `cable_kit.sh` (everything for the second laptop in one file), and the orchestrator recording which path each boundary took (`progress.boundaries`, the dashboard's *Link* column). Guide: `reference/CABLE_TEST.md`. `netns_pair.py --scenario compare` passes.
- [x] **O11 level 1 on hardware** (2026-09-24): two Arch laptops, one cable. 0.11 ms round trips and 58 MB/s each way over the cable against 3.2 ms and 6-14 MB/s on Wi-Fi, 585 MB intact. Four defects around it fixed (`reference/INCIDENTS.md`).
- [ ] **Peer outer sync inside a wired island** (was "ring"). Every group's outer-sync traffic goes through the orchestrator's one port, so on a switch that port, not the switch, is the limit (`research/WIRED_LINKS.md` §5, §10.3). Buys nothing on Wi-Fi. Design: `design/PEER_SYNC.md`.
  - [x] **The gate, measured in software** (2026-09-30): `scripts/ops/netns_switch.py`, a shaped gigabit switch of namespaces with the real orchestrator. At 362M the hub's outer step took 51-107 s for 2-4 groups at bf16 (21-50 s at int8), against 6-9 s (3-5 s) for the same machines exchanging a reduce-scatter's and an all-gather's bytes among themselves.
  - [x] **1. A share of the step** (2026-09-30): `diloco.owners`, `mean_share_to`, `stitch_to`; owners' shares stitched are the orchestrator's step to the byte, bf16 and int8. At `mu = 0` `_advance` takes the mean directly.
  - [x] **2. The orchestrator's half** (2026-09-30): a job's `sync_path` (`hub` by default, `auto` to allow it), manifests as arrivals, the plan, the fallback, owners' shares stitched and committed by the ordinary commit (`daemon/scheduler/peer_sync.py`, `tests/integration/test_peer_sync.py`).
  - [x] **3. The supervisor's half** (2026-09-30): `worker/src/peer.rs`, the exchange on port 47620 with the step's token and a sha256 per file; the arithmetic through `daemon/models/peer_share.py` on the embedded `daemon/`.
  - [x] **4. End to end in software** (2026-09-30): `netns_switch.py --train`, three real workers on the shaped switch. Peer steps on every worker, barrier wait 16.8-19.0 s against 22.3-23.8 s through the hub on 60 MB shards (`design/PEER_SYNC.md`). Found and fixed a single-stage group never syncing its final norm, and colliding probes hiding the island.
  - [x] **The drill** (2026-09-30): a worker's cable pulled after the first peer step; the next step fell back after one deadline, closed over the survivors, and the job finished. Found and fixed a machine lost at a sync boundary never being condemned, in every job.
  - [ ] 5. Three machines on a real switch (O11 step 3); then `auto` as the default.
- [ ] **O11 levels 2 and 3, and the missing half of level 1**: both laptops on one Wi-Fi network for a same-run comparison, `ethtool` and iperf3 for why the link carried 464 Mb/s, then the same jobs over the cable and over Wi-Fi. Needs 15 GB free on the second laptop.
- [x] **A pre-training job's artefact has its config** (2026-09-24): `/adapter/config` serves the model's own `config.json` for a `pretrain` job, and the dashboard offers it beside `model.safetensors`. `netns_pair.py` loads the pair with `from_pretrained`.
- [ ] **Windows and macOS workers.** The networking code is portable; there is no Windows or macOS build yet, and each needs its installer to handle the firewall (Windows) or run as a launchd daemon (macOS). Now O13, together with Sprint K's installers.

---

#### Sprint K - a fast data plane, and the desktop app

*Not a v2.0 phase. Built 2026-09-23 at the user's direction, measured before it was decided.*
Decisions: D30 (data plane) and D31 (desktop app). Design: `design/DESKTOP_APP.md`, and `design/HYBRID_NETWORK.md` for the wire.

- [x] **Tensors cross the wire as raw bytes** (frame kind 4): 4 MB encodes in 42 us instead of 2153 us, bulk through the channel rises from 0.84-1.09 to 1.35-2.0 GB/s, received tensors are views of one buffer. Losses bit-identical on the cable harness, seven checks pass. D30.
- [x] **Every other protocol measured or argued out**: QUIC, MPTCP, RDMA, AF_XDP, io_uring, NCCL/Gloo, BBR, a native extension. D30 records why; Python is not what bounds a token (under 1% of it).
- [x] **Inference links ask Wi-Fi for its video queue** (AF41), training links never. Whether an access point honours it is O12.
- [x] **The agent publishes its state** (`status.json`) and takes the owner's pause as a guard signal and pairing requests as a file: `dscp-worker pause` / `resume` / `status`.
- [x] **The desktop app**: Tauri, tray plus an on-demand window built from the dashboard's own components, the static worker bundled beside it, starting and stopping the agent it owns. Linux `.deb` 5.9 MB; 40 MB and 0.03% CPU in the tray.
- [x] **In sync with the web by construction**: the orchestrator is the only shared state, a pause shows on the dashboard as "paused by owner", and "Open on the web" pairs a browser in one click (`/join?code=`).
- [x] **Released as v0.8.0** (2026-09-23): the worker, and the desktop `.deb` with the same worker inside, both listed in the signed `SHA256SUMS`.
- [ ] **Windows and macOS installers** (O13): NSIS with the firewall rule and a macOS bundle are configured, neither is built. They wait on the worker builds.
- [ ] **O12**: does an access point honour AF41 under load. If not, the marking goes.
- [ ] **O15**: what a machine with several cards should run. Today the worker uses the first card, or the one `DSCP_GPU` names (step one, built 2026-10-08: the probe, the guard and the trainer all see that card only). One worker per card, **built 2026-10-11** on the owner's word (a card's block of ports is 30 higher per card, its own home and name; `reference/DEPLOYMENT.md`, *A machine with several cards*), layers across the cards second, tensor parallelism last and only by Q1's account (`research/TENSOR_VS_PIPELINE.md`). Step two is tested with a stand-in `nvidia-smi` and not on a machine with two real cards.

---

### After the pilot: zero setup, and open source (Sprints L-U)

The plan is [`design/ZERO_SETUP.md`](design/ZERO_SETUP.md): an audit of every manual step between a new machine and a running job, and the build order that removes them.
Its one acceptance test: two strangers, two wiped machines, no terminal and no address typed, a job training across both within ten minutes and a prompt answered by the pool.
None of it is a condition of the dry run or the pilot.

- [x] **L. The coordinator in the box** (built 2026-10-01, not yet released): `dscp coordinator` from the binary's own `daemon/` on port 47615, secrets it makes itself, the dashboard's static export served from the same port, `dscp coordinator link` to sign the owner's browser in, `dscp service install --coordinator`, and the `dscp` name. Accepted by `tests/integration/test_coordinator.sh`: an empty home, one command, twenty checks, the page opened in headless Chromium. Left: a release that carries it, and the same test on a second, wiped machine.
- [ ] **M. Join by link**: a link, QR or code instead of an address; the campus DNS record; a role the software proposes and the pool's owner confirms.
  - [x] First part (built 2026-10-02, not yet released): `dscp coordinator invite` and *Add a machine* on the Fleet page; `dscp join <link>` or `<code> --at <address>`; the pool's key proved before anything is presented; an invitation that expires and fixes the tier; `pool.json` with nothing secret in it; registration by the machine's own key; `dscp service install` for a worker. Accepted by the same test as L, now 35 checks.
  - [x] The desktop app's *Join a pool* (2026-10-02): one field for a link or a code, the pool shown once joined, the hand-set fields gone. Checked in a browser against the development bridge; the packaged app waits for the next `.deb`.
  - [x] The owner's say on the Fleet page (2026-10-02): *Make anchor* or *Make contributor* on each machine that has a key, with the sentence that says what an anchor is between the button and the change.
  - [x] The `dscp://` scheme (2026-10-14): the app registers it and opens its Join card with the link, a person presses Join (`design/DESKTOP_APP.md`); the join page links to it. Not yet clicked with the package installed.
  - [x] The `_dscp._tcp` record (2026-10-14): `dscp join <code>` with no `--at` asks the network's DNS, has the coordinator there prove its pool's key, shows the pool's name and four words and sends the code only on a typed yes (`design/ZERO_SETUP.md` 4.2). Tested against a DNS server in the test; not yet against a campus DNS.
  - [x] The QR code (2026-10-15): `coordinator invite` at a terminal prints the link in half blocks, a phone opens the join page and the page opens the app; none when piped or wider than 80 columns. Read back with `zbarimg` in `test_coordinator.sh`.
  - [x] Rung 3 end to end (2026-10-15): `tests/integration/test_join_dns.sh`, a DNS server and the coordinator in a namespace of their own, no root.
  - [x] Second part, in code (2026-10-30): the cable and mDNS rungs with their confirmation (`test_join_cable.sh`, two namespaces) and the role proposal (`doctor`, the Fleet card).
  - [ ] Second part, on hardware: the cable rung between two real machines, mDNS beside a running avahi, and a second, wiped machine.
- [ ] **N. Provisioning by itself**: no system Python, on first need with progress, `datasets` in the runtime, and not wheels through the mirror (decided against 2026-10-11); one folder tree under a root a person chooses, `dscp storage`, and a dataset chosen on the page and served as leased spans (4.13).
- [x] **O. Problems and repair** (built 2026-10-05; in 0.11.1 but for the last three, which are on `master`): one catalogue of problems with the same sentence in the terminal, the app and the web; a reachability self-test, from every address; firewall profiles in the `.deb` and `.rpm`; `doctor --fix`; a job that cannot be placed says why; a machine turned away is shown to the owner.
  Not run on two real machines, nor installed under a live `ufw` or `firewalld`.
- [ ] **P. One version, live pages**: workers align to the pool's version; pages and app on `GET /events`; resumption stated as a fact. The dashboard's pages and the desktop app's are on the stream (2026-10-08); a worker aligns itself from the coordinator's copy of its release (2026-10-08); a resting run says since when and from which step (2026-10-08); `dscp coordinator upgrade` installs the signed release and restarts the coordinator at once, with no drain (2026-10-11).
- [x] **Q. Inference** (built 2026-10-04, on one card; not on two machines or above 360M): an OpenAI-compatible endpoint, warm placements, the pool's own adapters, a chat page; many people at once from one placement, a key per person, a fair queue (4.9).
- [ ] **T. Sealed**: TLS pinned to the pool's key, an encrypted data plane, every route's credential asserted, dependency audits and fuzzing in `verify.sh`, refusing a device for good, quotas (4.15).
  - [x] On `master` since 2026-10-05, not released: the route-ownership test (73 routes), `audit.sh` as a stage of `verify.sh`, seeded fuzzing of the parsers, `dscp coordinator refuse` and `admit`, a ceiling of requests per machine, and the control plane over TLS on the pool's own key for the worker (`SECURITY.md`, `reference/API.md`).
  - [x] The data plane sealed per connection (2026-10-05, on `master`, not released): X25519 in the greeting, ChaCha20-Poly1305 a frame, the cipher added to a runtime in place, peer sync files sealed in `peer.rs`, and each link's state on the job's page. A tap in `netns_pair.py` reads nothing. Not captured between two real machines.
  - [x] The desktop app's reads over the sealed port (2026-10-08).
  - [x] The page saying whether it is sealed (2026-10-08).
  - [x] An owner's certificate for the page (2026-10-11, on the owner's word): two files in the coordinator's folder, served over HTTPS two ports above the coordinator's.
  - [x] A coverage-guided fuzzer for the Python readers (2026-10-08, `scripts/ops/fuzz.py`, a stage of `verify.sh`).
  - [x] `cargo fuzz` on the Rust parsers (2026-10-14: `worker/fuzz`, six targets, `scripts/ops/fuzz_rust.sh`; no finding in about 660 million inputs).
  - [x] The dashboard off Next 14 (2026-10-14): Next 16.4, React 19 and lucide 1.x in the dashboard and the desktop app; `npm audit --omit=dev` finds nothing in either, and `audit.sh` now fails on the dashboard as on the other trees.
- [x] **U. Succession**: every eligible machine a standby with a replica; the machines elect a coordinator by a majority of signed ballots; authority by certificate, never the pool's key copied (4.12). Six steps in `reference/SESSION_LOG.md`.
  - [x] U1, on `master` since 2026-10-05: every agent holds a numbered, checked copy of the coordinator's database (`GET /replica`). Nothing reads it yet.
  - [x] U2, on `master` since 2026-10-05 for a job's own files: listed by digest, mirrored by every agent under a cap of 2 GB a job, and found by a store opened on a copy. Not the dataset or the corpus, and not a job over the cap.
  - [x] U3, on `master` since 2026-10-05: the roster in every copy, one ranking rule in Python and Rust held to shared cases, and `dscp status` saying where a machine stands.
  - [x] U4's statement, on `master` since 2026-10-05: the pool signs, for each machine that could coordinate, that it may, for seven days; verified in the worker. Nothing asks for one yet.
  - [x] U5 and most of U6, on `master` since 2026-10-07: a claim every machine counts; a person's `takeover`; the machines voting by themselves after 90 s of silence, one ballot a term on disk; the elected one coordinating by itself; candidates making way; every running agent following without a restart; the maker not coordinating a pool that moved on, and taking it back with `coordinator reclaim`. From the binary on loopback, not on two real machines.
  - [x] D39's served files bounded to the last one (2026-10-07), and the coordinator's environment built ahead on a machine that may coordinate (U5b step 6, same day).
  - [x] A job in flight across a takeover, the acceptance test (2026-10-07, `netns_pilot.py --takeover`, every check), and `coordinator reclaim` bringing the stand-in's job files back (same day), and a stand-in standing aside for a later term (same day).
  - [x] A large job's next close at a stand-in on the groups' mean (D39, 2026-10-07), a corpus reaching a stand-in from the stages and an uploaded dataset held by every standby (U2, same day).
  - [x] `dscp follow <machine>`: a person's word on a second machine to go to a stand-in nobody voted for (2026-10-07).
  - [x] The owner's answers (2026-10-08): the operator's token stays with the maker (D37), and a large job closes on the groups' mean at a stand-in (D39).
  - [x] The takeover on two real machines (2026-10-12, node-a and node-c over Tailscale, `reference/INCIDENTS.md`): elected 2 of 2 at term 6 in 313 s, reclaimed at term 7 with 23 files, and both agents followed back without a restart after the same-URL TLS pin fix.
- [ ] **R. Windows and macOS** (O13).
  - [x] The worker builds for both from Linux (2026-10-09): a Windows `.exe` linked, macOS checked with clippy; `storage move` refuses up front where it cannot link the old path, and a leftover stage is no longer taken for dead where `/proc` is not there to ask. Run on neither.
  - [x] The desktop app for Windows (2026-10-15): clippy clean for `x86_64-pc-windows-gnu`; the installer opens the port block, not one program, since Python listens too; the app stops its agent by a file there. No NSIS bundle built yet (no `makensis` on node-a), and macOS needs Apple's SDK to check.
- [ ] **S. Public**: a container image for lab servers (4.14; built 2026-10-11, `scripts/ops/image.sh`, built and run again at 0.12.3 on 2026-10-14, not yet published); one licence in every manifest (done 2026-10-01: Apache-2.0, as `LICENSE` says; the two `package.json` and `tauri.conf.json` named none until 2026-10-14, and `audit.sh` now fails on a manifest without it), CI back (written 2026-10-15, `.github/workflows/ci.yml`: worker, desktop, orchestrator and audit, on pull requests and by hand only while the repository is private; not yet run on a runner), `SECURITY.md` (written 2026-10-02; private vulnerability reporting still has to be switched on in the repository's settings), a history check (passed 2026-10-09, `scripts/ops/history_check.sh`, and 2026-10-14 over 973 commits once it stopped finding its own source; run again at the switch), the quickstart (README, written 2026-10-11; it cannot be tried by a stranger until the repository is public), the repository made public.

Six decisions it needs first are in its section 9, two of which amend D8 and D28.
**Built in this order from 2026-10-02** (D37, which also amends D26): N, Q, O, T, U, P, R, S.
**D38, the same day**: native code only where a job's time account shows a part over 5% of a step or a token, and then as a CUDA kernel compiled inside the trainer; every large transfer streamed, resumed and verified; the hardware identified by the program (`design/ZERO_SETUP.md` 4.16, `research/EXTERNAL_REVIEW_2026-10-02.md`).
Sprint Q starts with the time account for a decoded token, and Sprint N's corpus is shared and resumable from 2026-10-02.

### Deliberately not in this milestone

Each was proposed, considered, and deferred with a reason. Recorded so they are not re-proposed.

| | why not |
|---|---|
| Elastic pipeline re-slicing (hot-patching a dead interior stage) | Revises D17; assumes frozen weights so it covers one of two workloads; and assumes host RAM that node-c does not have. O7 |
| A 64-byte `TensorFrame` wire protocol | `!QBI` with a CRC works and measured 33.3% better than JSON. The bottleneck is the outer sync, not the boundary. D30 later changed what goes *inside* the frame, not the frame, after measuring the codec at 2.2 ms per 4 MB |
| A Rust SSE gateway beside the daemon | A third language for a load nobody has measured. The orchestrator's unreachability was the averaging holding the event loop, and that is fixed |
| Prisma and a relational service database | Contradicts one coordinator and SQLite, which is a decision taken |
| Accounts and SSO | Out of the chosen scope. The schema is shaped so a person is additive |
| A BitTorrent checkpoint swarm | O9: unnecessary for LoRA at 2.5 minutes, and unmeasured against plain HTTP for pre-training |

---

The issue tracker is the authority on individual work; this says **why the milestones are in this
order** and **what cannot start until someone decides something.**

`DECISIONS.md` still wins over this file.
Two of the decisions below would change its text, and that is exactly why they are decisions and
not tasks.

## Where the project is

| milestone | | state |
|---|---|---|
| v0.1.0 | it runs | tagged |
| v0.2.0 | it survives | closed |
| v0.3.0 | it trains your data | closed |
| v0.4.0 | anyone can join | closed |
| v1.0 | a department runs it | 4 open |
| Backlog | needs a decision | 4 open |

v0.2.0 delivered recovery that fires for the failures that actually happen, a job that survives an
orchestrator restart, cancellation that reaches a training stage, a worker that does not exit after
one job, structured logging with an audit channel, a `/health` that can fail, a frame checksum, a
lock around the mutable state, and tests for the one file that computes gradients.

v0.3.0 delivered a dataset pipeline, held-out evaluation, resume of both data position and Adam
moments, a memory model refitted against a live GPU, selective recomputation and a chunked
cross-entropy, and an architecture harness that makes a `SUPPORTED_MODEL_TYPES` entry a claim
something checks.

v0.4.0 delivered credentials on both planes (#27), a worker that fetches and verifies its own
weights under a cap (#30), a signed release with a runtime fetch that cannot be half-completed
(#28), and D20, which settles how a Windows worker starts (#29) - a Task Scheduler logon task,
never a Service, because a Session 0 process cannot see the foreground window D18's gaming guard
depends on.

**Everything through v0.4.0 is closed**, and v1.0's two load-bearing issues with it. #31 made a
second group into data parallelism rather than waste, and #32 made a group the failure domain, so a
dead stage costs its own group and not the job.

Since then #33 (D14's verification now checks arithmetic, not step counts), most of #34 (a
campus model mirror, and per-port reachability) and #35 (D18's yield guards have a producer) have
closed too.

**Every buildable software item in v1.0 is now closed.** What is left is **D8's relay**, which is a
deployment decision rather than a coding one - D8 chose headscale plus DERP and rejected anything
hand-rolled - and **#5**, the wallet.

### What D21 added after that, and what it cost (2026-09-03)

D21's data plane, full-weight path and spike rollback were written and unit-tested, and then run.
The run found that **almost none of it was reachable**:

| | |
|---|---|
| `mode`, `init`, `optimizer` | on the Job and on the trainer's command line, and on nothing between - **no submitted job could pre-train** |
| `sync_every` | the same shape - **DiLoCo had never once run**, while the orchestrator reported an outer schedule throughout |
| `holds_embedding` / `holds_head` | never reached the trainer, so the embedding was never trained and never written |
| pre-training resume | gated on `not pretrain`, so recovery, rollback and replacement each restarted from random weights |
| `Reply` deriving `Default` | `restart_at: 0` where "not rewound" is `-1`, so one dropped progress POST rewound a live run to step 0 |

Plus the orchestrator's own memory: averaging under the shared lock, shards in SQLite, and
`sync_open` reading three models per dispatcher tick to compute a boolean. See the streaming rule
in `reference/GOTCHAS.md`.

**The lesson for the milestones below**: a field has to cross five boundaries to reach the trainer,
and a test on either side of a gap passes while the gap is open. Closing an item means running it.

## What comes after v1.0, and how it was sized

**D21, decided 2026-09-02, settles the scope by arithmetic.** Two workloads: **pre-training from
scratch at 1-2B**, and **LoRA at 7-40B** so a student can adapt a frontier-class model on the
department's consumer GPUs. Pre-training at 30-40B was rejected as arithmetically void (285 years on
three machines, ~10,000 GPUs for a thirty-day run) and full fine-tuning at that size was rejected on
three independent walls - memory, a Daly checkpoint efficiency of 21%, and licensing. The reasoning
and every measurement behind it is in `docs/research/SCALE_DIRECTION.md`.

What that leaves to build, in order:

1. **The data plane.** `daemon/data/store.py` is the first piece: a flat token file read by
   arithmetic. Measured at **0.18 bytes per token resident against 16.1**, which is what turns a 1B
   model's 322 GB corpus into a 40 GB file. Still to come: a global seeded order that survives a
   change in `G`, and consumed-position tracking by ID range rather than by `windows[g::G]`.
2. **A full-weight training path.** `worker/trainer.py` freezes every parameter in three places and
   trains adapters. Correct for D2, unusable for pre-training.
3. **Loss-spike detection, rollback and batch skip**, which every published pre-training run reports
   needing, and which only works over a replayable data order - so it is a constraint on (1), not a
   later feature.
4. **LoRA at 40B**, which at 24.2 GB against a 23.9 GB pool needs a fourth machine or a tighter
   configuration. 32B already fits at 20.0 GB.

## The one sentence that shapes everything next

**The system is mechanically correct and semantically empty.**

`grep -rn "dataset" daemon/` returns **zero hits**.
Every job ever run has trained on three hardcoded sentences in `worker/trainer.py`:

```python
CORPUS = (
    "The department pools idle GPUs so students can fine-tune models no single "
    "laptop can hold. Lab machines anchor every group. ..."
)
```

So the golden run's loss going 1.000 to 0.039 is **memorisation of a repeated string**.
It is a correctness signal - real proof that three machines compute what one process would - and it
is not a learning signal.
Everything downstream of it is right and empty: the credits are metered correctly for work that
taught nobody anything, and the adapter that comes out is the point of the job and measures
nothing.

That is v0.3.0, and it is the largest gap between what the docs describe and what exists.

## The dependency chain

```mermaid
graph TD
    D1["<b>Decision 1</b><br/>how does the loss see the labels?<br/>(#20, changes D12)"]
    D2["<b>Decision 2</b><br/>where does the data come from?<br/>(#19)"]
    D3["<b>Decision 3</b><br/>what does G&gt;1 do until DiLoCo?<br/>(#12, blocks v0.2.0)"]

    A22["#22 architecture harness<br/>2 architectures silently wrong"]
    A21["#21 discover LoRA targets<br/>+ a schedule"]
    A26["#26 pin attn_implementation"]

    B20["#20 labels reach the loss"]
    B19["#19 dataset pipeline"]
    B24["#24 held-out evaluation"]

    C23["#23 resume replays data"]
    C25["#25 selective recompute"]

    D1 --> B20 --> B19 --> B24
    D2 --> B19
    A21 --> B19
    D3 --> A12["#12 close v0.2.0"]
    A22 -.->|independent| B19
    A26 -.->|independent| B19
    B19 --> C23

    classDef dec fill:#7c2d12,stroke:#fdba74,color:#fff
    classDef free fill:#14532d,stroke:#86efac,color:#fff
    class D1,D2,D3 dec
    class A22,A21,A26 free
```

**#22, #21 and #26 need no decision and can start immediately.**
Everything else in v0.3.0 waits on Decision 1.

## Why #20 blocks the dataset

For a causal LM the labels are the input ids shifted by one, so **the labels are the raw text**.
Only the last stage computes the loss.
Under D12 the submitter is pinned to the **first** k layers.

`worker/trainer.py` currently says:

> *"This is why labels never cross the wire: the last stage scores a batch the first stage never
> sent it. Under D12 the submitter's raw data stays put."*

That is true **only because `CORPUS` is a public hardcoded string.**
It stops being true the first time a real dataset is attached, and it stops being true in the
plainest possible way: the last stage receives the submitter's text.
D12's three-layer mechanism does not cover it.
Its own answer for sensitive data is `--tier1-only`, and
`grep -rn "tier1_only\|dataset_privacy" daemon/ worker/` returns **zero hits** - that flag exists
in the decision and nowhere else.

So the dataset pipeline cannot be designed until it is settled how data reaches the loss.
Building it first would mean building a privacy violation and calling it a feature.

## The four decisions, and what was chosen

### Decision 1 - how does the loss see the labels? (#20, P0)

**Chosen: send labels forward with the activation, and build `--tier1-only`.**
D12 is amended (see its *Revised 2026-08-30* section) and the comment in `trainer.py` has to
change with it.

The label tensor is `batch x seq` int64, about 5 KB against a 2.62 MB activation, so it costs
nothing to move. What it buys is that the exposure is **explicit rather than accidental**: the code
will say the last stage receives the submitter's text, instead of a comment claiming it does not.

`--tier1-only` stops being an assumption and becomes load-bearing - it is now the *only* mechanism
protecting a private dataset, so `--dataset-privacy` must refuse a non-public dataset on a pool
containing Tier 2 unless it is set.

Ringing the pipeline was rejected on cost: a boundary hop on every step forever, to defend a
mechanism D12's own text calls defence in depth that must not be overstated.

| | option | cost | keeps D12 as written |
|---|---|---|---|
| 1 | **Ring the pipeline** - head and loss on stage 0, beside the embedding | one extra boundary hop per step, forever | yes |
| 2 | **Send labels forward** with the activation | ~5 KB against a 2.62 MB activation - free | no, but the leak becomes explicit |
| 3 | **Both ends read the same shard** | none | no - quietly breaks it |
| 4 | **`--tier1-only` mandatory for private data** | build the flag D12 already assumes | this *is* D12's own answer |

Tied embeddings already force `embed_tokens` onto the last stage on some models, so option 1's
weights are half-colocated already - it is less exotic than it sounds.

Against it: it adds a hop to every step for the life of the project, to defend a mechanism D12's
own text says is **"defence in depth"** that **"must not be overstated"**, because the literature
finds privacy risk *"highly non-uniform across layers with sharp transitions not predicted by depth
alone, and no single safe depth across architectures."*

### Decision 2 - where does the data come from? (#19, P0)

**Chosen: both - a named Hugging Face dataset each worker streams, and a file the submitter
uploads that the orchestrator stores and serves.**

Both, because they fail in opposite directions. Streaming is the only thing that works for 40 GB
of ids, and it needs every worker to reach the internet, which a lab machine behind a proxy may
not. Upload is bounded and offline and puts student data on the orchestrator at rest, which
Decision 1 now has an opinion about: an uploaded private dataset implies `--tier1-only`.

Independent of Decision 1 and needed at the same time.
A dataset has to be named, fetched, sharded per group, and shuffled.
The question is whether a job names a Hugging Face dataset that each worker streams, or uploads
a file the orchestrator stores and serves, or both.

Streaming is the only thing that works for 40 GB of ids - they will not be resident - but it makes
every worker fetch from the internet, which a lab machine behind a proxy may not do.
An upload path is bounded and offline but means the orchestrator holds student data, which
Decision 1 has opinions about.

### Decision 3 - what does G>1 do until DiLoCo exists? (#12, P0, blocks v0.2.0)

**Chosen: make `merge` group-aware.** Assemble the adapter from one group and record the others as
redundant, rather than refusing the set.

It wastes G-1 groups of compute, which is real, and it keeps D16's promise that volunteers get
used once a job is anchored - the promise clamping to one group breaks. Every job produces an
artefact and stays recoverable, and the waste disappears rather than the code when DiLoCo (#31)
lands. The redundancy must be **reported**, not silent: a job burning four groups to produce one
adapter should say so on the dashboard and in the audit channel.

Reproduced: four Tier 1 machines and a model that fits one card gives four groups of one stage,
with no warning. Nothing all-reduces - DiLoCo is specified in D6 and unbuilt - so the groups
diverge into four adapters and `merge()` refuses them, `GET /jobs/{id}/adapter` 409s forever, and
`freeze_checkpoint` returns -1 so the job can never be recovered either.

1. **Clamp to one group.** Tried and backed out: it breaks D16's promise that volunteers get used
   once a job is anchored. Three of four lab machines sit idle.
2. **Make `merge` group-aware** - assemble from one group, record the others as redundant. Wastes
   G-1 groups, keeps the volunteer promise.
3. **Build DiLoCo** (#31) and make the second group mean something. That is v1.0.

Silently producing an unassemblable plan is worse than all three.

### Decision 4 - is all-linear LoRA the default? (#21, P0)

**Chosen: yes - all-linear by default, with targets discovered by module type rather than literal
attribute name.**

This changes the planner's arithmetic: more adapters means more retained activations, so the
fitted memory model has to be re-checked against a real run before it is trusted again. That
re-check is part of the work, not a follow-up.

QLoRA's own conclusion is that *"LoRA on all linear transformer block layers is required to match
full finetuning performance"*, and that adapter **count** matters more than rank.
Today it is `q_proj, v_proj` at rank 8, reached by literal attribute name.

The convergence worth noticing: **discovering targets by module type instead of literal name fixes
the quality problem and two architectures at once** - Phi-3, whose attention is a fused `qkv_proj`,
and DeepSeek, whose MLA has no `v_proj` at all.

## Done since this was written

**#22 and #21 landed together on 2026-08-30**, because discovering LoRA targets by module type
was the same change that fixed Phi-3 and DeepSeek's `apply_lora` crash. See `AUDIT.md` §10b for
what the harness found. Two silently-wrong architectures are now correct, two crashing ones run,
two mis-sized ones size to within 2%, and two unverifiable ones were removed rather than claimed.

Still open from that pair: the planner's fitted activation coefficients were measured with
adapters on q/v alone, and all-linear is now the default. The error direction is understating a
stage, which is the direction that OOMs.

## What can start today, in order

**1. #22 - the architecture harness.** *(done)* The highest-value work in the tracker that needs no
decision. Of 15 entries in `SUPPORTED_MODEL_TYPES`, **four have ever been run.** Two are
*silently wrong* rather than crashing:

- **gemma2** applies `final_logit_softcapping` after `lm_head`, which `run_epilogue` never reaches.
- **cohere** applies `logit_scale`, and Command-R's is 0.0625 - so the loss temperature is **16x
  off**.

Both produce a plausible loss curve while not training that model, which is the most dangerous
class of bug in the repository. The root cause is one line in `daemon/models/boundary.py`:

```python
norm = getattr(model.model, "norm", None)
```

`getattr(..., None)` turns *"this architecture nests its norm elsewhere"* into *"train without the
final norm"* - the one place where a wrong architecture does not fail loudly, which D19 forbids.

`scripts/spikes/spike7_moe_slicing.py` is already the right shape: build tiny from config, then
profile, `find_decoder_layers`, `apply_lora`, boundary, epilogue, backward, no downloads. Run it
once per entry and the claim becomes a fact.

**2. #21 - target discovery and a training schedule.** *(done)* There is no LR schedule, no warmup, no
gradient clipping and no LoRA dropout: `opt = torch.optim.AdamW(trainable, lr=args.lr)` and nothing
else. At `lr=1e-3` on real data that is not invisible.

**3. #26 - pin `attn_implementation`.** The fitted memory model has no attention-score term, which
is what an SDPA/flash kernel that never materialises them looks like. If a machine silently falls
back to eager attention the planner is wrong by a quadratic term.

## Then, once Decision 1 lands

#20, then #19, then #24. A pool that cannot tell a student whether their fine-tune worked will not
get a second job, and today nothing measures it: no held-out split, no eval endpoint, no metric.
