# Elastic participation: training that survives everyone going home

Research and design for the requirement that people join and leave a run at will, that a run
spans days of partial availability, and that a returning device picks up where it left off.

Written 2026-09-07.
Status: **research and proposal**, not a decision.
`DECISIONS.md` remains the authority; nothing here is locked until it is written there.

---

## 1. What the requirement actually demands

Restated as arithmetic, because the numbers decide the design.

**Availability stretches wall-clock time by the reciprocal of duty cycle.**
Ten to twenty groups, each present roughly five hours a day, arbitrary arrivals and departures.
A model that needs three days of continuous training on the pool needs
`3 x 24 / 5 = 14.4` calendar days at a 21% duty cycle.
Every one of those transitions is a stop and a resume.
A run that loses one hour to a restart per transition loses **15 hours** over that model, which
is a fifth of the compute.

**The pool's size is a random variable, not a parameter.**
Today's planner solves `G x P` once, at admission, against the machines that happen to be present.
With people arriving and leaving all day, `G` at hour 1 and `G` at hour 4 are different numbers,
and the run has to be correct at both without stopping in between.

**Departure is the common case, not the exception.**
Measured on this pool this week: of the last six multi-group runs, **five ended because a machine
stopped answering** - a thermal yield, a USB bus reset, a keep-alive expiry.
Exactly one ended by finishing its steps.
A design that treats departure as a fault will spend its life in recovery.

**A returning device is worth re-absorbing.**
Somebody who leaves on day 2 and comes back on day 4 brings a GPU that the pool would otherwise
not have. They should rejoin the run in progress, not wait for the next one.

**The nineteen-hour window is bigger than the five-hour one, and this document originally missed
it.** Added 2026-09-07 after an outside review made the point (`research/EXTERNAL_REVIEW_2026-09-07.md`).
A 21% duty cycle is not only "people come and go". It is that **for nineteen hours a day the pool
is empty**, every day, and the run has to still be there in the morning.
Everything else in this document is about the five hours. None of it matters if the job does not
survive the other nineteen, and today it does not survive them by a wide margin: the longest
timer that governs a running job is **600 seconds**, and the ordinary path fires in under two
minutes. See §3.9.

---

## 2. Where DSCP is, measured

The honest starting position. Every number here was measured on the three-machine pool.

| capability | today | evidence |
|---|---|---|
| detect a departure | yes, phi-accrual, seconds | node-a's death at 16:35 was acted on |
| survive a departure | yes, by **restarting** the job | `restarted from step 399 after node-a stopped answering` |
| lose no more than one sync interval | yes | resumed from the last outer step, not from zero |
| continue *without* restarting | **no** | the surviving group is re-planned and its stages restart |
| absorb a returning device | **no** | nothing adds a group to a running job (see §3.1) |
| recognise a device across sessions | **partly** | `node_id` is operator-supplied; no durable identity |
| show a participant their history | **no** | the dashboard is per-job and per-node, not per-person |
| tolerate speed heterogeneity | **no** | the barrier runs at the slowest group's pace |

Two measurements from this week frame the rest of the document.

**The barrier costs what the slowest member costs.**
On the 1000-step run, node-a took 2.8 s/step and node-c took 1.0 s/step - a 4.7x spread on two
consumer laptops of the same generation.
node-c spent most of the run parked at a barrier waiting.
In a pool of twenty student machines the spread will be wider, not narrower.

**A sync moves a model per group per direction.**
At 362M in bfloat16 that is 724 MB up and 724 MB down, per group, per outer step.
Twenty groups at `sync_every 50` on a 1000-step run is **29 GB** of coordination traffic.

---

## 3. The gaps, named and sized

### 3.1 A run cannot grow

**D17 says newly joining workers are pooled into a new data-parallel group and admitted at the
next outer-sync boundary. Nothing implements it.**
`replan_group` *replaces* a group; `plan` re-plans the whole job; no code path increases
`num_groups` on a running job.
This is the same shape as the defects this project has found repeatedly - specified, believed
closed, never executed - and it is the single largest gap against the requirement.

Consequence: a device that returns on day 4 cannot join the run it left. It waits for the next one.

### 3.2 A run shrinks by restarting

Departure is handled by re-planning and restarting from the last outer sync.
That is correct and it is what saved today's run, but it discards up to one sync interval of work
on every departure, and it stops every *surviving* stage to do it.
At a 21% duty cycle with twenty participants, departures are continuous.

### 3.3 The barrier is synchronous and the pool is not homogeneous

Every group waits for the slowest.
Measured 4.7x spread on two similar laptops; a lab with mixed hardware will be worse.
Idle GPU time here is not a rounding error - on the 1000-step run it was most of node-c's day.

### 3.4 Checkpoints are shaped like the topology that wrote them, and they are not complete

A shard is a layer range belonging to a specific stage of a specific plan.
The layer split is a metadata string inside the file; the authoritative assignment lives in the
job's `plan`, which is rebuilt fresh on every dispatch. A returning device can only be useful if it
can be given *any* role, which means the checkpoint has to be independent of the arrangement that
produced it, and today it is not.

**Traced 2026-09-07, and the state is worse than "shaped wrongly": most of it is not saved at all.**

`save_optimizer` walks `model.named_modules()` and skips anything that is not a `LoRALinear`, then
looks for exactly `exp_avg` and `exp_avg_sq` in the optimiser state. Three consequences, none of
them reported as an error:

- **Under `--mode pretrain` there are no `LoRALinear` modules at all.** `unfreeze_stage` unfreezes
  raw block, embedding and head parameters. So the loop matches nothing, `tensors` is empty,
  `save_optimizer` returns `(0, 0)` before writing, and **no optimiser state is ever written for a
  pre-training job.** That is D21's first workload, and it is what ran on this pool this week.
- **`--optimizer adamw8bit` writes nothing either, in either mode.** bitsandbytes does not keep
  `exp_avg`/`exp_avg_sq`; it keeps quantised `state1`/`state2` with a per-block `absmax` and a
  `qmap` codebook. Nothing in the trainer mentions any of those names. `adamw8bit` is D21's default
  for anything large, because it is the difference between a 2B run fitting the pool and not.
- **The failure is silent.** `_write_adapter` calls `save_optimizer` unconditionally and reports
  `optimizer_tensors=0` in an event. Nothing treats zero as wrong.

So optimiser state survives a resume in exactly one configuration: `torch.optim.AdamW` over LoRA
adapters.

**Fixed 2026-09-07.** `save_optimizer` now enumerates trainable parameters by canonical name and
writes whatever the optimiser keeps against each of them, at its own dtype - so a quantised buffer
stays quantised rather than being widened on the way out and requantised on the way back in. It
knows nothing about `exp_avg`, which is the point: the previous version knew about exactly one
optimiser. An empty save is now distinguished from an impossible one, and the impossible one
raises. The keying by parameter path is also half of §5.4: state addressed by position in a
parameter list cannot be reloaded onto a different stage split. **The 1000-step run that recovered from a real hardware death at step 399 and which this
project recorded as a success resumed with a fresh optimiser**, and nothing said so.

Two smaller items in the same place. **RNG state is not saved**; every process calls
`torch.manual_seed(1234)` at start. That is harmless at the default `--lora-dropout 0.0`, where
nothing consumes the global stream, and it stops being harmless the moment dropout is non-zero.
And **there is no manifest**: the layout is implicit in safetensors headers, filenames and a few
SQLite columns, which is enough for `merger.py` to reassemble a plan it already knows and not
enough for a device to be given a role the checkpoint has never seen.

### 3.4b The duty cycle was an assumption

*Closed 2026-09-07.* Every arithmetic claim in this document rests on "about five hours a day",
which was an estimate somebody made once. A `sessions` table now records when each machine was
attached and why it stopped being, `GET /sessions` turns that into hours per machine per day over
a week, and the board says which of the two numbers it is showing.

Three ways it could have lied, each closed deliberately: a worker re-registers after every job, so
an already-open session is closed as `rejoined` rather than accumulating one per job; a machine
that vanishes without a goodbye has its session closed when the detector condemns it and reopened
when it returns; and an orchestrator that stops mid-afternoon leaves sessions with no end, which
are sealed at the next start-up rather than running to the present forever and reporting a duty
cycle of 100%.

### 3.5 A device has no durable identity

`node_id` comes from `DSCP_NODE_ID`, an environment variable the operator sets.
Re-registering with the same id takes over the record; a different id is a different machine.
There is no fingerprint, so "the same laptop came back" is not a question the system can answer,
and neither is "show me what I contributed".

### 3.6 There is no participant-facing service

The dashboard shows jobs, a fleet and a ledger.
There is no notion of a person, a session, a history, or joining a group.
The credit ledger is per `node_id` and knows nothing about who owns it.

### 3.7 The learning-rate schedule assumes it knows when the run ends

`lr_schedule` is linear warmup then cosine decay over `args.steps`, evaluated at the absolute step -
deliberately stateless so a resumed process needs no scheduler state, which is a good design.
It needs `steps` to be true. Under this requirement the length of a run is not knowable when it
starts: the pool's throughput is a function of who turns up, and a run that has to stop early stops
somewhere on a decay curve computed for an ending that never arrived.

Warmup-Stable-Decay is the published answer and it is a small change: warm up, hold at the peak for
as long as the run lasts, and decay only in the final stretch once someone decides where the end is.
Every checkpoint taken during the stable phase is then a usable starting point rather than a point
on a curve that assumed a different total.

### 3.8 Coordination traffic scales with the number of groups

29 GB per 1000-step run at twenty groups, and the orchestrator is one machine.

### 3.9 A job cannot idle, and the way it dies loses money

Traced through the code on 2026-09-07, because "it will probably fail" is not a specification.

**No timer anywhere waits longer than ten minutes.** `STALL_AFTER_S` is 120 s, `YIELD_GRACE_S` is
120 s, `START_WITHIN_S` is 600 s, the dispatcher ticks every 10 s, and the phi-accrual detector
puts a node past its `suspect` threshold of 3.0 within a few missed 30 s heartbeats.
There is **no job-level pause, hibernate, suspend or freeze**: every one of those clocks runs
unconditionally on every tick, for every non-terminal job, however long the pool has been empty.

**What actually happens when the room empties.** `_tend_running` computes `gone` as every stage
that was live and is not now, and calls recovery:

- `_recover_groups` needs a healthy surviving group. There is none, so it returns `False`.
- `_recover` freezes a checkpoint. **With no checkpoint** (`step < 0`) it returns `False`, the job
  is failed, and `mark_failed` settles it. That is the correct ending, and it costs the whole run.
- **With a checkpoint**, it sets the job back to `ADMITTED` and re-plans. `solve()` raises
  `TopologyError("no peers offered")` on both the normal and the Tier 1 only attempt, and `plan()`
  rejects the job.

That last branch is where two real defects live, and neither is about elasticity:

1. **A job rejected by recovery is never settled.** `_reject` sets the state and persists; it does
   not call `settle()`. `mark_failed` and `cancel` both do. So a run that completed 400 steps and
   then lost the room pays its contributors **nothing**, permanently, while a run that failed the
   other way pays them correctly. That is a D14 correctness defect and it is worth fixing on its
   own merits.
2. **The rejection is silent.** `_recover` returns `True` after the failed re-plan, so
   `_tend_running` does not call `_fail`, nothing is appended to `report.recovered` or
   `report.failed`, and `GET /dispatcher` reports that nothing happened while the job's state
   changed underneath it. This is the same shape as the four paths that read "the orchestrator was
   busy" as "the machine is dead": the system's own account of itself is wrong.

**And `REJECTED` is terminal.** `tick()` skips it on the first line, forever. When the students come
back at 10 the next morning, nothing looks at the job again. Resuming it requires a human to notice
and resubmit by hand.

**Two things a running job needs are not persisted at all.** `Job.restarts` and `Job.resume_step`
have no columns in the `jobs` table, so an orchestrator restart silently resets the restart budget
to zero and the resume point to -1. Overnight is exactly when an orchestrator restart is likely.

**The worker says nothing on the way out.** The only departure signal that exists is D18's
`yielded: true` heartbeat, which means "pausing, expect me back". There is no shutdown hook, no
signal handler on the supervisor, and no logind or power-broadcast integration, so closing a lid,
`systemctl stop`, a power cut and a crash are all the same event to the orchestrator: silence.

**Fixed 2026-09-07.** The supervisor listens for SIGTERM and SIGINT and says goodbye through
`POST /workers/{id}/detach`. Measured on node-a: the pool was empty **two seconds** after the
signal, against roughly 150 for the detector to reach the same conclusion. Before this SIGTERM
took its default disposition, so the process died without unwinding and even the `Drop` that stops
the trainer never ran, leaving the card held by an orphan.

A power cut and a crash are still silence, and always will be. What changed is that the two
departures a student actually performs - closing the lid, stopping the service - are now
announced.

---

## 4. What the field does about each

Sources at the end. Where a number is quoted it is theirs, not ours.

### 4.1 Elastic membership: quorum per step, not per job

**torchft** (Meta) is the closest published match to what §3.1 and §3.2 need.
A central **Lighthouse** plus a per-group **Manager**; every Manager heartbeats, and the
Lighthouse computes a **quorum at every step**.
Workers that are absent are excluded from that step rather than failing the job, and the
`ProcessGroup` is reconfigured live.
It explicitly supports LocalSGD, DiLoCo and Streaming DiLoCo, which is the family DSCP already
uses.
Meta reported training a Llama model through **2000 synthetic failures at roughly one every 15
seconds with no checkpoints**.

The architectural lesson: **membership is a per-step decision, not a per-job one.**
DSCP decides membership once at admission and treats every later change as a fault.

**prime** (Prime Intellect) is the closest match to the *deployment* we are describing.
INTELLECT-1 was trained on 10B parameters across up to 14 concurrent nodes on 3 continents with
**30 independent providers dynamically joining and leaving**, holding **83-96% compute
utilisation**.
Their `ElasticDeviceMesh` resizes the global process group as nodes come and go, where a stock
`DeviceMesh` would crash and need a cold restart - which is precisely DSCP's current behaviour.
They also use **phased checkpoint storage** and **peer-to-peer checkpoint transfer** so a joining
node gets current weights from a peer rather than from the coordinator.

### 4.2 Speed heterogeneity: make the interval elastic, not the barrier

Two families, and they combine.

**Speed-proportional inner steps.**
HALoS and Async Local-SGD scale a worker's local step count `H` to its measured speed: if worker 1
does `H=100`, a worker half as fast does `H=50`, so both reach the barrier together.
This is a small change to DSCP - `sync_every` becomes per-group rather than per-job - and it
directly reclaims the idle time measured in §3.3.

**Quorum merging with a grace window.**
Decoupled DiLoCo runs `M` learners independently and aggregates with a **minimum quorum `K <= M`**
and an **adaptive grace window** that absorbs straggler slack, merging with **token weighting** so
a slower contributor's smaller contribution counts proportionally.
This is exactly the "4 kept training while 1 was away" case in the requirement.

**Staleness correction for updates that arrive late.**
HeLoCo (2026) applies **per-tensor-block directional correction** to an arriving pseudo-gradient:
blocks well aligned with the outer momentum are kept, anti-aligned blocks are shrunk, weakly
aligned blocks are reoriented.
It reports **22.1% better wall-clock than synchronous Nesterov under severe system heterogeneity**,
with parameters `c_ok = 0.2`, `kappa = 3.0`, `beta_max = 0.5`, outer `mu = 0.9`, `eta = 0.7`.
It also uses **momentum-guided initialisation** - a returning worker starts from the look-ahead
model `theta - eta * mu * m` rather than the current one, which shrinks the gap a late return has
to close.

Worth being precise about a limit: **HeLoCo assumes a fixed worker set.** It solves staleness, not
membership. Membership comes from §4.1.

### 4.3 Checkpoints that outlive their topology

PyTorch **Distributed Checkpoint** decouples the stored layout from the runtime sharding: every
rank writes its own shard plus a `.metadata` file describing how the shards compose into the full
tensors, and load-time resharding replans which bytes each new rank needs.
The same checkpoint reloads onto a different number of ranks.
**Asynchronous saves** make frequent checkpointing nearly free.

DSCP's `merger.py` already streams and refuses a missing layer, an overlap or a truncation - the
correctness half is done.
What is missing is the metadata that makes a checkpoint describe itself independently of the plan
that wrote it.

### 4.4 Bandwidth

**int8 quantisation of the pseudo-gradient** (not of the weights) gives a **4x** payload
reduction, and INTELLECT-1 reports up to **400x** total reduction against naive data-parallel when
combined with DiLoCo.
Applied to DSCP's 724 MB shard that is roughly **181 MB**, on a path (`apply_to`, `for_layers_to`)
that already streams in chunks.

**Streaming DiLoCo** synchronises subsets of parameters in sequence rather than all at once, which
lowers peak bandwidth and lets a worker keep training while syncing.

### 4.5 Identity and abuse

BOINC gives a cross-project identity based on the volunteer's account, with clients attached to an
account manager that hands out credentials - identity belongs to the *person*, and machines attach
to it.
The literature is blunt about the failure mode: when participants may join and leave freely,
**Sybil attacks** are the standing risk, and the defence that works is **reputation weighted by
accumulated verified contribution**, so a fresh identity carries little weight.

DSCP already has most of the ingredients: an enrolment secret, per-worker tokens bound to a
`node_id`, D14's metering of *verified* work, and #33's TOPLOC-style commitments.
What is missing is the person, and the binding from person to machine to session.

---

## 5. Proposed architecture

Six changes, in dependency order. Each is separable and each is testable on the three-machine pool.

### 5.0 A job may sleep (added 2026-09-07, and it comes first)

An empty pool is a **state**, not a failure. Two new job states and one rule:

```
RUNNING  --- the last stage detaches, or all of them go silent --->  DRAINING
DRAINING --- in-flight microbatches finish, state committed     --->  HIBERNATING
HIBERNATING --- a device attaches and the plan can be solved    --->  PLANNED -> RUNNING
```

- **`DRAINING`** is the graceful path: stage 0 stops issuing new microbatches, the ones in flight
  finish, the optimiser steps, the lease ledger takes back what was not completed, and the
  checkpoint is written. It is entered from an explicit departure signal, or from the correlated
  departure detector below, or from a configured end-of-day window.
- **`HIBERNATING`** is the state a job sits in with zero participants. **Every failure clock is
  suspended in it**: no stall timer, no start-within timer, no phi-driven condemnation, and
  `restarts` is not incremented. A job may sit here for nineteen hours or three weeks.
- **Resuming** re-solves the topology against whoever is present, which is `plan()` unchanged.
  The only new thing is that entering it from `HIBERNATING` is normal rather than a recovery.

**The one rule that makes it safe:** *a job is only allowed to fail for a reason that is about the
job.* Losing every machine is a statement about the room, not about the run. Today the two are the
same code path, which is why an empty room produces a terminal state.

**Telling a mass departure from a mass failure.** The external review's heuristic is cheap and
right: the probability of K independent machines crashing inside sixty seconds is negligible, so a
correlated disappearance across groups is an evacuation and an uncorrelated one is a fault. Add to
it the check this project has learned to make four separate times: **before condemning anyone, ask
whether the orchestrator still has a network.** One gateway probe distinguishes "they all left"
from "I am the one who is disconnected", and this codebase has mistaken the second for the first in
four different places already.

**What a departure signal costs.** Almost nothing, and it removes the guessing: a `POST` on the way
out saying "detaching, planned" beats twenty seconds of phi-accrual inference. The worker already
has the yield path to hang it on. Linux logind's `PrepareForSleep`, Windows' `WM_POWERBROADCAST`
and a battery threshold are the three producers worth wiring, in that order.

### 5.1 Membership becomes a per-step quorum (the keystone)

Replace "plan once, treat change as a fault" with "the dispatcher recomputes the participating set
each outer step".

- A group is **admitted** at an outer-sync boundary if it has current weights (D17, finally built).
- A group is **excused** for a step if it has not arrived within the grace window.
- A group is **dropped** only after it misses `N` consecutive steps.
- `G` therefore changes between outer steps and never during one.

This is `torchft`'s Lighthouse quorum expressed in DSCP's own vocabulary, and the outer-sync
boundary is already the natural place: it is the only moment when every group's weights agree.

**Why it is safe here:** the corpus order is already a pure function of `(window count, seed,
epoch)` and takes no group count. Changing `G` re-slices the same global order rather than
producing a different one. That property was built for exactly this and has never been used for it.

### 5.2 The interval becomes per-group

`sync_every` moves from the job to the group, set from measured throughput so every group reaches
the boundary at about the same wall-clock time.
A group twice as fast does twice the inner steps and contributes proportionally more tokens; the
merge is **token-weighted**, which it already effectively is through the FLOPs meter.

This is the change that reclaims the idle time in §3.3, and it is the smallest of the five.

**Built 2026-09-29 (D35), differently.** Not `sync_every` per group: every recovery path turns an outer step into `o * sync_every`, so a group's steps stay the same and a faster group takes more optimizer updates in each, at a rate set from per-update time at every close.
The merge stays the plain mean, not token-weighted: a faster group's pseudo-gradient already carries its extra updates.

### 5.3 Late arrivals are merged with staleness correction

A group that misses its window is not discarded - its pseudo-gradient is applied with HeLoCo-style
per-block correction against the outer momentum, and a returning group initialises from the
look-ahead model.

**Revised 2026-09-28 by O1** (`research/RESEARCH_REGISTER.md`): outer momentum made held-out loss worse at 0.5 and worse again at 0.9 on real text, so `mu = 0` stays and the outer momentum vector is zero.
The correction and the direction test are therefore taken against a **rolling mean of the last few accepted pseudo-gradients** (a vector that exists at `mu = 0`), not against `m_t`.
A returning group initialises from the current global weights; the look-ahead model is the global weights when there is no momentum.
The hard staleness cutoff and the damping are unchanged by this.

**Built 2026-09-28 (D33).** Not applied on arrival: at `mu = 0` the next close is the plain mean and would erase it.
A late group's upload is kept and folded into the next close at `w(s)/G`, with `w(s) = (1 + s) ** -0.8`, and its direction is tested against `base - current`, which is what the rolling mean of accepted updates since it forked telescopes to.

### 5.4 Checkpoints describe themselves

A manifest beside the shards recording tensor names, global shapes, dtype, the byte ranges each
shard holds, and the step - so any arrangement can be reconstructed from any other.
This is what makes "the device that left on day 2 takes a different role on day 4" possible.

### 5.5 A participant service

The part that does not exist at all today.

- **Person** - an account, owning one or more devices.
- **Device** - a durable fingerprint, bound to a person, surviving reinstalls (see the open
  questions: what to hash).
- **Session** - a contiguous period a device was attached, with its own start, end, and metered
  contribution.
- **History** - per person and per device: sessions, jobs contributed to, credits earned and
  verified.

The ledger already produces the facts; nothing groups them by human.

---

## 6. Task breakdown

Ordered so that each phase is useful on its own and testable on three machines.

**Phase 0 - make the current behaviour visible (small).**
Per-group throughput in the progress stream; a `sessions` table recording attach and detach;
the dashboard showing them. No behaviour change, but nothing after this can be measured without it.

**Phase 1 - grow a running job (D17, finally).**
Admit a new data-parallel group at an outer-sync boundary.
Acceptance: start a run on two machines, attach a third mid-run, watch `G` go 2 -> 3 without a
restart, and confirm the corpus spans re-slice with no window served twice or skipped.
This is the single highest-value item and it is already a locked decision.

**It is not one change, and the acceptance criterion is why.** Two measurements, taken before
writing any of it:

*A mid-run `G` change double-trains a third of the corpus.* A stage computes its span once, at
process start, as `lo = total * gid // groups`. Admit a third group believing `G=3` while two
groups still believe `G=2`, and against the real 124,267-window corpus the spans are
`[0, 62133)`, `[62133, 124267)` and `[82844, 124267)` - **41,423 windows trained by two groups,
33.3% of the corpus.** Re-slicing everyone to `G=3` restores an exact cover, and moves every
group's span underneath it: `g0` shrinks from `[0, 62133)` to `[0, 41422)`, so windows it has
already consumed now belong to `g1`, whose own position is derived from a step count inside a
span that just moved. The Feistel order guarantees a clean re-slice *when every group agrees on
`G`*, and mid-run they do not.

*The whole run's batches are built at process start.* `need = args.steps * args.microbatches`,
materialised as tensors before step 0. A group's data assignment therefore cannot change without
restarting its trainer - and a trainer does not restart at an outer-sync boundary today, which is
the entire point of the boundary.

So Phase 1 is really three things, and the first two are what `CLAUDE.md` already lists as
outstanding under "consumed-position tracking by ID range":

1. **A lease ledger.** The orchestrator owns the global order and issues each group a *range* of
   positions for the coming interval, rather than every group deriving a span from `G`. Coverage
   becomes a property the orchestrator can state and test: issued at most once per epoch,
   completed plus outstanding plus unissued equals the whole range. Join, leave, return and speed
   differences are then one mechanism rather than four - a fast group simply asks for more, and a
   departed group's outstanding lease is reclaimed on expiry.
2. **A lazy batch stream in the trainer**, so a span can be replaced at a boundary without a
   restart. This also removes the up-front materialisation, which at 1000 steps is 98 MB of
   int64 tensors built before the first step and grows linearly with run length.
3. **Admission itself**, which becomes small once the first two exist: a joining group asks for a
   lease like everybody else.

The lease size that fits the current process model is one sync interval -
`sync_every x microbatches x batch` windows - renewed at each outer step, which is exactly when
membership is allowed to change.

**Phase 2 - survive an empty pool.** *(added 2026-09-07, and it is worth more than Phase 1)*
`DRAINING` and `HIBERNATING`, clocks that stop, correlated-departure detection, and a departure
signal from the worker instead of inferred silence. See §3.9 and §5.0.
Acceptance: kill every worker, leave it overnight, start one in the morning, and the run continues
from its last outer step with `restarts: 0` and every credit settled.

**Phase 3 - shrink without restarting.**
A departure excuses a group from the current outer step and drops it after `N` misses, instead of
re-planning the job.
Acceptance: kill a worker mid-interval; the run continues, `G` drops by one, and no surviving
stage restarts.

**Phase 4 - per-group `sync_every` from measured speed.**
Acceptance: on the 4.7x-spread pool, the fast group's idle time at the barrier falls below 10% of
wall clock.

**Phase 5 - checkpoints that are complete and describe themselves.**
Not only the manifest: §3.4 found that a pre-training job saves **no** optimiser state at all, and
that `adamw8bit` saves none in either mode, silently. WSD replaces cosine here too, because a run
under this requirement does not know its own length.
Acceptance: a shard set written at `G=3, P=1` loads at `G=2, P=2`, and a resume writes back every
tensor it read. Not bit-exactness: Spike 8 measured CPU against CUDA diverging 144x more than CPU
against CPU, and a resumed run lands on different hardware by design.

**Phase 6 - staleness-corrected late merges.**
**Gated on a measurement**, not on a design: every part of it except the hard cutoff is a function
of the outer momentum, and D6 measured this project's outer momentum at 0. See D27 and O1.
Acceptance: a group that returns two outer steps late is merged without raising held-out loss
against a control run.
**Accepted 2026-09-28** on node-a: SmolLM2-135M from scratch, two groups, `sync_every 50`, one group's trainer stopped (SIGSTOP) after outer step 2 and resumed once steps 3 and 4 had closed without it.
Its step-3 upload was kept, merged at the step-5 close (`s = 2`, `w(2) = 0.415`, halved by `G`, cos 0.30), and it rejoined at step 5 on time.
Held-out 6.3216 / 6.2845 (mean 6.303) against 6.313 with nobody late: inside the 0.0186 noise floor.
Setting it up found that a group that fell behind stayed behind in its labels (`reference/INCIDENTS.md`).

**Phase 7 - the participant service.**
Devices, sessions, history, pairing, and the portal. Specified in `PARTICIPANT_SERVICE.md`.

**Phase 8 - bandwidth.**
int8 pseudo-gradients on the existing streaming path; measure the 4x and re-measure the
orchestrator's exchange window. Load-bearing rather than optional: the adapter is 200 MB at `r=16`
all-linear on a 32B base, and this campus measures 9.8-26.6 MB/s.

**Build order is not phase order**, and the sprints that sequence them - with the three defects
found while tracing Phase 2 - are in [`../ROADMAP.md`](../ROADMAP.md). It is written there and not
here so the two cannot drift.

---

## 7. What this does not settle

**Six were open when this was written. Five are now decided** (2026-09-07), and the sixth is the
one that is a preference rather than a measurement. The register of what is locked, what is open,
and what experiment settles each is [`../research/RESEARCH_REGISTER.md`](../research/RESEARCH_REGISTER.md).

| | question | now |
|---|---|---|
| 1 | What a device fingerprint is made of | **D24.** The Ed25519 key is the identity; the fingerprint is metadata bound to it. Measured stable across reboots, a kernel and module change and any network change on two machines; a driver version update is the one test left (O5) |
| 2 | Whether a person is a first-class entity | **D24.** Devices only, no accounts, no SSO. The schema is shaped so a person is additive |
| 3 | How much staleness is allowed to count | **D33.** Merging allowed up to staleness bound, damped by `(1 + s) ** -0.8`. Beyond that, rejected and re-seeded from current global weights |
| 4 | Whether the coordinator stays a single machine | **D37.** One active coordinator at a time, backed by standby replicas with automated failover and election on timeout |
| 5 | Whether SQLite remains the store | **D26.** Yes. The proposed relational schema is adopted as tables, not as a second datastore |
| 6 | What "at any cost" means for correctness | **Still open.** O6 |

On the sixth, plainly: asynchronous merging trades convergence for utilisation, and there is a real
setting where a run that never stops converges worse than one that stops often. That is a
preference, not a measurement, and the project should state it before an algorithm states it by
accident.

**Two questions this document did not have, opened by the review:** whether D17's pipeline
immutability should be revised (O7), and whether the morning rehydration needs anything more than
HTTP (O9).

---

## Sources

- [torchft: fault tolerance for PyTorch (HSDP, LocalSGD, DiLoCo, Streaming DiLoCo)](https://github.com/meta-pytorch/torchft)
- [Fault Tolerant Llama: training with 2000 synthetic failures every ~15 seconds and no checkpoints](https://pytorch.org/blog/fault-tolerant-llama-training-with-2000-synthetic-failures-every-15-seconds-and-no-checkpoints-on-crusoe-l40s/)
- [torchft Manager documentation](https://meta-pytorch.org/torchft/manager.html)
- [INTELLECT-1 Technical Report](https://arxiv.org/abs/2412.01152)
- [INTELLECT-1 release notes](https://www.primeintellect.ai/blog/intellect-1-release)
- [prime: framework for globally distributed training](https://github.com/PrimeIntellect-ai/prime-diloco)
- [HALoS: Hierarchical Asynchronous Local SGD over Slow Networks](https://arxiv.org/html/2506.04531)
- [HeLoCo: asynchronous low-communication training under data and device heterogeneity](https://arxiv.org/html/2606.00271)
- [Pseudo-Asynchronous Local SGD](https://arxiv.org/html/2504.18454v1)
- [DiLoCoX: low-communication large-scale training for decentralized clusters](https://arxiv.org/pdf/2506.21263)
- [Getting Started with Distributed Checkpoint (DCP)](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)
- [Performant Distributed Checkpointing in Production](https://pytorch.org/blog/performant-distributed-checkpointing/)
- [Beyond a Single AI Cluster: A Survey of Decentralized LLM Training](https://arxiv.org/pdf/2503.11023)
- [hivemind: decentralized deep learning in PyTorch](https://github.com/learning-at-home/hivemind)
- [BOINC: A Platform for Volunteer Computing](https://boinc.berkeley.edu/boinc_papers/crossroads.pdf)
- [Secure Distributed Training at Scale](https://arxiv.org/pdf/2106.11257)
