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

### 3.4 Checkpoints are shaped like the topology that wrote them

A shard is a layer range belonging to a specific stage of a specific plan.
A returning device can only be useful if it can be given *any* role, which means the checkpoint
has to be independent of the arrangement that produced it.

### 3.5 A device has no durable identity

`node_id` comes from `DSCP_NODE_ID`, an environment variable the operator sets.
Re-registering with the same id takes over the record; a different id is a different machine.
There is no fingerprint, so "the same laptop came back" is not a question the system can answer,
and neither is "show me what I contributed".

### 3.6 There is no participant-facing service

The dashboard shows jobs, a fleet and a ledger.
There is no notion of a person, a session, a history, or joining a group.
The credit ledger is per `node_id` and knows nothing about who owns it.

### 3.7 Coordination traffic scales with the number of groups

29 GB per 1000-step run at twenty groups, and the orchestrator is one machine.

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

Five changes, in dependency order. Each is separable and each is testable on the three-machine pool.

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

### 5.3 Late arrivals are merged with staleness correction

A group that misses its window is not discarded - its pseudo-gradient is applied with HeLoCo-style
per-block correction against the outer momentum, and a returning group initialises from the
look-ahead model.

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

**Phase 2 - shrink without restarting.**
A departure excuses a group from the current outer step and drops it after `N` misses, instead of
re-planning the job.
Acceptance: kill a worker mid-interval; the run continues, `G` drops by one, and no surviving
stage restarts.

**Phase 3 - per-group `sync_every` from measured speed.**
Acceptance: on the 4.7x-spread pool, the fast group's idle time at the barrier falls below 10% of
wall clock.

**Phase 4 - self-describing checkpoints.**
Acceptance: a shard set written at `G=3, P=1` loads at `G=2, P=2`.

**Phase 5 - staleness-corrected late merges.**
Acceptance: a group that returns two outer steps late is merged without raising held-out loss
against a control run.

**Phase 6 - the participant service.**
Accounts, devices, sessions, history, join and leave from a UI.

**Phase 7 - bandwidth.**
int8 pseudo-gradients on the existing streaming path; measure the 4x and re-measure the
orchestrator's exchange window.

---

## 7. What this does not settle, and needs a decision

These change the design materially and are not mine to choose.

1. **What a device fingerprint is made of.**
   A hash of GPU UUID plus machine-id survives a reinstall of our software but not an OS reinstall;
   a hash including the MAC changes on a new network card. Stronger binding is more brittle.
   And the fingerprint must not become a way to identify a student across contexts they did not
   consent to.

2. **Whether a person is a first-class entity, and where accounts come from.**
   University SSO, or our own accounts? SSO gives real identity and a support burden; our own gives
   control and a password reset problem.

3. **How much staleness is allowed to count.**
   A group that returns after two days holds weights from two days ago. There is a point past which
   its pseudo-gradient is noise. Is a returning device re-seeded from current weights - simpler,
   discards their local work - or merged with correction?

4. **Whether the coordinator stays a single machine.**
   Everything above assumes one orchestrator. It is currently a 7 GB laptop that is also a worker,
   and it went unreachable for one to two minutes during every outer step until this week. Twenty
   groups is a different load.

5. **Whether SQLite remains the store.**
   It is right for one orchestrator. Accounts, sessions and history for twenty groups across
   months is a different shape, and the answer depends on question 4.

6. **What "no matter at what cost" means for correctness.**
   Asynchronous merging trades convergence for utilisation. There is a real setting where a run
   that never stops converges worse than one that stops often. The project should say which it
   prefers before the algorithm chooses for it.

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
