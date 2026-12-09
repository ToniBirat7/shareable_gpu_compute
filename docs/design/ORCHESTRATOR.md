# Orchestrator: workers, health, and the job queue

Steps 1 to 3 of the lifecycle in `ARCHITECTURE.md` §4, wired together: a worker
registers and heartbeats, a user submits a job, and the solver plans it against
whoever is actually online.

| Module | Job |
|---|---|
| `daemon/scheduler/failure.py` | phi-accrual suspicion per node (D13) |
| `daemon/node/workers.py` | who is online, and which peers the solver may use |
| `daemon/scheduler/jobs.py` | submit, admit against Tier 1 (D16), plan |
| `daemon/scheduler/assignments.py` | what each worker runs, derived from a plan, with its dial order (D28, D43) |
| `daemon/scheduler/{checkpoints,sync_rounds,spotchecks,rollback,job_data,regroup,job_evals}.py` | `JobQueue`'s sections as functions of the queue (`q: JobQueue`): checkpoints, resume and the artefact; the outer step's rounds; spot checks; spike rollback; corpus leases; regrouping; evaluation. A method on the queue holds the lock and calls them (W25) |
| `daemon/scheduler/outer.py` | outer sync and frozen checkpoints: the merging and averaging done with the queue's lock released (W25) |
| `daemon/api/orchestrator.py` | the HTTP surface: workers, jobs, credits, spot-checks, live state, health, and the state every router below reads |
| `daemon/api/{corpus,datasets,artefact,sync,replica,handover,devices,release}.py` | one router each: built corpora, uploaded datasets, the artefact, outer sync, the standby's replica, handing the pool back, devices and joining, the pool's release (W25) |
| `daemon/api/transfer.py` | no routes: shard folders, capped and resumable uploads, digests |

Earlier omissions (auth, credits, dataset staging, dispatch, DiLoCo sync, and settlement)
are now implemented across `daemon/`.

## Heartbeats are HTTP, not DHT

`daemon/node/registry.py` advertises capabilities over a hivemind DHT, which
suited the peer-to-peer inference design. D9 has one institution running one
orchestrator, and a worker that can reach it can simply tell it. The DHT path is
left alone; nothing new depends on it.

## Suspicion is continuous (D13)

A fixed timeout cannot separate "dead" from "slow", and Spike 1 measured
multi-second spikes on the Wi-Fi this runs on. Every false eviction costs a real
group drain, and recovery is tens of seconds even with warm standbys, so a
detector that is merely fast is worth very little.

The detector fits the mean and variance of each node's own heartbeat intervals
and reports phi, the negative log10 of the probability that a gap this long is
normal *for that node*. Measured, with 30 s heartbeats:

| Node | Behaviour | Silent 55 s |
|---|---|---|
| lab machine | metronomic | **draining** |
| student laptop | erratic Wi-Fi | **healthy** |

Same wall-clock silence, opposite verdicts, which is the entire point. A shared
deadline would evict the laptop for being on a shared network.

Thresholds: `suspect` at phi 3 stops new dispatch, roughly a 1-in-1000 chance of
being wrong. `drain` at phi 8 drains the group and promotes a standby, roughly
1-in-100,000,000, because it is expensive.

### Two states that are not failures

Neither is inferred from timing, because guessing them from timing is exactly
the mistake this module exists to avoid. Both are reported by the worker:

- **Yielded.** D18's gaming guard fired. The laptop stepped aside; evicting it
  would drain a group for a machine behaving as designed.
- **Migrating.** A laptop moving between access points keeps its identity and resumes on the next heartbeat via its Ed25519 device keypair without losing state (D24).

### The floor on the deviation has to scale

A metronomic node has near-zero measured variance, so any jitter reads as
certain death. An absolute floor alone is not enough either: it collapses the
graded response, so a node goes from healthy to drain-worthy within a couple of
seconds and SUSPECT never fires. The floor is `max(2 s, 10% of the mean)`, which
keeps the middle band open and widens it for jittery links.

## Admission is against Tier 1 alone (D16)

Admission and planning ask different questions, and both answers are kept:

```
admit   can this run on the lab machines alone?      -> yes, or rejected with a reason
plan    what should it use given who is online now?  -> the actual assignment
```

A job that only fits when eight volunteers happen to be online is a gang
scheduling problem under churn, and it fails at the worst moment rather than at
submission. So it is refused up front:

```
POST /jobs  ->  409
  REJECTED: Tier 1 alone cannot hold this job:
            Qwen3-8B needs 4 stages but only 3 peers are available
```

Three lab machines and two laptops were online. The laptops could have made up
the stage count. That is precisely what D16 says not to count on.

Add a fourth lab machine and the same request plans:

```
POST /jobs  ->  200
  Qwen3-8B  36 layers  state=planned
  1 group x 4 stages, boundary 1.261 s
    lab-a  layers  0-4    0.73 GB  (embedding)
    lab-b  layers  4-16   1.26 GB
    lab-c  layers 16-26   1.05 GB
    lab-d  layers 26-36   1.36 GB  (head)
```

## Liveness has to reach the solver

`topology.solve()` has no notion of a node being gone: a `Peer` is capacity, not
presence. It will happily place a pipeline stage on a machine that stopped
answering two minutes ago. Planning against `registry.dispatchable_peers()`
rather than against membership is what prevents that, and it is the reason the
registry exists at all rather than a dict of reports.

## Unmeasured links are unknown, not free

`Plan.slowest_boundary_seconds()` used to skip any link with no measurement,
so a plan built entirely on unmeasured links reported **zero** communication
cost. That is the most dangerous direction to be wrong in: it makes every
compute-to-communication comparison pass.

It now returns infinity, the API reports `slowest_boundary_seconds: null`
rather than a number, and the job carries a warning. There is no default
throughput to fall back on, because Spike 1 found a 2.7x directional difference
between two laptops of the same model in the same building. Hardware does not
predict link quality.

## A bug this found: pinning silently dropped layers

D12 pins the first `k` layers to the submitter. When `k` was **smaller** than
the submitter's memory-weighted share, its share was lowered to `k` and nothing
took up the slack.

A 36-layer Qwen3-8B planned onto 30 layers. Stages read `0-4, 4-14, 14-22,
22-30`, the last six layers were never assigned to anyone, and nothing raised.
The run would have trained a truncated model and produced wrong gradients with
no error anywhere.

It survived because the existing test inspected only the first stage. There is
now a parametrised test asserting the layers tile the model exactly, across four
model sizes and five pin depths, and `solve()` checks the invariant directly
rather than assuming it.

## Two bugs the dashboard found on its first live run

Both were invisible to the test suite and obvious the moment real workers and a
real browser were pointed at the thing.

**A worker that registered and died stayed healthy forever.** The phi detector
returned zero suspicion below five recorded intervals, on the reasoning that
startup is when heartbeats are least regular and eviction is most wrong. True,
but it made "we have not learned this node's rhythm" mean "this node is fine",
with no bound at all: a worker that registers and never beats again never
accumulates intervals, so it never leaves that branch. Four dead workers sat at
phi 0.0 and `dispatchable` for seven minutes, which is exactly the "solver places
a stage on a machine that stopped answering" failure the registry exists to
prevent. Below five samples the detector now judges against the nominal interval
with a wide spread, so silence is evidence even before a rhythm is known.

**And the fix immediately exposed a second one.** `spawn_heartbeat` beat once
straight after `register()`, and registration already counts as a heartbeat. The
first recorded interval was therefore a fraction of a second, which the detector
took for the node's rhythm and used to declare four healthy workers draining
twenty seconds after they joined. The supervisor sleeps first now, and the
nominal interval is a floor rather than a default, so neither half can cause it
alone.

The second bug had been there all along. The first one was hiding it.

**A third, on the reporting path.** The supervisor batched trainer events with
`recv_timeout`, which is a receive deadline, not a send deadline: a step every
half second reset it forever, so nothing was sent until a batch of 64 filled.
Runs still ended correct, because the `done` event carries the whole curve, and
that is precisely why no test caught it. Live, it was half a minute of a
dashboard showing nothing for a job that had been training the whole time.

## The pipeline depth floor, removed

The solver computed `stages_per_group = max(p_min, 4)`, reading D6's "target 4-6
stages per group" as a range. D6's revision after Spike 1 says the opposite in as
many words: **"prefer shorter pipelines, and recover scale through more
data-parallel groups."** Pipeline depth is how a model that does not fit is made
to fit. It is not a way to go faster, and every stage past the first buys a
boundary transfer that Spike 1 measured at 1.78 to 3.99 s against 4.10 s of
compute.

The floor was invisible while every machine in the pool was a 6 GB laptop and
everything interesting needed four of them. A 12 GB card joined, and Qwen3-8B at
nf4 - 4.40 GB, which fits on that card alone - was refused for wanting four
stages from a pool of three.

The same pool now:

| model | precision | size | plan |
|---|---|---|---|
| SmolLM2-135M | bfloat16 | 0.32 GB | 1G x 1P, all 30 layers on the 12 GB card |
| Qwen3-8B | nf4 | 4.40 GB | 1G x 1P, all 36 layers on the 12 GB card |
| Qwen3-8B | bfloat16 | 16.68 GB | 1G x 3P, 19 / 9 / 8 layers |
| Mixtral-8x7B | nf4 | 23.62 GB | refused: the pool offers 21.60 GB |

The three-stage split is the memory weighting doing its job: 19, 9 and 8 layers
against 11.4, 5.1 and 5.1 GB of usable VRAM.

### Three things this exposed underneath it

**A single stage could not satisfy the privacy pin.** D12 keeps layers 0..k on
the submitter's machine, and pinning fewer layers than a stage's share used to
raise `cannot pin only k of n layers with a single stage`. With one stage the
layers never leave any machine, so the pin is satisfied rather than impossible.
Unreachable while the floor stood.

**Surplus from a pin was redistributed round-robin, ignoring capacity.** When the
submitter was pinned to fewer layers than its share, the remainder was handed out
starting at stage 1 and cycling, which reliably overloaded that stage. It is
distributed by capacity now, in one branch that covers both directions rather
than two that covered one each. The floor hid it by leaving more stages to spread
across.

**The stage count ignored the pin.** `_min_stages` answers "how few stages could
hold this model" and cannot answer "how few given that k layers are nailed to the
first one". A pin skews the distribution, so an arrangement that is fine for an
even split can overflow the second stage. `solve` now tries deeper pipelines
rather than giving up on the first refusal, and says in a warning when it had to.

## A naming trap, fixed

`Group.slowest_link_mbps` was megabytes per second, while "mbps" conventionally
means megabits. An 8x error in a scheduler whose whole job is bandwidth. It is
`slowest_link_mb_s` now.

## Endpoints

All under `/api/v1`. Versioned because this is the surface external programs
build against: the Rust worker, and a CLI later.

| | |
|---|---|
| `POST /api/v1/workers/register` | node_id, tier, VRAM, the address peers should dial |
| `POST /api/v1/workers/heartbeat` | liveness, optional VRAM refresh, optional yield |
| `POST /api/v1/workers/link` | measured directional throughput, MB/s, optionally with the port it went over |
| `POST /api/v1/workers/port` | whether one machine can reach another on one port (#34) |
| `GET /api/v1/workers` | health, phi, seconds since heartbeat, unmeasured link count |
| `GET /api/v1/workers/{id}/assignment` | what this worker should run, if anything |
| `DELETE /api/v1/workers/{id}` | remove a worker |
| `POST /api/v1/jobs` | model name plus a verbatim HuggingFace `config.json` |
| `GET /api/v1/jobs`, `GET /api/v1/jobs/{id}` | state, reason, warnings, assignments, progress |
| `POST /api/v1/jobs/{id}/progress` | a worker forwarding its trainer's own JSON lines |
| `POST /api/v1/jobs/{id}/adapter` | one stage's LoRA weights, raw safetensors |
| `GET /api/v1/jobs/{id}/adapter` | the finished adapter, merged; 409 if incomplete |
| `GET /api/v1/jobs/{id}/adapter/config` | `adapter_config.json`, PEFT's schema |
| `GET /api/v1/jobs/{id}/resume` | the checkpoint a recovering job continues from |
| `GET /api/v1/credits`, `/credits/{node}` | D14 balances, verified share separate |
| `GET /api/v1/dispatcher`, `POST /dispatcher/tick` | what the watching loop is doing |

A job is planned from a few kilobytes of JSON. No weights are downloaded to
decide whether it can run at all.

### Running the surface on its own

`daemon/main.py` starts a hivemind DHT and the inference-era API alongside this,
and `docker compose up daemon-bootstrap` reserves a GPU to do it. Neither is
needed to run workers or develop the dashboard:

```
uv run scripts/ops/orchestrator.py --port 8000
```

Same router, same prefix, same state. When exposed beyond loopback,
requests require authentication via bearer tokens, Ed25519 signatures, or operator token.

A heartbeat from an unregistered node returns **409, not 404**: the endpoint is
right, the worker simply has not said what it is, and the fix is to register.

## The worker joins by itself

`dscp-worker agent` registers, heartbeats on a background thread, then polls for
an assignment and launches the trainer against it.

```
DSCP_ORCHESTRATOR=http://orchestrator:8000 DSCP_NODE_ID=lab-3 DSCP_TIER=1 dscp-worker agent
```

Polled rather than pushed: a worker knows when it is ready to ask, and the
orchestrator does not hold a connection open to every laptop on campus.

## Running is observed, not driven

Nothing dispatches. A job becomes `running` because a worker forwarded its
trainer's output, and a plan nobody picks up stays `planned` forever. Calling it
running at plan time would be the orchestrator reporting its own intent as fact.

The trainer already writes one JSON object per line to stdout, because the
supervisor has to follow it anyway. `dscp-worker` now reads that pipe on a
dedicated thread and POSTs the lines onward in batches, verbatim. Reshaping them
would mean the supervisor had to understand them, and it does not.

Four things this design turns on:

**The reporter is `node_id`, checked against the plan.** The stage index inside
an event cannot identify anyone: a job with several data-parallel groups has
several stages numbered zero, on different machines, doing different work.

**Reading is never allowed to block on the network.** A pipe that is not drained
fills, and a full pipe blocks the trainer inside `print`. Reporting happens on
its own thread so a stalled orchestrator cannot stall a training run.

**A lost batch costs resolution, not correctness.** The trainer's final `done`
event carries the whole loss curve at full precision, so a run that dropped
batches still ends with a complete one. That is why a failed POST is logged and
the run continues.

**The curve is thinned, never cropped.** A loss curve is most interesting where
it falls fastest, which is at the start, so a recent-window buffer would discard
exactly the interesting part. `LossSeries` doubles its stride instead: a run of
any length costs the same memory and still looks like itself.

A job is `done` only when **every** stage says so. The stage holding the head
finishes while the others are still flushing gradients, and settling there would
settle before the work was done. Failure is terminal in the other direction: a
`done` arriving after another stage errored must not walk a failed job back to
complete. And a terminal job stops being handed out, which is what stops a
worker relaunching the same stage on every poll.
`assigned: false` is the normal answer and is not an error.

**Tier is declared, never detected.** Whether a machine is departmental
infrastructure or a student's laptop is an administrative fact (D16). Inferring
it from hardware would put somebody's gaming laptop in the anchor set that jobs
are admitted against.

Three things the worker reports because the orchestrator cannot work them out:

- **Free VRAM, not total.** A lab machine with someone logged in has less to
  offer than its spec sheet says, and D18's guard depends on that being honest.
- **The address peers should dial**, taken from the routing table rather than
  from the HTTP connection. A worker behind NAT sees a different source address
  than the one its peers on the LAN must use.
- **Yielding.** D18's guard firing is a decision that machine made, and D13 is
  explicit that it must be told rather than inferred from silence.

`tflops` is left at zero rather than guessed. The solver weights placement by
capability, and an invented number corrupts a plan more quietly than a missing
one.

### Blocking, not async

The supervisor is otherwise plain `std::net`, and one heartbeat every thirty
seconds does not justify a second concurrency model beside it. The loop runs on
a `std::thread` with a blocking client. Adding `reqwest` with `rustls` took the
binary from 512 KB to **2.4 MB**, which is real but is noise against the 11 GB
embedded Python runtime it supervises.

### Two ports, and they are not interchangeable

`47610` is the loopback socket between the supervisor and the Python child it
supervises. `47600` is the data plane, and the one Spike 1's scoped firewall
rules actually open. Registering the wrong one advertises an address no peer can
reach, and it surfaces as a connection timeout at the far end of a job rather
than at registration. The first end-to-end run advertised 47610.

### Who listens is decided centrally, per link

Which half of the model a node holds and which end of the TCP connection it is
are separate questions, and conflating them cost a real run.

Every adjacent pair of stages gets one connection, and for each the **Tier 1
machine answers and the other dials**. A lab machine has a stable address and
rules an administrator can change; a volunteer laptop sits behind a firewall
nobody administers. The orchestrator decides, so no worker has to guess.

An earlier version pointed every stage at a single anchor. That is right for two
stages and wrong for more: stage 3 would have dialled stage 0, which is not its
neighbour. Each stage now gets its actual `upstream` and `downstream`:

```
stage 0/4  lab-1     layers [0:8]    up=none              down=listen:47600
stage 1/4  lab-2     layers [8:16]   up=dial :47600       down=listen:47601
stage 2/4  lab-3     layers [16:24]  up=dial :47601       down=listen:47602
stage 3/4  lab-real  layers [24:30]  up=dial :47602       down=none
```

Link `j` listens on `base + j`, so a node holding two links does not try to bind
one port twice. **A group of P stages needs P-1 consecutive ports reachable** on
whichever machines answer, which is a firewall requirement worth stating: Spike
1's scoped rules opened one port, not a range.

## The trainer

`worker/trainer.py` runs one stage. The supervisor launches it with the
assignment translated into flags:

```
trainer.py --job-id J --stage-idx 3 --total-stages 4 \
    --model-dir DIR --layer-start 24 --layer-end 30 \
    --upstream-dial 192.168.10.12:47602
```

It is the spike code promoted, not rewritten: the same profiler, boundary
contract, wire format and 1F1B schedule the spikes validated. A two-stage run
reproduces the Spike 6 single-process baseline to **`0.000e+00`**, and three
stages produce exactly the schedules `stage_schedule` predicts:

```
stage 0:  F0 F1 F2 B0 B1 B2     peak in flight 3
stage 1:  F0 F1 B0 F2 B1 B2     peak in flight 2
stage 2:  F0 B0 F1 B1 F2 B2     peak in flight 1
```

Progress is one JSON object per line on stdout, so the supervisor follows it
without parsing prose; human notes go to stderr so the two never interleave.

```json
{"event": "step", "stage": 1, "step": 7, "ms": 1233.9, "vram_mb": 0.0, "loss": 0.836397}
```

The per-step `loss` is rounded for reading. The `done` event carries full
precision, because that is what gets compared against a reference curve and six
decimals cannot tell an exact reproduction from a near one.

Only the ends load data: the first stage embeds it, the last scores it. Middle
stages never see tokens at all, which is D12 falling out of the structure rather
than being enforced.

## What is left

Earlier roadmap items (dispatch in `daemon/scheduler/dispatcher.py`, bearer and Ed25519 auth in `daemon/api/auth.py`, credit ledger and settlement in `daemon/accounting/`, SQLite persistence in `daemon/store/sqlite.py`, and worker client calls in `worker/src/client.rs`) are now built.
Batch sampling and challenge round trips for activation commitments remain to be wired.


## The dashboard

`dashboard/` is a Next.js app pointed at `NEXT_PUBLIC_DAEMON_URL` and reading
`/api/v1`. Eight pages: the desk, the fleet, jobs, the ledger, me, runs, chat and join.

```
uv run scripts/ops/orchestrator.py &
cd dashboard && npm install && npm run dev
```

The inference-era components are gone. They read a different set of endpoints on
the same daemon, none of them under `/api/v1`, so a page carrying both would
always have half of itself unreachable depending on which surface is running.

### The design system

Named **THE ARRAY**, and written down in `app/globals.css` rather than spread
through components. The idea it is built on is the project's own thesis: no
single card in the department can hold a model worth fine-tuning, and the pool
can. Everything on the surface serves making that arrangement visible.

**Dark is the default**, which is the opposite of a document. This is a machine
room readout watched on a lab monitor beside a terminal, and every figure on it
is live. Light is **authored separately**, not flipped: the signal has to darken
to stay readable on a pale ground and the sodium has to deepen or it turns into
highlighter.

**One motif, three places.** A model is a range of layers, cut into pieces and
handed out. That picture is the `.span` bar, and it draws the job plan, the pool
by machine, and the share of credit each node earned. A VRAM gauge is the same
picture applied to a card's memory. Free is drawn cold and held is drawn warm, so
a machine's state is legible before any number is read.

**Every number is monospaced and tabular.** Node ids, layer ranges, ports and
balances all line up in columns that update twice a second, and a proportional
face makes a table of them jitter.

An earlier version punched hairline cells across each bar, like a rack of
populated slots. It was removed: at 8px it read as the segment boundaries
themselves, which is the one thing the bar exists to show. Decoration that
competes with the content it decorates is not a style, it is a bug.

Two more details worth keeping. The VRAM bar fills with what is **free**,
matching the number beside it, because free is what the planner sizes against
and a used-fill makes a busy machine look like a full one. And a job with several
data-parallel groups draws one line per group: they train on different data and
each computes its own loss, so a merged series would zigzag between two curves
that are both fine.

### One thing the pages must not do

**Headline capacity counts dispatchable machines only.** The fleet page briefly
totalled every card that had ever registered and called it "what a job may be
planned onto". Four of those machines were at phi 16.7 and draining, so the
number promised hardware the planner would refuse to use. A dashboard that
overstates capacity is worse than one that shows nothing.

## What survives a restart, and what must not

Jobs, their curves and their credits are written to SQLite as they change.
**Workers are not, and that is not an omission.** A worker row is a claim about
the present, and a database is the one thing that cannot check it: restoring one
would assert that a machine is online when nothing has heard from it since before
the restart. A real worker re-establishes itself in one heartbeat interval.

The consequence worth stating plainly: **an orchestrator restart does not kill a
running job.** The data plane is peer to peer, so stages hold sockets to each
other and only *report* here. A run genuinely continues across the restart, and
its next progress POST lands on a job that remembers it. If the workers really
did die alongside the orchestrator, the dispatcher notices the silence and fails
the job with a reason rather than leaving it `running` forever.

Storage is optional. Without a database path everything behaves exactly as
before and nothing outlives the process, which is the right shape for tests and
for a deliberately ephemeral run.

    uv run scripts/ops/orchestrator.py --db data/orchestrator.db   # the default
    uv run scripts/ops/orchestrator.py --db :memory:               # keep nothing

## The dispatcher

Planning used to happen once, at submission, against whoever was online that
second, and nothing ever looked at a job again. Two things followed, both bad: a
job admitted on Tier 1 but planned onto a thin pool kept its thin plan after ten
laptops joined, and a job whose stage died stayed `running` forever, because
`running` was only ever set by a report arriving and nothing watched for one that
did not.

The loop does three things.

**It plans what can now be planned.** A job D16 admitted against Tier 1 is
re-planned as the pool grows. Not queuing in hope, which D16 forbids: the job was
already proved to fit the anchor set, and the wider pool is acceleration.

**It re-plans a job that lost a worker before anyone picked it up.** Safe exactly
while no assignment has been fetched. Once one has, the plan is binding: that
worker is already loading weights, which is a cold minute of reporting nothing,
and re-planning from under it would leave it computing layers that nobody will
send activations to. The handout is recorded for precisely this reason.

**It recovers a job that lost a machine, if it can.** D13 puts recovery ahead of
detection, and the reason is worth restating: a replacement has to page in a
weight shard either way, so detecting in two seconds rather than ten changes
nothing. What matters is that the work already done survives.

A running job whose machine stops answering is re-planned onto whoever is left
and **resumed from the last checkpoint every stage reached**. A closed laptop lid
costs the steps since that checkpoint rather than the whole run, which is the
difference between a pool of student laptops being usable and being a lottery.

It refuses to recover without a checkpoint every stage reached. Re-planning
without one would restart from step zero under a job that says it has been
training for an hour, which is worse than failing, because the failure is at
least visible. It also refuses when the re-plan lands on the same machines,
including the quiet one: nothing has changed, so restarting would lose the same
steps again, and again. Recoveries are capped at three, because a pool that keeps
losing machines is telling you something and a job that restarts forever burns
GPUs making the same small progress over and over.

The resume point is the **lowest** step any stage checkpointed at, not the
highest. Stages checkpoint independently, so at any instant one may be a step
ahead of the others, and resuming from the highest would replay the rest from a
point they never reached.

It does not dispatch in the push sense. Workers poll (D9), so the loop shapes
what a poll will find rather than sending anything anywhere.

## Credits (D14)

D14 is a decision about incentives before it is one about arithmetic. A node that
joins a group and leaves mid-step has **negative** value: it stalled everyone
else in its group and forced a recovery. Per-second accrual pays exactly that.

So accrual is per unit of finished work, metered in FLOPs rather than
GPU-seconds, because a 4090-second and a 3060-second are not the same good. For a
stage holding `L` layers over `T` tokens, one step is `6 x params(L) x T`, the
usual 2ND forward plus 4ND backward. Parameters come from the plan that sized
them; tokens come from the trainer, which is the only thing that knows its own
batch size and microbatch count and now says so in its `ready` event. Nothing is
inferred from wall clock. One credit is one PFLOP of finished work.

**What "verified" means here, precisely.** D14 requires verification within a
tolerance rather than by hashing, because Spike 2b measured honest peers on
different CPUs producing float32 gradients differing by up to 1.49e-08, so
hashing would flag every heterogeneous node as a cheat.
That comparison needs the same microbatch computed twice.
`daemon/accounting/commit.py` implements TOPLOC-style commitments to boundary activations (prover element count, tensor L2 norm, and top-k values and indices) and verifies them against a recomputed tensor within `tolerance.py` calibrated bounds, while batch sampling and challenge round trips remain to be wired.

What can be checked today is corroboration inside a pipeline group. Stages of one
group run in lockstep, so their step counts have to agree; a stage is credited for
the **median** of its group and marked verified only when its own claim matches
it. A stage claiming a hundred steps beside peers that ran twenty-four is paid for
twenty-four and marked unverified. The median rather than the minimum, so one
crashed stage does not zero the earnings of the three that ran to the end beside
it. That is a real check on a real lie, and it is not the same thing as verifying
the arithmetic, so every entry says which it is and balances report verified
credit as its own column.

A failed run still settles for the steps it finished. D14 meters completed
micro-batches, and twenty of twenty-four is twenty steps of real work however the
run ended.


## What recovery is, and what it is not

This is a **restart with a replacement**, not the live re-stitch D13 imagines,
and the difference is worth being precise about because the gap is where the
next work is.

**Every stage restarts, not just the replaced one.** A group's TCP links are
established at launch and the topology is fixed for the run, so a new machine
cannot be spliced into a live pipeline. Replacing one stage therefore restarts
all of them from the checkpoint. D13's warm standby, with its shard already
paged in and the client replaying cached activations into it, would restart only
the missing stage. That is a real improvement and it is not built.

**The checkpoint carries optimiser state, in a second file (#23).** It used to
carry LoRA weights alone, so Adam's moments were left behind and a resumed run's
trajectory differed from an uninterrupted one while they rebuilt: measured on
SmolLM2-135M at nf4, three steps after a resume the loss was 1.941 against 1.899
for the run that was never interrupted.

A second file rather than more keys in the first, because the adapter is the
artefact and PEFT's key convention is what makes it loadable by anyone who was
not us - optimiser tensors in it would be carried into what a student downloads.
The moments are keyed by module path, like the adapter's, so a replacement
machine that now holds layers 20 to 30 reads exactly its own; an index into the
previous run's parameter list would mean nothing to it. The step count travels
with them, because Adam's bias correction depends on it and restoring moments
without it corrects by the wrong amount.

Best effort throughout: a job checkpointed before this existed, or a stage that
died between the two writes, still resumes from the right weights and simply
starts Adam at zero. Refusing the whole recovery over the optional half would
turn a recoverable job into a failed one to protect a head start.

**The corpus resumes where it stopped (#23).** The training loop indexes by its
own step, which is 0 on a replacement machine however far the job had got, so
the position is baked into the batches at build time. Without it a job recovered
at step 400 retrained the first 400 steps' data - not a resume, an epoch nobody
asked for. Invisible against the hardcoded corpus, which is why it survived
until there was a real one.

**Checkpointing costs a write every N steps** on each stage. Longer and a lost
machine costs more, shorter and every stage stops to upload a file. N is 20 on a
first launch and for any job with an outer sync (its checkpoint rides the sync).
A job without one is sized when it is planned again (T14b): Daly's
`sqrt(2 x cost x MTBF)`, the cost being the slowest stage's checkpoint over its
measured uplink and the MTBF the group's expected time between departures by
tier, rounded to 20 x 2^k steps. The coordinator chooses one N per launch and
sends it in every assignment, because the store keeps only two shards a stage:
stages on different intervals could hold no step in common. A shard written
after step s resumes at s + 1 (T18).

## Loading the artefact

Adapters are written and read in PEFT's key convention, so the pair a job
produces loads anywhere:

```python
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-1.7B")
model = PeftModel.from_pretrained(base, "./adapter")
```

That convention is also what makes recovery work at all: a checkpoint is the
whole model's adapter, keyed by layer, so the machine that takes over a dead
node's range reads exactly the same file the node itself would have.

### Why `/resume` is a different endpoint from `/adapter`

They look like the same bytes and they are not the same question, which is why
one of them has to be frozen.

`/adapter` is the artefact: assembled on demand from the shards of whichever
stages are running now, and refused if that set has a hole in it. `/resume` is
the checkpoint: one merged file written at the moment a job was recovered.

Sharing an endpoint does not work, and the way it fails is instructive. A
replacement asking `/adapter` for its checkpoint is itself one of the current
stages, and it has uploaded nothing, so the set is by definition incomplete and
the answer is always 409. Worse, the shards from the machine that went away may
not line up with the new split, so merging them would collide on a layer. The
resume point is therefore frozen **before** anything moves, and the shards are
cleared behind it.

Found live: a replacement fetched its checkpoint, got a 409, logged
`starting fresh`, and quietly retrained a job the orchestrator had already
resumed at step 59.

## Anchor placement, and the schedule joining the plan (2026-08-25)

Two changes the Golden Run forced. Both are written up with their evidence in
[`../spikes/GOLDEN_RUN.md`](../spikes/GOLDEN_RUN.md).

### `_order_by_link` now ranks anchor placement above throughput

`_link_owners` hands a boundary to a Tier 1 machine when one is adjacent. Correct, but adjacency
was the only thing deciding it, and nothing put the anchor where it *is* adjacent to the most
boundaries. An anchor at stage 0 of a three-stage pipeline answers one boundary and leaves the
other joining two volunteer laptops - the exact case D16 exists to prevent.

The score is now `(-volunteer_boundaries, min_hop)`: fewest volunteer-to-volunteer boundaries
first, maximin measured throughput to break ties. A fast link nobody can open is worth nothing.

Deliberately a preference and not a precondition. With more volunteers than interior positions
some boundary must still join two of them, and `test_an_unavoidable_volunteer_boundary_is_still_allowed`
pins that it is allowed rather than refused.

### `steps` and `microbatches` belong to the job

They used to be trainer defaults the supervisor never overrode, so every job ran 24 steps at one
micro-batch no matter what was planned. With one micro-batch a P-stage pipeline is P GPUs doing
the work of one: `stage_schedule` degenerates and each stage waits for the one before it.

They could not be per-machine environment variables. `stage_schedule` is built from
`microbatches`, so two stages that disagree deadlock, each waiting for a send the other will
never make. They are now submitted once, stored, planned, carried in the `Assignment`, and passed
to every stage from that single source. The worker defaults them on deserialisation, so an
orchestrator too old to send them still produces the runnable single-micro-batch job it did
before.

## Sizing a job by what training costs, not by what the weights weigh (2026-08-26)

`bytes_required` was weights plus a KV-cache proxy, and modelled no training memory at all. It
came out 42% under on a measured run. `ModelProfile` now carries two more terms, both filled in
by `profile_config` and both left at zero for a profile built by hand in a test:

    activation_bytes_per_token   per layer, per token of one micro-batch
    logit_bytes_per_token        last stage only

and `_assign_layers` charges

    layers x activation_bytes_per_token x tokens x in_flight     in_flight = P - i
    logit_bytes_per_token x tokens                               last stage only

`tokens` is `batch x seq_len`, which is why `batch` joined the job: `seq_len` was already there
and the planner already sized against it, but the trainer ran at its own default of 256 and the
two never agreed about the one number activation memory scales with. Both now come from the plan.

`in_flight = P - i` is 1F1B's memory bound, and it is the reason the first stage is the expensive
one: it holds a micro-batch for every stage downstream of it until the backward pass comes back.

The logit term comes off capacity before layers are dealt, like the vocabulary, because it is
fixed for a stage's position rather than proportional to its layers. It is also large enough to
matter on its own - `tokens x vocab x compute_bytes x 2` is 0.61 MB per token on Qwen3-4B against
0.16 for an entire layer - and it is what makes the last stage the expensive end rather than an
interchangeable one.

Coefficients are measured, not derived, on one architecture. See
[`../spikes/GOLDEN_RUN.md`](../spikes/GOLDEN_RUN.md).
