# Roadmap: five milestones, and the four decisions that were blocking them

Written 2026-08-30, after v0.2.0 closed. **All four decisions were answered the same day**; each
section below records what was chosen and what it costs.

> **2026-09-03.** D21 was added after this was written and changed what "done" means: the
> milestones below are about the pool running at all, and D21 is about the two workloads it runs.
> The first of those - from-scratch pre-training - now works end to end on three GPUs
> (`docs/RESUME.md`), and getting there cost eighteen defects that only a live run could find.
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
> had to be taught that deliberate silence is not death. See `docs/RESUME.md`; three defects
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
