# Adjudicating an outside architecture review

An external agent was given the same requirement - 10-20 student machines, five hours a day, a run
that spans days - and produced its own architecture ("Distributed Campus Compute Architecture: 30B
Fine-Tuning Under Extreme Churn & Zero-Node Hibernation").
This document goes through it claim by claim and says what we take, what we take with a change,
what we defer, and what we reject, with the measurement or the decision behind each verdict.

Written 2026-09-07.
Status: **adjudication**. It changes `ELASTIC_PARTICIPATION.md` and `ROADMAP.md`, and it proposes
decisions rather than making them. `DECISIONS.md` remains the authority.

Read `design/ELASTIC_PARTICIPATION.md` first: it is our own research on the same requirement, and
this document is written against it.

---

## The headline: it found something we missed, and it is the biggest thing in the requirement

Our research treated the requirement as **churn** - people joining and leaving during the day.
The external review treats it as **churn plus hibernation**, and separates the two:

> For the subsequent 19 hours, **zero worker nodes remain online**.

That reframing is worth the whole document.
Our arithmetic said a 21% duty cycle stretches a three-day model to roughly fifteen calendar days.
What we did not then ask is what the *other* 79% does to a job that is still nominally running.
**Nineteen hours is the bigger window, and it happens every single day.**

Elastic membership - Phase 1, the work in flight - solves the five-hour window.
It does nothing for the nineteen-hour one.
A run that cannot survive an empty pool overnight never reaches day two, and every mechanism for
growing and shrinking during the day is then decoration on a job that dies at 5 pm.

**Verdict: adopt, and promote it above everything else in the plan.**

---

## Verdicts in one table

| # | Their proposal | Verdict | Why |
|---|---|---|---|
| 1 | Zero-node hibernation state machine (`DRAINING`/`HIBERNATING`/`RESUMING`) | **Adopt** | The 19-hour window is bigger than the 5-hour one, and nothing today survives it |
| 2 | Correlated-departure detection (mass exit is not N crashes) | **Adopt** | Cheap, and it is the signal that separates hibernation from failure |
| 3 | OS power hooks (D-Bus `PrepareForSleep`, `WM_POWERBROADCAST`) | **Adopt** | An explicit "I am going" beats inferring it, and D18 already has a yield path to reuse |
| 4 | Persist 8-bit optimiser state as quantised buffers, not dequantised | **Adopt, and it is worse than they thought** | It is not saved at all for pre-training or for `adamw8bit`, silently - see §3 |
| 5 | Persist RNG state for bit-exact resumption | **Adopt with change** | Worth doing; "0.0000 loss divergence" is not achievable and should not be the acceptance test |
| 6 | Self-describing checkpoint manifest | **Adopt** | Same conclusion our §5.4 reached independently |
| 7 | Three-tier staleness defence (hard cutoff, damping, cosine gating) | **Adopt with change** | Matches the chosen policy, but it depends on outer momentum, which we measured at zero - see §5 |
| 8 | Warmup-Stable-Decay learning rate | **Adopt** | Confirmed: `lr_schedule` is warmup then cosine over `args.steps`, and under churn that total is not knowable |
| 9 | Survival-probability-aware placement (Oort) | **Adopt with change** | The idea is right; the stated formula adds seconds to nats |
| 10 | Ed25519 device key in an OS keystore, challenge-response resume | **Adopt with change** | Right mechanism, wrong hierarchy: the key is the identity, the fingerprint is a hint - see §6 |
| 11 | Cross-platform hardware fingerprint | **Adopt** | Answers open question 1 concretely |
| 12 | Fuzzy 70%-match hardware drift tolerance | **Reject as specified** | A 70% match must not transfer a credit balance; the key already answers this exactly |
| 13 | `MAX_OVERDRAFT` / credit UI details | **Already done** | D22 shipped 2026-09-07; the floor is 50 credits, measured |
| 14 | Bilateral local expansion via host-RAM shadow caches | **Defer, and scope it** | Valid for LoRA only, and node-c has 7 GB of RAM behind a 12 GB card - see §4 |
| 15 | Step-boundary quiescence for a pipeline join | **Adopt as a rule** | The autograd hazard is real; the rule is free even if we never build 14 |
| 16 | 64-byte `TensorFrame` wire protocol | **Reject for now** | We have `!QBI` with a CRC, measured 33.3% better than JSON; the bottleneck is the sync, not the boundary |
| 17 | BBR, `TCP_NODELAY`, `TCP_QUICKACK`, 8-16 MB socket buffers | **Adopt the cheap half** | `TCP_NODELAY` yes; BBR is a measurement, not a default |
| 18 | Tier-1 seeded BitTorrent/BLAKE3 checkpoint swarm | **Defer, workload-scoped** | Unnecessary for LoRA (2.5 min), real for pre-training (25-50 min) - see §7 |
| 19 | Next.js + Tailwind + shadcn participant portal | **Adopt** | This is the frontend we owe the requirement |
| 20 | Rust Axum SSE gateway beside the Python daemon | **Reject for now** | A third language for a load we have not measured |
| 21 | Prisma + a relational service database | **Reject for now** | SQLite and one coordinator is a decision already taken |
| 22 | One-click pairing code (`GPU-7X2K`) | **Adopt** | The best single idea in their §6, and it makes device identity usable by a student |
| 23 | 30B as the headline workload | **Already decided, D21** | LoRA at 7-40B is workload 2; their VRAM arithmetic agrees with ours |
| 24 | "160 ms activation transfer over 1 Gbps" | **Reject the premise** | We measured 9.8-26.6 MB/s on this campus, not 125 - see §2 |
| 25 | "~30 MB LoRA adapter, 0.24 s, 98.6% efficiency" | **Reject the arithmetic** | 200 MB at r=16 all-linear, which Decision 4 made the default - see §2 |

---

## 2. The two numbers the whole performance argument rests on, and both are wrong

Their executive summary derives its efficiency claim from two figures.
Both are checkable against measurements this project already holds, and both are optimistic by
roughly an order of magnitude *in combination*.

**The link is not 1 Gbps.**
Spike 1 measured this campus: **26.6 MB/s in one direction and 9.84 MB/s in the other between two
laptops in the same building**, a 2.7x asymmetry, and the better-specified radio was the slower
uploader.
That is 67-213 Mbps against their assumed 1000.
D6 was revised for exactly this reason and now targets 4-6 pipeline stages instead of 10.

Their own document contradicts itself here: the memory-tier table in §2.1 prices a network peer at
**10-25 MB/s over Wi-Fi 6**, which is our measurement, while the executive summary prices the same
hop at 125 MB/s. Both cannot describe the same link.

Recomputing their activation transfer with our number:

| | their figure | at 26.6 MB/s | at 9.8 MB/s |
|---|---|---|---|
| 20.97 MB activation (H=5120, S=2048, B=1) | 168 ms | **788 ms** | **2,140 ms** |

Against the ~2,000 ms of compute they assume, the margin goes from "hidden cleanly" to between
2.5x and **1.07x**. That is not a comfortable pipeline; it is the same finding Spike 1 already
forced into D6, arrived at again.

**The adapter is not 30 MB.**
Decision 4 (2026-08-30) made **all-linear LoRA the default**, discovered by module type, because
QLoRA's own conclusion is that all-linear is required to match full fine-tuning.
At `r=16` on a 32B-class model (64 layers, `h=5120`, `ffn=13824`) that is **100.1 M trainable
parameters, 200 MB in bfloat16** - not 30 MB. Their figure is roughly the old `q_proj`/`v_proj`
at `r=8` configuration that Decision 4 replaced.

Compounding the two:

| one group, one direction, per outer step | their figure | at 26.6 MB/s | at 9.8 MB/s |
|---|---|---|---|
| adapter exchange | 0.24 s | **7.5 s** | **20.4 s** |

Their "> 98.6% training efficiency" therefore does not follow.
At `sync_every 50` and 2 s/step, an interval is 100 s of compute against 15-41 s of exchange for
**one** group, and the orchestrator does not serve groups in parallel today - we measured it
**unreachable for one to two minutes during every outer step** on a two-group 362M run.

**This does not sink their architecture. It sinks the claim that bandwidth is a solved problem in
it**, and it moves int8 pseudo-gradients (our Phase 7, their absent) from "nice" to "load-bearing".

---

## 3. Where their serialization section is exactly right

This is the strongest technical section in their document and it names a gap we had not.

> For 8-bit AdamW (`bitsandbytes`), moments are **never** dequantized to FP32 and requantized on
> load (which accumulates quantization drift). The raw `uint8` quantized state buffers (`state1`,
> `state2`), per-block FP32 `absmax`, dynamic quantile codebook (`qmap`), and scalar `step` are
> persisted directly.

`--optimizer adamw8bit` is D21's default for anything large - it is the difference between a 2B run
fitting the pool and not - and it is **refused rather than silently downgraded**, so a run that
asked for it has bitsandbytes state and nothing else.

**They are right, and the situation is worse than they assumed.** They assumed the state is saved
and merely round-tripped badly. Traced on 2026-09-07, it is not saved:

- `save_optimizer` skips every module that is not a `LoRALinear`, and under `--mode pretrain` there
  are none, so **a pre-training job writes no optimiser state at all**.
- It then looks for exactly `exp_avg` and `exp_avg_sq`, which bitsandbytes does not use, so
  **`adamw8bit` writes nothing in either mode**.
- An empty save returns `(0, 0)` and reports `optimizer_tensors=0`. Nothing treats that as wrong.

Optimiser state therefore survives a resume in exactly one configuration: `torch.optim.AdamW` over
LoRA adapters. The 1000-step pre-training run that recovered from a real hardware death at step 399
and which this project recorded as a successful recovery **resumed with a fresh optimiser**.

This is the most valuable thing the outside review produced, and it produced it by asking a
question about a component rather than by reading it.

Their second point is the one that matters for elasticity:

> Keys are mapped to canonical parameter paths ... rather than internal indices, permitting dynamic
> re-slicing across differing stage counts on Day 2

That is the same requirement as our §5.4 self-describing checkpoint, applied to the optimiser
rather than the weights, and we had not stated it. A checkpoint whose optimiser state is addressed
by *position in a parameter list* cannot be reloaded onto a different stage split, which is
precisely what a returning device on day 4 needs.

**Where to disagree: the acceptance test.**
They ask for "**0.0000 loss divergence** against an uninterrupted run".
Spike 8 measured CPU against CUDA diverging **144x more** than CPU against CPU, and Spike 2b
measured 1.49e-08 across AMD and Intel on a bit-exact-by-construction boundary test.
A resumed run lands on a different mix of machines by design. Demanding bit-exactness across a
resume is demanding that the pool be homogeneous, which is the opposite of the requirement.

The right acceptance test is the one D14's verification already uses: **resume within the
calibrated tolerance, and hold held-out loss against a control run**. State-completeness is
testable exactly (every tensor written is read back), and it is the part that is actually broken.

---

## 4. Elastic pipeline re-slicing: right hazard, wrong machine

Their §2 proposes that when an interior pipeline stage dies, its neighbours absorb its layers from
a **host-RAM shadow cache** in 62-125 ms, with no network transfer.

**The hazard they identify is real and the rule that follows is free.**
In 1F1B, stage `k` holds up to `P-1-k` in-flight autograd graphs; moving parameters underneath
them faults. Their answer - only ever cut over at a step boundary when in-flight microbatches have
drained - is correct and costs nothing to adopt as a rule, whether or not we build the mechanism.
It is the same reasoning that put admission at an outer-sync boundary in D17.

**Three reasons the mechanism itself is deferred.**

*It assumes frozen weights, so it covers one of two workloads.* Their §2.1 says so explicitly:
"Base model weights are frozen under LoRA (D2)". Under `--mode pretrain` (D21 workload 1) the
departed stage's weights have been changing since the last outer sync, so a neighbour's cached copy
is stale by up to a whole interval and absorbing it silently reverts those layers.

*The memory does not exist on this pool.* The tier table assumes a machine can hold its neighbours'
layers in pinned host RAM. **node-c is 7 GB of RAM behind a 12 GB card**, and it is also the
orchestrator; the streaming rule in `reference/GOTCHAS.md` exists because holding one model there
took the pool down. Holding a neighbour's slice as well is not available.

*It is elasticity for the axis D17 says is immutable.* D17: pipeline groups are immutable for the
life of a run; growth happens by adding data-parallel groups. Their §2 is a well-argued case for
revisiting that - and revisiting a locked decision is a decision, not a task.

**Verdict: adopt the quiescence rule now, record the hot-patch as a candidate revision to D17, and
require a memory measurement on a Tier 1 machine before it is considered.**

---

## 5. The staleness machinery needs a number this project measured at zero

Their §3 is the closest match to the policy already chosen for DSCP: merge a late update inside a
staleness bound, re-seed beyond it. Their version is concrete where ours was not - hard cutoff at
`s_max = 4`, polynomial damping `w(s) = (1+s)^-0.8`, cosine gating against the outer momentum, and
momentum-guided initialisation of a returning worker from `theta - eta*mu*m`.

**Every one of those except the hard cutoff is a function of the outer momentum `m_t`.**

D6 records what we measured: **the paper's outer momentum of 0.9 was consistently worse than plain
averaging, and the default is now 0.** Degradation was monotone in the momentum (0.0 -> 0.0876,
0.9 -> 0.1811) and plain averaging won at every sync interval and every run length tried.

With `mu = 0` the momentum buffer is the zero vector, and `cos(phi) = <D, m> / (||D|| ||m||)` is
undefined, not merely uninformative. Their §3.2 cannot be built on this configuration at all.

D6 is also explicit that this measurement was **one synthetic, data-limited problem**, and that the
likely mechanism - groups converging to different optima so the pseudo-gradient is dominated by
disagreement - does not apply to pre-training on effectively unlimited data. We now have exactly
that setting: 127M tokens of FineWeb-Edu, a 362M model from scratch, two groups.

**So this becomes an experiment before it becomes a design.**
Re-measure outer momentum on the real pre-training run. If it is still worse at `mu > 0`, their
§3.2 needs replacing with something that does not reference a momentum vector - the hard cutoff
and the damping survive on their own, and the direction test would have to be taken against the
mean of recent pseudo-gradients instead.

**Their EMA normalisation needs the same care.** Replacing `m_t = beta*m_{t-1} + D_t` with
`m_t = beta*m_{t-1} + (1-beta)*D_t` scales the outer update by `(1-beta)`, a factor of 10 at
`beta = 0.9`. It is a reasonable variance control under a varying `G` and it is **not** a
drop-in: the outer learning rate has to move with it or the run silently takes ten times smaller
steps.

**And one claim to reverse.** They require:

> Whenever a worker receives new outer weights, its local inner AdamW first and second moments
> **must be zeroed**.

As stated that is every outer step, which is not what DiLoCo does and would discard the inner
optimiser state on every sync - the state that took `sync_every` steps to build. Scope it to the
case that motivates it: **zero the inner moments when a worker is re-seeded from weights it did not
produce** (a return past `s_max`, a replacement, a rollback), never on an ordinary sync.

---

## 6. Identity: right mechanism, inverted hierarchy

Their §4 proposes a canonical SHA-256 hardware fingerprint as the identity, an Ed25519 keypair for
authentication, and a fuzzy 70%-weighted component match so a student who adds an eGPU keeps their
balance.

**The keypair is the identity. The fingerprint is a hint.**
A fingerprint is a *claim about* a machine that the machine itself computes and sends; anything a
worker can compute, a worker can lie about. A private key in the OS keystore is the only part of
that scheme that cannot be forged by the thing being identified. The correct hierarchy is:

- **identity** = the Ed25519 public key, generated once, never leaving the device;
- **fingerprint** = metadata bound *to* that key at enrolment, used for Sybil resistance
  ("this looks like a machine we already know under a different key") and for operator display;
- **credits and history** = attached to the key, never to the fingerprint.

With that ordering their fuzzy match stops being a security hole and becomes what it should be: a
hint to an operator that two records are probably the same laptop. As specified - a 70% component
match automatically updating the primary record - it is a way to inherit somebody else's balance by
matching three of five attributes, and it is not needed, because the device that changed its GPU
still holds the key that proves who it is.

The literature they and we both cite agrees on the defence that works: **reputation weighted by
accumulated verified contribution**, so a fresh identity carries little weight. D14 already meters
verified work and #33 already commits to it.

**Their pairing code is the best idea in the document.**
`POST /pair/initiate` returns a short code, the worker prints `GPU-7X2K`, the student types it into
the portal, and the device is bound to them. It turns "device identity" from an operator concept
into something a student does in ten seconds, and it fits the enrolment secret we already have.

---

## 7. The 10 AM stampede is real, and it is workload-scoped

Their claim: 20 nodes fetching a 16 GB base model unicast is 320 GB and 43 minutes.

Two corrections, then agreement.

*Base weights do not come from the orchestrator.* Workers fetch and verify their own weights under
a cap (#30), from Hugging Face or from the campus mirror (#34), and D15 caps the local model cache
so they stay on disk between sessions. The base model is a first-day cost, not a daily one.

*What is fetched daily is the checkpoint*, and its size is the workload's, not the base model's:

| daily rehydration, 20 nodes, from one orchestrator at 26.6 MB/s | |
|---|---|
| LoRA adapter, r=16 all-linear on a 32B base (200 MB) | **2.5 min** |
| pre-training weights, 1B bf16 (2 GB) | **25 min** |
| pre-training weights, 2B bf16 (4 GB) | **50 min** |

So: for D21 workload 2 there is no stampede and a swarm would be engineering for nothing.
For workload 1 there is one, and it eats a sixth of a five-hour session every morning.

**Verdict: defer, and when it is built, build it for pre-training and measure it against the
simplest thing first** - Tier 1 lab machines seeding over plain HTTP range requests, which is #34's
mirror with one more consumer. BitTorrent and BLAKE3 chunk manifests are the answer to a problem we
have not yet shown that HTTP fails at.

---

## 8. The stack: what we keep

Their §6 proposes Next.js + Tailwind + shadcn on the front, a **Rust Axum SSE gateway**, the
FastAPI daemon behind it, and **Prisma** over a relational database.

The front half is adopted; it is the participant service the requirement asks for and we have a
Next.js dashboard to grow into it.

The back half is rejected for now, on the same ground both times: **it is architecture for a load
nobody has measured.**

- *The Axum gateway* exists to keep 100 concurrent dashboards from starving the Python GIL. The
  measured problem is different and now fixed: the orchestrator went unreachable during the outer
  step because the averaging held the event loop, which `asyncio.to_thread` solved this week. A
  third language is a permanent cost against a hypothetical load.
- *Prisma and a relational service database* contradict a decision already taken this session:
  one coordinator, SQLite, for now. SQLite in WAL mode serves a department; changing that is
  answerable with a measurement when there is one.

Their Prisma schema is still useful as a **shape**: `Device`, `Session`, `Job`, `CreditTransaction`
with a nullable `owner` is exactly the right decomposition, and it is what our SQLite tables should
look like whether or not Prisma ever exists. Their `User` table stays unbuilt: device-only identity
is the chosen scope, and an account layer is additive later.

---

## 9. What they got right that we had not written down

Small things worth keeping, each cheap:

- **A departure window is a schedule, not just an inference.** A campus has timetables. Knowing that
  2:50 pm is when a lab empties is a legitimate input, and it costs a configuration line.
- **The coordinator network canary.** Before condemning workers, check whether the *orchestrator*
  lost the network. Four separate paths in this project have already mistaken "the orchestrator was
  busy" for "the machine is dead"; "the orchestrator is off the network" is the same error with a
  different cause, and one gateway ping distinguishes it.
- **Battery below 10% is a planned yield.** D18 has the yield path; the battery signal is not wired
  into it.
- **WSD over cosine.** A cosine schedule needs `T_total`. Under churn a run's length is not known
  when it starts, and a constant stable phase means any checkpoint taken during it is a usable
  starting point rather than a point on a decay curve that assumed a different ending.

---

## 10. What changes as a result

1. **The roadmap is reordered.** Zero-node hibernation moves ahead of everything except the Phase 1
   work already in flight. See `ROADMAP.md`.
2. **`ELASTIC_PARTICIPATION.md` gains a hibernation phase and a checkpoint-completeness phase**, and
   its staleness phase gains a prerequisite experiment.
3. **Four decisions are proposed** from what this review settles: hibernation as a first-class job
   state, device identity rooted in a keypair, the staleness policy, and the service stack.
4. **Two new research questions are opened**: whether D17's pipeline immutability should be revised,
   and whether outer momentum is worth anything on real pre-training data.

## Sources cited by the external document that we checked

Their sources overlap ours substantially (torchft, INTELLECT-1/prime, HALoS, HeLoCo, DCP, BOINC);
those are already listed in `design/ELASTIC_PARTICIPATION.md`.
The claims checked against **our own** measurements are Spike 1 (campus throughput),
Spike 8 (CPU/CUDA divergence), D6's revision (stage count and outer momentum), Decision 4 in
`ROADMAP.md` (all-linear LoRA), D15 (model cache), D21 (workload sizing) and D22 (the overdraft).
