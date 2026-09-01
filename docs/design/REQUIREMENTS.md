# Requirements: The Closed-Network Cohort

What we are building, for whom, on whose hardware.
Companion to `DECISIONS.md` (how) and `RESEARCH_FINDINGS.md` (why it is possible).

---

## 1. The two-tier cohort

The deployment target is a single institution: one university department, its labs, and its students.

### Tier 1 - Lab machines (static baseline)

GPU workstations in CS/AI labs, enrolled directly by sysadmins.

- Headless worker, run as an OS background service (`systemd`). **Not a Windows Service** - D20
  rules that out, and a Windows Tier 1 machine runs a Task Scheduler logon task plus lab-configured
  auto-logon. Linux is the preferred Tier 1 platform for exactly this reason.
- Always on. No tray icon, no user interaction, no consent prompt per job.
- **No individual incentive required.** These are departmental infrastructure.
- Continuously donate compute to maintain a **baseline credit buffer**, so a student who joins today can run something today.

### Tier 2 - Student laptops (elastic swarm)

Personal gaming laptops, RTX 3060/4060/5060 class.

- System-tray client with a visible on/off switch.
- **Automatic guards**: battery, thermal, and gaming. Yield immediately when the machine is needed by its owner.
- Participation is opt-in and revocable at any moment, with no penalty.

**Why this is the strongest part of the design.** Petals cleared every technical bar in 2022 and its public swarm sits near-empty, because a volunteer network with zero members is useless and nobody joins something useless. Tier 1 makes the network useful on day one, independent of how many students have joined. It is the answer to the cold-start problem that killed the prior art, and it is only available because we target an institution rather than the open internet.

---

## 2. Multi-tenancy and access

**Role-based multi-tenant queue.** Any authenticated user with a positive credit balance can queue a job: students, faculty, lab admins.

**Symmetric participation.** Every participant is both donor and consumer. Donate spare VRAM while studying or sleeping, accumulate credits, spend them on your own fine-tuning run.

Identity comes from the institution (university SSO), which is what makes the whole trust model work: real names, real accountability, and no need to solve adversarial verification cryptographically.

---

## 3. Models and data

**Base models:** public, openly licensed weights only. LLaMA 3.2, Qwen 2.5, SmolLM2, DeepSeek-R1-Distill, and similar. Fetched once and `mmap`-cached locally per worker, following prima.cpp's approach, which keeps memory pressure low by letting the OS page weights rather than holding them resident.

**Training data:** belongs to the submitting user. This is where the interesting problem lives; see section 6.

---

## 4. What the orchestrator does automatically

The admin does not hand-assign anything. The orchestrator:

**Solves topology.** Reads live peer VRAM, latency, and throughput and computes the group/stage split: `G` data-parallel groups of `P` pipeline stages. Per `DECISIONS.md` D6, roughly 10 x 10 for 100 devices, never one 100-stage pipeline. This is the `Halda`-style joint optimisation that prima.cpp characterised for inference, extended to training.

**Handles churn.** A student closes a lid. The orchestrator detects it, drains the affected pipeline group, and reassigns its layer range to a standby worker. The other groups keep training.

**Meters and settles credits.** Tracks contributed GPU-seconds and consumed GPU-seconds per user.

---

## 5. The economy

| | |
|---|---|
| Earn | Donating VRAM and compute while idle |
| Spend | Queuing your own fine-tuning jobs |
| Baseline | Lab machines donate continuously as a public good, seeding new members |

The target experience: a student's course-project LoRA run goes from *"15 hours on my laptop"* to *"under two hours on the pool"*.

**A note on that number.** The 45-minute figure implies a full 20x speedup on 20 peers, which is the ideal with zero overhead. Realistically expect **8-12x** after pipeline bubbles, network stalls, straggler waits, and churn recovery. That is still transformative and still worth building. It should be advertised honestly, because a promise of 20x that delivers 10x reads as failure, while a promise of 10x that delivers 10x reads as success.

---

## 6. Open problems this design creates

These are consequences of the requirements above, not objections to them. Each needs a decision.

### 6.1 Activation privacy is a real, unsolved risk

A student fine-tuning on their own data sends **intermediate activations to classmates' laptops**. This is architecturally identical to split learning, where reconstruction attacks are a documented and active research area: intermediate activations retain substantial information about raw inputs even several layers deep, and attacks such as UnSplit and ARES reconstruct training samples from the activation stream using only the model architecture and no auxiliary data.

Concretely: **a classmate running a worker can potentially reconstruct your training data.**

For public datasets and course projects, acceptable. For anyone's private research data, medical data, or unpublished work, it is not. Options, in increasing cost:

1. **Policy.** Declare the pool public-data-only, enforce socially. Cheapest, and probably correct for v1.
2. **Data-locality scheduling.** Keep the first `k` layers on the submitter's own machine so raw-adjacent activations never leave it. Cheap, meaningfully reduces leakage, does not eliminate it.
3. **Defences from the literature.** NoPeek, R³eLU perturbation, orthogonal projection (LightSplit). Real accuracy and complexity costs.

**Recommendation: option 1 plus option 2 for v1, stated explicitly in the UI.** Do not silently ship a system where students exfiltrate each other's data.

### 6.2 Sub-2-second failure detection is the wrong target

The stated goal is heartbeat timeout detection in under 2 seconds. This should be revised, for two reasons.

**It will produce constant false positives.** A fixed short timeout on a jittery shared medium cannot distinguish "dead" from "slow". Campus Wi-Fi shows 5-15 ms latency with multi-second spikes under contention; a 2-second threshold will evict healthy nodes mid-step, and each false eviction costs a real group drain and reassignment. This is the classic failure-detector tradeoff: short timeout means fast detection with many false positives, long timeout means the reverse.

**The right mechanism** is a **phi-accrual failure detector**: fit the mean and variance of recent heartbeat inter-arrival times, and output a continuous suspicion score rather than a boolean. Jittery links stop triggering false positives automatically, and different actions can use different thresholds: stop sending new micro-batches at low suspicion, drain and reassign only at high suspicion.

**And detection speed is not the bottleneck anyway.** Reassigning a layer range means a standby worker must page in its weight shard. Even with `mmap`, that is tens of seconds. Detecting in 2 s versus 10 s changes nothing if recovery takes 60 s. **Optimise recovery, not detection.** Keep warm standbys with shards already paged, and adopt Petals' client-side activation caching so a replacement can replay from the cached stage input rather than restarting the job.

Related: QUIC connection migration (D7) means a laptop roaming between access points changes IP without dropping the session. That node must **not** be treated as failed. The failure detector and the transport have to agree about this.

### 6.3 Gang scheduling is the hard scheduling problem

A job needing 20 peers for 45 minutes needs all 20 *simultaneously*. With volunteer laptops joining and leaving, this is gang scheduling under churn, and it is genuinely hard. Undecided:

- Does a job **queue** until enough peers are free, **shrink** to fewer peers with a longer runtime, or **preempt** a lower-priority job?
- Can a job **grow** mid-run when new peers join?
- What stops one user monopolising the pool?

Tier 1 lab machines help enormously here: they are the always-available core that makes gang scheduling tractable, with student laptops as elastic capacity on top. A job can be sized to run on lab machines alone and accelerated when students are online.

### 6.4 Credit design has sharp edges

- **A node that joins a group and then leaves has negative value.** It stalled the pipeline and forced a recovery. Naive per-second accrual rewards flakiness. Credits should weight *completed, verified* contribution, not wall-clock attachment.
- **Heterogeneous pricing.** A 4090-second is not a 3060-second. Meter in useful FLOPs or completed micro-batches, not seconds.
- **Verification.** Even in a trusted cohort, a client that returns plausible garbage should be caught. Spot-check re-execution with output hashing is the cheap, proportionate answer; zkML is not viable at these overheads.

### 6.5 Local storage is a finite resource students will notice

`mmap`-cached base models across many workers accumulates. LLaMA 3.2 8B at 4-bit is ~5 GB; several models across a term is tens of GB on a personal laptop. Needs a hard cache cap, LRU eviction, and a visible "DSCP is using N GB" figure in the tray. Students will uninstall over a surprise 50 GB.

### 6.6 The gaming guard needs a definition

"Yield when the user is gaming" is not directly observable. Candidate signals: sustained GPU utilisation from a foreign process, a fullscreen exclusive window, battery discharge, GPU temperature above a threshold, or simply any non-idle input in the last N minutes. Getting this wrong in either direction is fatal: too eager and we never contribute, too lax and we ruin someone's game and they uninstall.

---

## 7. What this changes about v1

Nothing in the ten locked decisions is contradicted. Three are refined:

- **D6 (topology)** gains a concrete driver: the solver reads live VRAM/latency/throughput, and Tier 1 machines are the stable backbone that groups are built around.
- **D10 (v1 = ~100 devices, one-click)** becomes more achievable, because Tier 1 is a small number of admin-installed machines. **Ship the headless Tier 1 service first.** It has no tray, no guards, no consent flow, and no signing urgency, and it produces a working network that Tier 2 clients can later join. That is a materially easier v1 than 100 student laptops.
- **D2 (LoRA first)** is reinforced: course-project fine-tuning is exactly the workload, and adapters are small enough that the submitting client can own them outright.

**Recommended sequencing:** Tier 1 headless service on lab machines → prove distributed LoRA on stable hardware → add the tray client and guards → open to students.
