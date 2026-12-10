# The research register: what is settled, what is open, and what would settle it

A locked question is one nobody may re-open without new evidence.
An open question is one that blocks a design and has an experiment attached.
The point of writing both down is that this project has twice built something twice because a
question felt open when it was not, and once built the wrong thing because a question felt closed
when it was not.

Written 2026-09-07, from `design/ELASTIC_PARTICIPATION.md` and
`research/EXTERNAL_REVIEW_2026-09-07.md`.

`DECISIONS.md` is the authority for anything locked. This file says **why it is locked and what
would unlock it**, which a decision record deliberately does not.

---

## 1. Locked. Do not re-litigate without the named evidence

| # | Question | Answer, and what locked it | Would re-open if |
|---|---|---|---|
| L1 | How big a model can this pool train? | Pre-train 1-2B, LoRA at 7-40B. D21, from arithmetic in `SCALE_DIRECTION.md`: 30-40B pre-training is 285 years on three machines | the pool reaches hundreds of GPUs |
| L2 | How do groups exchange work? | DiLoCo between data-parallel groups, activations only within a group. D6, validated by Spike 4 | a lower-communication method measures better on real data |
| L3 | How deep may a pipeline be? | 4-6 stages per group, not 10. D6 revised by Spike 1: campus Wi-Fi is 67-213 Mbps, so a boundary hop stops hiding behind compute | a wired lab segment is measured and is genuinely 1 Gbps. O11 is that measurement |
| L4 | How does a run grow? | By adding data-parallel groups at an outer-sync boundary, never by resharding a pipeline. D17 | see O7, which is exactly this |
| L5 | How is a departure detected? | Phi-accrual, thresholds 3.0 and 8.0, recovery optimised over detection. D13 | never on speed grounds: D13's own argument is that detection is not the bottleneck |
| L6 | What does a credit measure? | Verified work, `6 x params x tokens`. D14, calibrated by Spike 8 | a cheaper verification than recomputation is proven |
| L7 | May a job be admitted that the submitter cannot pay for? | Yes, to a bounded overdraft of 50 credits. D22, sized against measured run costs | the pool gets contributors who are not also submitters |
| L8 | Where does the corpus order come from? | A keyed Feistel permutation of `(count, seed, epoch)`, taking no group count. D21 step 1 | it will not: taking no group count is what makes elasticity possible |
| L9 | Which LoRA targets? | All linear layers, discovered by module type. Roadmap Decision 4, from QLoRA's own conclusion | a measurement on our workload contradicts QLoRA |
| L10 | One orchestrator or several? | One, with SQLite. Answered 2026-09-07 | see O8 |
| L11 | Accounts, or devices? | Devices only for now, no accounts and no SSO | two students share a laptop, or the department asks for per-person reporting |
| L12 | What happens to a very late update? | Merge inside a staleness bound, re-seed beyond it. Answered 2026-09-07 | see O3, which is the bound itself |
| L13 | Where is the model cut between machines? | At layer boundaries, never inside a matrix. D5 and D19; checked 2026-10-03 in `TENSOR_VS_PIPELINE.md`: 56 round trips a token against one at 7B, 315 ms against 23 ms on the Wi-Fi measured here, and a loss on the cable too | a link whose round trip is far below one layer's compute, which a GPU puts under a millisecond |

---

## 2. Open, and blocking. Each has an experiment

Ordered by what they block.

### O1. Is outer momentum worth anything on real pre-training data?

**Blocks:** the whole staleness design (§5.3 of `ELASTIC_PARTICIPATION.md`), because cosine gating,
directional projection and momentum-guided initialisation are all functions of `m_t`, and
`mu = 0` makes `m_t` the zero vector and the cosine undefined.

**What we know.** D6 measured `mu = 0.9` consistently worse than plain averaging, monotone in the
momentum, at every sync interval and run length tried, including 400 outer steps. **On one
synthetic, data-limited problem.** D6 itself names the likely mechanism - groups converging to
different optima so the pseudo-gradient is dominated by disagreement - and says it should not apply
to pre-training on effectively unlimited data.

**The experiment.** The 362M FineWeb-Edu run, two groups, `sync_every 50`, held-out loss, at
`mu in {0.0, 0.5, 0.9}`. Three runs of roughly an hour on the existing pool. This is the cheapest
high-value measurement outstanding anywhere in the project.

**Either answer is useful.** If momentum helps here, the staleness design is buildable as designed.
If it does not, the direction test has to be taken against the mean of recent pseudo-gradients
instead, and §5.3 is rewritten before it is built rather than after.

### Attempted 2026-09-09, and it did not get an answer

`scripts/ops/o1_momentum.py` exists and the setup is right: SmolLM2-135M from scratch, two groups
on one RTX 3060, `sync_every 50`, `seq_len 1024`, **127M tokens of FineWeb-Edu** - 62,133 windows
per group, so a 500-step run uses 0.8% of one epoch, which is the data-rich regime the hypothesis
is about. Held-out loss records per group, which is the number O1 compares.

**The mu = 0.0 run never finished.** It reached step 120 and then entered a rollback loop, which is
how the loss-spike defect below was found - the rewind went *forwards*, to a checkpoint after the
spike. Fixed, but the run had to be stopped: three momenta at 135M produce about 5.4 GB of shards
each and this disk had 11 GB.

**What is still unknown, and what it now needs.** Whether momentum helps on a language model. To
get it: the rollback fix (landed), room for the shards, and a decision about whether a from-scratch
135M at batch 1 spikes often enough that the comparison measures the detector rather than the
momentum. The last is the real question - at step 100 the loss is 7.2-8.3 and moving, and two
groups trained on disjoint data for 50 steps then averaged is a large step in weight space.


### Attempted again 2026-09-09, and it found two defects instead of an answer

The stabilisation worked and was worth having on its own. `microbatches 4` and
`warmup_steps 50` - the second of which no job could ask for until that day -
took the run from spiking at the first outer boundary to **zero spikes past nine
of them**, with a monotone held-out curve on both groups from 7.73 to 6.60.
Both spikes in the first attempt were the step immediately after a sync, so the
earlier comparison was measuring the detector.

The run was still not a measurement, for two reasons that only the
orchestrator's log knew:

- **Four of ten outer steps averaged one group.** Two workers share this laptop,
  so each read the other's training as foreign GPU load, yielded, and was
  excused from the barrier. A momentum comparison in which 40% of the barriers
  do not average is a comparison of something else.
- **Group 0 finished 500 steps and was handed the job again from random init.**
  It uploaded its step-499 checkpoint at 21:24:22 and was at step 19 of a second
  run when this was caught. Its held-out curve was two runs concatenated.

Both are fixed. What the experiment now records beside every number is what says
whether it is comparable: the outer steps that closed, the excused groups, the
per-group restarts. **A held-out loss without those is a number that looks like
a measurement**, and this register would have carried one.

### Third attempt, 2026-09-09: `mu = 0` is measured and comparable

The rerun found a fourth defect before it could finish.
The corpus loader's scan guard - how far a batch may read past held-out windows to fill itself - was sized on the lease width, which D25 made one outer-sync interval long, so it floored to four windows.
A group died the first time four held-out windows fell together, then restarted from random init because a trainer that exits without an `error` event leaves nothing for recovery to act on.
Both are fixed in v0.7.0.

The run after that is the first one this experiment can use:

| `mu` | held-out, group 0 | held-out, group 1 | outer steps | excused | restarts | wall |
|---|---|---|---|---|---|---|
| 0.0 | 6.5079 | 6.5264 | 9 | none | 0 | 1791 s |

SmolLM2-135M from random init, two groups on one RTX 3060, `sync_every 50`, `warmup_steps 50`, `microbatches 4`, 500 steps, FineWeb-Edu.
Raw record in [`o1-results.json`](o1-results.json).

**The two groups differ by 0.0186 inside one run.**
Same code, schedule and corpus, disjoint spans: that is the noise floor, and a momentum effect smaller than it is not an effect.

### Answered 2026-09-28: outer momentum makes it worse, as D6 found

| `mu` | held-out, group 0 | held-out, group 1 | mean | vs `mu = 0` | outer steps | excused | restarts | wall |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 6.5079 | 6.5264 | 6.5172 | - | 9 | none | 0 | 1791 s |
| 0.5 | 6.5381 | 6.5767 | 6.5574 | **+0.040** | 9 | none | 0 | 748 s |
| 0.9 | 6.6066 | 6.6097 | 6.6082 | **+0.091** | 9 | none | 0 | 769 s |

Every run comparable by the record the experiment keeps: nine outer steps closed, nothing excused, nothing restarted.
Both differences are more than twice the 0.0186 noise floor, every group at 0.5 is worse than every group at 0, and every group at 0.9 is worse than every group at 0.5.
**Monotone in the momentum, the same shape Spike 10 measured on its synthetic problem** - so it was not an artefact of that regime.

The `mu = 0` run is from 2026-09-09 and the other two from 2026-09-28, on node-a's RTX 3060 with the workers run from the build tree.
The code between them changed the averaging's speed (D29, bit-identical, which is the wall-clock difference) and nothing a 500-step run from step 0 exercises differently.

**What it decides:**

- **D6's `mu = 0` default stands**, now measured on real text rather than argued from one synthetic problem.
- **Sprint H's direction test is taken against a rolling mean of recent pseudo-gradients**, not against `m_t`, which at `mu = 0` is the zero vector. `ELASTIC_PARTICIPATION.md` §5.3 is rewritten on that basis before it is built.
- Momentum-guided initialisation of a re-seeded group is dropped for the same reason.

**What it does not show**: 135M, 500 steps, two groups. A much longer run or many more groups could still behave differently; nothing here suggests it, and revisiting needs that measurement.

### O2. What does an outer step cost at ten groups?

**Blocks:** every claim about the pool scaling past three machines.

**What we know.** Two groups at 362M: the orchestrator is **unreachable for one to two minutes per
outer step**, on a 7 GB machine that is also a worker. The exchange is a full model per group per
direction; int8 pseudo-gradients would cut it 4x on a path that already streams.

**The experiment.** Synthetic: N simulated groups uploading and downloading real-sized shards
against the real endpoint, measuring the closed window and the orchestrator's RSS. No GPUs needed,
so it can run today.

### Answered 2026-09-09 - and it overturns the assumption above

`scripts/ops/bench_sync.py`, real shards through the real endpoint, on node-a.

| groups | 90M | 362M | RSS |
|---|---|---|---|
| 2 | 24.3 s | **107.9 s** | 58 -> 65 MB |
| 4 | 42.8 s | 178.5 s | 59 -> 66 MB |
| 8 | 71.5 s | not run (disk) | 58 -> 64 MB |

**108 s at two groups and 362M corroborates the field note exactly**: "unreachable for one to two
minutes per outer step" was measured from a live run, and this reproduces it synthetically.

**Growth is sublinear**, about `N^0.72`: 1.65x for twice the groups. Extrapolated, ten groups at
362M is **roughly 344 s - close to six minutes per outer step**.

**Memory is not the constraint.** RSS moves 58 -> 66 MB and does *not* grow with the pool, from two
groups to eight. The streaming rule is doing exactly what it was written for, and the answer to
"does this scale past three machines" is not about memory at all.

**The constraint is arithmetic in pure Python, not bytes on a wire.** The averaging is 105 s of the
108 s closer; every non-closing upload together is 3.0 s, so **I/O is 2.9% of the window**. That is
**290 ns per float**, which is what an interpreted loop over 362M values costs and nothing more
mysterious.

**So int8 pseudo-gradients would not fix this**, and the line above saying they would "cut it 4x on
a path that already streams" is wrong. They cut *bytes* by four; `_advance` still runs once per
element, and the elements are what cost. Four times less to send off 2.9% of the window is a 2%
improvement.

**What would**: doing the loop somewhere other than interpreted Python. That collides directly with
the reason there is no tensor library on the orchestrator (D26, and node-c's 7 GB), so it is a real
decision rather than an optimisation - and it now has a number attached, which is what O2 was for.
The cheap half is that `_advance` is one function shared by both paths, so whatever replaces it
replaces it once.

### Acted on 2026-09-23: D29

The loop is numpy, bit-identical to the one it replaced (a test keeps the loop as the reference).
The same benchmark on the same machine:

| groups | 362M before | 362M after | RSS |
|---|---|---|---|
| 2 | 107.9 s | **9.2 s** | 74 -> 84 MB |
| 4 | 178.5 s | **22.0 s** | 74 -> 87 MB |

What is left is reading float32 shards from disk, not arithmetic.
The ten-group extrapolation above no longer holds; re-run O2 at 8 groups when the disk allows.

### O3. How stale is too stale?

**Blocks:** the numbers in the staleness policy, which is locked in shape (L12) and unlocked in
value.

**What we know.** The external review proposes `s_max = 4` outer steps with damping
`w(s) = (1+s)^-0.8`. Those are plausible and they are somebody else's numbers on somebody else's
workload. At `sync_every 50` and 2 s/step, four outer steps is under six minutes, which would
re-seed almost every overnight return - so the bound has to be expressed in something other than
outer steps, or the answer is that an overnight return is always a re-seed.

**The experiment.** Train a control. Detach a group for `k` outer steps, merge it back with and
without correction, compare held-out loss against the control at `k in {1, 2, 4, 8, 16}`.
Depends on O1 for the correction to be defined.

### Measured 2026-12-10, in simulation: the damping is right, the bound is cautious, and neither moves a run's end

`scripts/ops/o3_staleness.py` runs the outer step exactly as the pool does at `mu = 0` (D33): the new global weights are the mean of the groups that made the step, and a group late by `k` is folded in as `- w(k) / G * (base - its weights)`.
Four groups of `moments_rejoin.py`'s small transformer on its noisy Markov chain, 20 inner AdamW steps an outer step, moments kept (D33 and D31), 30 outer steps, five seeds, on node-a's RTX 3060.
Group 0's interval at one outer step arrives `k` steps late, and at that close four arms leave one state: refuse it (`drop`, which is what a re-seed gives), merge at weight 1 (`full`), merge at `w(k)` (`damped`), and what the pool does (`damped` inside `MAX_STALENESS` and a non-negative cosine, else `drop`).
Every number is the arm minus `drop`, paired by seed; negative is better.
Raw record in [`o3-results.json`](o3-results.json).

While the model is still learning (late at outer step 3, inner learning rate 3e-4, held-out 2.04 falling to 1.70):

| k | cos | `w(k)` | `full`, just after | `damped`, just after | `damped`, at the end | pool |
|---|---|---|---|---|---|---|
| 1 | 0.94 | 0.57 | -0.0207 (5 of 5) | -0.0131 (5 of 5) | -0.00003 | merges |
| 2 | 0.93 | 0.42 | -0.0125 (5 of 5) | -0.0063 (5 of 5) | -0.00002 | merges |
| 4 | 0.91 | 0.28 | -0.0057 (5 of 5) | -0.0023 (5 of 5) | -0.00003 | merges |
| 8 | 0.86 | 0.17 | -0.0009 (4 of 5) | -0.0006 (5 of 5) | -0.00002 | refuses |
| 16 | 0.80 | 0.10 | **+0.0015** (0 of 5) | -0.0001 (5 of 5) | -0.00003 | refuses |

On a plateau (late at outer step 8, learning rate 3e-3, held-out 1.71 to 1.70), the cosine falls to 0.15 to 0.20, still positive, so the pool merges inside the bound: `full` costs +0.003 to +0.006 just after the merge at every `k` (0 of 5 seeds better), and `damped` +0.0015 at `k = 1`, shrinking to nothing by `k = 16`.

What this says:
- **The damping earns its place.** Weight 1 is the larger gain while the model learns and the only measured harm on a plateau and at `k = 16`; `w(k)` kept between a half and two thirds of the gain and never cost more than 0.0015.
- **The bound of 4 is cautious, not wrong.** A damped merge 8 and 16 steps late still helped in every seed, by under 0.001. Raising the bound would buy that and cost disk: the coordinator keeps the global weights of the last `MAX_STALENESS` outer steps for exactly this merge (`prune_step_weights`), a gigabyte or more each at D21's 1-2B. It stays 4.
- **A late interval does not move where a run ends.** Eleven or more outer steps on, merge or refuse differ by under 0.0003 in every arm, and losing the interval altogether costs under 0.0007 against the group never being late. The choice matters for the next few steps' curve, not for the model.
- **The cosine test is not what refuses a stale update here.** It stayed positive at every `k` in both regimes; it guards a group whose weights went somewhere else (a different data mix, a fault), which this workload never produces.

Not measured: real data and a real model (O1's 135M harness on FineWeb-Edu is the next check, with one group delayed), several late groups at once, and returns hundreds of outer steps late, which the bound re-seeds and this does not reach.
Reproduce the plateau run with `--lr 3e-3 --late-at 8`; the defaults give the learning run.

### O4. Does a returning device's inner optimiser state survive?

**Blocks:** the resume path for a device that comes back on day 4.

**What we know.** The external review says zero the inner AdamW moments whenever new outer weights
arrive. As stated that is every sync, which discards the state that took `sync_every` steps to
build and is not what DiLoCo does. Scoped to re-seeding it is clearly right. Between those two lies
the actual question.

**The experiment.** Same harness as O3, varying only whether the moments are kept.

### Answered 2026-09-28: keep them - by twelve times the noise floor

| moments on an ordinary sync | held-out, group 0 | held-out, group 1 | mean | vs reset | outer steps | excused | restarts | wall |
|---|---|---|---|---|---|---|---|---|
| reset (before D33) | 6.5307 | 6.5460 | 6.5384 | - | 9 | none | 0 | 793 s |
| **keep** (D33) | 6.3062 | 6.3203 | 6.3133 | **-0.225** | 9 | none | 0 | 728 s |

O1's harness at `mu = 0`, varying only `inner_moments` (a job field for exactly this): SmolLM2-135M from random init, two groups on node-a's RTX 3060, `sync_every 50`, 500 steps, FineWeb-Edu.
Raw record in [`o4-results.json`](o4-results.json).
The gap is twelve times O1's 0.0186 noise floor, and every group that kept its moments beat every group that reset them.
The reset arm reproduces O1's `mu = 0` run of 2026-09-09 (6.5172) to within the floor, so the harness did not drift between the two days.
**Resetting on every sync was costing more than all of outer momentum's measured harm** (+0.091 at 0.9): Spike 4's reasoning - moments describe a trajectory that no longer exists - was wrong in this regime, where the synced weights are close to where each group already was.
`keep` stays the default; re-seeding still resets.
Measured on one model size and one run length; a larger model or `sync_every` is where it could still differ.

### Answered 2026-11-08 for a returning device: give it back its last moments

| Adam state at the rejoin | first 5 steps | worst of first 10 | held-out after 40 | sat out |
|---|---|---|---|---|
| zero (every rejoin of a sync job before D31) | 1.7881 | 1.8448 | 1.7426 | 60 steps |
| **stale**, the stage's own from when it left | **1.7307** | **1.7835** | **1.7319** | 60 steps |
| fresh, an oracle no departed stage has | 1.7357 | 1.7881 | 1.7332 | 60 steps |
| zero | 1.7944 | 1.8658 | 1.7467 | 200 steps |
| **stale** | **1.7384** | **1.8023** | **1.7290** | 200 steps |
| fresh | 1.7429 | 1.8054 | 1.7366 | 200 steps |

Held-out before the rejoin: 1.7407 and 1.7332.
`scripts/ops/moments_rejoin.py` (a small causal transformer on a noisy Markov chain, AdamW, five seeds, CPU in the torch test image): the same weights and the same next batches in every arm, only the Adam state differs.
Raw record in [`o4-rejoin-2026-11-08.json`](o4-rejoin-2026-11-08.json).
Zeros spike (the first five steps 0.05 above where the run stood) and are still worse forty steps on; moments from 200 steps before are as good as the oracle's.
The second moment, which sets each step's size, is what carries over, and it moves slowly.
Why it mattered: `netns_pilot` showed every rejoin of a sync job (each wake, each stand-aside, each group replaced) starting Adam at zero, since a clear dropped the leaving machine's shards and the global weights carry none (D31).
A clear now keeps each machine's newest moments, and a rejoin takes them however old.
Not measured: a model the size of a pilot job, or a rejoin onto weights far from the stage's own.

### O5. What is a device fingerprint made of, in practice?

**Blocks:** enrolment, and therefore all of the participant service.

**Design settled** in `design/PARTICIPANT_SERVICE.md`: the Ed25519 key is the identity, the
fingerprint is metadata. **Open**: which components are readable without root on each platform, how
often each changes in practice, and what a student is told about it. The privacy question is not a
footnote: this is a stable cross-context identifier for a personal machine.

**The experiment.** Compute the candidate block on all three nodes, then again after a reboot, a
driver update and a dock change. Cheap, and it is the only way to know which fields are stable.

**The block is now built and shipping** (Sprint F), so the measurement is against a real
implementation rather than a proposal. `worker/src/identity.rs::probe_hardware` reads:

```
DSCP-HWID-V1
os:<linux|windows|macos>
machine_id:      /etc/machine-id, then /var/lib/dbus/machine-id
chassis_uuid:    /sys/class/dmi/id/product_uuid    (root-only on many distributions)
gpu_uuid:        nvidia-smi --query-gpu=uuid
cpu:             <model name from /proc/cpuinfo>/<available_parallelism>
```

**Protocol**, one digest recorded at each step, and the assertion is that it does not move:

1. **Baseline** on each of node-a, node-b and node-c. Record the fingerprint *and* which components
   came back empty - a field that is blank everywhere is a field carrying no information, and the
   block is cheaper without it.
2. **Reboot** node-a. `machine_id` is the field this tests: it is generated at first boot and
   persists, but a machine cloned from an image shares one, which is the Sybil case worth knowing
   about before it happens in a lab of identical installs.
3. **Dock or interface change.** This should be a no-op by construction, since no MAC address is in
   the block. Worth doing precisely because it is the thing the external review wanted to include.
4. **Driver reload or update.** `gpu_uuid` comes off the card rather than the driver, so this is
   the prediction being tested; a UUID that moved with the driver would make the field useless.

**What to do with a component that turns out unstable**: drop it from the block rather than fuzzing
the comparison. A fingerprint is metadata that authorises nothing, so a narrower one costs an
operator some ability to notice that two records are one laptop - and a fuzzy match that promotes a
partial one to the same record is how somebody inherits a stranger's credit balance (D24).

**A version bump is a fleet-wide re-fingerprint.** `DSCP-HWID-V1` is inside the hashed bytes, so
changing the field list changes every device's fingerprint at once. That is survivable exactly
because the fingerprint is not the identity: the keys are unchanged and every device keeps its
history.

### Measured 2026-09-09, partly

`dscp-worker identity` prints the block and the digest, so this is a run rather than a reading of
the source.

| | node-a (laptop, RTX 3060) | node-c (VM, RTX 5070; this table said RTX 3060 until 2026-09-29, a label error) |
|---|---|---|
| fingerprint | `5a64f9c06c1ed1a961f7e0e752178a8c` | `9d380112c119164d5d3ce807d9137b01` |
| `machine_id` | readable | readable |
| `chassis_uuid` | **empty** | **empty** |
| `gpu_uuid` | readable | readable |
| `cpu` | `AMD Ryzen 5 6600H .../12` | `QEMU Virtual CPU version 2.5+/4` |

**`chassis_uuid` is empty on both**, exactly as the design guessed: `/sys/class/dmi/id/product_uuid`
is root-owned `0400` on both distributions, and the worker does not run as root.
A field that is empty everywhere carries no information and costs a line of hashing, so the case
for dropping it is open - **and it is not clear-cut**, because a worker that later runs as a system
service *would* read it, and dropping the field now means a second `V2` bump when that happens.

**Three runs on each machine gave the same digest**, and node-c's were taken with its GPU busy at
6.6 GB, so `gpu_uuid` does not vary with driver state under load. That is a weaker claim than the
driver-update test and worth exactly what it is.

**node-c is a VM, which is the Sybil case in miniature.** Its `machine_id` was generated when that
image first booted; a lab of machines cloned from one image would share it, and their fingerprints
would differ only by `gpu_uuid` and core count. That is an argument for the ordering D24 already
takes - the key is the identity, so two clones are two devices whatever they hash to - and against
ever promoting a fingerprint match to a device match.

### Measured 2026-09-29, without disturbing either machine

Twenty days after the baseline, `dscp-worker identity` gave **the same two digests**, `5a64f9c0...` on node-a and `9d380112...` on node-c, and in between both machines had lived through what the protocol meant to inflict:
- **Reboot: passed.** node-a has booted at least eight times since 2026-09-24 (`journalctl --list-boots`), the last at 15:09 that day; node-c rebooted on 2026-09-25. `machine_id` held on both.
  The key held too: node-a's worker, started after that reboot, printed `device: 3c88c26b... (resumed)` and node-c's orchestrator took it back under the same device id.
- **Interface change: passed, and more strongly than a dock change would show.** Run inside an unprivileged network namespace (`unshare -rn`), where the only interface is a loopback that is down, node-a's digest was unchanged: the block reads no interface at all.
- **Driver: half.** node-a moved from kernel 7.1.9 to 7.2.5 on 2026-09-24, so DKMS rebuilt the `nvidia` module and every boot since has loaded that new build; `gpu_uuid` did not move. The driver version itself (610.57.04) has not changed since 2026-08-18, before the baseline.

### Still open, and why

- **A driver version update.** Nothing to schedule: the next `nvidia-utils` upgrade on node-a is the test. Run `dscp-worker identity` after it; the prediction is that `gpu_uuid`, read off the card, does not move.
- **Resuming from a different subnet.** Both machines have one network; a second is the cable (O11).
- **node-b** was left alone. It is somebody else's machine, and a baseline there is worth less than
  not writing to it unasked.

So O5 is **closed but for the driver version**: the block is portable, and stable across reboots, a kernel and module change, and the absence of every network interface, on two machines and two very different CPUs.

### O6. Does the department want utilisation or convergence?

**Blocks:** nothing yet, and it decides the default the moment asynchrony exists.

Asynchronous merging trades convergence for utilisation, and there is a real setting where a run
that never stops converges worse than one that stops often. This is a preference, not a
measurement, and the project should state it before an algorithm states it by accident.

---

## 3. Newly opened by the 2026-09-07 review

### O7. Should D17's pipeline immutability be revised?

D17 locks pipeline groups for the life of a run. The external review makes a serious case for
hot-patching a departed interior stage into its neighbours from a host-RAM shadow cache, at
`62-125 ms` over PCIe rather than minutes over Wi-Fi.

**Three things have to be true before this is even considered**, and one of them is measurable
today: it assumes **frozen** weights, so it covers LoRA and not `--mode pretrain`; it assumes a
machine can hold its neighbours' layers in pinned host RAM, and node-c is **7 GB of RAM behind a
12 GB card** and is also the orchestrator; and it is a revision to a locked decision, which needs
D17's own reasoning answered rather than bypassed.

**The measurement that gates it:** peak host RAM on a Tier 1 machine during a real LoRA run at
32B-class stage sizes, against what a `+/- delta` layer cache would need.

### O8. When does one orchestrator stop being enough?

L10 locked it for now, deliberately, and O2 is the measurement that will eventually unlock it. The
threshold to watch is the closed window during an outer step: when it exceeds the grace the
dispatcher can allow, the coordinator has to change shape, and no amount of tuning postpones that.

### O9. Is HTTP enough for the morning rehydration?

Twenty devices attaching within minutes and pulling the current checkpoint:

| | from one orchestrator at 26.6 MB/s |
|---|---|
| LoRA adapter, r=16 all-linear on a 32B base (200 MB) | 2.5 min |
| pre-training weights, 1B bf16 (2 GB) | 25 min |
| pre-training weights, 2B bf16 (4 GB) | 50 min |

So it is a non-problem for one workload and a sixth of a session for the other. The question is
not "BitTorrent or not"; it is **whether Tier 1 lab machines seeding over plain HTTP range
requests is enough**, which is #34's mirror with one more consumer. Measure that before building a
swarm.

### O10. What is the real duty cycle, and what is the departure distribution?

Every arithmetic claim in this design rests on "five hours a day" and "people leave at random". A
`sessions` table makes both of them measurements instead of assumptions, and the distribution of
session lengths is also the input to survival-aware placement (putting the machines most likely to
vanish where their vanishing costs least).

**This is why Phase 0 is instrumentation and comes first.** Nothing after it can be evaluated
without it.

### O11. What does a wired segment deliver, and what does it change end to end?

Opened 2026-09-23.
Analysis: `research/WIRED_LINKS.md`.

**Blocks:** hardware acceptance of Sprint J, and it is the evidence L3 names for re-opening pipeline depth.

**First hardware measurement, 2026-09-24: level 1 of [`../reference/CABLE_TEST.md`](../reference/CABLE_TEST.md).**
Two Arch Linux laptops (node-a, `enp3s0`, and a student's, `enp43s0`, both RTX 3060 Laptop), one Ethernet cable, both ends on NetworkManager with a link-local-only profile, `scripts/ops/link_check.py`.
Over the cable, by IPv6 link-local with no configuration: round trip 0.109 ms median (0.222 ms p99), a 4 KB hop 0.356 ms (0.911 ms p99), 58.0 MB/s up and 57.9 MB/s down, 585 MB with every CRC matched and nothing lost.
Over Wi-Fi, same laptops, a few minutes earlier (the first run, whose cable path failed): round trip 3.16 ms, 4 KB hop 5.62 ms (64.9 ms p99), 14.4 MB/s up and 6.0 MB/s down, intact.
So on these two machines the cable gave 4.0x the upload, 9.6x the download, 16x lower median hop latency and 71x lower at the 99th percentile.

What this does not settle, and why:

- **Not one run.** In the second run the Wi-Fi path timed out and discovery got no Wi-Fi reply; the laptops were on differently named networks ("Nepa works" and "Nepa works 1"). The tool now shows the network name on both sides and warns on a mismatch.
- **The link speed is unexplained.** Both ports reported 100 Mb/s through `/sys/class/net/*/speed`, yet 292 MB crossed in 5.04 s each way, 464 Mb/s, which 100 Mb/s cannot carry: the reported figure was stale. And 464 Mb/s is about half of gigabit. Next run: `ethtool` on both ends and iperf3 over the same cable, to tell a slow link from a slow laptop or tool.
- **Levels 2 and 3 did not run**: the second laptop had 4.7 GB free, and `provision` needs about 12. `doctor` had said READY; it now says BLOCKED in that case.

What a better link would open, redone with these numbers, is `WIRED_LINKS.md` §10: past a margin of 3-4 a pipeline gains nothing more (1 GbE gives D21's workloads that), the next limit is the orchestrator's one port for the outer step, and the first purchase is a gigabit switch, not a faster cable - after iperf3 says why this cable carried half of gigabit.

**Partly answered in software, 2026-09-23.** Sprint J was built ahead of this measurement, at the user's direction, and accepted on `scripts/ops/netns_pair.py`: two namespaced machines on node-a with a link-local-only cable.
That settles *path choice*: stages, probes and the outer-sync path all found and used the cable, fell back when it was pulled, and produced results identical to the non-cable run (`design/HYBRID_NETWORK.md`).
It does not settle *speed*: both veths run at memory speed.
(Shaping turned out to work unprivileged, 2026-09-30; see *The outer step on a switch, in software* below.)
Step 3 below has also changed: D29 took the averaging loop from 108 s to 9.2 s at 362M, so the outer step now does follow the bytes much more closely.

**What we know.** All of it is arithmetic; nothing has been measured over a physical cable.
The compute-to-network ratio at a boundary works out to `18 l h B / F` for pre-training over a full-duplex link, and half that over Wi-Fi.
On that ratio, a 3-stage pre-training pipeline at 1.7B runs at 18-49% of compute speed on the measured Wi-Fi, and has about 4x headroom on 1 GbE.
QLoRA at 32B is roughly even on Wi-Fi and has 19x headroom on 1 GbE.
The outer step does not follow the cable: at 1.7B and three groups it is about 660 s of averaging loop, against 174 s of bytes on 1 GbE.

**The experiment.** Three steps, cheapest first. Step 1 needs a 5-port switch and three cables.

1. **The link.** Measure node-a to another machine through the switch: iperf3 each way, both ways at once (`--bidir`), and 10 minutes sustained. (Done for one cable with `link_check.py`, 2026-09-24, above; iperf3 still to do.)
   Then run `scripts/ops/link_check.py` between the two (any OS, Python only): it finds the cable by itself, checks every frame's CRC, and measures round trips and throughput over the cable and over Wi-Fi in one run.
   `scripts/spikes/spike1_netcheck.py` over the cable as well makes the numbers compare with Spike 1 line for line.
2. **The pipeline.** Run the same pipeline job twice, once over Wi-Fi and once over the cable, at the same topology.
   Record seconds per step, and GPU busy time per stage.
   `scripts/ops/cable_compare.py` does this: the same two-stage pre-train and inference with the cable and then without, reading each boundary's path from the orchestrator.
   A 2-stage 362M pre-train fits the pool today.
3. **The outer step.** Run `scripts/ops/bench_sync.py` across two machines over the cable instead of on one, to confirm that the loop and not the bytes is what is left.

**It is answered when** step 2 shows a measured speedup, or none, against the ratio's prediction.
The ratio says a 2-stage 362M pre-train should gain several times over, because on Wi-Fi it is network-bound.
If it does not gain, something the arithmetic leaves out is binding: the bubble, the CPU-side framing, or the trainer itself.
That is worth knowing before Sprint J builds anything.

**The CPU-side framing is now ruled out as that binding** (D30, 2026-09-23): a 4 MB activation encodes in 42 us and the channel moves 1.35-2.0 GB/s over loopback, above anything a laptop cable carries but USB4.
`bench_wire.py` cannot measure a real link (both of its processes run on one machine); `link_check.py` is what measures the data-plane frames across the cable.

**The outer step on a switch, in software (2026-09-30).** Step 3's question, asked without the hardware: `scripts/ops/netns_switch.py` joins one rootless namespace per machine to a bridge through a veth shaped to 1 Gb/s each way (`tbf`, which the kernel loads for an unprivileged namespace on demand), measured at 119 MB/s.
The real orchestrator ran on one, and 2-4 groups each uploaded a 362M shard at once and fetched the average.
The hub's window was 51.0, 94.2 and 106.7 s at bf16 and 21.2, 31.8 and 49.7 s at int8; its port carried exactly `2 x G x shard`.
The same machines exchanging a reduce-scatter's and an all-gather's bytes among themselves took 5.9-8.9 s and 3.2-4.8 s.
So on a switch the orchestrator's one port is the limit, which was the gate on a peer outer sync (`../design/PEER_SYNC.md`; evidence `switch-bench-2026-09-30.json`).
A real switch and three machines remain the confirmation.

**The procedure for two laptops** is [`../reference/CABLE_TEST.md`](../reference/CABLE_TEST.md), with a kit for the second laptop (`scripts/ops/cable_kit.sh`), since the repository is private.

### O12. Does a campus access point honour WMM priority for an inference link?

Opened 2026-09-23 by D30.

**Blocks:** keeping the AF41 marking on inference links. A mark nobody honours is a claim, and D30 says it is removed rather than kept as one.

**What we know.** RFC 8325 maps AF41 to 802.11 user priority 4, the video access category, which waits less for the air than best effort.
Setting it is unprivileged on Linux and macOS and verified by reading the socket option back (`tests/unit/test_wire_raw.py`). Windows drops it without a QoS policy.
Whether the department's access points keep it, re-mark it, or bleach it to zero is unknown, and it is the whole question.

**The experiment.** Two laptops on the department Wi-Fi, no cable, one 2-stage inference job each way: marked and unmarked, the same prompts, while a third machine saturates the access point with a bulk download.
Record tokens per second and the p99 of the per-token time. On one of the laptops, `tcpdump -v` (as root, on hardware we control) shows whether the DSCP field survives the access point.

**It is answered when** the p99 differs, or does not, under load.

### O13. Do the worker and the desktop app build and run on Windows and macOS?

Opened 2026-09-23 by D31.

**Blocks:** "any device" (the direction of 2026-09-23), and Tier 2 on anything but Linux.

**What we know.** The networking is portable by construction (`netdev`, `socket2`, dual-stack stdlib sockets), the app is Tauri with an NSIS installer hook for the firewall rule D28 needs and a macOS `Info.plist` with the Local Network usage string, and none of it has been compiled for either system.
Known gaps before a build: the agent has no graceful stop on Windows (no SIGTERM; the app kills it), the embedded Python runtime's provisioning is Linux-shaped, and macOS training is MPS, which is v2 (D3).

**The experiment.** A Windows 11 laptop with an NVIDIA GPU: build the worker, run `dscp-worker doctor`, `net` and `agent` against node-a's orchestrator, then install the NSIS build and check the firewall rule, the tray, pause, and a 2-stage job with node-a over a cable.
A Mac: the app and an agent that registers and yields; no training.

**It is answered when** a Windows machine completes a pipeline job with node-a over a cable, installed from the app's installer.

### O14. Is an int8 boundary free on the workloads this pool actually runs?

Opened 2026-09-24 by D32.

**Blocks:** making `boundary_codec: "int8"` the default, which roughly doubles the compute-to-network ratio of every training pipeline (`WIRED_LINKS.md` §11).

**What we know.** Pre-training SmolLM2-135M from scratch, 6.1M tokens, same weights and batches: held-out 5.8768 plain, 5.8795 plain with another data order, 5.8715 int8 at 3 stages, 5.8728 int8 at 6 (`dscp/bench/boundary/` on node-a). Within the noise floor, with no accumulation over more cuts. The literature agrees for 8 bits both ways (Bian et al. 2024), and warns that gradients below 6 bits do not survive.
Not measured: LoRA, where the frozen base's activations and the gradients reaching a small adapter may round differently; anything above 135M; any run longer than 3000 steps; and step time on a real slow link.

**The experiment.** `bench_boundary.py quality` extended to a LoRA run on a 1B+ base (the bench cuts one process, so node-a's 6 GB suffices at nf4). Then a two-laptop pre-train over Wi-Fi with `boundary_codec` none and int8, `cable_compare.py`-style, recording s/step and bytes.

**It is answered when** the LoRA A/B lands inside its noise floor and the Wi-Fi run's step time falls by at least a third, or either fails, in which case D32 stays opt-in and says why.

**Closed 2026-09-29.**
- **Quality (LoRA half, 2026-09-28):** on SmolLM2-1.7B at nf4, all-linear r=16, 1000 steps on node-c: 2.3787 plain, 2.3782 plain with another data order, **2.3788 int8 at four stages and at six**. Inside the noise floor. Results in `$DATA/dscp/bench/boundary/lora-*.json` on node-a.
- **Speed (timed Wi-Fi run, 2026-09-29):** pre-training SmolLM2-135M at seq 2048, 2 stages split 0-24 on node-c and 24-30 on node-a over real Wi-Fi, 30 steps:
  - `none` (bf16): 34.94 s wall (1.1647 s/step), 568.2 MB moved.
  - `int8`: 21.45 s wall (0.7150 s/step), 302.8 MB moved.
  - Step time fell by **38.6%** (1.63x speedup), beating the one-third requirement; bytes moved fell by 47%.
Both conditions met: `boundary_codec: "int8"` becomes the default.

### O15. What should a machine with several cards run?

Opened 2026-10-03 by `TENSOR_VS_PIPELINE.md`.

**Blocks:** nothing in the pilot, whose machines have one card each. It blocks using a lab workstation with two.

**What we know.** `probe_host` reads the first line of `nvidia-smi` and the trainer opens card 0, so a second card is not registered and not used.
Three ways to use it, cheapest first: one worker per card (each card a group, or two stages over loopback), layers placed across the cards in one process (one stage with their memory added), and tensor parallelism.
The first two work at nf4.
The third needs matching cards, bf16 weights, one process per card and a stage bound by arithmetic, and on consumer cards its sums go through host memory (no NVLink since the RTX 3090, no peer-to-peer on the RTX 4090); on four PCIe-only L40 cards communication was measured at up to 65% of inference latency.

**The experiment.** On a machine with two cards: (1) two workers, one per card, as two groups of one job, against one worker on one card; (2) one worker holding a model neither card can, layers across both; (3) only if Q1's account on that machine shows compute growing with the batch, the same model at bf16 with tensor parallelism of 2.
Record tokens per second, step time and the account's four numbers for each.

**It is answered when** (1) and (2) have run, which settles what the worker should do with a second card by default, and (3) has either beaten (2) by more than D38's 5% of a token or been shown not to.

**Needs first:** a card selector that the probe, the guard and the trainer all honour, since `nvidia-smi` does not read `CUDA_VISIBLE_DEVICES`.

### O16. What does a machine behind a relay cost, and what removes it?

Opened 2026-11-03 by the pilot week; the full reading is [`RELAYED_MACHINE.md`](RELAYED_MACHINE.md).

**Blocks:** pre-training (D21) on any machine with a hard NAT, which is most student laptops; and node-a's share of the pilot's own job.

**What we know.** node-a has a hard NAT (`MappingVariesByDestIP: true`), neither router maps ports, and node-a reaches node-c through DERP at about 0.5 MB/s and 127 ms.
At that rate a LoRA sync of the pilot's job is about 10 s each way, its checkpoint 108 s, and a 1B pre-training sync about 35 minutes.
The planner weighs links inside a group, never a machine's link to the coordinator.
SparseLoCo reports a sync about thirty times smaller than DiLoCo's at no loss (17.21 MB against 512.40 MB at 512M), with an error-feedback buffer the size of the model.
Since then (read 2026-12-09): Covenant-72B ([arXiv:2603.08163](https://arxiv.org/abs/2603.08163), March 2026) pre-trained 72B over the internet with SparseLoCo at top-64 of each 4,096 and 2 bits, more than 146 times smaller than a dense sync, at about 70 s of communication a round on 110 Mb/s uplinks; it reports no uncompressed baseline, so its loss cost is not measured.
Heterogeneous low-bandwidth pre-training ([arXiv:2601.02360](https://arxiv.org/abs/2601.02360), January 2026) puts slow machines in pipeline replicas with compressed activations beside SparseLoCo's sync: at 512M the loss rose 3.3% with activations at 1/8 and 9.8% at 1/768, on simulated 100 Mb/s to 1 Gb/s links.
Neither is measured at DSCP's relay rate (0.5 MB/s, 4 Mb/s), which is why (3) below is still the experiment.

**The experiments.** (1) A8: `netns_uplink.py`, master against `claude/sync-uplink-2`, two runs each, on a link shaped like the relay. (2) Placement by the uplink the sync itself measures, on namespaces. (3) O1's harness at 360M: int8 against top-k at 3.12% and 2 bits with error feedback, held-out loss against O1's noise floor.

(2) is built: the measurement on 2026-11-03 (`/workers` reports each machine's `uplink_mb_s`, timed from its sync uploads; the fleet card and the app's Network page show it), and the refusal on 2026-11-05 (`e2753bd7`, merged): a pre-training stage whose share of a sync, up and back at its measured uplink, outlasts what D35 lets the other groups cover is left out of a plan, refused by a replan or an admission, and its group dropped at a close while a group without such a machine remains; the worker raises `uplink-slow` from the sync reply. LoRA is never judged, and unknown is not slow. `netns_chaos.py --scenario 12` runs it with node-a's link shaped like the relay.

**It is answered when** (1) has a verdict, (2) refuses a pre-training group to a machine whose sync would outlast its interval and says why, and (3) has either stayed inside the noise floor at a thirtieth of the bytes or been shown not to.

(3) was measured on 2026-12-09 and 10 ([`RELAYED_MACHINE.md`](RELAYED_MACHINE.md) section 3.3, [`o16-results.json`](o16-results.json)): simulated SparseLoCo on O1's harness costs +0.182 held-out at the paper's 3.12% (ten times the noise floor, two runs each arm agreeing to 0.014); the best setting tried, 25% with no error decay, costs +0.025 at 500 steps and +0.031 at 2,000, for a sync 2.4 times smaller than int8's. No setting stayed inside the floor, and the gap did not close on the longer run. int8 stays the sync; placement (3.2) handles a relayed machine. O16 is answered for this pool's regime.

---

## 4. Closed by the 2026-09-07 review

Recorded so they are not researched again.

| Question | Closed how |
|---|---|
| Is the campus link fast enough to ignore bandwidth? | No. Spike 1: 9.8-26.6 MB/s measured, not the 125 MB/s an outside estimate assumed. Adapter exchange is 7.5-20.4 s per group per direction, not 0.24 s |
| Is a LoRA adapter small enough to ignore? | No. All-linear at `r=16` on a 32B base is 100.1 M parameters, 200 MB in bf16, not 30 MB |
| Should a resumed run be bit-exact against an uninterrupted one? | No, and it cannot be. Spike 8 measured CPU against CUDA diverging 144x more than CPU against CPU; a resumed run lands on different hardware by design. Test state completeness exactly, and loss within the calibrated tolerance |
| Should the fingerprint be the identity? | No. The key is the identity; anything a worker computes, a worker can forge |
| Does the front end need a second backend language? | Not for a measured reason. The orchestrator's unreachability was the averaging holding the event loop, and that is fixed |
