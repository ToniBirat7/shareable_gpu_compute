# Locked Decisions

Decisions we hold to unless new evidence overturns them. Each records the alternative rejected and why, so we do not silently re-litigate.

Requirements captured in `REQUIREMENTS.md`. Revise deliberately, with a dated note, not by drift.

---

## D1. Training engine: PyTorch

**Decided.** PyTorch is the training engine.

Rejected: **Burn** (Rust-native, CUDA+Metal, one binary) because it is young, warns of breaking changes, has no binary-record backward compatibility, and would be load-bearing for the entire project. Rejected: **llama.cpp/GGML** because it cannot train at all ([#18805](https://github.com/ggml-org/llama.cpp/issues/18805): no backward for `SET_ROWS` or `FLASH_ATTN_EXT`, broken across b7405..master). Rejected: **LibTorch/tch-rs** because there is no official build with MPS.

Cost accepted: the worker now contains a Python runtime. D4 addresses this.

**Revisit if:** Burn ships a stable release with proven cross-device gradient parity, or PyTorch's client footprint becomes the binding constraint on adoption.

---

## D2. First workload: LoRA / QLoRA fine-tuning

**Decided.** The first real workload is parameter-efficient fine-tuning, not training from scratch.

Why: ~19 GB across ~4 devices for a 26B base, versus 416 GB for full fine-tuning. Only ~1% of parameters are trainable, so the state that must stay coherent across machines is megabytes. It exercises the whole machinery (forward, backward, handoff, failover) at a fraction of the compute budget. Petals proved the shape in 2022.

Adopt **Petals' ownership split**: nodes hold *frozen* layers and return gradients with respect to activations; the initiating client owns the adapter weights. This dissolves multi-tenancy, most of the trust problem, and the need for distributed consensus on trainable state, in one design decision.

Training from scratch stays on the roadmap and is bounded: ~350M in ~12 hours, ~1B in ~4.4 days on 100 laptops at 25% MFU. Above ~3B it becomes a compute-budget problem no engineering fixes.

---

## D3. Nvidia first, Apple Silicon in v2

**Superseded by D40 (2026-11-07):** NVIDIA only on every platform; a Mac installs and coordinates but never trains.

**Decided.** v1 targets CUDA. Macs are not first-class participants in v1.

Why: it removes the single largest source of engine risk and keeps PyTorch viable, since PyTorch's Mac path is MPS and no LibTorch ships with it.

Cost accepted honestly: this excludes a large share of student laptops and weakens the "use the idle compute around you" premise. It is a sequencing decision, not a permanent one.

**Resolved by `REQUIREMENTS.md`:** Tier 2 is explicitly RTX 3060/4060/5060-class laptops, so Nvidia-first matches the stated cohort. Macs return in v2.

---

## D4. Worker = native Rust supervisor + embedded Python/PyTorch runtime

**Decided.** This is how D1 and the one-click requirement coexist.

```
dscp-worker  (Rust, native, signed, ~15-30 MB)
  ├─ installer, updater, system tray, battery/thermal guards
  ├─ networking: QUIC control plane, Tailscale/headscale connectivity
  ├─ tensor transport at layer boundaries
  └─ supervises ──► python runtime (embedded, isolated, fetched on first launch)
                      └─ PyTorch: forward, backward, optimizer
      local socket IPC between the two
```

The user installs one signed thing and clicks once. The Python environment is **fetched on first launch and isolated inside the install directory**, never touching a system Python. This is [LTX-Desktop's pattern](https://github.com/Lightricks/LTX-Desktop/blob/main/docs/INSTALLER.md) and it is proven.

**The embedded runtime must be a relocatable interpreter, not a virtual environment.** Spike 3 found that on a filesystem without symlink support (NTFS/`fuseblk`, common on external drives), `python -m venv` fails on its `lib64 -> lib` link, `--copies` does not help, and `uv venv` fails symlinking the interpreter. A `python-build-standalone` tree copied with symlinks dereferenced works. Two corollaries: the runtime ships `EXTERNALLY-MANAGED`, which must be cleared for our private runtime before pip will install into it; and provisioning must be verified by **importing** the package, never by checking that a directory exists, because a partially-written runtime looks complete on disk.

**Amended 2026-09-01 (#28), narrowing that rule to the case it was found in.** `provision` builds a venv, because on the filesystem a laptop actually has, a venv works and is one command. The rule holds where it was discovered: on a symlink-less filesystem venv creation fails, and it now fails with the Spike 3 explanation and the `cp -rL` workaround rather than a stack trace. The runtime lookup scans for any directory under `runtime/` containing `bin/python3`, so a hand-copied relocatable interpreter is still found and still used - the two approaches coexist rather than one replacing the other. What is *not* negotiable is the second corollary, and it is now enforced twice: a freshly built runtime must import the pinned torch, `transformers` and `bitsandbytes`, and on a GPU machine must complete a matmul on the card, before it is allowed to become the runtime.

**The signature in the diagram is real as of #28.** It was aspirational for the whole of v0.1.0 through v0.3.0: `SHA256SUMS` shipped with no signature, and a checksum served from the same release as the binary authenticates nothing. An Ed25519 public key is now compiled into the binary and embedded in the installer, and both refuse a release it does not verify. See AUDIT.md 10g for why this rather than a paid certificate.

Rust owns everything that faces the network or the OS. Python owns only the training step. This preserves the security argument that motivated Rust: untrusted tensors from classmates' machines are parsed in a memory-safe language before anything reaches the interpreter.

**Be honest about size.** The prior plan's "25 MB installer" is not achievable with a CUDA-capable training backend. LTX-Desktop measures ~10 GB on Windows/Linux for a comparable stack. Modern PyTorch wheels bundle their own CUDA runtime libraries, so no separate toolkit install is needed, but the download is large. Stage it: small signed installer, runtime fetched on first launch, progress shown.

**Hard limit, unchanged:** the NVIDIA *kernel driver* cannot be auto-installed by anyone. It needs admin. Our users have one because they game. Detect, degrade, and explain in one sentence.

---

## D5. Do not use `torch.distributed` for cross-node communication

**Decided.** We implement our own transport at layer boundaries.

Gloo is the only backend available on this kind of network and it is slow, and it segfaults on gradient packets above ~1 GB. NCCL assumes datacenter interconnect.

More fundamentally, this is the **rCUDA rule**: distribute at the neural-network computation-graph level, never below it. `torch.distributed` collectives assume a homogeneous, reliable, low-latency fabric. We have none of those. We move one activation tensor per stage boundary and do milliseconds of compute between transfers.

### Checked 2026-10-03: tensor parallelism between machines stays refused, on a cable too

Tensor parallelism slices every weight matrix across the cards and sums the parts twice per layer, so a token decoded through `L` layers on two machines makes `2L` round trips where a pipeline makes one.
For Qwen2.5-7B (28 layers) that is 56 round trips: 315 ms a token on the Wi-Fi measured here (5.62 ms a hop), against the 23 ms a token the pipeline ran at over the same Wi-Fi, and 20 ms on the cable (0.36 ms a hop), against about 0.6 ms of compute per layer that it could at best halve.
A training step moves `4L` whole hidden states where a pipeline moves two per boundary: sixty-four times the bytes at 32 layers.
Others measured the same on home hardware: prima.cpp timed a tensor-parallel system at 459 ms a token on an 8B over Wi-Fi, against 15 ms for the same model kept on one device.
The rule is one layer's compute against one round trip, and a GPU makes a layer take under a millisecond, so no link this pool will have qualifies.

**A machine with several cards** is the one place tensor parallelism is used elsewhere, and it is still not the first thing to build here.
Today the worker registers and uses the first card only.
The order is: one worker per card, then layers placed across the cards in one process, and tensor parallelism only for two matching cards serving a bf16 model whose time account (D38) shows a stage bound by arithmetic.
The first two work with 4-bit weights; the third does not.

Full analysis, sources, and an outside report checked claim by claim: `research/TENSOR_VS_PIPELINE.md`.

---

## D6. Topology: hybrid groups, never one deep pipeline

**Decided.** 100 devices means roughly **10 groups of 10 pipeline stages, data-parallel across groups.**

A 100-stage pipeline is 49.7% bubble at 100 micro-batches, and 1F1B requires 1.7 GB of in-flight activations per stage on a 6 GB device. It is memory-infeasible before it is bandwidth-infeasible. At 10 stages with 100 micro-batches: 8.3% bubble, 168 MB in-flight. Both fine.

Consequences:
- **DiLoCo/DeMo apply between groups, not within them.** They are data-parallel and need a full replica per participant; each *group* collectively holds one replica. That is where the 500x communication reduction lands.
- Churn is survivable: losing a device kills one group, not the whole run.
- The orchestrator's hardest job is **choosing G and P** and assigning devices to groups by capability and network locality. That is the real research contribution, close to what prima.cpp's `Halda` does for inference.

### Revised 2026-08-21 after Spike 1 measurement

Spike 1 measured real Wi-Fi and the planning assumption was wrong by ~6x. Effective bandwidth was
**67-213 Mbps, not ~400**, so a 33.6 MB boundary transfer takes **1.78 s best case and 3.99 s
worst**, not 0.67 s. Against 4.10 s of compute, the margin falls from **6.1x to between 2.3x and
1.0x**. See `SPIKE1_RESULTS.md`.

Two changes follow:

**Prefer shorter pipelines.** Target **4-6 stages per group** rather than 10, and recover scale
through more data-parallel groups. With a ~1-2x compute-to-communication margin, every extra stage
adds a hop that no longer hides behind compute. Shorter groups also shorten churn recovery, since
fewer peers are disrupted per failure.

**The solver needs per-link, per-direction throughput, not just VRAM.** Spike 1 found a **2.7x
asymmetry between two laptops in the same building** (26.6 vs 9.8 MB/s sustained), caused by one
machine's 162 Mbit/s receive path, and the *better-specified* radio was the slower uploader. The
two peers were also on different 5 GHz channels, so traffic crossed two wireless hops. Hardware
specs do not predict link quality; the solver must measure actual pairwise directional throughput
and place the slowest links at the fewest boundaries.

### Built 2026-09-01 (#31), and the paper's outer optimiser did not survive contact

DiLoCo between groups was specified here from the beginning and was unbuilt until now: `grep -rn
diloco` found a spike and two docstrings saying it was not there.

What that cost was not the redundancy `#12` reports. `corpus.shard()` splits the corpus by group
and the trainer calls it, so a G=2 job trained group 0 on half the data, and `#12` shipped group
0's adapter - the other half was discarded rather than duplicated. Measured on a data-limited
synthetic problem: one group 0.0929 held-out, two unsynced groups **0.3154**, which is three times
worse.

With averaging every 10 steps, two groups reach 0.0876 and four reach 0.0703 - monotone in the
number of groups, which is this decision's actual claim.

**The paper's outer momentum of 0.9 measured consistently worse than plain averaging, and the
default is now 0.** Degradation is monotone in the momentum (0.0 -> 0.0876, 0.3 -> 0.0882, 0.6 ->
0.1141, 0.9 -> 0.1811) and plain averaging won at every sync interval tried (5, 10, 20, 40) and at
every run length, including 400 outer steps - so this is not a "too few outer steps for momentum to
warm up" effect, which was the first hypothesis and was wrong.

The likely reason is a property of the workload rather than of the algorithm: with a small corpus
the groups converge toward *different* optima, so the pseudo-gradient is dominated by disagreement
between groups rather than by consistent progress, and momentum accumulates that disagreement.
DiLoCo was measured on LLM pre-training, where data is effectively unlimited and nothing overfits.
Fine-tuning a LoRA on a student's dataset is the opposite regime.

**This is one synthetic problem, not a language model.** The mechanism above is an explanation
rather than a measurement, and a real multi-GPU run should check it. Until then the default is the
value that measured better rather than the one that is published. `scripts/spikes/spike10_diloco_outer.py`
reproduces all of it.

---

## D7. Transport: QUIC control plane, TCP data plane behind a trait

**Decided.** QUIC for control, TCP first for bulk, both behind one interface so the choice is configuration rather than a rewrite.

QUIC's decisive win is **connection migration**: connections are keyed by Connection ID, not the IP/port 4-tuple, so a session survives a laptop roaming between access points. Our nodes are the most mobile anyone has built a training cluster from.

QUIC's cost, omitted from the prior plan: 2-4x CPU per byte, and macOS has no UDP GSO, making it syscall-bound near 137 MB/s and up to 16x slower than TCP on bulk under Wi-Fi loss. With D3 (Nvidia-first) this matters less in v1, but the trait keeps the option open.

Also decided: **not HTTP/3** (HTTP semantics are overhead on a tensor path), **not gRPC** (heavy codegen for one header plus a blob), and **drop base64** from the wire (33% inflation, two CPU passes per hop).

---

## D8. Connectivity: relay-first mesh, self-hosted

**Decided.** Adopt Tailscale's DERP model, self-hosted via headscale plus a relay on a university VPS.

The property that matters: every connection *begins* relayed and upgrades to direct opportunistically, so **connectivity never depends on hole-punching succeeding**. Under campus AP isolation, which blocks layer-2 forwarding between peers on the same SSID, we land in the relayed tier: one extra hop, not a failure.

Self-hosting keeps the institution in control with no third-party dependency and no per-seat cost.

**Rejected: mDNS and UDP-broadcast discovery** (exo's design). It is precisely the mechanism AP isolation blocks. Building it would be building the one thing guaranteed to fail on the target network.

**Amended 2026-10-01 (D36).** The rejection stands for what it was about: discovery as the mechanism a pool depends on.
mDNS is allowed as one optional rung of a new machine's first contact with a coordinator, tried after a join link and the campus DNS, never required, and never used for peer addresses.
On a home or office network it makes a pool appear with nothing typed; under AP isolation it finds nothing and costs a second.

---

## D9. Orchestrator stays Python

**Decided.** The existing `daemon/` becomes the orchestrator: scheduling, group assignment, ledger, dashboard API. It runs on one machine we control.

This matches INTELLECT-2, which chose a centralised orchestrator deliberately and documented it as a simplification rather than a failure. It also preserves 672 passing tests and a working dashboard.

---

## D10. v1 success = real deployment, ~100 devices, one-click

**Decided,** with the timeline stated plainly rather than optimistically.

This is the full product: signed installers, tray app, churn handling, non-technical users. Realistically **12-18+ months** solo. Every milestone in the demo tier (4-10 devices, manual setup, Tailscale prerequisite, ugly CLI) is a prerequisite, not an alternative.

Sequencing that follows: get 4 devices fine-tuning with manual setup, then harden, then package, then scale. Do not build the installer for something that does not yet work.

---

## D11. Ship the Tier 1 headless service before the Tier 2 tray client

**Decided.** v1 is the lab-machine service, not the student laptop app.

Tier 1 (`REQUIREMENTS.md` §1) is admin-enrolled workstations running a headless background
service. No tray, no battery/thermal/gaming guards, no consent flow, no urgent signing, no
non-technical users. It is a dramatically smaller v1 than 100 student laptops and it produces a
**working network that Tier 2 clients can later join**.

It also solves the cold-start problem that emptied Petals' swarm: the pool is useful on day one
regardless of how many students have installed anything.

Sequencing: Tier 1 service → distributed LoRA proven on stable hardware → tray client and guards →
open to students.

**"Service" here means `systemd`.** D20 rules out a Windows Service, so a Windows Tier 1 machine is
a logon task and needs auto-logon to behave like an always-on anchor. Linux is the preferred Tier 1
platform.

---

## D12. Public training data only in v1, plus data-locality scheduling

**Decided.** The pool is declared public-data-only, enforced by policy and stated in the UI.
Additionally, the scheduler keeps the **first k layers on the submitter's own machine** so that
raw-adjacent activations never leave it.

Why this is not optional: sending intermediate activations to peer machines is architecturally
identical to split learning, where reconstruction attacks are documented and active. Activations
retain substantial information about raw inputs several layers deep, and attacks such as UnSplit
and ARES recover training samples from the activation stream using only the model architecture.
**A classmate running a worker can potentially reconstruct another student's training data.**

Rejected for v1: cryptographic and perturbation defences (NoPeek, R³eLU, orthogonal projection).
Real accuracy and complexity costs, and disproportionate before the system works at all.

**Resolved mechanism (3 layers):**
1. `--dataset-privacy public` submission flag, declared in the UI.
2. First-*k* layer retention on the submitter's own node.
3. **`--tier1-only`** forces a job to execute strictly across institutional lab machines, never
   routing activations to student laptops. This, not first-*k*, is the answer for sensitive data.

**Caveat on first-*k*, which must not be overstated.** The literature shows deeper splits
progressively weaken reconstruction, but also that privacy risk is **highly non-uniform across
layers with sharp transitions not predicted by depth alone, and there is no single safe depth
across architectures**. Treat first-*k* as defence in depth. Measure per base model before
claiming any specific *k* is safe.

### Revised 2026-08-30: first-*k* never covered the labels

The mechanism above was written for the activation stream and is silent about the one thing that
carries the data in plaintext.

For a causal LM the labels are the input ids shifted by one, so **the labels are the raw text**.
Only the last stage computes the loss, and first-*k* pins the submitter to the **first** layers.
So the decision as originally written defends the submitter's data against reconstruction from
activations while handing the same data to the last stage in the clear, and nothing in the
three-layer mechanism covers it.

This was invisible for as long as it was untestable: every job so far trained on a hardcoded
public string, so no labels of consequence ever moved. It would have become true the first time a
real dataset was attached.

**Decided: labels travel forward with the activation, and `--tier1-only` is the answer for private
data.** A `batch x seq` int64 label tensor is about 5 KB against a 2.62 MB activation, so this
costs nothing in bandwidth. What it buys is that the exposure is **explicit rather than
accidental**: the code says the last stage receives the submitter's text, instead of a comment
claiming it does not.

Rejected: **closing the pipeline into a ring**, putting the head and loss on stage 0 beside the
embedding. It is the only option that preserves first-*k* as written, and tied embeddings already
half-colocate the weights, so it is less exotic than it sounds. Rejected because it adds a boundary
hop to every step for the life of the project in order to defend a mechanism this decision's own
text calls defence in depth that must not be overstated - and which the literature says has no
single safe depth anyway. Paying a permanent per-step cost for a defence we decline to make a
claim about is the wrong trade.

Rejected: **both ends reading the same shard**. Cheapest to build, identical exposure, and it
leaves the leak undocumented. Being explicit is the entire value of the chosen option.

**Consequences.** `--tier1-only` stops being a thing this decision assumes and becomes a thing
that must exist: it is now the *only* mechanism that protects a private dataset, so it is
load-bearing rather than an extra. The `--dataset-privacy` flag must refuse a non-public dataset
on a pool that includes Tier 2 unless `--tier1-only` is set. And first-*k* must be described as
what it is - a defence against activation reconstruction, and not a data-locality guarantee.

---

## D13. Phi-accrual failure detection, and optimise recovery over detection

**Decided.** No fixed heartbeat timeout. Use a **phi-accrual detector** that fits mean and variance
of recent inter-arrival times and emits a continuous suspicion score, with different thresholds
driving different actions: stop dispatching new micro-batches at low suspicion, drain and reassign
only at high suspicion.

Rejected: the sub-2-second fixed timeout. A short fixed threshold on a jittery shared medium cannot
distinguish "dead" from "slow", and campus Wi-Fi shows multi-second spikes under contention. Every
false eviction costs a real group drain and reassignment.

**Detection speed is not the bottleneck.** Reassignment requires a standby to page in its weight
shard, which is tens of seconds even with `mmap`. Detecting in 2 s rather than 10 s changes nothing
when recovery takes 60 s. Invest in **warm standbys with shards already paged** and **Petals-style
client-side activation caching**, so a replacement replays from the cached stage input instead of
restarting the job.

**Constraint:** QUIC connection migration (D7) means a laptop roaming between access points keeps
its session across an IP change. The failure detector must not treat that as a failure. Transport
and detector have to agree.

---

## D14. Credits meter verified work, not attachment time

**Decided.** Credit accrual is based on **completed, verified micro-batches**, not wall-clock time
connected.

Why: a node that joins a pipeline group and then leaves mid-step has *negative* value. It stalled
every other node in its group and forced a recovery. Per-second accrual rewards exactly the
behaviour that hurts the pool most.

Also decided: meter in useful FLOPs or completed micro-batches rather than GPU-seconds, because a 4090-second and a 3060-second are not the same good.

**Verification must use a tolerance, never exact comparison or hashing.** Spike 2b measured this directly: the same computation on an AMD Ryzen 5 6600H and an Intel i7-12700H produced gradients differing by up to **1.49e-08**, while identical code on one machine was bit-exact. Different BLAS microkernels and SIMD paths reorder floating-point reductions, and float addition is not associative. **An honest peer on different hardware produces different bits**, so output hashing would flag every heterogeneous node as a cheat. Compare within a tolerance calibrated against measured cross-hardware divergence (0.125 ULP at float32 here; expect more in bf16 and more again across CUDA architectures). zkML remains non-viable at these overheads.

**Built 2026-09-01 (#33), and what "verified" means today.** `tolerance.py` had
been calibrated since Spike 8 with no caller; `corroborated_steps` compared step
counts and called that verification. The gap is now filled by TOPLOC-style
commitments: a stage commits to the top-k by magnitude of each sampled boundary
activation plus the tensor's norm, the orchestrator samples claims to challenge,
and a recomputation is compared within the calibrated tolerance. Three checks -
the committed values, that they really are the largest, and the norm - because
each catches an attack the others pass.

Two consequences worth recording in the decision itself. **A commitment is only
checkable where the weights that produced it still exist**, so claims are
challenged at checkpoint or outer-sync boundaries and an unreconstructable claim
counts as neither verified nor failed. And **commitments are made at float32
even in a bfloat16 run**, because bfloat16's calibrated bound is 15% relative
and this decision's own module says 15% admits a great deal of dishonest work.

**The verifier is a Tier 1 anchor, and that is D16 applied to verification.** A
verdict decides whether somebody is paid, so it comes from a machine an
administrator controls rather than from a volunteer laptop that could be the
node being checked. It recomputes **stage 0 only** - a later stage's input is
its upstream neighbour's output, so checking one means recomputing the whole
prefix - and it **refuses rather than approximates** a stage it cannot
reconstruct, because a verifier guessing at a missing prefix would condemn a
node that did nothing wrong.

**A failed spot-check is not paid.** `meter` emits a zero-credit `rejected`
entry and `dscp.audit` records what the node would have earned. Unchecked work
is still paid: refusing would make credit depend on the sampling rate rather
than on the work.

An anchor asks for a spot-check whenever it has no assignment, and only then: a
verifier does a full forward, so a machine that stopped training to audit
somebody else would trade the pool's work for its own honesty check.

**Not yet closed:** later stages stay unverifiable until the prefix
recomputation is judged worth its cost. And a dishonest verifier can still send
wrong numbers - it cannot decide a verdict, because the orchestrator judges,
but Tier 1 is the only thing standing between that and a false rejection. See
AUDIT 10l.

**Post-training evaluation is unmetered (owner, 2026-10-31).** The finished-job
eval (held-out perplexity and the micro-benchmark, `design/EVALS.md`) is part of
the job's agreed cost: the machine that runs it earns no credit for it, and the
submitter pays nothing extra.

---

## D15. Hard cap on local model cache, with the number visible

**Decided.** `mmap`-cached base models are capped, LRU-evicted, and the current usage is shown in
the tray or status output.

A single 8B model at 4-bit is ~5 GB. Several across a term is tens of GB on a personal laptop.
Students uninstall over a surprise 50 GB, and that is a rational response. Default cap to be set
from real measurement; the requirement is that it exists and is visible.

---

## D16. Gang scheduling is anchored on Tier 1

**Decided.** Jobs are sized to run on Tier 1 lab machines alone, and **accelerated** when Tier 2
students are online, rather than requiring N volunteers to be simultaneously present.

A job needing 20 volunteer peers for 45 minutes needs all 20 at once, which is gang scheduling under
churn. Anchoring on the always-available Tier 1 core makes the problem tractable and turns student
laptops into elastic speedup rather than a hard dependency.

Still open, to be decided when the scheduler is designed: whether jobs may **grow** mid-run as peers
join, and what prevents one user monopolising the pool.

---

## D17. Jobs grow by adding data-parallel groups, never by resharding a pipeline

**Decided.** Pipeline groups are immutable for the life of a run.

Resharding a pipeline mid-run means moving weight shards and invalidating in-flight state, which
cascades bubbles through every stage. Instead, newly joining workers are pooled into a **new
data-parallel group** and admitted at the **next ~500-step DiLoCo outer-sync boundary**, where they
receive current weights plus outer momentum. Elasticity with zero mid-step disruption.

Node loss *within* a group is handled by standby promotion (D13), not resharding.

**Sharpened 2026-09-01 (#32).** A group that loses a stage is now replaced **as a whole**, on
whatever is spare, while the other groups keep training - and the replacement is allowed a
different number of stages and a different layer split from the group it replaced. That is not a
breach of this decision: nothing that is *running* is resharded. The distinction that makes it safe
is that groups meet only at the outer sync and exchange adapters rather than activations, so a
replacement has no peer waiting on a tensor from the group it succeeded.

**The caution this decision has not answered.** SWARM's 32-hour preemption trace shows a pipeline
drifting to **45% of optimal within a day** without periodic rebalancing. Immutability buys zero
mid-step disruption and pays for it in drift: every replacement is placed against the pool as it
stands at that moment, and nothing ever revisits an arrangement that was good when it was made.
Unmeasured here, because our runs are hours rather than days. It is the thing to look at first if
that changes.

Two consequences to engineer for:
- Admitting a group means a **full model transfer to each of its nodes**, a bandwidth burst at sync
  boundaries. Schedule against relay capacity.
- DiLoCo's outer optimizer must tolerate a **varying number of groups** between rounds. Outer
  momentum assumes a stable participant set; arrival and departure need explicit handling rather
  than being left to averaging.

---

## D18. Gaming guard: foreground fullscreen primary, foreign GPU load secondary

**Decided.** A Tier 2 worker yields when either signal fires, and yielding is never treated as
failure.

**Primary - foreground fullscreen.** Windows: `GetForegroundWindow()` then `WS_EX_TOPMOST` or an
active D3D/Vulkan swapchain. Linux: X11/Wayland `_NET_WM_STATE_FULLSCREEN`.

**Secondary - foreign GPU load.** Non-DSCP GPU utilisation above ~75% for more than 3 consecutive
seconds.

**On yield:** send `PAUSE_YIELD` over the control plane. The orchestrator pauses dispatch to that
node **without eviction or a group drain**. This is the same suspicion-versus-action separation as
D13: yielding is a known state, not a fault.

**Implementation correction.** `nvmlDeviceGetProcessUtilization` **does not work on Windows under
WDDM**, which always returns `NVML_VALUE_NOT_AVAILABLE` because the Windows kernel-mode driver owns
memory management rather than the NVIDIA driver. Windows is the primary Tier 2 platform, so
per-process NVML cannot be the mechanism there. Fall back to **total device utilisation minus our
own known contribution**, or Windows performance counters / DXGI. Expect this to be
platform-specific and fiddly.

Also required: battery guard (pause on battery by default) and thermal guard. Note that
hybrid-graphics laptops may run a game on the dGPU while the desktop composites on the iGPU, which
complicates both signals.

**Built 2026-09-02 (#35), Linux only** - `worker/src/guard.rs`. Four things the decision above did
not anticipate:

0. **The battery and thermal guards belong on Tier 1 too.** This decision is written about a Tier 2
   worker, but a lab machine at 92 C should step aside whoever owns it, and a desktop has no
   mains-less state to detect so its battery guard turns itself off unconfigured. Only the
   *fullscreen* guard is Tier 2 by default: a Tier 1 machine is what D16 anchors and verifies on,
   and a student watching a video would take it out of the anchor set for as long as the video ran.
   `DSCP_GUARD_FULLSCREEN=1` enables it on a lab machine that shares a desk.

1. **The implementation correction generalises past Windows.** `nvidia-smi pmon` on Linux reports
   `-` for the `sm` column of every *graphics* process, so "total device utilisation minus our own
   known contribution" cannot be computed there either. The secondary signal therefore fires only
   while our own trainer is not running, where nothing has to be subtracted. That is the case that
   matters most anyway: it is what stops a job being placed on a machine whose GPU is already busy.
2. **A session that will not answer is not an empty desktop.** `Some(false)` and `None` are
   different answers. A headless lab machine has nothing to yield to; a Wayland compositor whose
   IPC we do not speak is a *missing* signal, and a missing signal never fires a guard. `doctor`
   says which of the two a machine is.
3. **The hysteresis is asymmetric.** Firing takes 4 s (this decision asks for more than 3);
   releasing takes 60 s of continuous quiet. Yielding costs the pool a node, un-yielding costs a
   model load, and a game alt-tabbed for five seconds has not finished.

The heartbeat carries `yield_reason` alongside `yielded`, because a room of unplugged laptops and
an overheating rack are otherwise the same amber chip. It is free text and never branched on, so a
worker one release ahead can name a guard the orchestrator has not heard of.

---

## D19. Support dense decoder-only transformers; run everything else single-node

**Decided.** We split **dense decoder-only transformers** (Tier A). MoE decoder-only is v2.
Anything that fits on one device runs on one device. Encoder-decoder, U-Net and diffusion are out
of scope.

Rejected: "support every architecture." The architectures that are hard to split are the same ones
that never need splitting. ResNet-50 is 25.6M parameters (0.05 GB in bf16) and fits on a 6 GB
laptop a hundred times over; distributing it would add network latency to a workload with no memory
pressure to relieve. llama.cpp's RPC documentation states the general case directly: if the model
fits on one node, distributing it makes it slower.

Pipeline parallelism needs a deep, mostly-linear chain of similar-cost blocks with narrow
interfaces and no long-range connections crossing cuts. Decoder-only transformers satisfy all
three. CNNs and U-Nets fail the third: a skip from layer *i* to layer *j* must propagate through
every intervening stage as an identity mapping, and for U-Net-style long skips this dominates
inter-stage traffic.

**The mechanism** is the `nn.ModuleList` convention: practically every decoder-only model in
`transformers` exposes its blocks at `model.model.layers`, so a contiguous slice is a valid stage.
PEFT relies on the same convention. `torch.distributed.pipelining` (ex-PiPPy) does tracer-based
splitting and is worth reading, but it is alpha with expected API changes, so it is a reference and
fallback rather than a dependency.

**Four properties the splitter must actually handle** (everything else - attention variant, RoPE
flavour, norm placement, activation - is internal to a block and invisible to us):
tied embeddings (co-location constraint), MoE layers (indivisible, heavy), non-uniform layers
(Gemma 3's local/global interleave changes per-layer KV memory), and non-block modules (the
embedding table can be several GB).

**Fail loudly on anything unprofiled.** Reject at submission rather than splitting on a guess.
Silently mis-splitting produces wrong gradients, which is worse than a refusal.

Full analysis in `MODEL_SUPPORT.md`.

---

## D20. Windows autostart is a Task Scheduler logon task, never a Windows Service

**Decided 2026-09-01 (#29).** The worker starts in the interactive session at logon. It does not register a Windows Service, and it does not use Task Scheduler's *"Run whether user is logged on or not"*, which is the same thing wearing a different hat: that option runs the task in **Session 0**.

`DISTRIBUTION_STRATEGY.md` said the Windows worker registers a Service. That was written before anyone checked what Session 0 costs.

### The decisive argument is Windows', not NVIDIA's

D18's primary yield signal is `GetForegroundWindow()`. **A Session 0 process cannot see the user's foreground window, ever.** Each session gets its own window station, the interactive one is `WinSta0`, and a service is created in a separate non-interactive window station in Session 0. Messages pass only within a desktop. This is documented Windows behaviour since Vista, it is not a driver quirk, and no driver update will change it.

So a Windows Service on a student's laptop cannot tell whether they are playing a game. D18 already records that `nvmlDeviceGetProcessUtilization` returns `NVML_VALUE_NOT_AVAILABLE` under WDDM, so the **secondary** signal is degraded on Windows too. A service would leave Tier 2 on Windows with no working yield mechanism at all.

That breaks the only promise Tier 2 rests on. A student lends a laptop because the thing gets out of the way when they want it. Software that cannot detect that it is in the way will be uninstalled, correctly.

### The CUDA argument is real but murkier than the issue assumed, and it is not what decides this

Stated precisely, because the shape of the uncertainty matters more than the conclusion:

- NVIDIA **documented** that a CUDA application could not run as a service in Session 0 under WDDM.
- **TCC mode, the sanctioned escape, is unavailable on GeForce.** The current CUDA Windows install guide still says so: *"NVIDIA GeForce GPUs (excluding GeForce GTX Titan GPUs) do not support TCC mode."* GeForce is the whole Tier 2 pool and most of Tier 1.
- A driver change **around r352/r361 (2015-16) appears to have lifted the restriction.** An NVIDIA moderator says newer drivers "have worked around this limitation", pointing at driver release notes rather than any specification.
- The current CUDA Windows installation guide **does not mention Session 0 at all**. Not to permit it, not to forbid it.

So: probably works, never documented as supported, no test, no contract. That is a fine basis for a machine you administer and watch. It is a bad basis for an unattended install on hardware belonging to someone who will not read a log, where the failure mode is a silent driver update turning a lab into nothing.

We do not need to resolve it. Even if Session 0 CUDA works perfectly forever, the window station argument above still rules it out for Tier 2.

### Two projects that ship to non-experts reached the same place

Syncthing says it outright: *"starting Syncthing on login is the preferred approach for almost any end-user scenario. The only scenario where running Syncthing as a service makes sense is for (mostly) headless servers, administered by a sysadmin who knows enough to understand the security implications."* Their reasoning is a different one - an unprotected local API - which makes the agreement worth more, not less.

Ollama installs per-user into `%LOCALAPPDATA%\Programs\Ollama` with no administrator rights and autostarts from the interactive session.

### Rejected alternatives

**A Service in Session 0 that launches a helper into the user's session** (`WTSQueryUserToken` + `CreateProcessAsUser`). This is the recommended workaround wherever the Session 0 problem is discussed, and it does work - but `WTSQueryUserToken` **only succeeds for a session where a user is logged on**. It buys nothing on the axis we care about. What it costs is administrator rights, `SeTcbPrivilege`, and a second process lifecycle to get wrong. Strictly worse for v1: same capability, more privilege, more code.

**WSL2.** Tempting, because it would run the existing Linux worker unmodified. It is not a lifecycle answer: a Linux process inside WSL cannot call `GetForegroundWindow` on the host session either, so D18 is no better off. It also carries documented CUDA limitations - no full Unified Memory, restricted pinned memory, `--gpus all` only, Maxwell unsupported. Worth revisiting as a way to avoid a *Windows port* for Tier 1 lab machines; not as a way to avoid this decision.

**The Startup folder** (`shell:startup`), which is what Ollama uses. Task Scheduler instead, for three things the Startup folder does not have: restart-on-failure, a "stop on battery" condition that implements half of D18's battery guard for free, and enumerability - `schtasks /query` lists it and `schtasks /delete` removes it. Ollama has standing complaints (ollama#8783, ollama#14237) about adding itself to Startup silently with no visible way to stop it, and that is a mistake available to us for free.

### What this costs, stated plainly

**The worker does not run when nobody is logged in.** For Tier 2 that is correct behaviour and not a cost - a laptop with nobody at it is usually a laptop that is closed.

For **Tier 1 it is a real cost**, and it reaches further than availability. D16 anchors gang scheduling on Tier 1, and D17 makes a pipeline immutable once placed, so an anchor whose lifetime follows a human's logon session is a materially worse anchor: a logoff at 17:00 fails every job placed on it.

Two consequences follow:

1. **Prefer Linux for Tier 1.** `systemd` has none of these problems, and Tier 1 machines are administered by people who can choose the OS. This is now a recommendation in `DISTRIBUTION_STRATEGY.md`, not an accident of which machines we happened to have.
2. **A Windows Tier 1 machine needs auto-logon to a locked kiosk account**, and that is a lab administrator's decision, not the installer's. The installer must never configure it. The reason is specific: Windows auto-logon stores the password in the registry, in plaintext under `DefaultPassword` if set by hand, or as an LSA secret if set with Sysinternals Autologon - and an LSA secret is retrievable by any local administrator. A departmental machine may be fine with that. The installer cannot know, and a security trade made silently by an installer is the wrong kind of default.

### Implementation notes

- The task runs as **"Run only when user is logged on"**. The other option is Session 0. This is one checkbox, and ticking it silently undoes everything above.
- Restart on failure, and a start delay so the task does not race the NVIDIA driver at logon.
- Visible and removable without the installer: `schtasks /query /tn DSCP-Worker`, `schtasks /delete /tn DSCP-Worker`. Documented in the same place as the install command, not buried.
- ~~Per-user install under `%LOCALAPPDATA%`, no administrator, matching Ollama. An install that needs admin is an install a student cannot do on a managed laptop.~~
  **Amended 2026-11-07 (owner, U41):** the desktop app's installer is per machine, administrator once, because that one step opens the inbound firewall rule (TCP 47599-47620, UDP 47615 and 5353, `desktop/src-tauri/windows/hooks.nsh`) without which a Public-profile network blocks the stage that listens (D28).
  The one-line `install.ps1` stays per user with no administrator, so a student on a managed laptop still has a way in; such a machine dials out and lends without being listened to.
  The agent still starts per user at logon, so D18's guards keep the interactive session.

**Revisit if:** NVIDIA documents Session 0 CUDA under WDDM as supported *and* a Tier 1 Windows deployment actually needs unattended operation that auto-logon cannot provide. Both, not either - the window station limit on D18 is independent of NVIDIA and does not move.


---

## D21. Two workloads, sized by arithmetic: pre-train 1-2B, LoRA 7-40B

**Decided 2026-09-02.** The project supports exactly two things, and both were chosen because the
measured numbers support them rather than because they sounded ambitious.

1. **Pre-training from scratch at 1-2B parameters**, Chinchilla-optimal, verifiable, converged.
2. **LoRA / QLoRA fine-tuning at 7-40B**, so a student can adapt a frontier-class model on the
   department's consumer GPUs.

**Rejected: pre-training 30-40B from scratch.** Not on cost grounds - on arithmetic. `6ND` at
Chinchilla-optimal is 1.1e23 FLOP for 30B. Against this pool's **measured** 4 TFLOPS per GPU that is
**285 years on three machines and about 10,000 GPUs for a thirty-day run**. Three independent routes
agree: 32.4 years even at a physically impossible 100% MFU, 44 years at the 73% MFU Puro-2B actually
measured on consumer cards, ~350 years by rescaling Meta's published A100-hours. The largest model
anyone has pre-trained from scratch on consumer GPUs is **2B, and it took 96 RTX 5090s for 17.6 days**.
D2 already said "above ~3B it becomes a compute-budget problem no engineering fixes"; this is that
sentence with the measurement attached.

**Rejected: full fine-tuning at 30-40B.** Three separate walls, any one of which is disqualifying on
three machines. Memory: 450 GB of state against 23.9 GB of VRAM and 67 GB of host RAM, so it lands on
NVMe, where the measured penalty is 9x for CPU offload and **167x for NVMe** (LLaMA-20B on 4x H100,
0.4 s -> 3.7 s -> 67 s per iteration). Churn: Daly's checkpoint optimum gives **21% efficiency** for a
480-640 GB training state at a 4-hour MTBF, against **98%** for a 244 MB adapter. And licensing: a
full fine-tune ships the base weights, so the base licence attaches, and an MAU cap disqualifies a
licence from "free and open-source" under the Commission's GPAI Guidelines - Llama and Qwen2.5-72B
derivatives lose even the Art. 53(2) documentation waiver. It becomes reachable at **~12 nodes** with
an 8-bit stack, which is a scaling target and not a v1 one.

### Why these two sizes, specifically

| | memory | time on 3 GPUs | Daly efficiency at 4 h MTBF |
|---|---|---|---|
| pre-train 0.5B (10B tokens) | 8 GB AdamW | **29 days** | 90% |
| pre-train 1B (20B tokens) | 16 GB AdamW, 6 GB 8-bit | 116 days (12 GPUs for 30 d) | 83-90% |
| pre-train 2B (40B tokens) | 32 GB AdamW, **12 GB 8-bit** | 463 days (46 GPUs for 30 d) | 76-86% |
| LoRA 32B nf4 | 20.0 GB | ~3.5 days on 30M tokens | 98.6% |

Everything above fits, and the checkpoint efficiency stays in a band where a churning pool converges.
**0.5B is the size that actually finishes on today's three machines**; 1-2B is the size the department
reaches. That is the honest ladder.

**And the corpus fits.** 20-40B tokens is **40-80 GB at uint16** against 645 GB of free disk. This is
the single largest simplification the re-scope buys: at 30-40B the corpus was 1.2-2.4 TB and did not
fit on the pool at any encoding, forcing a streaming-with-remote-cache design. At 1-2B the whole
corpus is a local file, and the entire `cache_limit` / eviction / predownload apparatus that Mosaic
Streaming exists to provide is **not needed and should not be built**.

### What this does not excuse

**The data layer still has to be rebuilt, and the re-scope makes the case sharper, not weaker.**
A `Window` holds Python int tuples, measured with `tracemalloc` at **16.1 bytes per token resident**
over realistic repeating ids. A 1B model's 20B-token corpus is therefore **322 GB resident**, on
machines with 30, 30 and 7 GB of RAM. Read through `daemon/data/store.py` the same corpus costs
**0.18 bytes per token resident** and 40 GB on disk - an **89x** difference, and the difference
between the smallest viable run being impossible and being a file.

**A full-weight training path does not exist.** `worker/trainer.py` calls `requires_grad_(False)` in
three places and trains adapters over a frozen base - correct for D2's workload and unusable for
target 1. From-scratch also needs random init, and it needs the loss-spike machinery that every
published pre-training run reports needing: PaLM restarted ~100 steps back and skipped 200-500
batches; OPT-175B took 35+ manual restarts; OLMo 2 traced divergence to repeated n-grams. That
procedure is only possible over a **replayable** data order, which is a requirement on the data plane
and not a separate feature.

### Both workloads ran on the pool, 2026-09-03

Written a day after the decision, from live evidence rather than from the arithmetic above.

**Pre-training.** Job `80517fa859eb`: SmolLM2-135M from scratch, three data-parallel groups, one
stage each, nine DiLoCo outer steps, 200 steps. Train `11.27 -> 6.30 / 6.16 / 6.02`, held-out
`7.07 -> 6.35` on all three **within 0.009 of each other** across disjoint corpus spans - which is
the outer sync measured rather than assumed, because without it the groups train on different data
and drift. Artefact 269 MB of bf16, 272 tensors, every layer, loads and generates.

**LoRA.** Job `61dccaecc08d`: Qwen3-4B at nf4, one group x **two pipeline stages**, activations
crossing a real Wi-Fi boundary. Loss `3.65 -> 3.14`, held-out `2.93 -> 2.91`, 1.58 s/step. Adapter
504 tensors over layers 0..35 contiguous, all seven all-linear targets, 33 MB.

**What the runs changed about the sizing.** The planner had **no full-weight term at all** - it
modelled weights, KV and activations, which is right for a frozen base and wrong the moment a stage
trains its own weights. It sized the 135M run 29% under. The term is a gradient plus Adam's two
moments and **not** the weight, which the per-layer cost already carries: 4 bytes per trainable
parameter for `adamw8bit` at bf16, 6 for `adamw`, 12 at float32. Now 5% under.

A consequence worth stating because it enforces this decision by arithmetic: **an 8B full-weight
job is refused**, where before it was admitted and would have OOMed. 8B of weights, gradients and
moments is ~48 GB against ~21 GB usable on four 8 GB cards.

**What the runs did not settle.** 4.3M tokens against the ~2.7B a 135M model wants is 600x short of
Chinchilla, so the 135M artefact demonstrates the machinery and is not a good model. The 1-2B band
in this decision rests on the arithmetic above, not on a run - the largest thing this pool has now
actually pre-trained is 135M, and the largest it has fine-tuned is 4B.

**Revisit if:** the pool passes ~12 nodes (full fine-tuning at 30B becomes memory-feasible with an
8-bit stack), or a measurement overturns the 4 TFLOPS/GPU figure the time column rests on.

---

## D22. A bounded overdraft, not a prepay and not an honour system

**Decided 2026-09-07.** Admission estimates what a job will cost its submitter and refuses it when
that would take them past a fixed overdraft floor.
Anonymous jobs are unmetered and therefore unguarded.

D14 settled how credit accrues and how it is verified.
It says nothing about spending, and nothing ever declined a job:
the ledger has always debited the submitter exactly what it credited the pool, and always admitted
them anyway.
The wallet was a ledger.

**Why an overdraft rather than a prepay.**
Strict prepay - refuse any job the submitter cannot already cover - leaves a new student unable to
run anything until an instructor grants them credit or they serve GPU time first.
That is a different act from submitting, and making the department's primary use case wait on an
administrative step is how a pool goes unused.
The floor exists so that a first job needs no grant.

**Why the floor is 50 credits and not 10.**
The number has to be worth something measured, and this pool has the measurements.
A 1000-step run of a 362M model across two groups costs **46.4 credits**;
the 600-step run before it cost 27.8; a 2000-step three-group run would cost 139.2.
A floor of 10 would refuse every real job this project has ever run - strict prepay wearing an
overdraft's name.
Fifty buys one complete small pre-training run, or several exploratory ones, before a student has
earned anything.

**The estimate is the meter's own arithmetic**, evaluated against the plan instead of against
reported progress: `6 x params x tokens`, summed over every stage of every group.
Deriving it any other way lets a job be admitted as affordable and settle as unaffordable.
Two factors are easy to omit and both are large.
A step is `batch x seq_len x microbatches` tokens, not `batch x seq_len` - the trainer reports
12,288 on a run with `batch 3`, `seq 1024`, `microbatches 4`.
And the submitter pays every stage of every group, because G groups do G times the work in the same
number of steps.
Together they understate a 1000-step two-group run **sevenfold**: 6.7 credits against 46.4.

**402, not 409.**
409 says the pool could not run this job; 402 says it could and the submitter cannot pay for it.
The remedies differ - wait for machines, against earn or be granted credit - and a client that
cannot tell them apart will retry the one that can never succeed.

**Queue preference by balance is explicitly not part of this.**
It was proposed and is deferred, because D16 refuses a job it cannot place rather than queueing it:
there is no waiting queue to order.
It becomes a real question only if a queueing policy is ever decided, and building it now would be
ordering an empty set.

**What this does not do.** It does not price a job before planning - the estimate needs the stages,
so the guard lives in `admit` where a plan first exists.
It does not charge for a job that is refused, cancelled before it runs, or planned and never
started: `meter` bills finished work, which is D14 and is unchanged.

## D23. An empty pool is a state, not a failure

**Decided 2026-09-07.** A job whose participants have all left enters `HIBERNATING`, where every
failure clock is suspended, and leaves it when somebody attaches. Losing every machine is a
statement about the room, not about the run.

The requirement is 10-20 student machines present roughly five hours a day. That is a 21% duty
cycle, and the arithmetic everyone reaches for is that a three-day model takes fifteen calendar
days. The consequence nobody reached for is the other 79%: **for nineteen hours a day the pool is
empty**, every day, and the run has to still be there in the morning.

**What happens today, traced rather than assumed.** The longest timer governing a running job is
`START_WITHIN_S` at 600 s; `STALL_AFTER_S` and `YIELD_GRACE_S` are 120 s; the dispatcher ticks every
10 s; phi-accrual crosses `suspect` within a few missed 30 s heartbeats. Nothing pauses any of them.
With zero live nodes, `_recover_groups` finds no healthy group, `_recover` re-plans, `solve()`
raises `no peers offered`, and the job is **rejected**. `_reject` does not settle, so the
contributors are never paid for the work they did; `_recover` returns `True`, so the dispatcher
reports that nothing happened; and `REJECTED` is terminal, so when the students come back at 10 the
next morning nothing looks at the job again.

**Two new states.** `DRAINING` is the graceful path: stop issuing microbatches, finish the ones in
flight, step the optimiser, return unfinished leases, write the checkpoint. `HIBERNATING` is the
resting state, with the stall clock, the start-within clock, phi-driven condemnation and the restart
counter all suspended. Resuming re-solves the topology against whoever is present, which is `plan()`
unchanged; the only new thing is that arriving there from hibernation is normal rather than
recovery, so it must not burn a restart.

**Distinguishing an evacuation from a fault.** The probability of K independent machines crashing
inside sixty seconds is negligible, so a correlated disappearance across groups is an evacuation.
And before condemning anybody, the orchestrator probes its own gateway: this codebase has mistaken
"I am the one who is disconnected" for "they are all dead" in four separate places, and one ping
distinguishes them.

**Rejected: a long fixed timeout.** Ten minutes becomes twenty becomes an hour, and none of them is
nineteen hours; a job that must survive an arbitrary absence needs a state, not a bigger number.
**Rejected: failing the job and resubmitting in the morning.** It loses the plan, the leases and the
credit settlement, and it makes a person the recovery mechanism.

**Cost accepted.** A job that is genuinely abandoned now sits in `HIBERNATING` forever rather than
failing. An operator has to cancel it, and the dashboard has to make an abandoned job obvious.

---

## D24. Device identity is a keypair; the hardware fingerprint is metadata

**Decided 2026-09-07.** A device generates an Ed25519 keypair on first run, keeps the private half
in the OS keystore, and **is** its public key. The hardware fingerprint is recorded beside the key
as metadata. `node_id` becomes a display label.

Scope, decided with it: **devices only.** No accounts, no SSO, no `User` table, for now.

**Why the key rather than the fingerprint.** A fingerprint is a claim a machine makes about itself,
and anything a worker computes, a worker can fabricate. A private key in the OS keystore is the only
part of the scheme that the identified thing cannot forge. Everything durable - credits, sessions,
history - therefore hangs off the key, and a laptop that changes its GPU still holds the thing that
proves who it is.

**Rejected: a fuzzy component match promoting a partial fingerprint match to the same record.** It
was proposed as drift tolerance and it is a way to inherit somebody else's credit balance by
matching three attributes out of five. With the key primary it is also unnecessary, so it survives
only as a hint to an operator that two records are probably one laptop.

**Rejected for now: university SSO.** Real identity and a real support burden, and it answers a
question - who is this person - that device-only scope does not ask yet. The schema is shaped so a
`people` table and a nullable owner is additive.

**The fingerprint excludes MAC addresses** (a dock or a new card changes them, and several platforms
randomise them per network) and is stored hashed. It is a stable cross-context identifier for a
student's personal machine, so what it records is told to the student in the enrolment UI, in plain
text, before they click.

**Pairing is a short code.** The worker prints `GPU-7X2K`, the student types it into the portal, and
the device is bound to that browser. Single-use, short-lived, rate-limited, and carrying no
authority of its own. It is what turns device identity from an operator concept into something a
student does in ten seconds.

---

## D25. The corpus is leased, never derived from the group count

**Decided 2026-09-07.** The orchestrator owns the global order and issues each group a half-open
**range of positions** for the coming interval. A stage no longer computes its own share.

D21 made the corpus order a pure function of `(window count, seed, epoch)` that takes no group
count, precisely so that `G` could change. The derivation on the other side undid it:
`lo = total * gid // groups` is exact only while every group agrees on `groups`. Measured against
the real 124,267-window corpus, admitting a third group while two still believe `G=2` gives spans
`[0, 62133)`, `[62133, 124267)` and `[82844, 124267)` - **41,423 windows trained twice, 33.3% of the
corpus.** Re-slicing everyone restores an exact cover and moves every group's span underneath it,
and a group's position is derived from its step count inside that span.

A lease makes coverage a property the orchestrator can state and test: issued at most once per
epoch, and completed plus outstanding plus unissued equals the whole range. It also collapses four
problems into one mechanism. Join: ask for a lease. Leave: the lease expires and returns. Return:
ask for a lease. Twice as fast: ask twice as often.

**A reclaimed range goes back whole, so some of it is trained twice.** Tracking progress inside a
lease requires the holder to report it, and the holder is the thing that stopped reporting.
Re-training a few hundred windows is a rounding error against a corpus; a hole is silent and
permanent. **Duplicate over gap, deliberately.**

`daemon/data/leases.py` and its fifteen tests landed 2026-09-07, wired to nothing. The trainer still
derives `lo`/`hi` from `--groups`, and the whole run's batches are still materialised at process
start, which is why a span cannot change without restarting the trainer.

---

## D26. One coordinator, SQLite, and no second backend language

**Decided 2026-09-07.** The orchestrator stays a single Python process over SQLite. The participant
service is more tables and more routes in it, not a new service beside it.

D9 already decided the orchestrator stays Python. This extends it to the things a participant
service invites: a separate real-time gateway, and a separate database with its own ORM.

**Rejected: a Rust gateway for real-time updates.** It was proposed to keep concurrent dashboards
from starving the Python GIL. The measured problem was different and is fixed: the orchestrator went
unreachable for one to two minutes per outer step because the averaging held the event loop, and
`asyncio.to_thread` solved it. A third language is a permanent cost against a load nobody has
measured. Server-sent events from FastAPI is the same feature at none of the price.

**Rejected: a relational service database with an ORM.** SQLite in WAL mode serves a department, and
the store already survives an orchestrator restart mid-job. The shape of the proposed schema is
right and is adopted - `devices`, `sessions`, `jobs`, `credit_entries` - and it is adopted as
tables, not as a second datastore.

**Revisit if:** the closed window during an outer step exceeds what the dispatcher can allow. That
is the measurement that ends single-coordinator, and no amount of tuning postpones it. It is O2 in
`research/RESEARCH_REGISTER.md`.

**Amended 2026-10-02 (D37).** One coordinator *at a time* is what this decided, and that stands.
What no longer stands is that nothing holds a copy: eligible machines keep a replica of the database
and one of them can be elected when the coordinator is gone. Two never write.

---

## D27. A late contribution is merged inside a staleness bound and re-seeded beyond it

**Decided 2026-09-07, in shape. The numbers are open.**

A group that returns with a pseudo-gradient computed against old weights is not automatically
discarded and not automatically merged. Inside a bound its contribution is damped by staleness and
merged; past the bound the group is re-seeded from current weights and its local work is discarded.

**Why not simply merge everything.** An update computed two days ago points somewhere the loss
surface no longer is. Past some staleness it is noise with a plausible norm, which is worse than
nothing because it is indistinguishable from signal.

**Why not simply discard everything late.** That is the current behaviour by another name, and it
throws away exactly the contribution the requirement exists to capture: the person who trained for
five hours on Tuesday and reconnected on Thursday.

**What is not decided, and must not be guessed.** The bound itself, the damping exponent, and
whether a direction test against the outer momentum is part of it. All three are functions of the
outer momentum vector, and **D6 measured this project's outer momentum at 0** - on one synthetic,
data-limited problem, which D6 itself flags as the wrong regime for the conclusion. At `mu = 0` the
momentum buffer is the zero vector and a cosine test against it is undefined rather than merely
uninformative.

So the first piece of work under this decision is a **measurement, not an implementation**:
outer momentum at `mu in {0, 0.5, 0.9}` on the real 362M FineWeb-Edu run. See O1 and O3 in
`research/RESEARCH_REGISTER.md`. Building the staleness machinery before that measurement means
building it against a vector that may be identically zero.

**One correction to the published recipes, recorded so it is not reintroduced.** Zeroing a worker's
inner optimiser moments belongs to **re-seeding**, not to every outer sync. Zeroing them on an
ordinary sync discards the state that took `sync_every` steps to build, which is not what DiLoCo
does.

---

## D28. Wire + Wi-Fi: a link is a list of paths, and the cable goes first

**Decided 2026-09-23.** Every machine advertises every interface that can carry the data plane, labelled `wired`, `wireless`, `tunnel` or `other`.
A stage that dials is handed all of its peer's addresses in order: the path a probe measured, then the cable, then the address that routes to the orchestrator, then the rest.
Wi-Fi keeps the control plane - registration, heartbeats, assignments, progress - and the cable carries what is heavy: pipeline activations, outer-sync shards and checkpoints.

**Why.** A worker used to report one address, the one its kernel picks to reach the orchestrator, which on a laptop is Wi-Fi.
Two laptops joined by a cable therefore sent every activation through the air beside it.
`research/WIRED_LINKS.md` measured what the cable is worth: pre-training at 1-2B moves from network-bound (18-49% of compute speed on Wi-Fi) to compute-bound (4x headroom on gigabit), and a switch gives every port its own full-duplex link where Wi-Fi shares one channel's airtime.

**How it is built** (`design/HYBRID_NETWORK.md`):

- **IPv6 link-local is the zero-configuration path.** Two machines on a bare cable, with no DHCP server, both get an `fe80::` address on Windows, macOS and Linux with nothing typed. The address is meaningless without the dialler's own interface index, so the orchestrator ships addresses without zones and the dialling supervisor adds its own.
- **Tried in order, not raced.** A listener takes exactly one peer, so racing connections can leave the two ends disagreeing about which socket is the link. A cable answers in microseconds or not at all, so trying it first with a short deadline costs nothing when it is absent.
- **Mutual handshake, and the listener survives strangers.** A link-local address on a switch can be answered by the wrong machine; that candidate now fails its handshake and is skipped. A connection that fails the handshake no longer ends the stage.
- **Links are measured, not assumed.** An idle worker probes the peers the orchestrator says are due (never a busy one, never a pair measured in the last ten minutes), cable first, and reports throughput and which address carried it. The planner has consumed link measurements since Spike 1; this is the first thing that produces them.
- **Groups form inside wired islands.** A machine with a cable to some group joins that group rather than the next in turn, and only when that arrangement cannot hold the model does capability balance win. A pool with no cable plans exactly as before.
- **The orchestrator is found over the cable too.** With G > 1 the heavy traffic is a model per group per outer step, to the orchestrator and back. A worker that reaches the orchestrator through its own wired interface sends that traffic there, and falls back on the first transport error.

**Rejected: multicast or broadcast discovery on the wire.** D8 rejected it on Wi-Fi because AP isolation blocks it. On a cable it would work, but the coordinator is already reachable and already knows everyone's addresses, so exchanging them there needs no extra firewall rule and no macOS Local Network prompt.
**Amended 2026-10-01 (D36).** That reasoning assumes a coordinator the machine already knows. For first contact only, a machine may ask its link-local neighbours on a wired interface whether one of them is, or knows, a coordinator. Peer addresses still come from the coordinator and nowhere else.
**Rejected: moving the data plane into the Rust supervisor.** D4 says Rust owns what faces the network, and the trainer's data plane is Python. Measured: the Python channel moves 1 GB/s over loopback, including safetensors, CRC-32 and copies - 9x gigabit and 3.5x 2.5 GbE. It is not the bottleneck below USB4, and moving it would mean handing sockets across a process boundary on three operating systems. Revisit if a USB4 or 10 GbE link measures it as the limit.
**Rejected: interface names from the operator as the mechanism.** `DSCP_WIRED_IFACES` exists for what a heuristic cannot know - a veth in a test, a USB adapter labelled oddly - but zero configuration is the default, not the exception.

**Revisit if:** O11 on real hardware shows a cable path chosen but slower than the air (a misclassified interface), or a pool where link-local is filtered.

---

## D29. The outer step's arithmetic is native, not interpreted

**Decided 2026-09-23. Amends D26**, which left the outer step as stdlib Python and named its own trigger for revisiting: "the closed window during an outer step exceeds what the dispatcher can allow".
O2 met it. At 362M and two groups an outer step closed the orchestrator for 107.9 s, and 97% of that was an interpreted loop at about 290 ns a parameter - projected at 660 s for 1.7B and three groups, longer than the training it synchronises. No cable shortens arithmetic.

**Decided:** the loops are numpy. Each operation runs in float64 and is stored to float32 at exactly the points the loop stored to `array('f')`, so the output is the same to the bit, and a job that started before the change resumes after it with its weights unmoved. A test keeps the loop verbatim as the reference.
Measured with O2's own benchmark on node-a: **9.2 s at two groups and 22.0 s at four**, against 107.9 s and 178.5 s, at about 85 MB resident. What remains is reading float32 shards from disk.

**Still not a second backend language.** numpy is a C library behind the same Python process, which is what D26 protects. A Rust extension would have bought the same arithmetic for a build step on every orchestrator.
**Not yet:** peer-to-peer averaging among stage replicas, which would take the hub's network card out of the path too. It changes who holds the outer momentum and how D27's late merges work, so it waits on O1 and Sprint H.

---

## D30. The data plane stays TCP and Python; tensors cross it as raw bytes

**Decided 2026-09-23.** Tensors are sent as frame kind 4: a fixed binary manifest of names, dtypes and shapes, then each tensor's own bytes, 64-byte aligned.
The sender makes the one host copy it must make anyway, and the receiver reads the payload into one buffer with `recv_into` and hands out views of it.
Safetensors (kind 1) is still decoded and no longer sent. The frame header (`!QBI`) and its CRC-32 are unchanged.
Inference links, and only those, are marked DSCP AF41, which RFC 8325 maps to Wi-Fi's video access category.

**Why, measured** (`scripts/ops/bench_wire.py`, two processes over loopback on node-a):

| | before | after |
|---|---|---|
| encode a 4.19 MB activation | 2153 us | 42 us |
| decode it | 77 us | 7.5 us |
| bulk through `Channel`, 4-34 MB frames | 0.84-1.09 GB/s | 1.35-2.0 GB/s |
| one inference hop, round trip, p50 | 235-244 us | 189-203 us |

Ranges are separate runs on a laptop whose clocks move; before and after were run alternately, from the commit before and the commit after.
A bare socket makes the same round trip in 16-19 us. What is left of the hop is torch's dispatch in the codec, about 25 us for each of the four encodes and decodes in a round trip, and the thread handoffs in `Channel`, about 50 us.
Against a token, it does not matter: the cable harness generated at 42-45 tokens a second, 22-24 ms a token, so the whole hop is under 1% and the cable round trip beneath it is less.
The losses of every harness job are identical to the bit before and after.

**Rejected, each for a stated reason:**

- **Moving the data plane to Rust or C.** The throughput is past every laptop link but USB4, and the latency is past the token by two orders. A native extension would need a wheel per platform inside the embedded runtime for a saving nobody could measure end to end. Revisit when a measured job, not a benchmark, is bound by it.
- **QUIC.** Its gains are streams without head-of-line blocking, 0-RTT and connection migration. A boundary is one ordered stream, connections are made once a job, and migration is what D28's ordered candidates already give at job start. Userspace QUIC costs 2-3x the CPU per byte of kernel TCP, on laptops that are also training.
- **MPTCP.** Linux-only, and subflows over a second interface need `ip mptcp endpoint` configured as root: not zero-configuration. D28 also keeps Wi-Fi free for the control plane on purpose.
- **RDMA, RoCE, iWARP, AF_XDP, DPDK.** No laptop NIC does RDMA, and kernel bypass needs root and a supported NIC.
- **io_uring and MSG_ZEROCOPY.** Linux-only, and they save the kernel copy; the copies that cost were in Python, and are gone.
- **NCCL, Gloo, UCX.** NCCL has no Windows build and needs `torch.distributed` rendezvous; Gloo's TCP transport is this protocol with more machinery.
- **BBR or another congestion control.** Setting it per socket needs it in `tcp_allowed_congestion_control`, which is `reno cubic` by default and root to change.
- **An unthreaded `Channel` for inference.** It would save about 50 us of a 22 ms token, 0.2%.

**What does matter for inference latency** is compute (about 11 ms per stage per token in eager HuggingFace) and, off the cable, Wi-Fi's queueing. AF41 is the only unprivileged lever on the second. Whether an access point honours it is O12.

**Revisit if:** a USB4 or 10 GbE link measures the Python path as the limit, or O12 finds AF41 re-marked everywhere, in which case the marking is removed rather than kept as a claim.

---

## D31. The desktop app is a Tauri tray over the worker, and the orchestrator is the only shared state

**Decided 2026-09-23.** The Tier 2 client is `desktop/`: a Tauri 2 app whose window is React, built from the dashboard's own design system and components, which are imported rather than copied.
It ships with the static worker beside it (Tauri's `externalBin`), in one installer per platform.
The worker agent stays the only thing that speaks to the pool as this machine.

**How the three pieces stay in sync:**

- **Pool state has one home, the orchestrator.** The web dashboard and the app read the same `/api/v1` routes, so neither can disagree with it. The app makes those requests from Rust, which keeps the page free of CORS and of any address it could be pointed elsewhere with.
- **Machine state is published by the agent** to `$DSCP_HOME/status.json` (`worker/src/status.rs`), rewritten on every change and every heartbeat. No local port: a file's permissions are the access model, nothing prompts a firewall, and it is the same on all three systems.
- **The owner's controls are files the agent watches.** `paused` is one more guard signal (`Signal::Paused`), so a pause stops the trainer, yields, reaches the orchestrator and shows on the dashboard as a battery yield does, within two seconds and without debouncing. `pair.request` asks the agent to mint a pairing code, because only the agent holds the worker token that minting needs; `/join?code=` on the web claims it in one click.
- **An agent run as a service is watched, never started twice or stopped.** The app starts the bundled agent only when no live one is publishing, and a SIGTERM or the tray's Quit stops only the agent it started.

**Light, measured** (release build on node-a, `docs/design/DESKTOP_APP.md`): 5.9 MB `.deb` with both binaries; tray only, one process, 40 MB and 0.03% CPU; window open and idle, 324 MB across WebKit's processes and 3.6% CPU; window closed again, 165 MB and 0.07%.
The window is created when asked for and destroyed on close, which is what releases the WebKit renderer. The dashboard's infinite "breathing" animation is off in the app: in WebKitGTK it cost 4-5% of a core on a window nobody watches.

**Rejected:**

- **Electron.** A browser per app, around 150 MB installed and resident before any page loads.
- **A native toolkit (Slint, egui, iced, Qt).** Lighter while open, and a second UI for the same pool that would drift from the web one; the design system exists once, in `dashboard/app/globals.css`.
- **The web dashboard in a browser tab, served by the worker.** No tray, no start-at-login, no pause from the menu bar, and a listening port on every laptop.
- **A local HTTP or gRPC API in the agent.** See the file argument above.
- **Loading the remote dashboard in the webview.** Nothing works offline or before the machine is paired, and the local controls would still need a bridge.

**Consistent with D20:** start-at-login is a per-user logon entry, so the agent runs in the interactive session where D18's guards can see the foreground.
**Revisit if:** the window's WebKit cost proves a problem on 8 GB machines, in which case the tray is kept and the window becomes the web dashboard opened in the owner's browser.

---

## D32. A training boundary may send int8, with one scale per 32 values

**Decided 2026-09-24, revised 2026-09-28.** A job may ask for `boundary_codec: "int8"`. Its stages then send each activation forward and each activation gradient back as int8 values with one scale per block of 32 values along the last dimension, in the tensor's own dtype (`daemon/net/codec.py`).
That is 1.0625 bytes a value: 0.53 of bf16's bytes and 0.28 of float32's.
The frame is unchanged: an encoded tensor is two ordinary kind-4 tensors, `h` and `h~scale`, so a receiver needs no setting and decodes whatever arrives. Labels, positions and inference traffic are never encoded; a tensor that is not finite is sent as it is, so a diverging run still shows it.
**The default since 2026-09-29**, when O14's last half measured it (see *Revisit*); `none` stays, as the control arm.

**Why the bytes and not the protocol.** On Wi-Fi a pre-training pipeline is network-bound (`research/WIRED_LINKS.md` §4: 0.18-0.49 of compute speed for 1.7B at 3 stages), and D30 already took the wire format out of the cost. What is left is the number of bytes.

**Why per block, not per token: the revision.** The first version had one scale per token and passed on a 135M model trained from scratch. On pretrained models it did not:

| forward only, 4 stages, held-out loss | SmolLM2-1.7B (nf4) | SmolLM2-360M |
|---|---|---|
| plain | 2.4849 | 2.7940 |
| int8, one scale per token | +0.0280 | +0.0126 |
| int8, per 64 values | +0.0004 | +0.0011 |
| **int8, per 32 values** | **-0.0000** | **-0.0001** |

A trained transformer carries massive activations: 41,216 at a cut of SmolLM2-1.7B, and a typical token's largest value is about 60 times its median. One scale per token spends the 256 levels on that one channel and rounds the rest of the token to zero. A young model has not grown them, which is why the first measurement could not see it.

**Measured with the per-block codec** (`scripts/ops/bench_boundary.py`, identical weights and batches per comparison):

| workload | plain | plain, other data order (noise floor) | int8 | int8, more cuts |
|---|---|---|---|---|
| pre-train SmolLM2-135M from random, 3000 steps, node-a | 5.8768 | 5.8795 | **5.8781** (3 stages) | - |
| **LoRA on SmolLM2-1.7B at nf4**, all-linear r=16, 1000 steps, node-c | 2.3787 | 2.3782 | **2.3788** (4 stages) | **2.3788** (6 stages) |

The per-token version measured 5.8715 and 5.8728 on the pre-training row at 3 and 6 stages; per block is strictly finer.
End to end in `netns_pair.py --scenario pipeline`, a two-stage pre-train moves about half the bytes.
The codec costs 0.3-3.4 ms to encode and 0.06-1.1 ms to decode per tensor on the GPU, against 9-4900 ms of link time it saves per tensor between gigabit and the measured Wi-Fi; relative error 0.56% on Gaussian data. It runs before the host copy, so PCIe carries the small bytes too.

**Why this and not less.** Bian et al. (arXiv 2401.07788) found activations tolerate 4 bits at a model-parallel boundary but gradients degrade below 6 and collapse at 4, and that error feedback does not help. TAH-Quant (arXiv 2506.01352) reaches 3-4 bits only with Hadamard rotations and per-tile budgets - tiles for the same outlier reason measured above; subspace methods (Protocol Models, arXiv 2506.01260) reach 100x by changing the architecture. 8 bits in blocks both ways needs no state, no calibration and no change to the model.

**Rejected:**

- **A new frame kind or a compressed frame.** Nothing about the frame was the cost, and a second format is a second thing an old stage can misread.
- **One scale per token or per tensor.** Measured above.
- **Keeping the outlier channels in bf16** (LLM.int8()-style decomposition). Blocks of 32 already measure lossless, with no per-model channel list to find and ship.
- **Deciding per link** (compress on Wi-Fi, not on the cable). The rounding is part of how a run is trained, so it belongs to the job and is recorded with it.
- **4 bits, error feedback, rotations, subspaces.** Revisit only after int8 is the default and a run is still network-bound.

**Made the default 2026-09-29, when O14 was answered.** LoRA quality was inside the noise floor on 2026-09-28 (2.3788 vs 2.3787 control). The timed two-machine Wi-Fi run (pre-training SmolLM2-135M at seq 2048, 2 stages split 0-24 on node-c and 24-30 on node-a over Wi-Fi, 30 steps): `none` (bf16) was 34.94 s (1.1647 s/step, 568.2 MB moved); `int8` was 21.45 s (0.7150 s/step, 302.8 MB moved). Step time fell by 38.6% (1.63x speedup), beating the one-third criterion; wire bytes halved (47% reduction). **Revisit (to remove it) if** any longer or larger run separates from its plain twin by more than its noise floor.

---

## D33. A late group is folded into the next outer step at w(s)/G; Adam's moments are dropped only on re-seed

**Decided 2026-09-28**, under D27, now that O1 measured `mu = 0`.
A group that misses an outer step keeps its upload for that step (`late-<node>-<step>.safetensors`, row kind `late_sync`), and the **next close** adds its pseudo-gradient, `base - its weights`, at `w(s) / G`.
`base` is the global weights it started that interval from, `s` how many steps late it is, `G` the groups the close averages, and `w(s) = (1 + s) ** -0.8` (0.57 at one step, 0.28 at four).
It is refused, and the group re-seeded, past `s = 4`, when its base was not kept, or when its pseudo-gradient points against where the others went (`cos(base - late, base - current) < 0`).
The global weights of a step are kept only when some group missed it, and only for four more steps.
The trainer keeps Adam's moments across an ordinary outer sync and drops them when the download says `x-dscp-reseed`.
A group handed a later step than it asked for labels its next upload by that step, so its base is the weights it really started from.

**Why at the next close and not on arrival.** At `mu = 0` a close is the plain mean of the groups' weights and never reads the previous global weights.
A delta written into them mid-interval is gone after one close: measured at 1e-8 of itself in the first implementation.
Merging inside the close also puts it under the close's compare-and-set, where the first implementation raced it and moved the step counter backwards.
**Why `/ G`.** Every on-time group moves the weights by `1/G` of its own pseudo-gradient; without the share, a group one step late moved them 0.57 against an on-time group's 0.33.
**Why this direction test.** At `mu = 0` there is no momentum vector to test against (D27).
The mean of the accepted updates since the group forked telescopes to `base - current`, which is already on disk, so nothing new is stored and the test is one streamed pass.
**Why keep history only for a missed step.** At 1-2B each kept step is gigabytes, and a step every group made needs none.
**Why keep the moments.** D27 already put zeroing them on re-seeding, not on every sync.

**Rejected:**
- **Applying the late delta to the global weights on arrival.** Lost by the next close, and a second writer to the global weights racing the close.
- **A stored rolling direction vector.** A float32 copy of the model, read and rewritten in full on every outer step, which undid the streaming that keeps 1-2B inside a 7 GB orchestrator.
- **Falling back to the current weights when the base is missing.** That merges `current - late`, a different vector, silently.

**Keeping the moments is measured (O4, 2026-09-28):** held-out 6.313 kept against 6.538 reset every sync, twelve times the noise floor, at SmolLM2-135M and 500 steps.
**Accepted (2026-09-28):** a group two steps late, merged, left held-out loss at 6.303 against 6.313 with nobody late, inside the noise floor.
That says the merge does no harm; it does not tune the exponent or the bound, which stay reasoned.
It needs `max_missed_syncs` of at least 3: at the default 2, a group two steps late has already been dropped, so by default only `s = 1` is reachable.
**Known gap:** a group that misses a step has its lease released and re-issued (D25), so its late data is also trained by whoever takes those positions.

## D34. An outer sync may send int8 blocks both ways; the global weights stay full precision

**Decided 2026-09-28.** `sync_codec: "int8"` sends a stage's outer-sync upload and the slice it downloads in D32's layout: one int8 per value and a scale per 32 values along the last dimension (the whole row when it is not a multiple of 32).
0.53 of bf16's bytes each way, measured 143 MB against 269 MB at SmolLM2-135M.
The orchestrator dequantises a chunk at a time inside the streamed step (`diloco._read_chunk`), averages in float32 as before, stores the global weights at their own precision, and quantises only the slice it serves (`for_layers_int8_to`).
The trainer encodes the file it uploads and decodes whatever it downloads. **The default since 2026-09-29** (see *Revisit*); `none` stays, as the control arm.

**Why the weights and not a delta.** §11.1 of `research/WIRED_LINKS.md` assumed int8 needed a delta against the last global weights or error feedback, both of which put a model's worth of state on every worker and require both ends to agree on the base.
It was measured first instead: the trainer rounding its weights through the codec at every sync, both directions, then the real wire.
Held-out loss, O1's harness at `mu = 0` with moments kept: **6.313 plain, 6.323 simulated, 6.319 over the wire**, inside the 0.0186 noise floor.
Rounding a weight per 32-value block costs about `absmax / 254`, around a tenth of what a 50-step interval moves it, and it does not accumulate: the next interval trains from the rounded weights.
**Why the numpy and torch quantisers are one layout:** a test encodes the same tensors on both sides and requires every byte equal, both ways.

**Rejected:**
- **A delta against the last global weights.** More accurate and stateful at both ends; not needed at the measured cost. Revisit if a longer or larger run separates.
- **Quantising the stored global weights.** They are the job's artefact and every group's starting point; rounding them would compound across steps rather than wash out.

**Made the default 2026-09-29, once a timed Wi-Fi run showed the outer step shortening**, and only after the supervisor stopped uploading each checkpoint ahead of the sync it precedes (`reference/INCIDENTS.md`): before that, int8 syncs saved 5% because 540 MB of checkpoint went first.
SmolLM2-135M pre-trained from scratch, two groups (node-c, and node-a over Wi-Fi at about 9 MB/s), 60 steps, `sync_every 20`, rates on; node-a's wall clock and barrier wait, in seconds:

| supervisor | `none` | `int8` |
|---|---|---|
| checkpoint uploaded inline, ahead of the sync | 118.6 / 97.3, 120.8 / 100.5 | 112.2 / 90.3, 106.6 / 75.6 |
| checkpoint behind the sync | 96.5 / 76.8 | 73.6 / 51.8 |
| and latest wins, no duplicate at the end | 91.2 / 72.3 | 72.0 / 48.6 |

int8 takes a fifth to a quarter off the run; held-out loss at step 59 was 6.87 / 7.39 against 6.90 / 7.40, which at 60 steps says only that nothing broke, and the quality claim rests on the 6.319 against 6.313 above.
**Revisit (to reach for deltas) if** a longer or larger run separates from its plain twin by more than its noise floor.


## D35. A faster group takes more optimizer updates a step, so every group reaches the barrier together

**Decided 2026-09-29.** Each data-parallel group runs at a rate `r >= 1`: at step `j` of an outer interval it takes `floor((j+1) r) - floor(j r)` updates, each on its own batch, so an interval of `H` steps is `floor(H r)` updates.
At every outer close the orchestrator sets each group's rate so that every group's next interval is predicted to end together (`daemon/scheduler/rates.py`, `rates_to_arrive_together`).
An interval costs a group its updates, at its per-update time (the median of its last nine steps, the slowest stage for a pipeline), plus a fixed part no rate shortens: fetching the weights, the held-out eval, saving and uploading its own.
The fixed part is what the group's last interval, from one close to its next upload as the orchestrator stamped them, held beyond the updates it took.
The slowest group takes one update a step; the others take `(target - fixed) / (H x per-update)`, clamped to `[1, 8]` and held in hundredths.
Until every group has an interval measured (the first close, or the first after a restart, since the stamps are not persisted) the fixed parts are taken as equal, which is `slowest / own`.
The rate reaches the stages with the weights (`x-dscp-rate`, then `served.json`), and in the assignment for a stage that (re)joins; leases are sized for `floor(H r)` updates; credit pays per update; and every stage reports how long it waited at each barrier (`synced.waited_s`, totalled as `sync_wait_s`, read by `scripts/ops/barrier_idle.py`).
`adapt_rates: false` is the control arm.

**Why updates per step and not steps per interval.** `ELASTIC_PARTICIPATION.md` §5.2 proposed per-group `sync_every`.
Every path that recovers a job counts in steps: resume, rollback, checkpoint choice, admission, the outer-step labels and the dispatcher's test for a stage at the barrier all turn an outer step into `o * sync_every`.
Keeping every group on the same steps and varying what a step does leaves all of them untouched; it is the same speed-proportional local work HALoS and Async Local-SGD use, delivered without a second clock.
**Why per-update time and a fixed part, each measured:** neither depends on the rate a group was already running at, so the controller has one fixed point and cannot oscillate.
Per-update time alone was the first version, and it left node-c waiting about a second at every close on hardware (below).
**Why only the first step after a boundary commits (#33):** a commitment is checkable only against weights unmoved since the boundary, which is already the only step a spot-check can verify; at rate 1 nothing changes.

**Rejected:**
- **Per-group `sync_every`.** The design's own proposal; see above. It would make `outer * sync_every` a per-group function everywhere that recovers a job.
- **More microbatches per step for a faster group.** Same idle time reclaimed, but the microbatch index is baked into the verifier's windows, the data offsets and the 1F1B schedule, and a larger batch buys less per token than more updates below the critical batch size.
- **Token-weighted merging.** A faster group's pseudo-gradient already reflects its extra updates; weighting it by tokens as well would count them twice. The close stays the plain mean (D6, O1).

**Measured on node-a alone** (two workers sharing one card, so no real speed gap): rates retuned at every close, a group at 1.21 took `floor(20 x 1.21) = 24` updates an interval, and each group waited 10.1-10.5% of wall clock - the fixed cost of a sync, which no rate removes.
Most of that was the supervisor polling for the close every 2 s, which every group but the last to arrive pays; at 0.5 s the same job waited 4.4-5.8%.
**On node-a and node-c, 2026-09-29, first version: better by 41 s, and the criterion not met** (SmolLM2-135M LoRA at seq 1024, `sync_every 20`, `eval_every 20`, 200 steps, orchestrator on node-c; from node-c's database):

| arm | node-c waited | node-a waited | node-c beyond node-a | held-out, node-c / node-a |
|---|---|---|---|---|
| `adapt_rates: false` | 64.3 s of 85.9 (74.9%) | 10.8 s of 85.4 (12.6%) | 53.5 s (62.3%) | 2.5669 / 2.5681 |
| `adapt_rates: true`, per-update time only | 23.3 s of 79.5 (29.3%) | 10.8 s of 74.2 (14.5%) | 12.5 s (15.7%) | 2.5675 / 2.5671 |

node-c ran at 2.96 (94.3 ms against 279 ms an update) from the second interval and took 348 extra updates; its step then took 282.8 ms against node-a's 279.2, so compute was level.
The criterion was node-c's wait under 10% of wall clock, and it was not met.
**As written it could not be**: `waited_s` runs from the upload being asked for to the weights arriving, so it holds the sync's own transfer, which the slowest group pays too (node-a, 14.5%).
The part a rate can remove is the wait beyond the slowest group's, and that was 15.7%.
It had two causes, neither a transfer the rates were meant to hide:
- **The first interval runs at 1**, before anything is measured: 20 x (279 - 94) ms, about 3.7 s.
- **node-a's interval had a dearer fixed part** that per-update time does not see, about a second a close: its upload crossed Wi-Fi to an orchestrator that shares node-c's host, and its held-out eval, due at every close, runs at a third of node-c's speed.

The fixed part is now measured and levelled (above), and the acceptance restated as node-c's wait beyond node-a's under 10% of wall clock.
**Accepted on node-a and node-c, 2026-09-29, after that fix** (eea7fff, the same job; `barrier_idle.py`):

| arm | node-c waited | node-a waited | node-c beyond node-a | held-out, node-c / node-a |
|---|---|---|---|---|
| `adapt_rates: false` | 50.8 s of 72.6 (70.0%) | 10.8 s of 71.0 (15.1%) | 55.2% | 2.5664 / 2.5689 |
| `adapt_rates: true` | 11.3 s of 72.9 (15.4%) | 12.0 s of 71.6 (16.8%) | 0.0% (node-a 1.0% beyond node-c) | 2.5676 / 2.5676 |

node-c ran at 2.86 after the first close and 3.15-3.7 after every later one (3.32 at the end), 407 extra updates; the interval spans the orchestrator measured for the two groups were within 0.1-0.9 s of each other at every close.
What is left, about 15% each, is the sync's own transfer and polling, the same on both machines; `sync_codec: "int8"` (D34) is what shortens it.
Held-out loss was inside the noise floor in both arms, although node-c trained on 2.9 times the tokens with rates on.
**Revisit if** a pipeline group's slowest stage turns out to be a poor proxy for its per-update time, or the sync's fixed cost (not the gap between groups) is again most of the wait.

---

## D36. One program that needs no configuration: the coordinator ships in the binary, and a machine joins by a link

**Decided 2026-10-01**, by the owner, from the audit and plan in `design/ZERO_SETUP.md`.
The project is to be open sourced as a framework people on one premise install without typing an address, choosing a tier, opening a port by hand or installing Python.
Its acceptance test is that document's section 1: two strangers, two wiped machines, no terminal, a job training across both within ten minutes and a prompt answered by the pool.

**What is decided:**

- **The coordinator is a subcommand of the one binary.** It runs the orchestrator from the `daemon/` the binary already carries, on the runtime it already provisions, and serves the dashboard as static files from the same port. The orchestrator stays Python (D9); what changes is who launches it and where its code comes from. Secrets are generated on first start, not chosen.
- **The binary is `dscp`**, and `dscp-worker` stays as an alias so every existing unit and script keeps working.
- **First contact is a ladder, and no rung is required**: a join link (also a QR code and a short code), what the machine already knows, a `_dscp._tcp` SRV record in the campus DNS, link-local neighbours on a cable, mDNS, and last a field to type into. This amends D8 and D28, each of which records the amendment.
- **A machine never joins a pool because something on the network said it was one.** A link carries the pool's key fingerprint; on the rungs with no link a person confirms the pool's name and fingerprint on both screens.
- **Tier is still an administrative fact (D16), proposed by the software and confirmed by a person.** The first machine is offered *Start a pool here*; later machines join as contributors, and the pool's owner approves an anchor.
- **A worker aligns itself to the pool's version** before taking work, through the signed upgrade path, fetched from the coordinator. As a service it does so without asking; in the desktop app it does so and says so in a notification.
- **Inference before Windows and macOS** (Sprint Q before R): an OpenAI-compatible endpoint and a chat page, on the serving path that already exists.
- **Apache 2.0, in every manifest, and public after the pilot and Sprints L and M**: not while starting a pool still needs a clone, a toolchain and hand-written units.

**Rejected:**

- **A second installer for the coordinator.** Three things to install was the problem; the binary already carries the code.
- **Rewriting the orchestrator in Rust so the binary is self-contained.** D9 stands, and the runtime is already on the machine.
- **Serving the dashboard from Node at run time.** A second runtime and a second port on the one machine that has to stay up.
- **Discovery as a requirement.** Every rung fails somewhere (AP isolation, no DNS record, no cable), which is why it is a ladder and why the link, which involves no discovery, is first.
- **A prompt before every version alignment.** A machine that does not align cannot take work at all (`FrameTooLarge`), so the prompt would only be asking whether to be useful.

**Revisit if:** the static export cannot carry a page the dashboard needs (a server-rendered route), or the coordinator profile of the runtime turns out to need the torch stack after all.

---

## D37. Any machine can coordinate, chosen by the machines; and the pool serves many people at once

**Decided 2026-10-02**, by the owner, after the first two-machine dry run.
The design is `design/ZERO_SETUP.md` sections 4.9, 4.12, 4.13, 4.14 and 4.15.

**What is decided:**

- **The pool must outlive the machine that started it.** Every eligible machine keeps a replica of the coordinator's state, and when the coordinator is gone the machines elect one of themselves. This amends D26, which records it: still one coordinator at a time, no longer one machine for ever.
- **The election is a vote, and a majority of the last known roster wins.** Each machine signs one ballot for the best candidate it can reach; a candidate with an older replica than the voter's is refused. With one machine left a person breaks the tie. **Confirmed by the owner 2026-10-04**: the quorum is a majority of the last known roster, not of the machines that happen to answer.
- **Authority moves by a signed statement, not by copying the pool's key.** The pool's private key stays where it was made.
- **One folder tree, the same on every machine, under a root a person chooses once**: because any machine may be promoted, and so that a dataset, a model and a coordinator's state each have a place a person can see, cap and move.
- **A dataset is chosen once by whoever submits and split by the pool**: the coordinator builds the corpus and each machine fetches the spans it is leased (D25).
- **Inference is a service for many people**: an OpenAI-compatible endpoint on the premise's network, decoding every active conversation in one batch, with a key per person and a fair queue. This extends D36's Sprint Q.
- **A switched segment is where the pool goes past D21's 40B**, for inference and for LoRA. D21's arithmetic for pre-training is untouched: no cable changes how many FLOPs a model needs.
- **The network is sealed before the project is public**: TLS pinned to the pool's key on the control plane, an encrypted data plane, every route's credential asserted by a test, dependency audits and fuzzing in `verify.sh`.
- **The binary and the desktop package stay the product.** A container image is published for lab servers and nothing else.

**Recorded while building it (2026-10-05).** Two things the decision left open were told to the owner as what would be built unless said otherwise. The owner confirmed both the same day ("Approved. Proceed with U5b steps 1 and 2 ... using the 7-day permission and limited successor rules"):

- **The pool's word that a machine may coordinate lasts seven days.** A weekend without the coordinator still has an heir; a machine refused on Monday is no heir by the Monday after; and a pool whose maker has been gone a week cannot be taken over without it.
- **A machine in the pool's place runs the jobs and serves, and does not grow the pool.** It invites nobody and gives no machine the word that it may coordinate, because both are signatures under the pool's key, which it does not hold.

**Confirmed by the owner 2026-10-08: the operator token stays on the machine that made the pool.** Neither the token nor a hash of it travels in the copy every machine holds.
While a stand-in coordinates, submitting and cancelling take the token that stand-in made for itself, which only a person at that machine reads (`dscp coordinator secrets`); what was running keeps running, and the maker's token works again once it takes the pool back (`coordinator reclaim`).
Rejected: the token in the copy, which puts the pool's operator credential on every machine the pool said may coordinate, laptops included; and a hash of it in the copy, which is the same credential for anyone who can guess or has seen it, for a convenience used only while the maker is away.

And one thing the decision implied and did not say: **the majority is of the roster the pool itself signed.** A candidate that could say how many it had to convince could always say one.

**Rejected:**

- **A copy of the pool's key on every machine.** A machine evicted last term could mint invitations for ever.
- **Election by a formula with no vote.** The coordinator is the hub of every outer sync, and the best machine on paper is useless if half the room cannot dial it; only the voters know that.
- **Election without a majority**, so that a single survivor takes over by itself. Two halves of a partition would each do it, and two coordinators planning one job is the failure D26 exists to prevent.
- **Raft over the database, or WAL streaming (Litestream, LiteFS).** Litestream has no failover; LiteFS needs FUSE and a Consul lease; a consensus log for a database of megabytes that changes at outer closes is machinery a laptop pool does not need. A snapshot per state change loses what a coordinator restart already loses.
- **A container as the way to install.** On Windows it needs WSL 2, Docker Desktop and the NVIDIA toolkit before DSCP, and it cannot see the desktop session or the battery the guards watch.
- **Serving through a second inference engine** (llama.cpp, vLLM) beside the trainer. The split, the boundaries and the guards are the product; a second engine is a second set of each. D1 stands.

**Revisit if:** the election cannot be made to pass the rehearsal's partition cases; a snapshot per outer close is measured to cost more than the close; batched decoding in the PyTorch stages is measured far enough below a single-machine engine that people would rather not use the pool.

---

## D38. Native code goes where a measured job puts it; large transfers stream, resume and are verified; the program identifies the machine

**Decided 2026-10-02**, by the owner, after reading two outside blueprints (`research/EXTERNAL_REVIEW_2026-10-02.md`).
The design is `design/ZERO_SETUP.md` section 4.16.

**What is decided:**

- **No overhead is a requirement, and a measurement is how it is met.** Every job reports where its time went: compute, the boundary codec, the wire, and waiting. A part that takes more than 5% of a step or of a decoded token in a measured job is rewritten at a lower level; a part under that is left alone, however slow it looks in a benchmark. This replaces D30's "revisit when a measured job is bound by it" with a number. The 5% was the recorder's proposal; **the owner confirmed it 2026-10-04**.
- **Custom CUDA is allowed, and it lives inside the trainer.** A kernel is compiled for the card it is on with the NVRTC the runtime already carries, at first use, in the trainer's own process and CUDA context, and launched on torch's tensors. No CUDA toolkit, no compiler and no wheel per platform on anyone's machine.
- **The order is the measured one**: batched decoding with a static key-value cache (Sprint Q), then nf4's dequantise-and-multiply at 30B and above, then the int8 codec. Each is taken only when the time account says it is the largest part left.
- **Every transfer over a megabyte is streamed, resumable and verified.** It is never held whole in memory, a cut transfer continues from the last byte received, and a digest of the whole file is checked before the file is put where anything reads it. True today of models and of built corpora; to be made true of the runtime's wheels, checkpoints and a standby's replica.
- **SHA-256 is the digest.** It is what the Hub publishes for weights, and one core hashes 2.1 GB/s on node-a, seventeen times gigabit.
- **The program identifies the machine and chooses for it**: the card, its compute capability and driver choose the PyTorch build (built); the wired and wireless interfaces choose the path (D28, built); the disks choose the default root (4.13); reachability chooses which end dials (Sprint O). The installer applies the third (2026-10-04): a machine with no `~/.dscp` is asked for its root at a terminal, and with nobody to ask it takes the internal disk with the most room. A person is asked only what the program cannot know.

**Rejected:**

- **The supervisor driving the GPU through `libcuda`.** It is another process and so another CUDA context: it cannot see the trainer's tensors, and bringing them to it is the host copy the kernel was meant to remove.
- **Rewriting the data plane in Rust or C now.** D30's measurement stands: the hop is under 1% of a token and the codec 1.3% of a step.
- **A content-addressed chunk store with BLAKE3 and a Merkle root.** Resuming by range and a whole-file digest give the same two properties with what is already built; fixed chunks deduplicate nothing between two models; BLAKE3 is a dependency on both sides for a speed no link here can use.
- **Kernel bypass, `splice`, registered I/O, pinned ring buffers.** D30 rejected each for a stated reason, and none has changed.
- **Precompiled kernels per GPU architecture.** A fatbin per architecture is a build matrix; NVRTC on the machine is one source file.
- **A phi-accrual failure detector.** Fixed timeouts pass the rehearsal; revisit on the first false eviction.

**Revisit if:** the time account shows a part over the threshold that a kernel cannot reach from inside the trainer; a 10 GbE or USB4 link makes hashing or the Python socket path the limit; leased spans (D25) are fetched without the whole corpus, which needs a digest per span.

---

## D39. A successor takes a large job's weights from the groups that hold them, not from a mirror

**Decided 2026-10-05**, by the owner, when building the replica (D37, `design/ZERO_SETUP.md` 4.12) met a job it could not copy.

**What is decided:**

- **Every machine holds the pool's database and the files of every unfinished job up to 2 GB a job** (`DSCP_REPLICA_MAX_GB`). That covers a LoRA job whole: its files are megabytes.
- **A job over that is mirrored to nobody.** A full-weight job's global weights are the model, rewritten at every outer close, and sending them to every standby at every close costs the pool a second sync an interval for something that is used once, if ever.
- **A coordinator that takes over asks the groups.** Each stage's machine keeps the global weights it was last served (`<stem>.global-<step>.safetensors`, beside its adapter), and the stages of one group hold the whole model between them. The successor collects the step the groups agree on and continues from it.
- **What that loses is the outer momentum**, which only the coordinator held. It is 0 unless a job sets it, and a peer sync already refuses a job that does; a job that set it restarts that buffer at zero after a takeover, and is told.

**Rejected:**

- **Mirroring large jobs to the best-ranked standby alone.** Half the bytes of mirroring to all, still a model an interval over the same links the sync uses, and the one machine holding it is one machine.
- **Raising the cap until everything fits.** The cap is what keeps a laptop that joined to lend a card from being sent 8 GB every ten minutes.

**Amended 2026-10-08, confirmed by the owner: a stand-in without a large job's global weights closes the next step on the plain average of the groups' weights, instead of collecting from the stages the weights they were last served.**
At outer momentum 0, which is every job's unless it sets one, the outer step is the plain average of the groups (`diloco.apply`), so closing on that average is exactly what collecting the last-served weights and updating against them would give, with no extra transfer and no question of which step the groups agree on.
The stages still keep the last global weights they were served (`<stem>.global-<step>.safetensors`), and a group that rejoins resumes from the outer boundary as before.
What it loses is what collecting would have lost too: the outer momentum, which restarts at zero.
Built 2026-10-07 (`reference/API.md`, *A large job's weights at a stand-in*; `test_a_close_without_the_global_weights_here_is_the_groups_mean`).

**Revisit if:** a takeover finds groups that disagree on the step they were last served often enough to matter (the lowest common step is then older than the last close); or a job with outer momentum is common, which would make the buffer worth a mirror of its own.

---

## D40. NVIDIA cards only, on every OS and CPU; every machine installs

**Decided 2026-11-07**, by the owner: "make everywhere compatible, Mac, Windows, Linux, every OS ... Mac does not have Nvidia graphics cards, and should be limited to nvidia GPUs only for every architecture (auto detection and zero setup burden)".

**What is decided:**
- Training and serving run on NVIDIA cards only, on Linux and Windows, x86_64 and aarch64. No Apple, AMD or Intel GPU path is planned: D3's "Apple Silicon in v2" is withdrawn.
- Every machine installs with one command and nothing to configure. One without an NVIDIA card (every Mac, Windows on Arm, a desktop with another vendor's card) is told in one sentence that it cannot lend a GPU and what it can do: coordinate a pool, run the app, chat with the pool's models, submit jobs.
- The torch build a machine installs is chosen from its OS, its card and its driver, and every machine of a pool runs one torch version.

Why: the cohort's training cards are NVIDIA (`REQUIREMENTS.md`), PyTorch's only training path that every platform shares is CUDA, and an MPS or ROCm path would be a second engine to keep correct (D14's tolerance holds only when the operator implementations match). A Mac is still the machine many people in a department own, so it must still be a first-class member of a pool in every role but one.

The matrix, the audit of the code against it, and the order the gaps close in: `research/PLATFORMS_2026-11.md`.

## D42. An adapter trained on private data answers its submitter

**Decided 2026-11-09**, by the owner: "Restrict prompting to the submitter's key by default."

**What is decided:**
- A LoRA adapter whose job read a private dataset (`dataset_privacy: private`) is prompted through `/v1/chat/completions` and `/v1/completions` only with the key the job names as `submitter_id`, or with the operator token.
- Any other key is told the adapter is not there (404, as for one that does not exist) and does not see it in `/v1/models`.
- An adapter trained on public data is the pool's, as before.
- Downloading an adapter's weights stays the operator's alone.

Why: a fine-tune remembers its data, so prompting it is a way to read the data, and a private dataset is the submitter's (D12).
An explicit list of keys per adapter was the other option; it waits until somebody needs to share one.
D41 is held for the heterogeneous-compute proposal, which is not decided.

## D43. Speed shares the layers, the cable is dialled first, a group that never started is dropped, and an ended job keeps only what it can still use

**Decided 2026-12-08**, by the owner, each as recommended in `research/OWNER_DECISIONS_2026-12.md` (sections 2 to 5).

**What is decided:**
- **A pipeline is split by speed as well as memory (D100, D111).** Each machine's measured seconds per layer, for that model and dtype (a stage's `account.compute_s` over its layers and steps), choose the contiguous split whose slowest stage is fastest, within each stage's memory. A machine never measured is weighted by memory, as before. At a depth where the full count of groups does not fit, fewer groups are tried too, and where speeds are known arrangements are compared by estimated step time; a machine is left out when the plan without it is faster, and the plan says so. As built: the speed is a stage's compute seconds per layer and token, latest per machine, model, dtype and mode, taken from a stage still training once it has three settled steps and replaced by its whole account when it finishes (so a first run teaches the next plan even when cancelled); a served model reports no tokens per step and is split by memory; fewer groups are tried, and arrangements compared, only when every machine offered has one, so an unmeasured pool plans exactly as before; the estimate is compute only, which favours a pipeline over a machine alone. Checked live on 2026-12-10 (node-a and node-c, Yi-1.5-6B at nf4): speeds learned from a running job, the same job then planned on node-c alone, and a larger one split 24 and 8 layers instead of 19 and 13 (RESUME).
- **The cable is dialled first, a tunnel last (D101, D103; amends D28's order).** Wired candidates, then direct addresses of the peer's other network kinds (each with the trainer's existing 5 s connect deadline for a path that is not a cable, `daemon/net/paths.py`), then the measured path if it is neither, then the registered host when it is a tunnel. A measurement reorders candidates only within one kind, so a path measured while the cable was down never outranks the cable once it is back.
- **A group that fails before its first step is dropped, not the job (D114).** It leaves as a group that does not arrive at an outer close leaves (D33, D35), its machines are freed, and the job fails only when no group is left training; the job's report names the dropped group and why. As built: "left training" is any group still in the run, stepping or still loading, since a broken copy of the weights fails in seconds, before a healthy group's first step.
- **An ended job keeps only what its state can still use (D119).** `done`: the final stage shards the artefact is merged from, nothing else. `cancelled`: nothing, deleted at settle. `rejected` and `failed`: the resume point, for 7 days, so Revive works (`REVIVABLE`), then nothing. The owner can delete one job's files at once, and a coordinator refused for disk says how much ended jobs hold. As built: the resume point of a rejected or failed job is everything a revive reads (the frozen point, the outer sync's weights, the kept moments), so that state keeps all its files for the 7 days; a finished or cancelled job's outer-sync row stays, emptied, as its record; the dispatcher sweeps every 10 minutes for a week that ran out and an upload that landed after its job ended; the owner's deletion is `DELETE /api/v1/jobs/{id}/files`.

Why: the measurements behind each are in BACKLOG's rows; on two laptops the memory split ran 3.3 times slower than the fast card alone, the cable sat unused beside a 47 Mbps tunnel, a healthy group's work was thrown away with its sibling's, and seven cancelled test runs filled a coordinator's disk.

---

## Spikes that can still invalidate the above

In order. Each is days-to-weeks and each is cheap relative to being wrong.

1. ~~**Network reality.**~~ **PASSED 2026-08-21.** Direct TCP and UDP both work, no AP isolation.
   Throughput was 6x below the planning assumption, which revised D6. See `SPIKE1_RESULTS.md`.
2. ~~**Layer-boundary backward.**~~ **PASSED 2026-08-21.** All 53 parameter gradients are
   **bit-identical** to a single-process baseline across two spawned processes exchanging tensors
   as serialised bytes. Zero difference, not merely within tolerance. `scripts/spike2_boundary_autograd.py`.
   This was the highest technical risk in the project and it is retired.
2b. ~~**Layer boundary over the network.**~~ **PASSED 2026-08-21.** Stage A on one laptop, stage B on another, activation and gradient crossing a real Wi-Fi TCP socket. Bit-exact on identical hardware; 1.49e-08 divergence across AMD/Intel, which is hardware float rounding rather than a boundary defect. Boundary round trip 64.5 ms for a 65.5 KB activation. `scripts/spike2b_network_autograd.py`, results in `SPIKE2_RESULTS.md`.
3. ~~**Embedded runtime install.**~~ **PASSED 2026-08-21 on Linux.** A 512 KB Rust supervisor provisions an isolated Python 3.12 + torch runtime, spawns the trainer, runs a training step and shuts it down in 1.4 s. Four filesystem findings, chiefly that **no virtual environment can be used** on a filesystem without symlink support (both `venv` and `uv venv` fail); a relocatable interpreter is required. See `SPIKE3_RESULTS.md`. Windows/macOS, CUDA, signed installers and update flow remain.
4. ~~**Hybrid topology.**~~ **PASSED 2026-08-21.** 4 processes as 2 groups x 2 stages, each group on its own data shard, DiLoCo outer sync every 15 steps. Both baseline and hybrid converged from chance (`ln(256)=5.72`) to ~0; hybrid tracked the baseline to within 0.68% of the distance travelled, with **15x less coordination** than per-step sync. Not bit-exact, and correctly so. See `SPIKE4_RESULTS.md`.

**All four blocking spikes have passed.** D1, D4, D6, D7 and D14 are validated or corrected by measurement rather than assumption.
