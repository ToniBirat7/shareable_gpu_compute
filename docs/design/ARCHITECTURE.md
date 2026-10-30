# Architecture

Authoritative technical specification. Aligned to `DECISIONS.md` D1-D39.

- **What** we are building and for whom: `REQUIREMENTS.md`
- **Why** these choices: `DECISIONS.md`, `RESEARCH_FINDINGS.md`
- **What we borrow**: `PRIOR_ART.md`

---

## 1. System shape

A single institution runs one orchestrator. Workers are enrolled lab machines and volunteered student laptops. Users submit LoRA/QLoRA fine-tuning jobs against openly licensed base models and pay in credits earned by contributing.

```
                    ORCHESTRATOR (Python, one machine, institution-run)
                    ├─ auth (university SSO), multi-tenant job queue
                    ├─ topology solver: choose G groups x P stages
                    ├─ phi-accrual health, standby pool, churn recovery
                    ├─ credit ledger, spot-check verification
                    └─ dashboard API (Next.js)
                                    │
                        control plane: QUIC
                        connectivity: self-hosted headscale + relay
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
   TIER 1 WORKER              TIER 1 WORKER              TIER 2 WORKER
   lab workstation            lab workstation            student laptop
   headless service           headless service           tray app + guards
   always on                  always on                  elastic, opt-in
        │                           │                           │
        └──── data plane: TCP (QUIC behind a trait), safetensors, raw binary ────┘
                     activations forward, activation-gradients backward
```

Every worker is the same binary in two modes. Tier 1 runs headless as a system service; Tier 2 adds a tray UI. One codebase, one protocol. The yield guards run on both - only the *fullscreen* one is Tier 2 by default, because the others are about the hardware and a lab machine at 92 C should step aside whoever owns it (#35).

---

## 2. Worker internals

Per D4, the worker is two processes so that PyTorch and one-click installation can coexist.

```
dscp / dscp-worker  (Rust, native, static, signed, 9.2 MiB binary as of v0.12.4)
├─ install / update / self-check
├─ service mode (Tier 1) or tray mode (Tier 2)
├─ connectivity: headscale join, relay fallback
├─ transport: QUIC control, TCP bulk, both behind one trait
├─ tensor framing, safetensors, raw binary on the wire
├─ yield guards: battery, thermal, foreign GPU load; fullscreen on Tier 2
├─ model cache: mmap, hard cap, LRU, usage visible
└─ supervises ──► trainer process
                  ├─ embedded Python, isolated in the install dir
                  ├─ PyTorch + PEFT
                  └─ forward / backward over its assigned layer range
     local socket IPC between the two
```

**Rust owns everything touching the network or the OS.** Untrusted tensors arriving from other people's machines are parsed in a memory-safe language before anything reaches the interpreter. That was the argument for Rust and it survives the move to PyTorch.

**Python owns only the training step.** The environment is fetched on first launch and isolated inside the install directory. It never touches a system Python.

**Installer size, stated honestly.** A CUDA-capable PyTorch stack is gigabytes, not the 25 MB an earlier plan claimed. A comparable desktop product measures ~10 GB on Windows. Stage it: small signed installer, runtime fetched on first launch, visible progress.

**Hard limit.** The NVIDIA kernel driver cannot be auto-installed by anyone; it needs admin. Tier 1 machines are admin-provisioned anyway. Tier 2 users have a driver because they game. Detect, degrade, and explain in one sentence.

---

## 3. Parallelism topology

Per D6: **G data-parallel groups of P pipeline stages.** Never one deep pipeline.

```
100 devices = 10 groups x 10 stages

within a group : pipeline parallel
                 activations at layer boundaries, latency-sensitive
                 8.3% bubble at 100 micro-batches, 168 MB in flight per stage

across groups  : data parallel, DiLoCo outer sync every ~500 steps
                 latency-tolerant, ~500x less traffic than per-step sync
```

The arithmetic that forces this: bubble is `(p-1)/(m+p-1)`, so p=100 with m=100 is **49.7% idle**, and 1F1B holds activations for up to `p` in-flight micro-batches, which is **1.7 GB per stage** on a 6 GB device that also holds its weight shard and optimizer state. It is memory-infeasible before it is bandwidth-infeasible.

This also puts DiLoCo and DeMo where they actually work. Both are **data-parallel** methods requiring a full replica per participant; a single group collectively holds one replica, so DiLoCo governs group-to-group sync, not intra-pipeline traffic. Compress with DCT top-k, and use **error feedback via momentum subtraction** or convergence silently degrades.

### Topology solving

The orchestrator reads live VRAM, latency, and throughput per peer and chooses G and P. This is prima.cpp's `Halda` framing (placement as an NP-hard joint optimisation over compute, communication, disk, and memory) extended from inference to training.

Constraints the solver must respect:
- Tier 1 machines anchor every group; Tier 2 fills remaining stages.
- Stages within a group should be network-local to each other where possible.
- Memory-weighted assignment: layers proportional to available VRAM, per exo's approach.
- The submitter's own node holds the first *k* layers (§6).

---

## 4. Job lifecycle

1. **Submit.** Authenticated user queues a LoRA job: base model, dataset, privacy flag, credit budget.
2. **Admit.** Orchestrator checks credit balance and sizes the job **against Tier 1 capacity alone** (D16), so it can run without depending on volunteers being present.
3. **Plan.** Solver picks G and P, assigns layer ranges, designates warm standbys.
4. **Stage.** Workers `mmap` their weight shard from local cache or fetch it once.
5. **Run.** Micro-batches flow through each pipeline group; activations forward, activation-gradients backward. Per Petals' ownership split, **workers hold frozen base layers and never update them**; the submitting client owns the adapter weights.
6. **Sync.** Every ~500 steps, groups exchange outer momentum (DiLoCo).
7. **Settle.** Credits debited from submitter, credited to contributors by verified completed micro-batches.

### Elasticity

**Pipeline groups are never resharded mid-run.** Moving weight shards and invalidating in-flight state mid-step causes cascading bubbles.

Instead: **new capacity forms new data-parallel groups, admitted at the next outer-sync boundary.** A joining laptop is pooled with others into `G_new`, receives current weights plus outer momentum at the 500-step boundary, and starts contributing. Zero mid-step disruption.

Two implementation notes this creates:
- Admitting a new group means a **full model transfer to each of its nodes**, which is a bandwidth burst at sync boundaries. Schedule it against the relay's capacity.
- DiLoCo's outer optimizer must tolerate a **varying number of groups** between sync rounds. Outer momentum assumes a stable participant set; group departure and arrival need explicit handling rather than being left to averaging.

Loss of a single node inside a group is handled by recovery (§5), not by resharding.

---

## 5. Health, failure, and recovery

Per D13. Three points, in order of importance.

**Suspicion is continuous, not boolean.** A phi-accrual detector fits mean and variance of recent heartbeat inter-arrival times and emits a suspicion score. Different thresholds drive different actions:

| Suspicion | Action |
|---|---|
| low | normal dispatch |
| rising | stop dispatching new micro-batches to this node |
| high | drain the group, promote a standby, reassign the layer range |

A fixed short timeout is rejected: it cannot separate "dead" from "slow", and campus Wi-Fi shows multi-second spikes under contention. Every false eviction costs a real drain.

**Recovery is the bottleneck, not detection.** A standby must page in its weight shard, which is tens of seconds even with `mmap`. Detecting in 2 s rather than 10 s changes nothing when recovery takes 60 s. Therefore:
- Keep **warm standbys** with shards already paged for each active group.
- Adopt **Petals' client-side activation caching**: the client caches the activation sent into each stage, so a replacement replays from the cached input rather than restarting the job.

**Roaming is not failure.** Workers authenticate with Ed25519 keys (D24), so a laptop changing IP addresses resumes on its next heartbeat without losing state.

**Yielding is not failure either.** A Tier 2 worker that hits a guard sends a `PAUSE_YIELD` control frame. The orchestrator pauses dispatch to that node without triggering eviction or a group drain.

---

## 6. Privacy

Per D12. This is a safety property, not a feature.

Sending intermediate activations to peer machines is architecturally **split learning**, where reconstruction attacks are documented and active. Activations retain substantial information about raw inputs, and attacks such as UnSplit and ARES recover training samples from the activation stream using only the model architecture and no auxiliary data.

Three layers of defence:

**1. Policy.** v1 is public-training-data-only, declared in the UI and carried as a submission flag (`--dataset-privacy public`).

**2. First-*k* layer retention.** The submitter's own node always holds layers `0..k`, so raw-adjacent activations never leave the machine that owns the data.

> **Calibrate *k* by measurement, not by assumption.** The literature is clear that deeper splits progressively weaken reconstruction, but equally clear that **privacy risk is highly non-uniform across layers with sharp transitions not predicted by depth alone, and there is no single safe depth across architectures.** Treat first-*k* as defence in depth that reduces leakage. Do not present it as a guarantee, and measure per base model before claiming a specific *k* is safe.

**3. `--tier1-only`.** Private or unpublished research data forces execution strictly across institutional lab machines in controlled labs. Activations never route to student laptops. This, not first-*k*, is the real answer for sensitive data.

---

## 7. Tier 2 yield guards

A Tier 2 worker must be invisible to its owner. Too eager and it never contributes; too lax and someone's game stutters and they uninstall.

**Primary signal: foreground fullscreen.**
- Windows: `GetForegroundWindow()`, then check for `WS_EX_TOPMOST` or an active D3D/Vulkan swapchain.
- Linux: X11/Wayland `_NET_WM_STATE_FULLSCREEN`.

**Secondary signal: foreign GPU load.** Yield when non-DSCP GPU utilisation exceeds ~75% for more than 3 consecutive seconds.

> **Implementation correction.** `nvmlDeviceGetProcessUtilization` **does not work on Windows under WDDM**, which returns `NVML_VALUE_NOT_AVAILABLE` because the Windows kernel-mode driver owns memory management rather than the NVIDIA driver. Windows is the primary Tier 2 platform, so per-process NVML cannot be the mechanism there. Fall back to **total device utilisation minus our own known contribution**, or to Windows performance counters / DXGI. Budget for this being platform-specific and fiddly.

**Also required:** battery guard (pause on battery by default), thermal guard (yield above a temperature threshold), and note that hybrid-graphics laptops may run the game on the dGPU while the desktop composites on the iGPU, which complicates both signals.

On any guard firing: `PAUSE_YIELD`, no eviction.

**Built 2026-09-02 (#35) in `worker/src/guard.rs`, Linux only, and on both tiers except the
fullscreen guard.** A Tier 1 machine is departmental infrastructure that D16 leans on as an anchor
and a verifier; a student watching a video on it would take it out of the anchor set for as long as
the video ran, and the department has already decided that machine contributes.
`DSCP_GUARD_FULLSCREEN=1` turns it on for a lab machine that shares a desk with somebody. Battery from
`/sys/class/power_supply`; thermal from a threshold *and* the card's own throttle reasons;
fullscreen over Hyprland and sway IPC and X11 `xprop`; foreign GPU load only while our own trainer
is not running, because per-process attribution turns out to be unavailable on Linux too - `pmon`
reports `-` for a graphics process's `sm`, not just NVML under WDDM. A session that will not say
what is focused is a *missing* signal, not a negative one, and never fires the guard. Firing takes
4 s and releasing takes 60 s of quiet, because un-yielding costs a model load. The heartbeat goes
out before the trainer is stopped, so the stage that goes quiet is a known departure rather than a
suspected one. See AUDIT 10m.

---

## 8. Transport

Per D5, D7, D8, D28, D30, D32, D36.

| Plane | Protocol | Rationale |
|---|---|---|
| Control | HTTP/1.1 over TLS | Pinned Ed25519 certificate (D37), standard HTTP semantics, synchronous `reqwest` on worker |
| Data | TCP raw frames | Custom `!QBI` framing, kind-4 raw tensors, zero base64, optional int8 quantisation (D32) |
| Peer sync | TCP + ChaCha20-Poly1305 | Symmetric key exchange on TCP 47620 for outer parameter updates (D34) |
| Connectivity | Join-link ladder + direct cable | Direct LAN/Wi-Fi, DNS SRV, IPv6 link-local cable (D28, D36) |

**Not HTTP/3 or QUIC** (data plane QUIC rejected in D30 for CPU cost; control plane uses HTTP/1.1 with pinned TLS). **Not gRPC** (heavy codegen for one header plus a blob). **Not `torch.distributed`** across nodes: Gloo is slow and segfaults above ~1 GB gradient packets, and collectives assume a fabric we do not have. **Not mDNS or UDP broadcast as the way to find a pool**: that is exactly what campus AP isolation blocks. Both are late, optional rungs of the join ladder (`ZERO_SETUP.md` 4.2: link-local multicast on a cable, then mDNS), after the link, a known address and DNS.

Wire format is **custom binary frame (`!QBI`) with raw tensor payload**. Base64 inflates every transfer 33% and costs two CPU passes per hop.

---

## 9. Build order

Per D11, Tier 1 first. It has no tray, no guards, no consent flow, no signing urgency, and no non-technical users.

| Phase | Deliverable | Gate to pass |
|---|---|---|
| **0** | Network reality check | Two machines on the target network open a socket. Throughput, latency, jitter measured. *Days.* |
| **0** | Layer-boundary backward spike | Two processes, one machine: forward and backward across a stage boundary, gradients match a single-process baseline. *Weeks. Highest risk.* |
| **1** | Tier 1 headless service, 3-4 lab machines | One LoRA job completes end to end across real machines. |
| **2** | Topology solver + churn recovery | Kill a node mid-run; the job survives via standby promotion. |
| **3** | Hybrid topology | 2 groups x 2 stages with DiLoCo sync between them. Convergence matches single-group baseline. |
| **4** | Tier 2 tray client | Guards, consent, signing, notarization. Students join. |
| **5** | Scale + credits | ~100 devices, multi-tenant queue, ledger settlement. |

**Phase 0 gates everything.** If the backward-across-a-boundary spike fails or takes months, the plan changes rather than the schedule slipping.

Honest timeline for D10 (real deployment, ~100 devices, one-click), solo and part-time: **12-18+ months.** Phases 0-2 are roughly the first 4-6.

---

## 10. Reused from the existing codebase

The Python work is not discarded. It becomes the orchestrator.

| Existing | Fate |
|---|---|
| `daemon/api/` | Orchestrator API (86 routes across 77 OpenAPI paths). Job queue, auth, coordination. |
| `daemon/scheduler/` | Basis for the topology solver. Latency-aware placement across tiers. |
| `daemon/scheduler/peer_tracker.py` | Basis for phi-accrual health. |
| `daemon/accounting/ledger.py` | Credit ledger. Per-micro-batch metering (D14). |
| `dashboard/` | Orchestrator dashboard. Keep. |
| `tests/` | 2,170 pytest tests. Keep. |
| `daemon/execution/runner.py`, `POST /shard` | **Reference, not product.** Right shape, superseded by the Rust worker. Its base64 encoding is explicitly dropped. |
| `daemon/models/loader.py` | Superseded. The worker loads its own shard via PyTorch. |
