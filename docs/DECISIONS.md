# Locked Decisions

Decisions we hold to unless new evidence overturns them. Each records the alternative rejected and why, so we do not silently re-litigate.

Status: **provisional pending the closed-network requirements conversation.** Revise deliberately, with a dated note, not by drift.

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

**Decided.** v1 targets CUDA. Macs are not first-class participants in v1.

Why: it removes the single largest source of engine risk and keeps PyTorch viable, since PyTorch's Mac path is MPS and no LibTorch ships with it.

Cost accepted honestly: this excludes a large share of student laptops and weakens the "use the idle compute around you" premise. It is a sequencing decision, not a permanent one.

**Open for the requirements conversation:** whether Macs should still *join* the network in v1 as CPU-only or coordination-only participants, rather than being excluded entirely.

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

Rust owns everything that faces the network or the OS. Python owns only the training step. This preserves the security argument that motivated Rust: untrusted tensors from classmates' machines are parsed in a memory-safe language before anything reaches the interpreter.

**Be honest about size.** The prior plan's "25 MB installer" is not achievable with a CUDA-capable training backend. LTX-Desktop measures ~10 GB on Windows/Linux for a comparable stack. Modern PyTorch wheels bundle their own CUDA runtime libraries, so no separate toolkit install is needed, but the download is large. Stage it: small signed installer, runtime fetched on first launch, progress shown.

**Hard limit, unchanged:** the NVIDIA *kernel driver* cannot be auto-installed by anyone. It needs admin. Our users have one because they game. Detect, degrade, and explain in one sentence.

---

## D5. Do not use `torch.distributed` for cross-node communication

**Decided.** We implement our own transport at layer boundaries.

Gloo is the only backend available on this kind of network and it is slow, and it segfaults on gradient packets above ~1 GB. NCCL assumes datacenter interconnect.

More fundamentally, this is the **rCUDA rule**: distribute at the neural-network computation-graph level, never below it. `torch.distributed` collectives assume a homogeneous, reliable, low-latency fabric. We have none of those. We move one activation tensor per stage boundary and do milliseconds of compute between transfers.

---

## D6. Topology: hybrid groups, never one deep pipeline

**Decided.** 100 devices means roughly **10 groups of 10 pipeline stages, data-parallel across groups.**

A 100-stage pipeline is 49.7% bubble at 100 micro-batches, and 1F1B requires 1.7 GB of in-flight activations per stage on a 6 GB device. It is memory-infeasible before it is bandwidth-infeasible. At 10 stages with 100 micro-batches: 8.3% bubble, 168 MB in-flight. Both fine.

Consequences:
- **DiLoCo/DeMo apply between groups, not within them.** They are data-parallel and need a full replica per participant; each *group* collectively holds one replica. That is where the 500x communication reduction lands.
- Churn is survivable: losing a device kills one group of ten, not the whole run.
- The orchestrator's hardest job is **choosing G and P** and assigning devices to groups by capability and network locality. That is the real research contribution, close to what prima.cpp's `Halda` does for inference.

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

## Spikes that can still invalidate the above

In order. Each is days-to-weeks and each is cheap relative to being wrong.

1. **Network reality.** Can two laptops on the target network open a socket at all? Throughput, latency, jitter. *Days.* Blocks everything.
2. **Layer-boundary backward.** Two processes, one machine: forward across a stage boundary, backward across it, correct gradients versus a single-process baseline. *Weeks.* Highest technical risk.
3. **Embedded runtime install.** Ship a Rust binary that fetches an isolated Python+PyTorch env and runs one training step, on a clean Windows machine. *Weeks.* Validates D4 end to end.
4. **Hybrid topology on 4 devices.** 2 groups x 2 stages with DiLoCo sync between groups. Prove convergence before scaling.
