# Research Findings: Distributed Training on a Closed Consumer Network

Research pass for the Aug 2026 direction: **end-to-end training** (from scratch and fine-tuning)
across up to 100 heterogeneous consumer devices on a closed network, driven by a central orchestrator.

This supersedes the inference-first framing. It also **corrects three claims** in the prior plan
that do not survive checking.

---

## 0. The three corrections, up front

| Claim in the prior plan | Status | Consequence |
|---|---|---|
| Vendor `llama.cpp` / GGML as the engine | **Wrong for training** | `llama-finetune` is broken on every modern architecture as of Jan 2026. GGML's backward pass is incomplete. It cannot train. |
| QUIC for the **data plane** (activations) | **Half wrong** | Right for control, wrong-by-default for bulk on macOS. Measure before committing. |
| 100 devices in a pipeline | **Arithmetically bad** | A 100-stage pipeline is 50% bubble and needs 1.7 GB of in-flight activations per stage. The topology must be hybrid. |

Each is developed below. None is fatal. All three change the build order.

---

## 1. The engine problem, which is now the central question

The project's purpose changed from *serving* a model to *training* one. That invalidates the engine choice, because the engine must now compute gradients.

### llama.cpp / GGML cannot train

[Issue #18805](https://github.com/ggml-org/llama.cpp/issues/18805): `llama-finetune` fails on **LLaMA 3.2, Qwen2.5, and SmolLM2** across builds b7405 through current master. Three cascading root causes:

1. `GGML_OP_SET_ROWS` has **no backward implementation** and is not in allowed view-ops.
2. `GGML_OP_FLASH_ATTN_EXT` has **no backward case**.
3. Disabling flash attention overflows the graph node budget.

Training is not a maintained path in llama.cpp. It is an inference engine that once had a training example. Building a training platform on it means owning GGML's autograd ourselves, which is a multi-year project on its own.

**llama.cpp remains the right choice for an inference-only product. It is the wrong choice for this one.**

### The realistic candidates

| Engine | Autodiff | Nvidia | Apple GPU | Language | Verdict |
|---|---|---|---|---|---|
| **Burn** (tracel-ai) | Yes | CUDA | **Metal** | Rust | **Strongest fit.** One kernel language (CubeCL) → CUDA, ROCm, Metal, Vulkan, WebGPU, CPU. Reported ~97% of PyTorch+CUDA on Phi-3 with ~30% lower memory. |
| PyTorch | Yes, mature | CUDA | MPS | Python | Most capable, worst client story. |
| LibTorch (C++/`tch-rs`) | Yes | CUDA | **No** | C++/Rust | **Disqualified.** No official LibTorch build with MPS. Half our fleet is Apple. |
| tinygrad | Yes | CUDA | Metal | Python | Elegant, weak multi-machine. |
| llama.cpp/GGML | **Broken** | CUDA | Metal | C++ | Inference only. |

**Burn is the only option that gives autodiff, Nvidia, and Apple GPU from one native codebase.** That is a strong, and slightly uncomfortable, conclusion: it makes a young framework load-bearing.

Caveats to accept consciously:
- Burn is "in active development, and there will be breaking changes."
- No backward compatibility for binary record formats across versions.
- Its **Remote backend is Beta, and we must not use it.** It ships tensor *operations* over the network, which is the rCUDA anti-pattern at op granularity. We use Burn locally on each node and do our own distribution at layer boundaries.

**Open question requiring a spike, not a decision:** can Burn train a real transformer block on both a 3060 and an M-series Mac, producing matching gradients? Until that is answered empirically, every downstream plan is provisional. This is the single highest-risk item in the project.

---

## 2. Topology: 100 devices is not a 100-stage pipeline

Pipeline bubble is `(p-1)/(m+p-1)` for `p` stages and `m` micro-batches. Computed:

| Stages | m=8 | m=32 | m=100 | m=500 | m=2000 |
|---|---|---|---|---|---|
| 4 | 27.3% | 8.6% | 2.9% | 0.6% | 0.1% |
| 10 | 52.9% | 22.0% | 8.3% | 1.8% | 0.4% |
| 20 | 70.4% | 37.3% | 16.0% | 3.7% | 0.9% |
| 50 | 86.0% | 60.5% | 32.9% | 8.9% | 2.4% |
| **100** | **92.5%** | **75.6%** | **49.7%** | 16.5% | 4.7% |

To get a 100-stage pipeline under 5% bubble you need ~2000 micro-batches in flight.

And 1F1B scheduling requires each stage to hold activations for up to `p` in-flight micro-batches:

| Stages | In-flight activations per stage (seq=2048, bf16) |
|---|---|
| 10 | 168 MB |
| 50 | 839 MB |
| **100** | **1.7 GB** |

1.7 GB of activations per stage, on a 6 GB device that must also hold its weight shard and optimizer state. **The deep-pipeline design is memory-infeasible before it is bandwidth-infeasible.**

### The correct topology is hybrid

Do not build one 100-stage pipeline. Build **G groups of P stages, data-parallel across groups**:

```
100 devices  =  10 groups  x  10 pipeline stages

within a group : pipeline parallel, activations at layer boundaries, low latency needed
across groups  : data parallel, DiLoCo-style sync every ~500 steps, latency-tolerant
```

At p=10 with m=100 micro-batches: **8.3% bubble, 168 MB in-flight**. Both tractable.

This also makes DiLoCo and DeMo apply properly. They are **data-parallel** techniques requiring each participant to hold a full replica; they cannot compress a pipeline's activation traffic. In the hybrid topology, each *group* collectively holds one replica, and DiLoCo governs group-to-group sync. That is where the 500x communication reduction lands.

It has a second benefit: churn. Losing a device kills one group of ten, not a hundred-stage pipeline. The other nine groups keep training.

**Consequence:** the orchestrator's hardest job is not "split the model across N devices." It is **choosing G and P**, assigning devices to groups by capability and network locality, and rebalancing as devices leave. That is the actual research contribution, and it is close to what prima.cpp's `Halda` solver does for inference.

---

## 3. Training from scratch: bounded, not absurd

The instinct is that training from scratch on laptops is impossible. The arithmetic disagrees, within limits.

Assume 100 laptops at ~12.7 TFLOPS with 25% MFU (consumer hardware, pipeline bubbles, real overheads) = **~318 TFLOPS effective aggregate**. Chinchilla-optimal at 20 tokens/param, 6 FLOPs/param/token:

| Model | Tokens | FLOPs | Time on 100 laptops |
|---|---|---|---|
| 124M (GPT-2 small) | 2.5B | 1.9e18 | **~3 hours** |
| 350M | 7B | 1.5e19 | **~12 hours** |
| **1B** | 20B | 1.2e20 | **~4.4 days** |
| 3B | 60B | 1.1e21 | ~39 days |
| 7B | 140B | 5.9e21 | ~214 days |

**Training a 1B model from scratch on 100 student laptops in under a week is real.** That is a genuinely compelling demonstration and a defensible research claim.

Above ~3B it stops being a systems problem and becomes a compute-budget problem that no engineering fixes. Double every figure if the topology is poorly chosen (50% bubble).

Fine-tuning is far cheaper and should be the first workload regardless.

---

## 4. Transport: the correction

The prior plan put QUIC on the data plane for activations. The evidence is mixed and platform-dependent.

**QUIC's real wins, which are large for us:**
- **Connection migration.** QUIC identifies connections by Connection ID, not the IP/port 4-tuple, so a session survives a laptop roaming between access points. Our nodes are the most mobile anyone has built a training cluster from. This alone justifies QUIC on the control plane.
- **No head-of-line blocking across streams**, so a stalled tensor does not block heartbeats.
- 0-RTT resumption, mandatory TLS 1.3.

**QUIC's costs, which the prior plan omitted:**
- **2-4x CPU per byte versus TCP+TLS**, because reliability and ordering run in userspace. On a thermally throttled laptop already saturating its GPU, this is not free.
- **macOS has no UDP Generic Segmentation Offload.** One `sendmsg` per ~1400-byte packet, versus Linux handing the kernel a 64 KB buffer. Measured: QUIC on macOS is syscall-bound around **137 MB/s**, and a single QUIC stream can lose to TCP on bulk transfer **by up to 16x under Wi-Fi loss**.
- On clean links QUIC converges with HTTP/2. It buys resilience, not peak throughput.

**Decision: QUIC for the control plane. Data plane behind a transport trait, TCP first, benchmarked on real hardware before committing.** Cheap now, expensive to retrofit.

**Not HTTP/3.** HTTP semantics are pure overhead on a tensor path. Raw QUIC streams.
**Not gRPC.** Heavy codegen for a one-header-plus-blob message; reported "faster seeks, slower bulk."
**Drop base64.** It inflates every transfer 33% and costs two CPU passes per hop.

### Connectivity is still the first thing to test

Campus client isolation blocks layer-2 forwarding between peers on the same SSID. Any mDNS or UDP-broadcast discovery (exo's design) is dead there. Tailscale's DERP model is the fix: every connection begins relayed and upgrades to direct opportunistically, so **connectivity never depends on hole-punching**. Under isolation you land relayed: one extra hop, not a failure.

Given the closed-network target, a **self-hosted headscale plus a relay on a university VPS** is likely the right shape: no third-party dependency, institution keeps control.

---

## 5. Prior art, re-read for training

| System | Adopt | Do not |
|---|---|---|
| **Petals** | Frozen layers on servers, client owns adapters. Activation caching for stage-failure replay. | Its public-WAN framing; Linux+CUDA-only dependency. |
| **exo** | Memory-weighted layer partitioning. | UDP-broadcast discovery: exactly what AP isolation blocks. |
| **prima.cpp** | `mmap` weights (keeps memory pressure <6%), piped-ring parallelism with prefetch, and the `Halda` framing of placement as an NP-hard joint optimisation. | Assuming its results transfer: it is inference-only. |
| **DiLoCo / DeMo** | 500-step outer sync; DCT top-k with **error feedback via momentum subtraction**. | Applying them to pipeline traffic. They are data-parallel and need a full replica per participant. |
| **rCUDA** | The rule: distribute at layer boundaries, never at the driver level. | Any "make the remote GPU look local" design, including Burn's Beta Remote backend. |
| **HetHub** | Heterogeneous hybrid parallelism is proven at scale: Llama-140B on 768 mixed AMD+Nvidia accelerators, up to 97.49% of theoretical. | Assuming datacenter interconnect assumptions hold on Wi-Fi. |
| **SWARM** | Square-cube law: compute O(n³) beats communication O(n²), so bigger models distribute *better*. Randomised, adaptively rebalanced pipelines. | |
| **GPUnion** | Provider kill switch is what makes people join. 34%→67% utilisation in six weeks. | Its scope: whole jobs to single GPUs, no model splitting. |
| **INTELLECT-2** | Centralised orchestrator is a legitimate choice; they documented it deliberately. | They refused P2P weight transfer on security grounds. |

---

## 6. Where this leaves the language question

The prior reasoning holds and gets stronger under training:

The worker is ~90% networking, state machines, and parsing **untrusted tensors from classmates' machines**, and ~10% GPU calls. Memory-unsafe parsing of peer data in a daemon on someone's personal laptop is not defensible when a safe option exists at no cost on the hot path.

What changes: with **Burn**, there is no longer a C++ engine to wrap. Burn is Rust, CubeCL kernels are Rust. The FFI boundary that justified "vendor C++" mostly disappears. That makes the stack simpler and the Rust case stronger, at the price of depending on a younger framework.

C++ would only win if we were forking an existing C++ engine's internals. For training, there is no C++ engine worth forking: GGML's autograd is incomplete and LibTorch has no Metal.

**The 25 MB installer figure in the prior plan is not achievable** with a bundled CUDA-capable training backend. cuBLAS and CUDA runtime alone are hundreds of MB to low GB. Either fetch backends on first run (Ollama's approach) or expect a much larger installer. Worth stating honestly rather than promising 25 MB and shipping 1.5 GB.

---

## 7. What must be spiked before anything else is designed

In order. Each is days-to-weeks, and each can invalidate the plan.

1. **Network reality.** Can two laptops on the target network open a socket? Measure throughput, latency, jitter. *Days.*
2. **Burn cross-device gradient parity.** Train one transformer block on a 3060 and on an M-series Mac. Do gradients match to tolerance? *Weeks. Highest risk in the project.*
3. **Layer-boundary handoff with backward.** Two processes, one machine: forward across a stage boundary, backward across it, correct gradients. *Weeks.*
4. **Hybrid topology on 4 devices.** 2 groups x 2 stages, DiLoCo sync between groups. Prove convergence before scaling to 100.

If (2) fails, the options are PyTorch with a worse client story, or contributing autograd upstream to GGML, or narrowing to inference. Better to know in month one.

---

## Sources

- [llama.cpp #18805: llama-finetune broken on modern transformers](https://github.com/ggml-org/llama.cpp/issues/18805)
- [Burn](https://github.com/tracel-ai/burn) / [burn-autodiff](https://crates.io/crates/burn-autodiff) / [burn-tch (no official MPS LibTorch)](https://docs.rs/crate/burn-tch/latest)
- [tch-rs](https://github.com/LaurentMazare/tch-rs)
- [PipeFill: Using GPUs During Bubbles in Pipeline-parallel LLM Training](https://arxiv.org/pdf/2410.07192)
- [HETHUB: Distributed Training with Heterogeneous Cluster](https://arxiv.org/html/2405.16256)
- [DiLoCo](https://arxiv.org/abs/2311.08105) / [DeMo](https://arxiv.org/abs/2411.19870)
- [SWARM Parallelism](https://arxiv.org/abs/2301.11913)
- [Prima.cpp](https://arxiv.org/abs/2504.08791)
- [Petals](https://ar5iv.labs.arxiv.org/html/2209.01188)
- [rCUDA middleware](https://network.nvidia.com/pdf/whitepapers/rCUDA_Middleware_and_Applications.pdf)
- [Measuring QUIC vs TCP computational efficiency (Fastly)](https://www.fastly.com/blog/measuring-quic-vs-tcp-computational-efficiency)
- [Connection Migration - quic-go](https://quic-go.net/docs/quic/connection-migration/)
- [Tailscale NAT traversal](https://tailscale.com/blog/nat-traversal-improvements-pt-1)
