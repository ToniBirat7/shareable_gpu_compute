# DSCP Reality Check: Is Shared Consumer GPU Compute Feasible?

Written 2026-08-20, in response to the question "am I solving the right thing, and is this even possible?"

This document separates what is proven, what is an active research frontier, and what is not currently possible.
It is deliberately blunt.

---

## 1. The most important thing in this document

Your written goal and your codebase are solving two different problems.

Your stated goal is **training**: a student fine-tunes Gemma 4 26B-A4B by borrowing idle GPUs on the university network.
What DSCP currently implements is **inference**: routing a completed model's forward pass across peers.

These are not the same problem and they do not have the same answer.
Distributed inference on consumer hardware is essentially solved, with several working systems.
Distributed training on consumer hardware is an open research problem with a specific structural obstacle described in section 4.

Almost everything that follows depends on which of the two you actually want.

---

## 2. Your intuition is correct, and it is not naive

The premise holds up. State it precisely:

- Consumer GPUs are abundant and idle. This is true and measurable.
- Aggregate VRAM in a university building far exceeds any single student's card.
- The binding constraint for a student is VRAM capacity, not FLOPs.
- Nothing in the standard toolchain lets you borrow a friend's idle VRAM.

This is a real gap, and you are not the only person who noticed.
There is a 2025 paper, **GPUnion: Autonomous GPU Sharing on Campus**, whose motivation section is almost word for word your description, down to naming undergraduates without funding as the target user.
**ReclaimNet** (2026) addresses the same campus scenario with a focus on letting providers reclaim their hardware instantly.

Having your idea independently published by researchers is a good sign, not a bad one.
It means the problem is real.
It also means novelty will not come from the idea itself, and you should stop looking for it there.

---

## 3. What has already been built

| System | What it does | Scale reached | Network | Training? |
|---|---|---|---|---|
| **Petals** | Pipeline-parallel inference + PEFT over volunteer GPUs | BLOOM-176B, ~1 step/s | Internet | PEFT only |
| **exo** | Heterogeneous inference, Apple + NVIDIA + AMD | Consumer clusters | LAN / Thunderbolt | No |
| **prima.cpp** | 30-70B on mixed CPU/GPU home clusters | 70B at 674 ms/token on 4 devices | Wi-Fi included | No |
| **llama.cpp RPC** | Layer offload to remote devices | Varies | LAN | No |
| **Gleam** | CUDA API remoting over LAN | Inference workloads | 1 Gbps | No |
| **SWARM** | Model-parallel training on unreliable nodes | 1.1B shared (~13B unshared) | <200-400 Mb/s | Yes |
| **DiLoCo / OpenDiLoCo** | Low-communication data-parallel training | 10B+, cross-continent | Internet | Yes |
| **DiLoCoX** | Pipeline + low-comm, 1000x compression | Qwen1.5-107B | 1 Gbps | Yes |

Read the last two rows carefully, because they are where your answer lives.

**prima.cpp is the closest working thing to your inference vision**, and it beats exo and llama.cpp by 5-17x on time-per-output-token.
If inference is your goal, that is your benchmark and your competition.

---

## 4. The structural problem, and why training is hard

This is the core of the reality check.

There are two ways to spread a model across machines, and each solves one of your two constraints while breaking the other.

**Data parallelism** gives every node a full copy of the model and splits the data.
Communication is small and infrequent, and DiLoCo pushes it further by syncing every 500 steps instead of every step, cutting inter-node traffic by ~500x.
This works beautifully over bad networks. It has been done across continents at 90-95% compute utilization.
**But every node must hold the entire model.**
Gemma 4 26B in bf16 is about 52 GB. At 4-bit it is roughly 15 GB.
A 6 GB RTX 3060 cannot hold it. Data parallelism is therefore unavailable to you.

**Pipeline / model parallelism** splits the model by layers so no node holds all of it.
This is exactly your instinct, and it is the right instinct for the memory problem.
Four 6 GB cards give 24 GB aggregate, which fits a 4-bit 26B base with room to spare.
**But communication now happens at every layer boundary, on every forward pass and every backward pass.**

The 2025 survey *Beyond A Single AI Cluster* states the gap plainly: datacenter pipeline parallelism runs over ~300 Gb/s InfiniBand, while consumer internet is ~1 Gb/s, so activations and their gradients need roughly **300x compression** to be competitive.
The same survey concludes that low-communication data parallelism is "relatively mature" while **"pipeline parallelism remains the primary bottleneck."**

So:

> The technique that solves your memory problem is the one that breaks on your network.
> The technique that survives your network requires memory you do not have.

That is the scissors. Everything hard about your project is downstream of it.

---

## 5. Is anyone closing the scissors? Yes, right now

This is the genuinely encouraging part, and it is recent.

**DiLoCoX** (2026) combines pipeline parallelism with a dual-optimizer policy, one-step-delay communication overlap, and adaptive gradient compression.
It trained a 107B model over **1 Gbps** with a 1000x compression ratio, reaching 3,728 tokens/s where vanilla AllReduce managed 10.4.
That is a 357x speedup, and it is a real result.
The catch: 20 nodes of 8x A800-40G each. 160 datacenter GPUs. The per-node hardware is nothing like a laptop.

**Heterogeneous Low-Bandwidth Pre-Training of LLMs** (2026) is closer to you than anything else I found.
Resource-limited participants are **grouped to jointly instantiate one replica via pipeline parallelism**, each hosting one stage, communicating over 100 Mb/s to 1 Gb/s links.
Inter-stage traffic is compressed by projecting activations and gradients onto a low-rank subspace, achieving 87.5% to 99.9% compression.
That is architecturally your idea.
The catch: they tested 178M, 512M, and 1B models, and at 87.5% compression on a 512M model loss degraded 3.3%.
Two orders of magnitude below Gemma 4 26B.

**SWARM Parallelism** makes the most encouraging theoretical claim: as models grow, compute cost rises faster than network footprint, so household connections are more viable than intuition suggests.
They trained ~13B-equivalent on preemptible T4s under 400 Mb/s.

The honest summary: the exact thing you want is an active research frontier as of 2026, being worked on by multiple groups, with results at 1B and results at 107B-on-datacenter-hardware, and nothing yet at 26B-on-laptops.

---

## 6. The blockers specific to your scenario

Four things will hurt you that are not in any of the papers above.

**6.1 Mac and NVIDIA cannot train together today.**
You named both. MLX is Metal-only, and there is no supported path for distributing a workload across Apple Silicon and a CUDA box.
MLX has begun adding CUDA support for development, but operator coverage is incomplete.
PyTorch's MPS backend exists but is not optimized for unified memory and lacks NCCL.
For inference, exo works around this with its own abstraction layer. For training collectives, nothing does.
Supporting both is not a feature you add later. It is a second implementation.

**6.2 University Wi-Fi is worse than you think.**
Gleam measured CUDA API remoting over 1 Gbps: Wi-Fi added ~53% overhead **with** their optimizations, and 81x without.
Wi-Fi is shared, half-duplex, and jittery, and pipeline parallelism is latency-sensitive at every layer boundary on every step.
Campus networks also commonly enable client isolation, which blocks peer-to-peer entirely.
Assume wired Ethernet for anything real, and treat Wi-Fi as a demo mode.

**6.3 Backward passes need memory you have already spent.**
Pipeline-parallel training must retain activations for every in-flight micro-batch until its backward pass arrives.
Your 6 GB is mostly full of weights. Gradient checkpointing cuts activation memory 60-70% but costs ~30% more compute.
This is the constraint that most often turns "the math says it fits" into an OOM.

**6.4 MoE cuts both ways.**
Gemma 4 26B-A4B routes through 8 of 128 experts, activating only 3.8B parameters per token.
Compute per token is therefore small, which helps you.
But if you split experts across devices, routing becomes a data-dependent all-to-all, which occupies **40-60% of iteration time even on datacenter interconnect** and would be catastrophic on Wi-Fi.
Keep all experts of a layer on one node and pipeline only across layers. Your layer-splitting instinct already avoids this trap. Do not abandon it.

---

## 7. Verdict by tier

**Tier 1. Distributed inference across heterogeneous consumer devices on a LAN.**
Feasible today. Proven by exo, prima.cpp, llama.cpp RPC, Petals.
This is where DSCP already is. It is also crowded, and prima.cpp is well ahead.

**Tier 2. Distributed PEFT / LoRA fine-tuning with a frozen quantized base split across a LAN.**
Feasible, and this is the sweet spot.
Petals proved the shape: servers hold frozen layers, clients own small trainable adapters.
Only adapter gradients cross the network at the client boundary, and adapters are megabytes rather than gigabytes.
Aggregate VRAM math works: 4x 6 GB = 24 GB against a ~15 GB 4-bit 26B base.
Nobody has packaged this well for a campus LAN with heterogeneous consumer cards.
**This is the largest real gap between what exists and what students need.**

**Tier 3. Full fine-tuning of a 26B model across 6 GB laptops.**
Not currently feasible, and not close.
Full fine-tuning needs weights plus gradients plus optimizer states, roughly 16 bytes per parameter with Adam in fp32, so ~400 GB for 26B.
No compression scheme closes that gap on consumer hardware.

**Tier 4. Pretraining from scratch on a campus swarm.**
Not feasible, and not worth your time.

---

## 8. Am I asking the right questions?

Partly. Here is where I would push back.

**"Is it feasible?" is the wrong question.** It is feasible at 1B and infeasible at 26B-full-finetune, so the answer is a curve, not a yes or no. The better question is *at what model size, on what network, for what training method does this stop working*, and that is a question you can answer empirically with the hardware you already have.

**You are over-scoping the compute type.** You wrote "used for any compute not restricted but just for compute." Generic remote compute is a different and much harder product than LLM layer sharding, and the two share almost no design. Gleam does generic CUDA remoting and pays 53% overhead on Wi-Fi for inference alone. Pick one.

**You have not stated a success metric.** "Sharing GPUs" is not measurable. "A student fine-tunes a 26B model with a LoRA adapter to loss X in under Y hours across N campus machines, versus Z hours renting an A100" is. Without that number you cannot tell progress from motion.

**Over-confident? No. Mis-aimed? Slightly.** The idea is sound and the problem is real. But you spent 428 sprints building analytics endpoints for an inference daemon whose core layer-splitting path was never wired, while the thing you actually described wanting is fine-tuning. That is a targeting problem, not an ambition problem.

---

## 9. What I would build

**Narrow the claim to one sentence you can defend:**

> DSCP lets a group of trusted machines on one LAN pool their VRAM so a student can LoRA-fine-tune a model too large for any single machine.

Not "any compute." Not "the public internet." Not "full fine-tuning." Not Mac in v1.

**Then, in order:**

1. **Wire the pipeline you already planned.** `POST /shard` has zero callers and `allocate_layers()` output is used only as a logging label. Until a forward pass actually crosses two machines, nothing else is real. This is the single highest-value fix in the repo.
2. **Prove inference on 2 nodes**, wired Ethernet, one model, measured tokens/s. Publish the number honestly.
3. **Add the backward pass** for LoRA adapters only. Frozen 4-bit base stays sharded and resident; only adapter gradients move. This is Tier 2 and it is the actual contribution.
4. **Measure the scissors yourself.** Sweep model size and bandwidth until it breaks. That curve is a publishable result and it is the honest core of a thesis.
5. **Only then** consider subspace projection of inter-stage activations, following the heterogeneous low-bandwidth paper. That is where the research novelty is.

**Deliberately defer:** Mac support, WAN/NAT, incentives and credits, generic compute, full fine-tuning.

**One warning.** Your `runner.py` calls `layers[idx](hidden)` without `position_embeddings`, and `uv.lock` resolves transformers 5.8.1 where modern LLaMA-family decoder layers require it. That code has never run, because the GPU extra is never installed in the test image. Step 1 will surface it immediately.

---

## 10. Sources

- Petals: https://arxiv.org/abs/2209.01188
- SWARM Parallelism: https://arxiv.org/abs/2301.11913
- Beyond A Single AI Cluster (survey): https://arxiv.org/pdf/2503.11023
- DiLoCo: https://arxiv.org/pdf/2311.08105
- OpenDiLoCo: https://arxiv.org/pdf/2407.07852
- DiLoCoX: https://arxiv.org/pdf/2506.21263
- Heterogeneous Low-Bandwidth Pre-Training: https://arxiv.org/html/2601.02360
- prima.cpp: https://arxiv.org/abs/2504.08791
- GPUnion: https://arxiv.org/pdf/2507.18928
- ReclaimNet: https://arxiv.org/pdf/2605.28872
- Gleam: https://arxiv.org/html/2607.23115
- Gemma 4 model card: https://huggingface.co/google/gemma-4-26B-A4B
