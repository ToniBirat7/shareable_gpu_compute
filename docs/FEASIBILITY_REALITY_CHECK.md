# Reality Check: Can We Pool Consumer GPUs to Train Large Models?

Written 2026-08-20, in response to the founding question behind this project:

> Students have decent laptops with idle GPUs.
> A student who wants to fine-tune a 26B MoE model can't, because his 3060 has 6 GB.
> But his friends on the same university WiFi have idle GPUs.
> What if a library made that compute poolable?

This document answers four things: is it feasible, has it been tried, where exactly it breaks, and what you should actually build.

---

## 1. The verdict, up front

**Your instinct is correct and is backed by published work. Your specific framing has three problems, and only one of them is about GPUs.**

Splitting a model across several consumer machines and running it as one is not speculative. It ships today in at least four independent systems. The theory says communication gets *easier* relative to compute as models get bigger, which is the opposite of most people's intuition and it works in your favour.

The three problems are:

1. **Training and inference are different problems separated by a factor of ~4,000 in network traffic and ~22x in memory.** This project's existing research measured the inference case and concluded "feasible". That conclusion does not transfer to training.
2. **WiFi is the wrong medium, and campus WiFi may not even permit it.** Not because of bandwidth. Because of jitter, and because of AP isolation.
3. **The hard part is not the GPU math. It is churn.** Students close laptops.

None of these kill the idea. All three narrow it. Section 7 has the version I think is genuinely buildable.

**Are you being overconfident?** Partly, but not in the way you fear. You are not overconfident about the concept, which is sound. You are overconfident about the *scope*: "train a 26B model" is doing enormous work in that sentence. Swap "train" for "fine-tune with LoRA" and "26B dense" for "a model whose 4-bit weights fit in the pool" and the project goes from impossible to hard-but-real.

**Are you asking the right questions?** Mostly. See section 8 for the question I think you are missing.

---

## 2. The one number that reframes everything

This repo's own research (`.wiki-branch-pipeline-parallelism/`) established that at inference decode time, the tensor crossing the network between two pipeline stages is **4 KB**. That number is why the feasibility verdict was GO.

That number is for `seq_len=1`. Autoregressive decode moves one token at a time.

Training moves a whole sequence, and moves it twice, because the backward pass sends gradients back along the same wire:

| Case | Tensor at each stage boundary |
|---|---|
| Decode, seq=1 (what was measured) | 8 KB |
| Training forward, seq=2048 | 16.8 MB |
| Training forward + backward | **33.6 MB** |

That is **4,096x** more traffic per boundary crossing. Every feasibility conclusion in the existing research wiki was computed on the left column.

Now the surprise. Run the arithmetic on whether that actually matters:

| Link | Time to move 33.6 MB |
|---|---|
| **Real Wi-Fi, measured 2026-08-21** | **1.78 s best, 3.99 s worst** |
| Campus WiFi (~400 Mbps, *estimated*) | 0.67 s |
| 1 GbE wired | 0.27 s |
| Thunderbolt 5 | 0.003 s |

> **Measured, and the estimate was wrong.** Spike 1 put two laptops on real Wi-Fi and got
> **67-213 Mbps effective**, not ~400. See `SPIKE1_RESULTS.md`. Everything below this point was
> computed from the estimate; the corrected conclusion follows the compute table.

| Compute | Time per micro-batch (4B active params, seq 2048, fwd+bwd) |
|---|---|
| RTX 3060 laptop | ~4.1 s |
| RTX 4090 | ~0.7 s |

**Estimated: compute takes ~6x longer than communication.** **Measured: between 2.3x and 1.0x.**

In the worst measured direction, moving one activation took **3.99 s** and computing on it took
**4.10 s**. Compute still meets or exceeds communication, so the square-cube law holds
directionally, but the comfortable margin does not exist. Bandwidth is not the *dominant* cost, and
it is no longer negligible either. D6 was revised accordingly: shorter pipeline groups, and
link-aware placement.

This is not luck. It is the [square-cube law that the SWARM Parallelism paper](https://arxiv.org/abs/2301.11913) identified: matrix multiply compute scales as O(n³) while activation transfer scales as O(n²), so **the bigger the model, the more compute-bound each network hop becomes.** Large models are *easier* to distribute over slow links than small ones. SWARM trained a 13B-class model on preemptible T4s over **under 200 Mb/s**, and reported only 10-20% GPU idle at 500 Mb/s and tolerable efficiency at 100 ms round-trip latency.

So the honest bandwidth verdict is: your idea survives the bandwidth question. It fails elsewhere.

---

## 3. Where it actually breaks: memory

Here is the memory math for a 26B-total / 4B-active MoE, computed rather than guessed.

| Configuration | Memory | 6 GB laptops needed (5 GB usable) |
|---|---|---|
| Inference, 4-bit | 13 GB | 3-4 |
| Inference, bf16 | 52 GB | 11 |
| **Full fine-tune** (bf16 weights + grads + Adam fp32 m/v + fp32 master) | **416 GB** | **83** |
| **QLoRA** (4-bit frozen base + ~1% trainable adapters) | **19 GB** | **4** |

Full fine-tuning is dead on arrival. 416 GB is not a network problem or a scheduling problem, it is a wall. Eighty-three synchronised student laptops is not a system, it is a fantasy.

**QLoRA collapses that 416 GB into 19 GB, a 22x reduction, and that single fact is what makes your entire idea viable.** The reason is not just that the base model is quantised. It is that the *trainable state* becomes ~1% of the model, so the thing you must keep coherent across machines becomes tiny.

The practical rule this gives you:

> Pool aggregate VRAM to hold a **frozen, quantised** base model.
> Train only **adapters**.
> Never try to hold optimizer state for the full model anywhere.

MoE helps you twice here, and it is worth understanding why, because it is the strongest argument for your specific example. Total memory is set by all 26B parameters, but compute per token is set by only the 4B active ones. A pool of weak GPUs is exactly a machine with lots of aggregate memory and weak per-node compute. MoE is the architecture that best matches that shape.

It also hurts you once: MoE routing is dynamic, so tokens scatter to experts on different machines, producing irregular all-to-all traffic rather than the clean point-to-point handoff of a dense pipeline. On a shared wireless medium, all-to-all is the worst possible pattern.

---

## 4. Where it actually breaks: the network you chose

Bandwidth is fine. These are not.

**Jitter and stragglers.** Ethernet gives 1-3 ms latency with near-zero jitter. WiFi 6 gives 5-15 ms with spikes under contention. Pipeline parallelism is unusually sensitive to this: [research on straggler-resilient pipelines](https://www.usenix.org/conference/nsdi26/presentation/wu-tianyuan) shows that minor communication delays cascade into "bubbles" through the whole pipeline in a domino effect, and that head-of-line blocking in GPU kernel scheduling amplifies it. Your slowest node sets the pace for everyone, on every micro-batch. A lecture hall of laptops on one access point, all contending, is close to the worst case.

**AP isolation, and this is the one that can kill the project outright.** Most university and enterprise WiFi enables client isolation, which blocks layer-2 frame forwarding between clients on the same SSID. Devices can reach the gateway and the internet, but they **cannot see or reach each other at all**. No pings, no discovery, no direct transfers. It is deliberate security policy and you will not be granted an exception for a student project.

This deserves emphasis because it invalidates the core scenario as literally described. Two students sitting in the same room on the same campus WiFi may be unable to open a socket to each other, no matter how good your software is.

Check this before you write another line of code:

```bash
# from laptop A
ip addr show          # note A's address
python3 -m http.server 8000
# from laptop B, same SSID
curl -m 5 http://<A-address>:8000    # times out => AP isolation, P2P is off the table
```

If it fails, your options are a wired lab switch, a dedicated SSID from IT, a self-hosted access point, or relaying everything through a rendezvous server, which reintroduces a central bottleneck and doubles every hop's latency.

Note that Apple already conceded this argument. Their [JACCL backend shipped at WWDC 2026](https://developer.apple.com/videos/play/wwdc2026/233/) does MLX collectives at 50-60 Gbps and sub-50 µs, and it requires **Thunderbolt 5 cables in a fully-connected topology**, capping practical clusters at 4-6 nodes. The company with the most to gain from wireless Mac clustering shipped cables.

**Churn.** [GPUnion](https://arxiv.org/html/2507.18928), a real campus GPU-sharing deployment, measured 2-4 interruptions per job. It survived that only because it schedules **whole jobs to single GPUs** with checkpoint-and-migrate. In model-parallel training, one node vanishing mid-step corrupts the step for every node. Petals and SWARM both spend most of their engineering budget here, not on the math.

**Thermals.** Laptop GPUs sustain far below their burst numbers. A 3060 laptop under a 40-minute training run throttles hard, and the pipeline runs at the pace of whichever laptop is on a duvet.

---

## 5. What already exists

You are not first, and that is good news. Nobody has assembled these into the thing you described.

| System | What it does | What it proves for you |
|---|---|---|
| [Petals](https://github.com/bigscience-workshop/petals) (BigScience/Yandex) | BitTorrent-style P2P inference and PEFT for models to 405B | The architecture works over the public internet. Crucially it **already does distributed fine-tuning**: servers hold frozen layers and return activation gradients, clients own the trained adapters. That is your use case, shipped, in 2022. |
| [SWARM Parallelism](https://arxiv.org/abs/2301.11913) | Model-parallel training on unreliable heterogeneous nodes | Training over <200 Mb/s links is possible. Source of the square-cube law. |
| [exo](https://blog.exolabs.net/nvidia-dgx-spark/) | Heterogeneous local clustering, Mac + NVIDIA + Linux | Your exact hardware story. 8x M4 Pro Minis run DeepSeek V3 671B at 5.37 tok/s. **Inference only.** Linux GPU support still maturing. |
| [llama.cpp RPC](https://github.com/ggml-org/llama.cpp) | Split a GGUF across machines over TCP | Simplest working version. Its own docs warn: if the model fits on one node, adding RPC makes it **slower**. Value is capacity, not speed. |
| [GPUnion](https://arxiv.org/html/2507.18928) | Campus voluntary GPU sharing, provider keeps a kill switch | Closest to your social model. Utilisation 34% to 67% in six weeks. But it schedules whole jobs and explicitly does **not** solve heterogeneous large-model distribution. |
| [Prime Intellect INTELLECT-2](https://arxiv.org/html/2505.07291v1) | 32B model via globally decentralised RL | Largest real decentralised run. Two details matter to you: their orchestrator is **centralised** (they call it a single point of failure), and they **refused P2P weight transfer on security grounds**, using CDN-style relays at ~590 Mb/s instead. |
| [DiLoCo](https://arxiv.org/abs/2311.08105) / OpenDiLoCo | Sync every ~500 steps instead of every step | 500x less communication for data-parallel training. The right tool when each node *can* hold the whole model. |

Read the survey line for the summary: decentralised **inference** shows near-parity with centralised. Decentralised **training** on volunteer hardware runs at 10-20% of centralised efficiency and is "feasible primarily for fine-tuning smaller models, not pre-training from scratch."

Two things worth internalising:

**Petals already built the thing you described, three years ago.** Before writing more code, run it. Understanding precisely why it did not take over the world is worth more than any design document, including this one.

**Your central-orchestrator instinct is right.** You worried it might be naive. INTELLECT-2, the largest real deployment, made the same call and documented why. Fully decentralised coordination is a research problem; a central orchestrator is an engineering decision. Take the engineering decision.

---

## 5b. Who is actively closing the gap, right now

This is the encouraging part, and it is recent enough that it did not exist when this project started.

**DiLoCoX (2026)** combines pipeline parallelism with a dual-optimizer policy, one-step-delay communication overlap, and adaptive gradient compression.
It trained a **107B model over a 1 Gbps link** with a 1000x compression ratio, reaching 3,728 tokens/s where vanilla AllReduce managed 10.4.
A 357x speedup, and a real result.
The catch: 20 nodes of 8x A800-40G each. 160 datacenter GPUs. Per-node hardware nothing like a laptop.

**Heterogeneous Low-Bandwidth Pre-Training of LLMs (2026)** is closer to your idea than anything else published.
Resource-limited participants are **grouped to jointly instantiate one model replica via pipeline parallelism**, each hosting one stage, communicating over 100 Mb/s to 1 Gb/s links.
Inter-stage traffic is compressed by projecting activations and gradients onto a low-rank subspace, achieving 87.5% to 99.9% compression.
Architecturally, that is precisely what you described.
The catch: tested at 178M, 512M, and 1B parameters, and at 87.5% compression on a 512M model, loss degraded 3.3%.
Two orders of magnitude below a 26B target.

The honest summary: **the exact thing you want is an active research frontier as of 2026.**
Multiple groups are working on it.
There are results at 1B on low-bandwidth heterogeneous links, and results at 107B on datacenter hardware.
There is nothing yet at 26B on laptops, and the gap between those two result sets is where your project would have to live.

That is not a reason to stop. It is a reason to be precise about which end of that gap you are targeting, and to expect that the answer is closer to 1B than to 26B for a first working system.

Note also that **prima.cpp** is meaningfully ahead of DSCP on the Tier 1 inference problem specifically. Worth studying before duplicating effort.

---

## 6. Honest status of this repo against that vision

Relevant because the gap is larger than the docs suggest:

- DSCP today is a **single-node inference server** with peer-aware routing and a large analytics surface. It runs the whole model locally or proxies the whole job to one peer.
- `POST /shard`, the endpoint that would execute a layer range, has **zero callers**. `allocate_layers()` runs but its output is only used as a logging label. Pipeline parallelism is specified, not wired.
- There is no backward pass, no optimizer, no gradient transport, no adapter storage anywhere in the codebase. Training is not partially built; it is absent.
- The research corpus that produced the GO verdict measured seq=1 decode. Per section 2, the training case is 4,096x different.

This is not a criticism of the work. The API and operational surface are genuinely well built. But the distance from here to "students pool GPUs to fine-tune a 26B model" is most of the project, and the docs currently read as though it is nearly done.

---

## 7. What you should actually build

Four tiers, in dependency order. Each is independently useful, which matters because you may stop at any point.

### Tier 0: Answer the network question this week
Run the AP-isolation test in section 4 on your actual campus network. Also measure real peer-to-peer throughput and jitter between two student laptops. Everything below depends on the answer, and it takes an afternoon. **Do not skip this.**

### Tier 1: Heterogeneous distributed inference on a LAN
Pool VRAM across Nvidia laptops and Macs so the group can run a model none of them can hold. Wired where possible.

This is where DSCP already points, it is the tier that unambiguously works, and it is where the honest novelty is. exo does Mac-first with immature Linux GPU support; llama.cpp RPC does GGUF-only with no scheduling; Petals is internet-first and heavyweight. **A genuinely good campus-LAN system that treats a 3060 and an M2 as first-class peers, with one-command onboarding, does not cleanly exist.** That is a real contribution and a defensible thesis.

Success test: three laptops that individually cannot load a model, jointly serving it at usable speed.

### Tier 2: Distributed LoRA/QLoRA fine-tuning
The tier your original question was really about, and it is reachable, with the scope corrections from section 3.

- Frozen 4-bit base sharded across the pool.
- Only adapters train. Per section 3, this is a ~19 GB problem, not a 416 GB one.
- Follow Petals' ownership model: nodes hold frozen layers and return activation gradients; the initiating client owns the adapter weights. It sidesteps most trust and coherence problems in one design decision.
- Start with a 7B model on 3 wired nodes. Prove one training step end-to-end before optimising anything.

Gradient checkpointing is mandatory here, and be aware it buys memory by recomputing activations, which makes you *more* compute-bound, which per section 2 is a trade you want.

### Tier 3: Scheduling, incentives, churn
The orchestrator you described: read model architecture, read the pool, decide the split. Take GPUnion's provider-autonomy model directly, since a kill switch is what makes people willing to join. This is also where your existing ledger and PeerTracker work becomes relevant.

### What to abandon
- Full fine-tuning of anything above ~1B on consumer hardware.
- Pre-training from scratch. Not a scope problem; a compute-budget problem measured in GPU-years.
- Training over WiFi, unless Tier 0 says otherwise. Design for wired, treat WiFi as degraded mode.
- Serving anonymous public users. Petals' unsolved trust problems become yours instantly. Keep it to a known cohort where social accountability substitutes for cryptography.

---

## 8. The question you did not ask

You asked whether it is technically feasible. Given the corrections above: yes, at Tiers 1 and 2.

The question you skipped is: **why would anyone leave your client running?**

Every system in section 5 clears the technical bar. Petals works. It has been available for three years and its public swarm is usually near-empty. The binding constraint on volunteer compute has never been whether the tensors can be split. It is that contributing costs battery, heat, fan noise, and bandwidth, and delivers nothing to the contributor.

GPUnion is the instructive counter-example, and it is worth noticing *why* it worked: it operated inside a single university, where participants know each other, the machines are institution-owned lab hardware rather than personal laptops, and providers keep a kill switch. It solved the social problem first and the technical problem second.

Your original intuition already contains this insight. You said "students in a University", not "strangers on the internet". A closed cohort with real identities, shared interest, and reciprocity is a *stronger* foundation than a token incentive scheme, and it is the part of your idea that is most differentiated from prior art. It also happens to dissolve the sybil, verification, and payment problems that consumed a whole research domain in this repo's own wiki.

If you build this, build it for one lab or one department first, where "I'll run yours if you run mine" is enforceable by people knowing each other. Grow only if that works.

---

## 9. Summary

| Question | Answer |
|---|---|
| Is "is it feasible?" the right question? | No. It is feasible at 1B and impossible at 26B-full-finetune, so the answer is a curve. Ask instead: *at what model size, on what network, for what training method does this stop working* - and answer it empirically on hardware you already own. |
| Is the core idea sound? | Yes. Four shipped systems prove the mechanism. |
| Is bandwidth the blocker? | No. Compute dominates at training sizes; the square-cube law favours you. |
| Can you full fine-tune a 26B on 6 GB laptops? | No. 416 GB. Not close. |
| Can you QLoRA fine-tune one? | Plausibly, on ~4 nodes, wired, with real engineering. |
| Can you do this over campus WiFi? | Probably not, and possibly not even at layer 2. Test first. |
| Is the GPU math the hard part? | No. Churn, jitter, and volunteer motivation are. |
| Has it been done? | Petals did most of Tier 2 in 2022. Run it before building. |
| Where is the real gap? | Heterogeneous Mac+Nvidia LAN clustering with genuine ease of use, inside a trusted cohort. |
| Are you overconfident? | About scope, yes. About the concept, no. |

The idea is good. It is roughly 5-10x more work than it appears, the interesting difficulty is somewhere other than where you are looking, and the version worth building is narrower and more useful than the version you described.

---

## Sources

- [SWARM Parallelism: Training Large Models Can Be Surprisingly Communication-Efficient](https://arxiv.org/abs/2301.11913)
- [Petals: Collaborative Inference and Fine-tuning of Large Models](https://ar5iv.labs.arxiv.org/html/2209.01188) / [repo](https://github.com/bigscience-workshop/petals)
- [Distributed Inference and Fine-tuning of LLMs Over The Internet](https://arxiv.org/pdf/2312.08361)
- [INTELLECT-2: Reasoning Model Trained Through Globally Decentralized RL](https://arxiv.org/html/2505.07291v1)
- [Beyond A Single AI Cluster: A Survey of Decentralized LLM Training](https://arxiv.org/pdf/2503.11023)
- [DiLoCoX: A Low-Communication Large-Scale Training Framework for Decentralized Cluster](https://arxiv.org/pdf/2506.21263)
- [DiLoCo: Distributed Low-Communication Training](https://arxiv.org/abs/2311.08105) / [OpenDiLoCo](https://www.primeintellect.ai/blog/opendiloco)
- [GPUnion: Autonomous GPU Sharing on Campus](https://arxiv.org/html/2507.18928)
- [Attack of the Bubbles: Straggler-Resilient Pipeline Parallelism (NSDI '26)](https://www.usenix.org/conference/nsdi26/presentation/wu-tianyuan)
- [EXO: NVIDIA DGX Spark + Mac Studio disaggregated inference](https://blog.exolabs.net/nvidia-dgx-spark/)
- [Explore distributed inference and training with MLX (WWDC 2026)](https://developer.apple.com/videos/play/wwdc2026/233/)
- [Expert Parallelism for MoE Models](https://apxml.com/courses/mixture-of-experts/chapter-4-scaling-moe-distributed-training/expert-parallelism-moe)
- [What Is AP Isolation? (TP-Link)](https://www.tp-link.com/us/blog/2586/what-is-ap-isolation-and-when-to-enable-it-/) / [Client Isolation in UniFi](https://help.ui.com/hc/en-us/articles/18965560820247-Implementing-Network-and-Client-Isolation-in-UniFi)
- [llama.cpp RPC backend: distributed inference across machines](https://sharedllm.org/blog/llama-cpp-rpc-distributed-inference.html)
- [GPU VRAM Requirements to Fine-Tune LLMs in 2026](https://www.spheron.network/blog/gpu-vram-requirements-fine-tune-llm-2026/)
