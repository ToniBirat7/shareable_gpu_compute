# Prior Art: What to Steal, What to Avoid

Every system below solved part of this problem. None solved all of it.
This document extracts the specific, adoptable lesson from each, and names the specific thing each got wrong or left undone.

The goal is not a literature review. It is a list of decisions already made for us.

---

## The five that matter most

### 1. Petals (BigScience / Yandex / HSE / HuggingFace)

BitTorrent-style serving of BLOOM-176B and Llama-2-70B over the public internet on a Hivemind DHT. Achieved roughly 4-6 tok/s on 70B across worldwide volunteers.

**Adopt: the ownership split.** This is the single most valuable design decision in the entire prior art. Servers hold **frozen** pretrained layers and return gradients *with respect to activations*. They never update their own parameters. Clients own the trainable adapters.

Three problems dissolve at once:
- Multiple users train different tasks against the same servers without interference.
- A server never holds anything worth stealing or corrupting, because it holds public weights.
- The trainable state is megabytes, so it lives on the client and never needs distributed consensus.

**Adopt: greedy routing and activation caching.** Clients pick the best-scoring available server per stage rather than solving a global optimum. Cache the activation sent to each stage so a replacement node can replay and rebuild its KV-cache after a failure.

**Avoid: the public-WAN framing.** Petals' swarm is usually near-empty. Its technical bar was cleared in 2022; what it never solved was why a stranger would run a server. We target a closed campus cohort precisely to sidestep this.

**Avoid: the Linux + PyTorch + CUDA hard dependency.** It excludes Macs, which are half our target hardware, and makes the install story hostile to anyone who is not already an ML engineer.

---

### 2. exo (exo-explore)

P2P clustering for Apple Silicon via MLX, with memory-weighted ring partitioning and zero-config discovery.

**Adopt: memory-weighted partitioning.** Assign layers proportional to each device's available memory rather than evenly. Obvious in hindsight, essential with heterogeneous hardware.

**Adopt: the zero-config ambition.** exo's `pip install` then "it just finds the other machines" is the correct UX target. It is the bar to clear.

**Avoid: UDP broadcast discovery.** exo announces itself by UDP broadcast every 2.5 seconds. This is elegant on a home LAN and **guaranteed to fail on the network we are targeting**, because broadcast between clients is exactly what campus AP isolation blocks. Adopting this mechanism would be adopting the one thing that cannot work here. See `NETWORKING.md`.

**Avoid: single-vendor lock-in.** exo is Apple-first; Linux GPU support has lagged, and community forks reach for Tinygrad to get Nvidia. Being genuinely dual-vendor from day one is a real differentiator.

**Note:** exo has no fine-tuning and no accounting layer. That space is open.

---

### 3. prima.cpp

The closest existing system to Tier 1, and the one most worth reading. 30-70B inference on heterogeneous low-resource home clusters, over Wi-Fi, cross-platform.

**Adopt: `mmap`-backed weights.** Keeps memory pressure below 6% by letting the OS page weights rather than loading them resident. This is what makes a 70B model tractable on machines that cannot hold it.

**Adopt: piped-ring parallelism with prefetching.** Overlaps disk load with compute, hiding the I/O that would otherwise dominate on low-RAM devices.

**Adopt the framing of the assignment problem.** Their `Halda` algorithm treats layer placement as NP-hard and solves over compute, communication, disk, memory, and OS behaviour jointly. Our current `allocate_layers()` sorts by free VRAM and nothing else. That is the naive version of a problem someone has already characterised properly.

**Result to respect:** 5-17x lower time-per-output-token than llama.cpp, exo, and dllama on 30B+ models.

**Strategic consequence:** prima.cpp is ahead of us on pure Tier 1 inference and it is C++. Rebuilding it is wasted effort. Either contribute to it, or build the layer above it that it does not address: trust, accounting, onboarding, campus-scale membership.

---

### 4. DiLoCo (Google DeepMind) and DisTrO / DeMo (Nous Research)

Two independent attacks on the same bottleneck: gradient synchronisation traffic.

**DiLoCo:** replicas train on disjoint data islands with local AdamW, synchronising an outer Nesterov momentum only every ~500 steps. **500x less communication**, matching fully-synchronous quality on 8 workers over links measured at 127-935 Mbit/s.

**DeMo / DisTrO:** decouples momentum per node, then applies a discrete cosine transform plus top-k sparsification, reusing the momentum buffer as error feedback. **One to two orders of magnitude** less communication than AdamW with no noticeable convergence change. DCT is chosen because it is cheap and good enough, the same reasoning as JPEG.

**Adopt: the principle, and know when it applies.** Both are **data-parallel** techniques. They assume each node can hold a full model replica. On 6 GB laptops holding a model that does not fit on any single device, neither applies directly to the model-parallel case.

Where they *do* apply to us: if we ever run several small pipeline groups in parallel, DiLoCo-style infrequent synchronisation is exactly how those groups should exchange updates. Design the group-to-group protocol with a 500-step sync in mind, not a per-step one.

**Adopt from DeMo specifically:** error feedback via momentum subtraction. If we compress anything on the wire, compressing without error feedback silently degrades convergence. That is a trap worth knowing about before writing a compressor.

---

### 5. rCUDA, and the rule it teaches

rCUDA intercepts the CUDA API and forwards calls to a remote GPU. It works for workloads that alternate long CPU and GPU phases. It collapses for anything latency-sensitive, because CUDA applications make enormous numbers of small API calls and every one becomes a network round trip.

**The rule, stated plainly:**

> Never distribute at the CUDA driver level.
> Distribute at the neural-network computation-graph level: layer boundaries, or model replicas.

This is not a preference, it is a consequence of arithmetic. At a layer boundary you move one activation tensor per stage and do milliseconds of compute between transfers. At the driver level you move a message per kernel launch and per memory check, and there is no compute between transfers to hide the latency.

**Practical consequence for us:** any proposal of the form "make the remote GPU appear local" is the rCUDA design and will fail the same way. The unit of distribution is a **layer range**, and the unit of transfer is an **activation tensor**. This is already the shape of `POST /shard`, which is the one piece of the existing codebase that was designed correctly, even though nothing calls it yet.

---

## Secondary lessons

| Source | Lesson |
|---|---|
| **SWARM Parallelism** | The square-cube law: compute scales O(n³), activation transfer O(n²), so larger models are *easier* to distribute over slow links. Trained ~13B-equivalent on preemptible T4s under 200 Mb/s. Also: randomised, adaptively rebalanced pipelines rather than fixed assignment. |
| **INTELLECT-2** | A centralised orchestrator is a legitimate engineering choice, not a failure. They chose it deliberately and documented it. They also refused P2P weight transfer on security grounds and used CDN-style relays instead. |
| **GPUnion** | Campus GPU sharing works when providers keep a **kill switch**. Utilisation 34% to 67% in six weeks. It schedules whole jobs to single GPUs, and explicitly does not solve heterogeneous large-model distribution. That gap is ours. |
| **BOINC** | 24 years of evidence that friction destroys the volunteer pool. When onboarding needs a community troubleshooting checklist, the project has already failed. |
| **Ollama** | The reference implementation for "one binary, GPU auto-detected, works for non-experts." Read `install.sh`. |
| **llama.cpp RPC** | Its own docs warn that if the model fits on one node, adding RPC makes it *slower*. The value of distribution is capacity, never speed. |

---

## What nobody has built

Cross-referencing the above, the unclaimed intersection is:

1. **Genuinely dual-vendor.** Nvidia and Apple Silicon as equal first-class citizens, not one as an afterthought. exo is Apple-first; Petals is CUDA-only; prima.cpp is closest but is a research artefact rather than a product.
2. **Campus-network-aware.** Every discovery mechanism in prior art assumes a flat LAN or the open internet. None handles AP isolation, which is the actual network students are on.
3. **Trust from membership, not cryptography.** Prior art either assumes benevolence (exo, on your own LAN) or tries to solve adversarial verification (Petals, INTELLECT-2, and an entire research domain in this repo's own wiki). A closed cohort with real identities makes most of that unnecessary.
4. **Distributed PEFT packaged for non-experts.** Petals proved the mechanism in 2022 and never made it installable by a second-year undergraduate.

That intersection is the project. It is a systems-and-product contribution, not an algorithms contribution, and it is worth being honest about that: the novel work is in integration, networking, and usability, not in inventing a new parallelism scheme.

---

## Sources

- [Petals: Collaborative Inference and Fine-tuning of Large Models](https://ar5iv.labs.arxiv.org/html/2209.01188) / [repo](https://github.com/bigscience-workshop/petals)
- [exo](https://github.com/exo-explore/exo)
- [Prima.cpp: Fast 30-70B LLM Inference on Heterogeneous and Low-Resource Home Clusters](https://arxiv.org/abs/2504.08791)
- [DiLoCo: Distributed Low-Communication Training](https://arxiv.org/abs/2311.08105) / [OpenDiLoCo](https://www.primeintellect.ai/blog/opendiloco)
- [DeMo: Decoupled Momentum Optimization](https://arxiv.org/abs/2411.19870) / [Nous Psyche](https://nousresearch.com/nous-psyche)
- [rCUDA middleware and applications](https://network.nvidia.com/pdf/whitepapers/rCUDA_Middleware_and_Applications.pdf) / [A Complete and Efficient CUDA-Sharing Solution for HPC Clusters](https://www.mcs.anl.gov/papers/P5137-0514.pdf)
- [SWARM Parallelism](https://arxiv.org/abs/2301.11913)
- [INTELLECT-2](https://arxiv.org/html/2505.07291v1)
- [GPUnion: Autonomous GPU Sharing on Campus](https://arxiv.org/html/2507.18928)
- [Ollama install.sh](https://github.com/ollama/ollama/blob/main/scripts/install.sh)
