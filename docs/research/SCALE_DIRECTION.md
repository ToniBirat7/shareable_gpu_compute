# Any architecture, 30-40B, full fine-tune or from scratch: what the numbers say

Research and planning notes for the direction set on 2026-09-02. Nothing here is built.

**The ask.** Any architecture at 30-40B, for PEFT, full fine-tuning, or pre-training from scratch.
Three GPUs now, more in production, **local Wi-Fi first** with cabling possible later. Take the data
plane as seriously as the model plane.

**The short answer.** Two of the three are reachable; the third is arithmetically void and should be
re-scoped rather than attempted. The binding constraint is not the one it looks like. And the data
plane is already blocking something the project decided it wanted a year ago, independently of
model size.

Labels: **[M]** measured and published · **[R]** measured on *this* pool · **[A]** arithmetic.

---

## 0. Two corrections to my own first pass

Stated up front because both cut against what I told you before the evidence was in.

**QLoRA throughput: I was about 8x too pessimistic.** I scaled from this repo's measured 4 TFLOPS
per GPU, which was recorded on a **4B** model. That number does not transfer: a big quantised base
is a dense GEMM workload and runs far hotter. Answer.AI's published benchmark file measures
**Yi-34B QLoRA at 434 tok/s on two RTX 3090s and Llama-2-70B at 178 tok/s**, at 46-55% MFU **[M]**.

**Full fine-tuning 30B is VRAM-bound, not speed-bound, and the wall falls at ~12 nodes rather than
~174.** LLMQ measures **32B full-parameter training at 3,400 tok/s and 51% MFU on four RTX 4090s**
**[M]**. Full fine-tuning at this scale on consumer silicon is a solved problem *given enough VRAM*.
My earlier 174-GPU figure came from assuming the 4 TFLOPS rate throughout, and it was wrong.

Nothing corrects the pre-training verdict, which holds by three independent routes.

---

## 1. What this pool actually is

| | |
|---|---|
| GPUs | RTX 5070 (12.8 GB), 2x RTX 3060 Laptop (6.4, 6.1 GB) |
| Usable VRAM after D18's reserve | **23.9 GB** **[R]** |
| Host RAM | 30 + 30 + 7 GB |
| Link, measured | **26.6 MB/s** one way, **9.8 MB/s** the other **[R]** |
| Per-node availability | under 3 h on a weekday (AUDIT 16) |

Budget consumer FLOPS at the **FP32-accumulate dense** figure and never the marketing number. The
RTX 5070's "988 AI TOPS" is FP4 with sparsity; the usable bf16 training peak is **61.7 TFLOPS**,
one sixteenth of it **[M]**. The 3060 Laptops are 20-26 TFLOPS depending on their TGP bin, and the
60 W and 130 W parts differ by 16-21% - a static per-machine property worth measuring once and
storing.

`solve()` against exactly this pool already says where the ceiling is **[R]**:

| model | nf4 | bfloat16 |
|---|---|---|
| Qwen3-32B | **2 stages, 15.2 GB** | refused (59.8 GB) |
| Mixtral-8x7B | **refused at 23.55 GB against a 23.9 GB pool** | refused |

**Mixtral is refused even though it fits.** An MoE layer carries eight experts, so the per-layer
grain is too coarse for any assignment of whole layers to land inside every peer's budget. Capacity
is necessary and not sufficient. That is the first thing "any architecture" runs into, and it is
already in the code.

---

## 2. Memory

Sixteen bytes per parameter for textbook mixed-precision AdamW, twelve without master weights, six
with 8-bit optimiser states. nf4 is **0.531** B/param, not 0.5 - the double-quantisation constants
are real **[A]**.

30B, seq 2048, micro-batch 1, full activation checkpointing:

| | total | vs 23.9 GB VRAM | vs 67 GB host RAM |
|---|---|---|---|
| **QLoRA r=16, nf4 base** | **19.4 GB** | **0.81x - fits** | 0.29x |
| Full FT, 8-bit Adam | 171 GB | 7.1x | 2.6x |
| Full FT, bf16 + AdamW | 450 GB | 18.8x | 6.7x |
| **Pre-training from scratch** | **identical to full FT: 450 GB** | 18.8x | 6.7x |

**Pre-training is not a lighter lift than fine-tuning.** It is byte-for-byte the same memory and
about 100x the compute. If the goal treats "from scratch" as the cheaper option, it is inverted.

Activations are not the problem: with checkpointing, ~3 GB at seq 2048 **[A]**, and the formula is
verified against Korthikanti et al. Checkpointing costs 36-39% of step time **[M]**.

---

## 3. Compute

`6ND`, `~4ND` for LoRA. Method calibrated against Llama-2-34B's published 1,038,336 A100-hours,
which reproduces as 35.0% MFU - inside the known band **[A on M]**.

| target | on 3 GPUs | GPUs for 30 days |
|---|---|---|
| **QLoRA 34B, 50M tokens** | **2-5 days** | <1 |
| QLoRA 34B, 1B tokens | 60-102 days | ~4 |
| Pre-train 1-2B, Chinchilla | 116-365 days | ~12 |
| Full FT 30B, 1B tokens | *does not fit* | **~12** (8-bit stack) |
| **Pre-train 30B, 600B tokens** | **285-350 years** | **~10,000** |

The pre-training row is not a slow row. At **100% MFU** - a regime no system has ever reached - the
silicon alone needs **32.4 years for a 30B** **[A]**. At the 73% MFU that Puro-2B actually measured
on consumer cards, 44 years. Rescaling Meta's real A100-hours gives ~350 years. Three independent
routes, one answer. You cannot engineer past four orders of magnitude.

For calibration: **the largest model ever pre-trained from scratch on consumer GPUs is Puro-2B - 2B
parameters, and it needed 96 RTX 5090s for 17.6 days** **[M]**.

---

## 4. The constraint that binds, and why more nodes does not lift it

Full-weight training changes what has to move when a node leaves, and that matters more than memory
or FLOPs.

Today a dead stage costs a **120 MB adapter**, re-served in 5 seconds. Under full fine-tuning it
costs that stage's share of **weights plus optimiser state**. Against churn of one departure every
`3h/n`:

| nodes | gap between departures | re-serve a full-FT 30B stage |
|---|---|---|
| 3 | 60 min | 94 min |
| 20 | 9 min | 31 min |
| 100 | 1.8 min | 5.7 min |

**Recovery is slower than the failure rate at every pool size**, and the ratio does not improve,
for a reason worth writing out.

This is the textbook checkpointing result arriving by another route. Daly's first-order optimum gives
efficiency `1 - sqrt(2d/M)` for checkpoint cost `d` and MTBF `M`. At a 4-hour MTBF: a **244 MB LoRA
adapter (d~2 s) runs at 98.3%**; a **480-640 GB full training state over 1 GbE (d~75 min) runs at
21%**. Checkpointing alone, before any consideration of compute or memory, converts a churning pool
from viable to not. The recovery budget is `MTBF x link x stages`. MTBF shrinks as
`A/n`; stages grow as `n/k`. **The `n` cancels exactly.**

> The largest model this pool can *full-weight* train is a property of the campus - link bandwidth
> and how long a machine stays up - and is **completely independent of how many machines join**.

| change | ceiling |
|---|---|
| today: Wi-Fi 26.6 MB/s, 3 h availability | **8 B parameters** |
| Tier 1 only (lab machines up 12 h) | 32 B |
| gigabit ethernet | 33 B |
| **a returning node reuses its own local copy** | **160 B** |
| 2 replicas per stage, recovery is a local promote | 80 B |

You chose Wi-Fi first. **That is workable, because the two software levers are worth more than the
cable.** A node that comes back with its own copy of its stage, and a second replica per stage, both
reach 30-40B without touching the network. Cabling stays in reserve as a 4x multiplier.

**Note what is *not* a problem.** DiLoCo's outer sync moves the whole model instead of an adapter,
but compute between syncs scales with `N` too, so overhead is a **constant 9.2% at H=100** and 1.8%
at H=500 **[A]** - matching OpenDiLoCo's measured 93.1% and INTELLECT-1's 83-96% utilisation **[M]**.
The planned traffic is fine. The unplanned kind, at a rate set by churn, is the whole problem.

**And one trap to avoid inheriting.** DiLoCo, OpenDiLoCo and INTELLECT-1 all require **every worker
to hold a full model replica** **[M]**. They solve interconnect, not per-node VRAM. On 6 GB cards
that mechanism unlocks at 1-3B, not 30B. DSCP's G x P topology - a *group* holds the model across P
stages - is what makes 30B reachable here at all, and it is the thing this project has that the
DiLoCo line does not.

---

## 5. The data plane

### What exists

`daemon/data/corpus.py` and `worker/trainer.py:training_batches`:

```
tokenise()      -> every document, in memory
pack()          -> list() of every window
split_holdout() -> two more lists
shard(g, G)     -> windows[g::G], another list
order()         -> a full materialised permutation
```

Five passes, each `O(corpus)` in RAM, on **every stage-0 worker**, redone from scratch on every run
and every resume. For the 30M-token instruction sets it was built for that is 120 MB and entirely
correct. Past that, five things break: it is a Python list; `order(count,...)` needs the corpus
counted before the first step; `shard()` fixes `G` at plan time; the resume offset is meaningless
across a `G` change; and tokenisation is on the critical path rather than done once into a durable
format.

**The first of those has a measured cost.** A `tuple` of 2048 Python ints is **73,768 bytes on this
machine - 36.0 bytes per token**, against 2 bytes as a uint16 memmap. A `Window` holds `ids` *and*
`labels`, so the effective figure is ~72 B/token, an **18-36x blowup**. At `max_documents = 200_000`
and everything resident in `list[Window]`, the practical ceiling on a 16 GB lab machine is roughly
**200M tokens** - 0.03% of a 30B model's pre-training budget, and about 1% of even the 1-2B
from-scratch budget this pool can actually reach.

### The data layer is why half of D17 was never built

D17 says joining workers are "pooled into a **new data-parallel group** and admitted at the next
outer-sync boundary". That half does not exist. `num_groups` is set at admission and **never mutated
anywhere in `daemon/`**; `replan_group` (#32) passes `max_groups=1` and substitutes a group in
place.

The reason is the data layer. A group's corpus is `windows[g::G]`, so changing `G` does not
redistribute data - it gives every group a **different set of windows**. Measured against the real
`shard()` and `order()`, for a job that trains 100 steps of 4 windows at `G=2` then admits a third
group **[R]**:

| | |
|---|---|
| group 0's corpus before / after | 500 windows / 334 windows |
| windows in common | **167** |
| already trained, served again | **379** |
| skipped as "already seen", never trained | **45** |

No error is raised anywhere. **The data plane is the blocker for the elasticity the project already
decided it wanted** - which is a better reason to fix it than the 30-40B goal is.

### What the field actually does

**Shuffle once, offline, at token-write time, over an index - not at runtime, over data.** This is
the single strongest finding, and Megatron and HuggingFace arrived at it independently. Megatron
builds a global permutation `Sh_idx` of 4-8 bytes per sample, `numpy.save`s it, and every rank
`mmap`s it read-only; datatrove permutes document boundaries and does one sequential-write pass. The
index is **0.05-0.1% of the data** - about 2.9 GB for a 1T-token corpus **[A]**. A true global
shuffle is affordable; permuting the *data* is not.

That matters because runtime shuffling is always local. MosaicML's `py1e` (the current default)
smears each shard's samples over a window of `shuffle_block_size` and sorts - on a 10B-sample corpus
that is a shuffle radius of 2.6e-5 of the dataset. WebDataset's `shardshuffle=True` silently becomes
a **100-shard sliding window**. Neither composes into a global shuffle. They are sufficient *only if
the on-disk order is already random*.

**Does imperfect shuffling actually cost anything?** There is no published loss curve for LLM
pre-training. What exists is sharper than a slogan: shuffle quality only bites when consecutive
on-disk records are **correlated**. A DNA-LM benchmark where 37% of consecutive sequences overlapped
by 90% measured a **34% relative MCC collapse** and *flipped model rankings* under buffer shuffling
**[M]**. And at HPC scale, local shuffling matched global shuffling almost everywhere - except when
per-worker sample counts got small, where ImageNet-50 lost **30% accuracy at 128 workers**;
**exchanging 30% of each worker's shard per epoch recovered global-shuffle accuracy in every case
tested up to 4,096 workers** **[M]**. That 30% exchange is a cheap, principled target and it maps
directly onto re-drawing shard-to-group assignment at each outer sync.

### Streaming bandwidth is a non-problem, and that was not obvious

Worth stating because it kills a worry, and because it is counter-intuitive. Training compute is
`6ND`, so tokens/s/GPU is fixed by MFU and model size, and bytes/s is that times bytes-per-token:

| run | tok/s/GPU | at 4 B/token |
|---|---|---|
| LLaMA-65B pre-training (measured, 2048x A100) | 380 | **1.5 KB/s** |
| MPT-7B pre-training (measured, 440x A100) | 2,769 | **11.1 KB/s** |
| LoRA 7B on an RTX 4090 | 688 | **2.8 KB/s** |

**MPT-7B's entire 440-GPU cluster consumed 4.87 MB/s of training data**, for a $200k run **[A on M]**.
A hundred RTX 4090s doing LoRA on a 7B need **280 KB/s between them**. Mosaic's own simulator
defaults to 500 MB/s per node because it was calibrated for *vision*, where a GPU eats ~50 MB/s of
JPEG - **three to five orders of magnitude more per FLOP than text**.

So the campus Wi-Fi is not the data plane's problem, and never was. What actually bites on a slow
link is four other things: **shard-granularity amplification** (fetching a 64 MB shard to read one
8 KB sample is 8,000x), **cache thrash** when the local cache is below the working set,
**request count and RTT** rather than bytes - HuggingFace got IP-blocked for issuing 100,000
requests a minute and fixed it by coalescing into 32 MiB ranges - and **startup**, where Megatron's
index build leaves every GPU idle for minutes.

### The fix for the `G` problem is already published

Nous Research's Psyche solves exactly the bug measured above, and the mechanism is simple enough to
copy. Data is a flat pre-tokenised file; a sequence is addressed by `(file, byte_offset)` computed
by arithmetic with **no index at all**; the global order is a **seeded ChaCha8 permutation** of
every `(file, offset)` pair; and the coordinator hands each client **a range of batch IDs**. Their
documentation states the property directly: *"This order is deterministic, and is distributed across
each client, so no piece of data will be trained on more than once."*

That is the whole answer. **Address the corpus by a global, seeded sequence index and assign ID
ranges, instead of computing `windows[g::G]` locally.** Changing `G` then changes only who is given
which IDs - it does not change what any ID means. The consumed-position checkpoint becomes a set of
ID ranges, which stays meaningful across a reshape. D17's elasticity becomes buildable, and the
379-windows-re-trained failure cannot occur.

MosaicML states the same principle more precisely, and their `relaxed` partitioning is the reference
implementation: **the global sample order is a pure function of `(epoch_size, canonical_nodes, seed,
epoch)` and takes no node, rank or worker count at all.** Topology only *reshapes* that fixed 1-D
order. Two details worth stealing rather than rediscovering: the resume state is five scalars, one of
which (`initial_physical_nodes`) is **sticky and persisted forward across every resume**, because
without it the reshape cannot be reproduced on the third restart; and a **hash of the corpus manifest
belongs in that state**, which Streaming omits and Megatron includes - adding a shard shifts every
global sample ID and nothing detects it.

One bug of theirs not to copy: Streaming rounds a non-aligned resume offset **down**, replaying up to
`P-1` samples on every resume at warning level. In a system where D14's "verified" is meant to mean
arithmetic, a permanent unaudited duplication is not a rounding detail.

Prime Intellect's ZeroBand reaches the same shape from the other direction: `data_files[rank::world]`
with `StatefulDataLoader` for resume. Disjoint assignment by construction, no negotiation.

### But strict disjointness is the wrong choice for *this* pool

Every reference implementation - OpenDiLoCo, ZeroBand, torchft - shards disjointly, and it is worth
being clear that they do it for **bookkeeping, not convergence**. Three things say so:

- **The theory assumes the opposite.** Stich's Local SGD convergence result, the one torchft's own
  `LocalSGD` cites, samples "uniformly in [n]" - **i.i.d. with replacement from the same global set**.
  Overlap between workers is the modelling assumption, not a violation of it. A disjoint partition is
  a variance-reduced special case.
- **The variance it buys is nothing.** The finite-population correction is `1 - (B-1)/(n-1)`. At a
  6T-token corpus and a 4M-token batch that is **1 - 6.7e-7**: disjointness buys a variance reduction
  of **0.00007%**, far below the noise floor of any run.
- **And it costs data under churn, which everyone acknowledges.** torchft's own docstring: *"if a
  replica group is down that group examples will never be used."* OpenDiLoCo carries a
  `fail_rank_drop` flag for the same reason.

That trade is fine for Prime Intellect's rented H100s and wrong for student laptops. **With a static
disjoint partition, a machine that leaves takes its slice of the corpus with it. With overlapping or
resampled assignment, a departing node costs throughput and never costs data.** For a pool whose
whole design driver is churn, that is the right side of a 1e-7 trade.

The real hazard is not overlap, it is *structured* non-IID assignment. FedAvg's bound carries a
`6L.Gamma` term that never vanishes and an `8(E-1)^2 G^2` term that grows **quadratically in the
number of local steps** - which is exactly what DiLoCo maximises. DiLoCo survives large `H` only
because `Gamma` is tiny when every shard is drawn from the same web corpus. So: overlap freely,
but never let a group's slice become *systematically* different from another's. DiLoCo's own paper
does one thing here worth copying - in its non-IID setting it **rescales each outer gradient by the
number of examples in that shard** rather than taking a uniform mean.

**A caveat on all of the above:** no published experiment isolates duplicate sample exposure across
local-SGD replicas within one inner loop. The argument is Stich's sampling assumption plus the
finite-population correction, not a measurement. It is a cheap ablation to run at ~150M scale, and
worth running before relying on it.

### Compressed text on the wire beats pre-tokenised

nanochat measures 250M characters compressing to ~100 MB at zstd:3, which at ~4.2 chars/token is
**~1.68 bytes per token on the wire** **[M]** - *less than an uncompressed uint16 token stream* and
2.4x less than the int32 a 128k vocabulary needs. Both ZeroBand and nanochat therefore ship
**compressed raw text and tokenise on the fly at the edge**.

For this pool that trade is close to free: lab machines have idle CPUs, tokenisation runs at
~7 CPU-hours per TB, and the pool's disk is the binding constraint. It also means the "corpus does
not fit" problem is 2.4x smaller than the tokenised figures below suggest.

### The storage question

600B tokens is **1.2 TB at uint16 and 2.4 TB at uint32**, or about **1.0 TB as compressed text**.
Free disk on this node is 645 GB, and 505 GB of it is an external USB HDD. The corpus for a
from-scratch 30B **does not fit on the pool at any encoding**, so the data plane must be
streaming-with-local-cache rather than distribute-then-train. Storage is the real constraint here;
bandwidth, per the section above, is not.

### Preparation cost, for a 5 TB corpus on 3 machines

| stage | rate | CPU-hours | notes |
|---|---|---|---|
| URL + exact dedup (Bloom) | ~30 CPU-h/TB | ~150 | **removes 53% of documents. Do it first.** |
| Language ID + heuristics | **122 CPU-h/TB** **[M]** | ~300 | Dolma's published figure |
| MinHash dedup | **770 CPU-h/TB** **[M]** | ~1,850 | SlimPajama: 2.5 days on 64 cores |
| Tokenisation | ~7 CPU-h/TB | ~15 | **13 minutes. Free.** |
| Global shuffle (terashuf-style) | - | ~50 | I/O-bound |
| | | **~2,400 CPU-h ≈ 2 days** | |

**Tokenisation is free** - one to two orders of magnitude cheaper than dedup. Nobody's pipeline is
tokenisation-bound; you will be I/O-bound. Two things will actually break: MinHash **clustering is
single-node** and FineWeb allocates 200 GB for it, and the pipeline needs **NVMe scratch at ~2.5x
corpus size** (on spinning disks the 40 h estimate doubles). A *learned* quality classifier is the
one stage a 3-machine cluster cannot afford at all - FineWeb-Edu cost **6,000 H100-hours** for 15T
tokens **[M]**.

---

## 6. What I would build, and in what order

You selected all four targets and Wi-Fi first. Sequenced by what unblocks what:

**Phase 1 - the data plane (you picked this first, and it is right).** Four pieces, in order:

1. **A global seeded sequence index**, Psyche-style: address the corpus by `(file, offset)` computed
   arithmetically, permuted by one seed, and have the orchestrator assign **batch ID ranges** rather
   than have each worker compute `windows[g::G]`. This is what closes D17's elasticity and it is
   worth doing whatever happens to model size.
2. **A durable on-disk format** so tokenisation stops being redone every run. Megatron's `.bin`/`.idx`
   is +0.5% overhead with O(1) access; MDS is +0.13% and brings streaming and a documented cache
   model. Either is fine; the framing choice is noise next to uint16-vs-int32 and compression.
3. **Streaming with a bounded local cache**, so no node needs the whole corpus. Mosaic publishes the
   only closed-form for how much disk this needs - `L = k.S.ceil(B/Q).ceil(C/P)` - and the shuffle
   algorithm moves it by 64x, which is the knob to reach for when disk is tight.
4. **Shuffle once, offline, over the index** - not at runtime over data.

**Phase 2 - QLoRA at 30-40B as the headline capability.** It already fits: 19.4 GB against 23.9,
tiling 36/12/12 of 60 layers. At 113-323 tok/s a 50M-token instruction tune is **2-5 days**. This is
the one row where the original 30-40B ask is satisfiable *today*, and the nf4 pipeline is the same
code path that scales to 12 and 50 nodes.

**Phase 3 - the two software levers that lift the full-weight ceiling from 8B to 80-160B.**
Persistent local stage state, so a returning node reuses its own copy; and per-stage replicas, so
recovery is a local promote. Both are pure software, both work over Wi-Fi, and without them full
fine-tuning cannot survive churn at any pool size.

**Phase 4 - full fine-tuning, on an 8-bit stack, targeting ~12 nodes.** Needs optimiser-state
sharding across the pool, which does not exist today because LoRA states are tiny. At 12 nodes this
is 1B tokens in one to two weeks **[M-derived]**.

**Phase 5 - pre-training from scratch at 1-2B, not 30-40B.** 12 GPUs, Chinchilla-optimal, a real
converged publishable model. At 30-40B it needs ~10,000 GPUs and no engineering changes that.

### Prior art that is doing exactly this, and is a year ahead

**Pluralis Research has built DSCP's architecture.** Agora (arXiv 2607.13332, July 2026) pre-trained
an **8.6B model from scratch across 330 churning nodes in 7 pipeline stages where no participant
holds full weights** - 669 joins and 607 departures mid-run, 500B tokens, 40 days, at **63% of a
centralized H100 baseline's efficiency**, over links described as *"hundreds of megabits per second,
tens to hundreds of milliseconds"*.

Their method paper (Protocol Models / Subspace Networks, arXiv 2506.01260) is the one to read first:
it compresses activations **and activation gradients, forward and backward**, at **100x from hidden
4096**, and reports an **80 Mbps decentralised run matching a 100 Gbps centralised one on perplexity
at 1.7% throughput loss**. That is the single most relevant result to the Wi-Fi-first choice on this
page. They also have SENTINEL (arXiv 2603.03592) - stagewise integrity verification for
pipeline-parallel training across untrusted stages, which is #33's problem in DSCP's exact topology.

**Two things it does not establish.** Their demonstrated atomic unit is a **24 GB A10g or L4**, not a
6-13 GB card. And Agora publishes **no weights and no benchmark table** on an empty HuggingFace org -
it is currently a loss curve. So the closest thing to a proof that this architecture works is at
8.6B not 40B, on 24 GB cards not 6 GB, and unfalsifiable. **More plausible than a year ago; still no
independent confirmation at this hardware tier.**

### The licensing changes shape too, and it points the same way

Worth knowing before choosing full fine-tuning, because it is a second independent argument for the
frozen base. With an adapter you ship a delta and the user brings the base. **With full fine-tuning
the shipped artefact embeds the base weights, so the base licence attaches unambiguously** - the
"Llama-" name prefix, the "Built with Llama" notice, the acceptable-use flow-through, the 700M MAU
clause.

And two EU AI Act findings that are sharper than expected. The Commission's GPAI Guidelines
(C(2025) 7719, Nov 2025) para 80 lists **usage restrictions triggered by user-scale thresholds as
disqualifying a licence from being "free and open-source"** - so Llama (700M MAU) and Qwen2.5-72B
(100M MAU) derivatives do not even get Art. 53(2)'s documentation waiver. Meanwhile para 60 says a
downstream modifier becomes a *provider* only if its training compute exceeds **a third of the
original's**, and this pool at ~7e20 FLOP/year misses even the lowest fallback threshold by ~47x.

**The frozen-base design keeps the project out of provider status; full fine-tuning and from-scratch
walk it in.** If full FT does happen, do it on Apache-2.0 or MIT bases only - Qwen3, OLMo 2, Mistral,
Granite, SmolLM, DeepSeek-R1. Note Qwen2.5-3B-Instruct is research-only and Qwen2.5-72B carries a
100M MAU cap. (Not legal advice.)

### What I would push back on

**Pre-training a 30-40B is not a scaling target, it is a category error**, and it is the one item I
would not put on a roadmap at any horizon. Everything else on this page is reachable.

**"Any architecture" is worth replacing with a list, and the census says how short that list is.**
Grepping `transformers` 5.16.1: of 509 model directories, **53 (10.4%) are a genuinely uniform flat
stack** where "give each stage L/P layers and ship `[B,S,H]`" is unconditionally correct. Of 164
`*ForCausalLM` dirs, 82% have `self.layers`, but only **32%** survive the full funnel. 105 of the 323
`self.layers` directories have **two or more** stacks, so `model.model.layers` does not exist at all.
Every project that has tried to cover HF models for pipeline parallelism by hand lands in single
digits: Colossal-AI ShardFormer supports PP for 6 of its 16 families, Megatron ~6, PiPPy's examples 4.

**And the automatic splitters do not rescue this.** `torch.distributed.pipelining` has been alpha for
nine PyTorch releases; `pytorch/PiPPy` was archived read-only in August 2025. Issue #155589 is open
against **stock Llama-2-7b**, failing in `unflatten.py` because `LlamaRotaryEmbedding` is decorated
`@torch.no_grad()` - a pattern in most modern HF decoders. The decisive signal: **torchtitan, written
by the same team, uses the manual front-end and no tracer at all.**

### I was wrong about MoE: it is the *easy* case

I told you MoE "already fails in your solver". The refusal is real but I drew the wrong conclusion
from it. `DeepseekV3DecoderLayer.forward` is **byte-identical** to `LlamaDecoderLayer.forward` -
routing, dispatch and combine are entirely internal to `self.mlp`. **Nothing extra crosses a pipeline
cut.** And expert parallelism, the thing MoE is normally split with, is the expensive alternative:
all-to-all costs `4kTHb` per layer against `2THb` once for a PP cut, so **4x a whole PP cut per layer
at top-2 and 16x at top-8** - and it is a collective that blocks on the slowest link, where a PP cut
is point-to-point. Under pure PP there is no all-to-all, no capacity factor, no token dropping and no
expert-skew barrier.

The only real question is whether one layer fits, and at 4-bit nearly everything does: Mixtral 8x7B
**0.73 GB/layer**, Qwen3-30B-A3B **0.31 GB/layer**, GPT-OSS-120B 1.60 GB. Mixtral's refusal at 23.55
GB against a 23.9 GB pool is a **near miss on tiling** (31 of 32 layers fit), not a structural
property of MoE. Two genuine caveats: layer-boundary quantisation is lumpy - Mixtral needs 32 devices
at bf16 and 6 at int4 - and **fine-grained MoE is worse** for a resident-layer scheme, needing
~10,240 tokens per microbatch to be compute-bound against Mixtral's 800.

**So MoE and MLA belong in Tier A now, not v2.** MLA likewise costs the splitter nothing; it only
breaks the memory *estimator*, which is 57x too conservative on KV cache if it assumes GQA.

Encoder-decoder puts cross-attention across every cut - Megatron implemented it, capped it at *"at
most one skip connection"* by source comment, forbids interleaving outright, and has **since deleted
the feature from `main`**. Mamba-style models are fine for PP *training* (the scan is layer-internal),
but layer-type cost spreads run **4x to 27x**, so equal-count balancing is meaningless; Zamba2 ties
weights across depths, which PP has no channel to reconcile.

### What a U-Net actually costs to cut, in numbers

D19 rejected U-Nets on the argument that a long skip must propagate through every intervening stage.
That argument is now measured, and it is worse than the wording suggested.

Cutting SDXL's U-Net at the mid block, at 1024px in bf16 **[A on measured configs]**:

| | |
|---|---|
| the activation you would expect to send | 2.50 MiB |
| the nine skip tensors that must cross with it | **48.75 MiB** |
| total | 51.25 MiB, **95% of it skips** |

**19.5x amplification over the natural activation**, and the ratio is resolution-invariant. Three
things make it worse than that number alone:

- **The worst skips come from the cheapest layers.** The three 10 MiB tensors are the 320-channel
  128x128 stage, which is the least compute-dense part of the net. Balancing by compute puts a
  boundary exactly where the traffic is worst.
- **There are only about seven places to cut**, and `transformer_layers_per_block = [1, 2, 10]`
  means they are wildly unequal. Balanced N-way splitting is not available at any useful N.
- The published fix (Pulse, ICDCS'26) is to **collocate each down block with its mirror up block**,
  so a stage holds a matched pair. That reaches 89% communication reduction, but it makes the
  pipeline a set of nested brackets rather than a chain - a stage's two halves are separated in time
  by everything the inner stages do.

Pulse measures skip traffic at **85.5-90% of all inter-device communication** on UViT and SDv2. And
`DeepSpeed`'s pipeline API has no answer at all: it requires the model to be "a sequence of layers"
passing a single tensor or tuple, so a skip must be relayed through every intermediate stage by
hand.

**By contrast a DiT is the easy case, and by a wide margin.** FLUX.1-dev at the same resolution
costs **27.00 MiB per cut - 1.0x the natural activation - at any of 57 identical cut points**, with
a per-block granularity of 2.86%. Everything else it needs is a **6 KiB modulation vector**
broadcast per step. Even PixArt's per-block cross-attention, which looks like a problem, is a
**270 KiB per-prompt** broadcast that amortises to nothing over 20-50 denoising steps.

**So the honest scope for diffusion is: DiT-family yes, U-Net no.** That is a narrower and better
claim than "diffusion is out", and it is the same shape as D19's existing rule - a deep, mostly
linear chain of similar-cost blocks with narrow interfaces. FLUX satisfies it; SDXL does not.

One implementation note if a DiT is ever wired up: FLUX's boundaries are not uniform. Cuts 1-18
carry **two** tensors (`hidden_states` and `encoder_hidden_states`); from cut 19 they are
concatenated into one. Total bytes are identical, the frame shape is not. Its RoPE frequencies are
recomputable at each stage from the sequence shape and must not cross the wire - the same fix as
Spike 5's `position_embeddings`.

**Layer-wise pipelining for diffusion *training* is a two-paper literature** (DiffusionPipe, Pulse);
everything else in the field is FSDP plus sequence or context parallelism. Worth knowing before
treating it as a solved technique to adopt.

**Tensor parallelism is permanently off the table** and should be written down as such - 8.72 GB per
step at 30B means 4:1 communication-to-compute at 500 Mbit/s and 21:1 at 100. Pipeline parallelism
at layer boundaries, with **fat stages (>=15 layers)** and **M >= 4P microbatches**, puts
communication at **3.2% of step time** **[A]**. D19 is right; do not revisit it.

Checked again on 2026-10-03 against this pool's measured round trips and against other people's
measurements on home hardware: [`TENSOR_VS_PIPELINE.md`](TENSOR_VS_PIPELINE.md). The conclusion
stands, on a cable as well as on Wi-Fi.
