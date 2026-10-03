# Tensor parallelism against pipeline parallelism: what this pool splits, and where

Written 2026-10-03.
Prompted by an outside report on Zach Mueller's note *Tensor Parallelism vs Pipeline Parallelism*, which the owner asked to have researched in depth.
The report is checked claim by claim in section 7; the sections before it are the research itself.

## The answer, before the argument

1. **Across machines the split stays at layer boundaries** (D5, D6, D19).
   Tensor parallelism between machines is refused on a cable as well as on Wi-Fi, and this is now measured by other people on home hardware, not only argued here.
2. **Inside one machine with several cards, tensor parallelism is the last of three options, not the first.**
   One worker per card comes first, layers placed across the cards in one process comes second, and both work with the 4-bit weights D21's fine-tuning depends on.
   Today the worker uses the first card and ignores the rest, which is the real gap.
3. **What tensor parallelism buys, every card busy on every token, this pool gets another way**: data-parallel groups when training, one batch per token when serving.
4. **Speculative decoding is worth a place in Sprint Q**, after batching, with a draft from the target's own family.
5. **Interleaved 1F1B is not adopted**: it shrinks the bubble by multiplying the crossings, and the crossing is what this pool is short of.

Nothing here reverses a decision.
D5 gains a dated note, the plan gains one step and one question, and one thing joins the list that waits for hardware.

---

## 1. What the article says, and what it does not

The article is about two hundred words and has no numbers in it.
Its whole content is this.

- Pipeline parallelism splits the depth of the model: layers 0-15 on one card, 16-31 on the next, and a card waits while the activations are elsewhere.
- Tensor parallelism slices inside a layer: each card holds a part of every weight matrix (attention heads 0-3 on one, 4-7 on the other), every card multiplies its slice, and "a fast all-reduce across GPUs stitches the partial results back" before the next sub-layer starts.
- Pipeline keeps each card's memory small and "introduces bubble time"; tensor keeps every card busy and "demands higher bandwidth for the intra-layer all-reduces".
- "In practice you'll often stack both: pipeline across nodes for memory, tensor within each node for speed."

Everything else the outside report attributes to it (the per-matrix layout, the count of all-reduces, a "3D hierarchy", any figure) comes from the Megatron-LM paper and from the report's own arithmetic.
That is not a fault in the material, which is standard, but the source for it is the paper and it is cited as the paper below.

## 2. The two cuts

| | Pipeline | Tensor |
|---|---|---|
| What is cut | the stack of layers, into contiguous runs | every weight matrix inside every layer |
| What crosses between cards | one activation per boundary going forward, one gradient coming back | a partial result from every card, summed, twice per layer each way |
| How often, decoding one token through `L` layers on two cards | once | `2L` times |
| How often, one training step | twice per microbatch per boundary | `4L` times per microbatch |
| Who is idle | a stage, while the activation is on another stage (the bubble) | nobody, if the sum is fast |
| What it needs from the link | little: the round trip is paid once | everything: the round trip is paid per sub-layer |
| What a slow or missing card does | stalls one group | stalls every multiplication on every card |

The Megatron-LM paper's first takeaway is the rule the article repeats: "tensor model parallelism should generally be used up to degree g when using g-GPU servers, and then pipeline model parallelism can be used to scale up to larger models across servers".
The servers it means have NVLink between their cards.

## 3. Across machines

### Decoding, with this pool's own measurements

A token's boundary payload is `2h` bytes, 7 KB for Qwen2.5-7B, so bandwidth is irrelevant and the round trip is the whole cost.
The round trip for a payload of that size was measured on 2026-09-24 (`reference/CABLE_TEST.md`): 0.36 ms median on the cable, 5.62 ms median and 64.9 ms at the 99th percentile on Wi-Fi.

Qwen2.5-7B has 28 layers and ran here split across two machines over Wi-Fi at 42-44 tokens/s, about 23 ms a token with its one hop inside that.

| Two machines, Qwen2.5-7B | Round trips per token | On the cable | On Wi-Fi |
|---|---|---|---|
| Pipeline (what runs) | 1 | 0.36 ms | 5.6 ms |
| Tensor | 56 | 20 ms | 315 ms |

On Wi-Fi tensor parallelism spends 315 ms a token on round trips alone, so it could not pass about 3 tokens/s whatever the cards are, against the 42-44 measured.
One round trip in a hundred takes 64.9 ms, and a token makes 56 of them, so about four tokens in ten would meet one.

On the cable it loses too, and this is the part the usual argument skips.
The 23 ms token is about 17 ms of compute over 28 layers, 0.6 ms a layer.
Tensor parallelism halves a layer's compute at best, saving 0.3 ms, and pays two round trips, 0.72 ms, to do it.
At batch 1 it would not even save the 0.3 ms: decoding here is bound by the cost of launching each operation, about 11 ms per stage per token (D30), not by the arithmetic inside it, and launching half a matrix costs what launching a whole one does.

**The rule is the ratio of one layer's compute to one round trip**, not the kind of link.
Tensor parallelism pays when a layer takes much longer than the hop; a GPU makes a layer take less than a millisecond, so no link this pool will ever have qualifies.

### Training, by bytes

One all-reduce carries the whole hidden state, `B x S x h x 2` bytes.
At the report's shape (`B = 2`, `S = 2048`, `h = 5120`) that is 41.9 MB.

| Two machines, 32 layers, one microbatch | Tensors crossing | Bytes | At the measured 58 MB/s |
|---|---|---|---|
| Pipeline | 2 | 84 MB, about half at int8 (D32) | 1.4 s, 0.7 s at int8 |
| Tensor | 128 | 5.4 GB | 92 s |

Sixty-four times the bytes for the same step, and `research/SCALE_DIRECTION.md`'s figure for a 30B model at its own shape is 8.72 GB a step: four times the compute at 500 Mbit/s, twenty-one times at 100.

### What other people measured

- **prima.cpp** (ICLR 2026) ran a home cluster of four devices over Wi-Fi at 3-7 ms a hop and compared itself with dllama, which is tensor-parallel.
  On an 8B model dllama took 459 ms a token against 15 ms for prima.cpp, which at that size keeps the whole model on one device, and the paper gives the reason in one sentence: "64 all-reduces per token incur at least 192 ms of delay under Wi-Fi latency".
  Its own design is a pipeline around a ring, and its scheduler removes a device when the hop to it costs more than the layers it would hold.
- **Distributed Llama** (dllama) is the one project that does run tensor parallelism over Ethernet, and its own figures show when that works.
  On Raspberry Pi 5 boards behind a gigabit switch, Llama 2 7B went from 441 ms a token on one board to 341 ms on two and 219 ms on four, with 83 ms and 55 ms of that being network transfer.
  It gains there because a Pi's CPU takes about 13 ms a layer, so a gigabit round trip is small beside it.
  It also quantises what it sends to 8 bits, runs only on a power of two of nodes, and does inference only.
  This is section 3's rule from the other side: slow compute per layer makes the hop affordable.
- **Flash Communication** measured tensor parallelism inside one server: on four L40 cards, which have PCIe between them and no NVLink, communication was up to 65% of inference latency, against about 20% on four A100 cards with NVLink.
  Quantising the all-reduce to 4-8 bits bought up to 2.06 times on the first and 1.19 on the second.
- Two other lines of work shrink the bytes of an all-reduce (compression by 3.5 to 4.5 times; synchronising only half the channels).
  Neither reduces the *number* of round trips, and for decoding on this pool's links the number is the cost.

So there is no version of cross-machine tensor parallelism that this pool is one optimisation away from.

## 4. Inside one machine with several cards

This is where the article, the paper and the report all say tensor parallelism belongs, and for a server with NVLink they are right.
The pool this project is for is lab workstations and student laptops, and no machine in it today has two cards.

### What happens today

`probe_host` (`worker/src/client.rs`) reads the first line of `nvidia-smi`, and the trainer opens `cuda`, which is card 0.
A machine with two cards registers one card's memory and trains on one card.
The second card is not used at all.
That is the gap, and tensor parallelism is not what closes it.

### Three ways to use the second card, cheapest first

| | What it is | What it needs | Works with nf4 | What the pool sees |
|---|---|---|---|---|
| **a. One worker per card** | two workers on one machine, each bound to one card | a card selector that the probe, the guard and the trainer all honour (`nvidia-smi` does not read `CUDA_VISIBLE_DEVICES`) | yes | two machines; each card is a group, or two stages with a boundary over loopback |
| **b. Layers across the cards** | one trainer placing a run of layers on each card (`device_map`) | the probe to report every card; the planner to size the stage against their sum | yes | one stage with the cards' memory added |
| **c. Tensor parallelism** | every matrix sliced across the cards | one process per card, `torch.distributed`, a sharding plan per architecture | no | one stage, faster if the sum is fast |

**(a)** is almost what already ran: step 0.1's proof on 2026-10-03 was two workers with separate homes on one machine, sharing one card.
Two cards make it two groups with no boundary and no bubble, which is the best case this pool has.
**(b)** is what lets one machine hold a model neither card can, with the activation crossing PCIe once per boundary inside one process, no socket and no codec.
**(c)** is the only one that speeds up a single stream of tokens, and it carries five conditions.

1. **Consumer cards have no fast path between them.**
   NVLink ended with the RTX 3090, and NVIDIA states that peer-to-peer over PCIe is not supported on the RTX 4090, so an all-reduce goes through host memory.
   The L40 figure above (65% of latency in communication) is what PCIe alone costs with professional cards.
2. **PyTorch's tensor-parallel API is still marked experimental** (`torch.distributed.tensor.parallel`, through 2.12) and shards `nn.Linear` and `nn.Embedding`.
   A bitsandbytes 4-bit layer is neither, so tensor parallelism means bf16 weights, which removes the reason a 7-40B model fits on these cards at all.
3. **The cards must match.**
   The slices are equal, so a 24 GB card beside a 10 GB card is used as two 10 GB cards, and the slower one sets the pace of every multiplication.
4. **It needs one process per card**, where the trainer today is one process owning one CUDA context.
5. **The model has to be bound by arithmetic, not by launch cost**, or halving the matrix halves nothing; at batch 1 it is not (D30).

D5 does not forbid (c): its reasons are about a network between machines.
D38 does gate it: nothing native or structural is built until a time account on a real job shows where the time is, and there is no machine to take that account on.
The report cites D38 as a criterion for adding intra-node tensor parallelism when a machine with two cards registers; D38 says no such thing.

**So the order is (a), then (b), then (c) only if** a machine with two matching cards joins, the model it serves runs at bf16, and Q1's account on that machine shows a stage bound by arithmetic.

## 5. Keeping every card busy without slicing a matrix

What tensor parallelism buys is that no card waits.
A pipeline has two other ways to get that, and this pool already uses one.

### Training

- **Groups.** At `P = 1` there is no bubble at all, and D6's data-parallel groups keep every card working on its own batch.
  This is what the two-machine dry run did (`G = 2`, `P = 1`).
- **More microbatches.** The bubble is `(p-1)/(m+p-1)` (`design/PIPELINE.md`): on two stages 50% at `m = 1`, 20% at `m = 4`, 11% at `m = 8`.
  It costs memory on the first stage, linearly, and no extra crossings.
- **Interleaved 1F1B**, which the report proposes, gives each card `v` separate runs of layers and divides the bubble by `v`.
  The report says this comes "without increasing network traffic".
  The paper that introduced it says the opposite: "this schedule requires extra communication. Quantitatively, the amount of communication also increases by v."
  Its measured gain was up to 10%, shrinking as the batch grows.
  Here a boundary over Wi-Fi has a margin of 1.0 to 2.3 times against compute (D6, revised), so doubling the crossings to recover part of a 20% bubble is a loss; on a cable, where the margin is about 19 times, it would be affordable, and `m` is still the cheaper lever.
  **Not adopted.**
  It would reopen only if Q1's account shows a cabled pipeline whose wait is large and whose wire is small.

### Serving

One conversation through `P` stages keeps each stage idle `(P-1)/P` of the time: the next token cannot start until the last stage has produced this one.

- **One batch per token** (Q3) fills that idle time with other people's tokens.
  While a pass is bound by launch cost its time barely grows with the batch, so eight conversations cost about what one does.
- **Staggered cohorts.**
  Split the conversations into `P` cohorts, one stage apart, and every stage is always working on some cohort.
  This returns nothing while the pass is launch-bound (`P` cohorts of `B/P` produce what one cohort of `B` does) and returns up to `P` times once the batch is large enough that a pass is bound by arithmetic.
  Which regime a placement is in is exactly what Q1's account says, so this is a note on Q3's design, not a step: build the batch so that it can be split into cohorts, and split it when the account shows compute growing with the batch.

## 6. Speculative decoding

A small draft model proposes the next `k` tokens; the large model checks all `k` in one forward pass and keeps the prefix it agrees with.
Under greedy decoding the output is identical to decoding without it, token for token.

**Why it suits a pipeline.**
One pass through the stages costs one round trip per boundary whether it carries one position or eight, and while a pass is launch-bound its compute is nearly flat too.
So the gain is the number of tokens accepted per pass, on the cable as much as on Wi-Fi: it amortises the 11 ms a stage, not only the hop.
prima.cpp reports 26 tokens/s on a 32B model across a home cluster with it.

**What the report's version gets wrong.**

- It names SmolLM2-135M or 360M as the draft for a 30B or 70B target.
  A draft must share the target's vocabulary, and SmolLM2's is not Qwen's.
  The draft is the target family's own small model (Qwen2.5-0.5B for Qwen2.5-7B, 14B or 32B); decoding across vocabularies exists but accepts less.
- "From N hops to N/4" assumes four tokens accepted per pass.
  Acceptance is a property of the draft, the target and the text, and is measured, not assumed.
- It does not say where the draft runs.
  The edge-cloud literature is consistent that a draft beside the verifier beats a draft far from it unless the round trip is shorter than the drafting time, so the draft belongs on the machine that drives decoding, not on the asker's.

**What it competes with.**
Speculation spends the same spare capacity that batching does.
vLLM's own measurements show it helping at low load and slowing the system once enough requests share a batch, and it exposes a switch to turn speculation off above a batch size.
So for a department asking at once, batching comes first, and speculation is for the hour when one person is asking.

**What it needs from Q3.**
A rejected suffix has to be removed from every stage's key-value cache, so Q3's static cache keeps a length per conversation that can be moved back, not only forward.
That is cheap if it is designed in and awkward if it is not.

**Verdict:** a step after Q3 (Q6 in the plan), built only if Q1's account after Q3 shows one conversation's token still dominated by per-pass cost.
Its test is exact: the same tokens as greedy decoding without it.

## 7. The outside report, claim by claim

| Claim | Verdict | Why |
|---|---|---|
| The article concludes "pipeline across nodes for memory, tensor within each node for speed" | correct, and it is all the article concludes | section 1 |
| Its section 2 as a "deconstruction of the article" | the content is right, the source is not | the matrix layout and the all-reduce counts are Megatron-LM's; the article has neither |
| DSCP researched this and decided it (D5, D6, D19, `SCALE_DIRECTION.md`) | correct | `SCALE_DIRECTION.md` says tensor parallelism is off the table; D5 is the rule it follows from |
| Tensor parallelism on a cable costs 64 x 0.11 ms = 7 ms a token | too low by three | 0.11 ms is a 64-byte round trip; a token's payload measured 0.36 ms, so 23 ms at 32 layers |
| On Wi-Fi, 64 x 5.62 ms = 360 ms, under 3 tokens/s | correct | and prima.cpp measured the same effect on other hardware |
| Pipeline decoding ran at 42-44 tokens/s on a 7B over Wi-Fi | correct | 2026-09-29; the line number it cites in `RESUME.md` is wrong |
| At `B = 2`, `S = 2048`, `h = 5120` a pipeline step moves 33.6 MB | wrong for that shape | that shape is 41.9 MB a tensor, 84 MB a step; 33.6 MB and the 4.1 s of compute beside it are Spike 1's, at another shape |
| Tensor parallelism moves 8.72 GB a step | a real figure, for 30B at `SCALE_DIRECTION.md`'s shape | the report's own shape gives 5.4 GB at 32 layers |
| 8.72 GB at 58 MB/s is 150 s, a ratio of 21:1 | two sources mixed | 21:1 is the ratio at 100 Mbit/s; 58 MB/s is 464 Mbit/s, where the same source gives about 4:1 |
| Communication is 3.2% of a pipeline step | correct as quoted | it is `SCALE_DIRECTION.md`'s figure for stages of 15 layers or more and `m >= 4P`, not a measurement of a run here |
| int8 halves boundary bytes "without loss of accuracy" | inside the noise floor on what was measured | D32, O14: 135M pre-training and LoRA on 1.7B |
| D6 means pipelines of 2 to 4 stages | D6 says 4 to 6 as a ceiling | what has run is `P = 1` and `P = 2` |
| The bubble is `(P-1)/M` | a different ratio from ours, both valid | that is bubble over ideal time (the paper's); `design/PIPELINE.md` uses bubble over total, `(p-1)/(m+p-1)` |
| Churn is handled by D33, the bubble by D35 | misattributed | D6 and D17 are why a lost machine costs one group; D35 levels groups at the barrier and does not touch the bubble |
| 30B to 70B at 15 to 44 tokens/s | not measured | 42-44 is a 7B; nothing above 14B has run here |
| Intra-node tensor parallelism over PCIe has "sub-microsecond all-reduces" | no | section 4: no peer-to-peer on current consumer cards, and 65% of latency in communication on PCIe-only professional ones |
| An RTX 4090 beside an RTX 3080 as one tensor-parallel stage | no | unequal cards; section 4, condition 3 |
| "Criterion (D38)" for adding it | not in D38 | D38 gates native code on a measured job |
| Interleaved 1F1B halves the bubble "without increasing network traffic" | contradicted by its own source | communication grows by `v`; section 5 |
| Speculative decoding with a SmolLM2 draft, N hops to N/4 | right idea, wrong draft, assumed acceptance | section 6 |
| Continuous batching with a static cache is the immediate priority | agreed, and already the plan | Q3, after Q1's account |

The same paste said the other tool's blueprint had been revised again.
The lines named were read on 2026-10-03 and are now right: succession by a majority of the last known roster, a hop as 0.36 ms plus bytes over 58 MB/s, whole safetensors files under `models/<basename>/`, and the three ports.
The rest of that file was not read again.

## 8. What changes

1. **D5** gains a dated note: tensor parallelism between machines is refused, with the measured arithmetic and the outside measurements, and a machine with several cards is used by one worker per card before anything is sliced.
2. **The plan** (`RESUME.md`): Q3 keeps a cache length that can move back and a batch that can be split into cohorts; Q6 is speculative decoding, gated by Q1; a machine with two cards joins the list that waits for hardware, with the card selector as its first piece.
3. **The register** (`RESEARCH_REGISTER.md`): L13 locks the cut across machines, and O15 asks what a machine with several cards should run.
4. **Not adopted:** interleaved 1F1B, cross-machine tensor parallelism in any compressed form, a draft model from another family.

## Sources

Read on 2026-10-03.

- Zach Mueller, *Tensor Parallelism vs Pipeline Parallelism*, 2025-07-16: https://muellerminute.substack.com/p/tensor-parallelism-vs-pipeline-parallelism
- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*, SC 2021 (the takeaways, the bubble, the interleaved schedule): https://arxiv.org/abs/2104.04473
- Li et al., *Prima.cpp: Fast 30-70B LLM Inference on Heterogeneous and Low-Resource Home Clusters*, ICLR 2026 (the dllama comparison, the 32B figure): https://arxiv.org/abs/2504.08791
- Distributed Llama, the project's README (tensor parallelism over Ethernet, its limits and its Raspberry Pi figures, taken from a search summary of that README and not re-derived): https://github.com/b4rtaz/distributed-llama
- *Flash Communication: Reducing Tensor Parallelization Bottleneck for Fast Large Language Model Inference* (the L40 and A100 shares): https://arxiv.org/abs/2412.04964
- Hansen-Palmus et al., *Communication Compression for Tensor Parallel LLM Inference*: https://arxiv.org/abs/2411.09510
- *Tensor-Parallelism with Partially Synchronized Activations*: https://arxiv.org/abs/2506.19645
- PyTorch, `torch.distributed.tensor.parallel` (experimental; what it shards): https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html
- Puget Systems, on multi-GPU RTX 4090 and peer-to-peer, quoting NVIDIA: https://www.pugetsystems.com/labs/hpc/problems-with-rtx4090-multigpu-and-amd-vs-intel-vs-rtx6000ada-or-rtx3090/
- vLLM, *How Speculative Decoding Boosts vLLM Performance by up to 2.8x* (and where it stops helping): https://vllm.ai/blog/2024-10-17-spec-decode
- *Speculation at a Distance: Where Edge-Cloud Speculative Decoding Actually Pays Off*, read as a search summary only: https://arxiv.org/abs/2606.25091
