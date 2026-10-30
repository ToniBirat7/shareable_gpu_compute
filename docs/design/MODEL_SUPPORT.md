# Model Architecture Support

Which architectures we split, which we deliberately do not, and what the splitter must understand.

---

## 1. The headline: "support everything" is a scope error

The instinct is that a general platform must handle every architecture - transformers, MoE, ResNet,
VGG, U-Net, plain MLPs. It should not, and the reason is arithmetic rather than engineering
laziness.

**The architectures that are hard to split are the same ones that never need splitting.**

Assume 6 GB usable on an RTX 3060:

| Model | Params | bf16 | 4-bit | Needs distributing? |
|---|---|---|---|---|
| ResNet-18 | 11.7M | 0.02 GB | 0.01 GB | No |
| ResNet-50 | 25.6M | 0.05 GB | 0.01 GB | No |
| ViT-tiny | 21.7M | 0.04 GB | 0.01 GB | No |
| VGG-16 | 138M | 0.28 GB | 0.07 GB | No |
| BERT-large | 340M | 0.68 GB | 0.17 GB | No |
| SmolLM2-1.7B | 1.7B | 3.40 GB | 0.85 GB | No |
| Llama-3.2-3B | 3B | 6.00 GB | 1.50 GB | No |
| Qwen3-8B | 8B | 16.0 GB | 4.00 GB | No (at 4-bit) |
| **Gemma-3-27B** | 27B | 54.0 GB | 13.5 GB | **Yes, ~3 nodes** |
| **Mixtral-8x7B** | 47B | 94.0 GB | 23.5 GB | **Yes, ~5 nodes** |
| **Llama-3.1-70B** | 70B | 140 GB | 35.0 GB | **Yes, ~7 nodes** |

Every convolutional and vision model in that table fits on a single laptop several times over. And
per [llama.cpp's own RPC documentation](https://sharedllm.org/blog/llama-cpp-rpc-distributed-inference.html):

> if the model fits on one node, adding RPC workers will likely slow things down

Distributing ResNet-50 across four laptops would be **strictly worse** than running it on one. We
would add network latency to a workload that has no memory pressure to relieve. Supporting it is
not a feature; it is a way to make users' jobs slower.

**The rule:** we distribute models that do not fit on one device. Everything else runs locally, on
one worker, and that is the correct answer rather than a limitation. The orchestrator should detect
this case and schedule a single-node job.

---

## 2. What makes a model splittable

Pipeline parallelism needs a **deep, mostly-linear chain of similar-cost blocks**. Three properties:

1. **Uniform repeated blocks.** N structurally identical layers in sequence, so any boundary is a
   valid cut and cost per stage is predictable.
2. **Narrow interfaces.** One tensor crosses each boundary. Cut cost is `seq_len x hidden x dtype`,
   independent of where you cut.
3. **No long-range connections crossing cuts.** Data flows forward one block at a time.

Decoder-only transformers satisfy all three, which is why they are the only architecture family
that both needs distribution and tolerates it.

### Where the others fail

**CNNs and U-Nets fail property 3.** Skip connections from layer *i* to layer *j* must
[propagate through every stage in between as identity mappings, adding copy operations across
devices](https://arxiv.org/pdf/2210.09147). For U-Net-style long skips, this
[dominates inter-stage traffic in naive pipeline parallelism](https://arxiv.org/pdf/2606.19163).
A residual *inside* a transformer block is fine because it never crosses a boundary; a residual
*spanning* blocks is the problem.

**Encoder-decoder models** (T5, Whisper) have cross-attention from every decoder layer back to the
encoder output, so the encoder output must be resident at, or shipped to, every decoder stage.

**Plain MLPs and small classifiers** fail property 1 in the sense that matters: they are not deep
enough for stages to be worth the network hop.

---

## 3. The support matrix

| Tier | Family | Examples | Status |
|---|---|---|---|
| **A** | Dense decoder-only transformer | Llama 3.x, Qwen 2.5/3, Gemma 2/3, Mistral, Phi, SmolLM2, DeepSeek-R1-Distill | **v1 target** |
| **B** | MoE decoder-only | Mixtral, Qwen2-MoE, Qwen3-MoE | **Supported** in profiler/topology; DeepSeek-V3 unsupported, §5 |
| **C** | Fits on one device | ResNet, VGG, ViT, BERT, anything under ~8B at 4-bit | **Single-node path.** Supported by running locally, not by splitting. |
| **D** | Encoder-decoder, U-Net, diffusion | T5, Whisper, Stable Diffusion | **Out of scope.** Long-range connections make pipeline splitting pathological, and none of them need it at these sizes. |

Tier A is not a narrow bet. It is essentially everything anyone wants to LoRA fine-tune, and it is
the only family where a student genuinely cannot proceed alone.

---

## 4. Variation inside Tier A, and what actually matters

Tier A models differ in many ways. Most are irrelevant to us. Sorting them is the useful work.

**Irrelevant to splitting** - internal to a block, so the splitter never sees them:
attention variant (MHA / MQA / GQA / MLA), RoPE variant and base frequency, norm type and placement
(pre/post RMSNorm), activation function (SwiGLU, GeGLU), QK-norm, attention soft-capping.

Gemma 3 is a good stress test: it interleaves **5 local sliding-window (1024-token) layers per 1
global layer**, uses GQA with both pre- and post-norm, and runs **different RoPE base frequencies**
on local (10k) versus global (1M) layers. None of that changes where we can cut. All of it changes
**per-layer KV-cache memory**, which the memory estimator must know.

**Relevant to splitting** - the splitter must handle exactly these four:

| Property | Why it matters | Handling |
|---|---|---|
| **Tied embeddings** | `embed_tokens` and `lm_head` share one weight tensor. If the first and last stage differ, one weight is needed in two places. | Replicate embedding table at both ends: stage 0 holds embedding, last stage accounts for `embedding_bytes` for head (`daemon/scheduler/topology.py:342`). |
| **MoE layers** | An MoE layer must stay whole in one stage, and holds far more parameters than a dense one. | §5 |
| **Non-uniform layers** | Local vs global attention (Gemma 3) changes per-layer KV memory; some models have wider first/last blocks. | Memory-weighted assignment per layer, not uniform layer counts. |
| **Non-block modules** | Embedding table and final norm + `lm_head` are large and sit outside the block list. | Assign explicitly; the embedding table alone can be several GB at large vocab. |

**Everything else is a config field we read and ignore.**

### The mechanism: the ModuleList convention

Practically every decoder-only model in `transformers` exposes its blocks as an `nn.ModuleList`,
conventionally at `model.model.layers` (some older ones use `h`). PEFT relies on the same
convention for adapter placement, and supports `target_modules="all-linear"` to avoid
per-architecture module-name tables.

That gives us a generic split handle:

```
blocks = model.model.layers          # nn.ModuleList, length = num_hidden_layers
stage_k = blocks[start:end]          # a contiguous slice is a valid pipeline stage
```

This is the whole trick, and it is why Tier A is tractable while "all architectures" is not.

**Do not hand-roll graph partitioning first.** `torch.distributed.pipelining` (migrated from
PiPPy) does tracer-based splitting with arbitrary split points and reconstructs the module
hierarchy per partition. It is **alpha with API changes expected**, so treat it as a reference
implementation and a fallback rather than a dependency. The ModuleList slice is simpler, more
predictable, and sufficient for Tier A.

---

## 5. MoE, and why it is v2

MoE is attractive here: total memory scales with all experts while compute scales only with the
active ones, which matches a pool of many weak GPUs. It is also the hardest thing in Tier B.

**An MoE layer cannot be split across stages.** Standard practice is that
[the entire MoE layer, gating network and all its experts, resides within a single pipeline
stage](https://apxml.com/courses/mixture-of-experts/chapter-4-scaling-moe-distributed-training/pipeline-parallelism-moe),
because splitting one means routing tokens across the stage boundary for every token.

Three consequences:

1. **Stage memory becomes wildly uneven.** A stage holding MoE layers carries far more parameters
   than a dense one. Uniform layer-count assignment produces stages that do not fit. Memory-weighted
   assignment is mandatory, not an optimisation.
2. **Expert parallelism is a different axis.** Splitting experts across devices is a third
   parallelism dimension alongside pipeline and data, and it produces irregular all-to-all traffic
   driven by dynamic routing. On shared Wi-Fi, all-to-all is the worst possible pattern.
3. **Load imbalance is unsolved at device level.** Auxiliary load-balancing losses, expert-choice
   routing, and DeepSeek-V3's bias adjustment all operate at the routing level and
   [cannot correct device-level imbalance caused by expert placement](https://arxiv.org/pdf/2605.05049).

**v2 approach:** treat each MoE layer as an indivisible, heavy unit in the memory-weighted
assignment. Do not attempt expert parallelism. That gets Mixtral-class models working without
opening the all-to-all problem.

---

## 6. What the orchestrator needs from a model

A small, mechanical profile per model, derived once from the HF config and cached:

```
architecture family        dense-decoder | moe-decoder | single-node
num_hidden_layers          block count
blocks_path                "model.layers"
per_layer_param_bytes[]    per-layer, not averaged (MoE and non-uniform layers differ)
per_layer_kv_bytes[]       per-layer at target seq_len (local vs global attention differ)
embedding_bytes            often several GB at large vocab
lm_head_bytes
tie_word_embeddings        bool -> replicated at both ends
moe_layer_indices[]        indivisible units
hidden_size, dtype         -> boundary tensor size = seq_len x hidden x dtype
```

From this the solver computes stage assignment, and `hidden_size x seq_len x dtype` gives the
cut cost, which is uniform across boundaries.

**Fail loudly on anything unprofiled.** A model we cannot profile should be rejected at submission
with a clear message, not split on a guess. Silently mis-splitting produces wrong gradients, which
is far worse than a refusal.

---

## 7. Practical scope for v1

Support **one architecture family, properly**: dense decoder-only transformers, LoRA fine-tuning,
4-bit base.

Validate against a deliberately awkward set:
- **SmolLM2-1.7B** - small enough to debug, real transformer, fast iteration.
- **Llama-3.2-3B** - the reference shape.
- **Qwen3-8B** - first model genuinely needing 2 nodes at 4-bit.
- **Gemma-3-12B/27B** - non-uniform layers (local/global interleave), the hardest Tier A case.

If those four work through one code path, Tier A is done. Mixtral comes after.

---

## Sources

- [Gemma 3 Technical Report](https://arxiv.org/pdf/2503.19786) - local/global interleave, dual RoPE frequency, GQA
- [Pipeline Parallelism - PyTorch docs](https://docs.pytorch.org/docs/main/distributed.pipelining.html) - tracer-based splitting, alpha status
- [Pipeline Parallelism for MoE Models](https://apxml.com/courses/mixture-of-experts/chapter-4-scaling-moe-distributed-training/pipeline-parallelism-moe) - MoE layers stay within one stage
- [Piper: Efficient Large-Scale MoE Training](https://arxiv.org/pdf/2605.05049) - device-level expert imbalance
- [PARTIME](https://arxiv.org/pdf/2210.09147) - skip connections as identity mappings across stages
- [Pulse: Automatic Pipeline Parallelism for Diffusion Models](https://arxiv.org/pdf/2606.19163) - long skips dominating inter-stage traffic
- [PEFT LoRA docs](https://huggingface.co/docs/peft/en/package_reference/lora) - ModuleList convention, `all-linear`
- [llama.cpp RPC backend](https://sharedllm.org/blog/llama-cpp-rpc-distributed-inference.html) - distribution costs speed when the model already fits


---

## What actually fits, measured

Sizing a job and running it are different questions, and they disagreed until
2026-08-24: the orchestrator planned in `nf4` while the trainer hardcoded
`float32`. The same model is 33 GB at one and about 4 GB at the other, so a job
could be admitted and then fail on load. The dtype now travels with the plan.

On four peers with 5.7 GB free each, against the committed fixture configs:

| Model | Params | float32 | bfloat16 | nf4 |
|---|---|---|---|---|
| SmolLM2-135M | 0.1B | fits | fits | fits |
| Llama-3.2-3B | 3.2B | fits | fits | fits |
| Gemma-3-4B | 3.9B | no | fits | fits |
| Qwen2.5-7B | 7.6B | no | fits | fits |
| Qwen3-8B | 8.2B | no | fits | fits |
| Mixtral-8x7B | 46.7B | no | no | no |

Precision is the difference between a 135M toy and an 8B model on the same
hardware. Mixtral stays out of reach at any precision on this pool, which is
what D19 means by refusing rather than guessing.

### Measured on real weights, SmolLM2-1.7B at bfloat16

| | |
|---|---|
| Whole model | 3.4 GB |
| Stage `[0:12]` resident | 1812 MB |
| Stage `[12:24]` resident | 1812 MB |

Each half is 53% rather than 50% because the tied embedding is replicated: 1.61
GB of layers plus 0.20 GB of embedding table on each end. Spike 5 predicted
exactly that and charged it to both end stages.

This is the whole thesis in one measurement. The model does not fit on a 6 GB
card beside anything else, and each half fits with room to spare.

### bfloat16 is a GPU optimisation, not a general one

It halves what crosses the wire, 0.59 MB per step against 1.18 MB, because the
activation is half as wide. But on CPU it costs about **67 s per step against
1 s** for float32: there is no CPU fast path and the arithmetic is emulated.
Do not reach for it to make a CPU run cheaper.


## Benchmark: SmolLM2-1.7B across two laptops

The first run of a model that does not fit on one card. 24 layers cut at 12,
bfloat16, two RTX 3060 laptops on ordinary Wi-Fi.

```
node A  layers [0:12]  + embedding      192.168.10.123, listening
node B  layers [12:24] + norm + head    dials A
```

| | one card | node A | node B |
|---|---|---|---|
| Peak VRAM | 4814.6 MB | **2390.7 MB** | **2673.8 MB** |
| Wall, 6 steps | 8.4 s | 9.5 s | 9.4 s |
| Loss | 0.9568 -> 0.7368 | | 0.9568 -> 0.7368 |

**`max |diff| = 0.000e+00`.** Splitting a 1.7B model across two machines gives
bit-identical results to running it on one.

The single-card figure is the point: 4814.6 MB of a 5753 MB card, with nothing
else running. Anything else on that GPU and the job does not start. Split, the
largest stage is 2673.8 MB, which leaves room for a student to keep using their
laptop.

2390.7 + 2673.8 = 5064.5 MB against 4814.6 undivided, **1.05x**. The split costs
5% more in total because the tied embedding sits on both ends. The per-machine
number is what decides whether a laptop can join, and it is 56% of the whole.

### What crosses the wire

The activation is `batch x seq x hidden x 2` = 2 x 256 x 2048 x 2 = **2.097 MB**
per hop, four times the 135M model's, because hidden went from 576 to 2048.
Both nodes reported 12583446 bytes each way over 6 steps, which is exactly
6 x 2.097 MB in both directions.

Projected onto Spike 1's measured link:

| | |
|---|---|
| A to B at 26.6 MB/s | 79 ms |
| B to A at 9.8 MB/s | 214 ms |
| Network per step | **293 ms** |

Against roughly a second of compute per step, that is a margin near 3x, still
inside the band Spike 1 collapsed the estimate to. The asymmetry matters more
than the total: the slow direction carries the gradient and costs nearly three
times the fast one, so **which peer sits at which end of the cut is not
arbitrary**.

### Two bugs this run found

**Byte accounting was read before the writer flushed.** A six-step run reported
five gradients sent while the peer had received all six. The bytes were fine;
the count was not. Counters are read after draining now.

**The last stage was sending its loss curve back up the peer link**, where no
stage read it. The peer that finished first hung up, the other saw EOF, and the
drain turned an ordinary shutdown into a failure. The link carries tensors;
each stage reports its own outcome on stdout, which is what the supervisor
reads.

## How far this pool actually goes, measured 2026-08-25

Three machines: RTX 5070 (12.8 GB), two RTX 3060 Laptops (6.4 and 6.1 GB). Usable after D18's
reserve: 12.32 + 5.94 + 5.64 = **23.9 GB**. Every row below is `solve()` against exactly that
pool, not an estimate. "disk" is the HuggingFace checkpoint, which is bfloat16 in every case.

| model | nf4 | bfloat16 | float32 | checkpoint |
|---|---|---|---|---|
| SmolLM2-135M | 1P | 1P | 1P | 0.3 GB |
| SmolLM2-1.7B | 1P | 1P | 1P | 3.4 GB |
| Qwen3-4B | 1P | 1P | **3P** (9/19/8) | 8.1 GB |
| Qwen3-8B | 1P | **3P** (9/19/8) | refused (30.6 GB) | 16.4 GB |
| Qwen3-14B | 1P (7.33 GB) | refused (28.3 GB) | refused | 29.5 GB |
| **Qwen3-32B** | **2P** (43+21 layers, 15.2 GB) | refused (59.8 GB) | refused | 65.5 GB |
| Mixtral-8x7B | refused (23.55 GB) | refused | refused | 93 GB |

Two things worth reading off it.

**A 32-billion-parameter model fits on two of these machines.** Qwen3-32B at nf4 is 15.20 GB and
tiles as 43 layers on the 5070 and 21 on a 3060 Laptop. That is the ceiling of what this pool can
train, and it is four times the largest model anyone has actually run on it.

**Mixtral-8x7B at nf4 is refused at 23.55 GB against a 23.9 GB pool.** Not an arithmetic error:
the total fits but the *tiling* does not. An MoE layer carries eight experts, so the per-layer
grain is coarse enough that no assignment of whole layers lands inside every peer's budget.
Capacity is necessary and not sufficient, which is why `solve()` refuses rather than rounds.

### The ceiling moved from VRAM to disk

Quantisation buys VRAM and costs nothing on disk, because nf4 quantises *at load* from the
bfloat16 checkpoint. So the pool that can train Qwen3-32B in 15.2 GB of VRAM must first put
**65.5 GB of checkpoint** on every participating machine. VRAM stopped being the binding
constraint two rows before disk did.

This is what the shard-skipping in `_stream_weights` attacks. A stage opens only the checkpoint
shards holding tensors it owns, so the node holding 21 of Qwen3-32B's 64 layers reads roughly a
third of the checkpoint rather than all of it. The same lever also explains the float32 trick used
for the Golden Run: upcasting a bfloat16 checkpoint doubles VRAM without touching the download,
so Qwen3-4B at float32 needs three machines' worth of VRAM (14.86 GB) against 8.1 GB on disk.

### What the planner still does not model

- **Host RAM.** It sizes against VRAM alone. node-c has 12.8 GB of VRAM behind 7 GB of RAM, and
  before the streaming loader that made it unusable for any multi-stage job. The loader no longer
  needs the whole model in host memory, but the planner still cannot express the constraint.
- **Disk.** Nothing checks that a peer can store the checkpoint it is about to be sent.
- **Reachability.** See `reference/GOTCHAS.md`. An unreachable pair reads as unmeasured, and
  unmeasured is treated as free.
