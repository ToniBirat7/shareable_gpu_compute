# Every GPU in the room: Apple, AMD and Intel beside NVIDIA (2026-11-07)

The owner's question: can a Mac be used for compute, and can every GPU in students' laptops, on Windows, macOS and Linux, be used so no compute is wasted?
This document answers it per vendor, OS and role, against the code as it stands and against what the platforms allow in November 2026, and ends with a phased plan and a D41 the owner can decide on.
D40 stands until then: NVIDIA only; a Mac coordinates, runs the app and chats, and never trains.
Nothing here edits `DECISIONS.md`.

## 1. The short answer

- A Mac can serve a pipeline stage for inference, with the same trainer on PyTorch's MPS device, and that is worth building first: it is one PyTorch, so the wire, the planner and the one-version rule hold.
- A Mac can hold a LoRA stage only at 32 GB of memory or more, or with a 4-bit base through bitsandbytes' new and slow MPS path, and it will be the slowest stage of its pipeline by 6x to 15x.
- No non-NVIDIA machine is worth a pre-training stage: D21's arithmetic is FLOP bound, 8-bit optimizers are not on MPS, and a stage 10x slower than its neighbours sets the pace of its whole group.
- AMD and Intel laptops are mostly out by the vendors' own support lists; AMD desktops (RX 7900, RX 9000) and Strix APUs, and Intel Arc, are possible with the same PyTorch code and nobody in reach owns one.
- MLX, llama.cpp's RPC and Petals are not paths for this project, each for a measured reason below.
- Two of the external draft's eight claims hold, three are refuted, and three are true only in part.

## 2. What was verified today

- `daemon/models/generate.py:57` (`check_config`, I18) reads `use_sliding_window` with a default of `True`, so a config that never sets it and has a `sliding_window` is refused.
- Since `3327b2a8` the same check runs on the submitted `config.json` at `POST /jobs` and `/jobs/plan` (`check_config_json`), so the refusal is a 422 and no machine loads a weight; before it, both machines loaded Hermes, one stage failed, and recovery rejected the job for "11.65 GB across 1 peers" (I21, I22).
- Hermes-2-Pro-Mistral-7B's `config.json` on the Hub has `model_type: mistral`, `sliding_window: 4096` and no `use_sliding_window`.
- The worker runtime's transformers 5.8.1 (`torch 2.13.0+cu126`) builds `MistralConfig()` with `sliding_window 4096`, `use_sliding_window` unset and `layer_types None`, so `sliding = 4096` and the guard raises `GenerateError`: refused before a weight is loaded, on every machine of the placement.
- Qwen2.5-7B-Instruct's config has `use_sliding_window: false` and `sliding_window: 131072`; transformers fills `layer_types` with 28 `full_attention` entries, so `sliding = None`, the set minus `full_attention` is empty, and it passes.
- Qwen2.5-7B-Instruct (28 layers, bf16, 15.23 GB) is on node-a (`dscp/models` on New Volume) and node-c (`~/.dscp/models`), SHA256 identical, fetched 2026-11-07; it is the full-attention replacement for G6.
- The same guard is engine neutral: it reads a config, not a model, so a Mac stage would refuse the same models for the same reason.

### Measured on the owner's M4 (2026-11-07, on battery, 16 GB)

The runtime pins install on it: uv put Python 3.12 and torch 2.13.0 with transformers 5.8.1 under `/Volumes/Mac/dscp/mps-venv` (664 MB), nothing on the internal disk, and `torch.backends.mps.is_available()` is true on macOS 26.7.1.
`torch.mps.recommended_max_memory()` is 11.84 GB of the 16, which is the ceiling a stage can plan on, not `hw.memsize`.
A 4096 x 4096 matmul runs at 0.91 TFLOPS in float32, 1.13 in bfloat16 and 1.11 in float16; the same measurement on node-a's RTX 3060 is about 20x that, so a Mac stage is compute bound at roughly a twentieth of a laptop NVIDIA stage.
Decode attention (grouped query, 32 query heads over 8, head 128, 4k context) takes 1.13 ms a call on torch 2.13, against the 465 us the 2.15 blog reports for an M5 Pro before 2.16's Metal kernels.
What bounds a served stage is memory bandwidth: an M4's 120 GB/s streams a 5 GB share of a 7B's layers in about 42 ms a token, so a Mac holding a third of Qwen2.5-7B caps the pipeline near 24 tokens/s where the two NVIDIA cards alone reach 42 to 44, which is the "within 2x" gate of phase 1 and no better.
The plan's claim that a Mac can serve stands; its claim that it should hold a large share of the layers does not, and the speed term in the planner is what keeps a Mac's share small.
DSCP's own stage code ran on it unchanged the same evening: `boundary.run_layers`, `generate.stage_forward` and a `DynamicCache` per stage, two stages in one process, SmolLM2-360M-Instruct, 32 greedy tokens (`mps_stage_spike.py`, kept on the drive under `tmp/`).
At float32 on MPS every token matched the CPU run (17.5 tokens/s after the first, the first stage's time holding the one-off Metal compile); at bfloat16 it ran at 26.4 tokens/s and diverged from the CPU at token 15, which is bf16 rounding and not an error, and the same model on the M4's CPU alone ran at 24.8 tokens/s at float32.
So no operator in the serving path is missing on MPS, exactness at float32 holds, and the gain over the Mac's own CPU is small for a 360M model; the 7B case is what phase 0 measures.
The 7B case, measured the same evening with real weights (`mps_7b_stage.py`: Qwen2.5-7B-Instruct layers 10 to 18, 3.91 GiB in bf16, loaded from two shards, through `stage_forward` with a KV cache, random hidden in): a 64-token prefill takes 204 ms once Metal has compiled (1.55 s the first time), and one decode token through those 9 of 28 layers takes 73.5 ms at the median (46.8 ms at best, 115 ms at worst) on battery, with 5.94 GiB allocated on MPS.
That is a ceiling of 14 tokens/s for a Mac stage holding a third of a 7B, where the two NVIDIA cards alone reached 42 to 44, so the "within 2x" gate of phase 1 fails at that share and the bandwidth estimate above (42 ms) was optimistic by half.
The same arithmetic says a Mac holding three layers would add about 25 ms a token, close to the NVIDIA pair's own 23 ms, which is the share the planner's speed term would give it: a Mac extends what a pool can hold by a few layers, and does not halve the work of a card.

## 3. What the code does today

| Concern | Where | What it does |
|---|---|---|
| Device | `worker/trainer.py:4184`, `:4340` | `--device` admits `cuda` or `cpu`; without it, CUDA or an error that names `torch.cuda.is_available()`. There is no `mps`, `xpu` or ROCm word anywhere in the trainer. |
| Quantised base | `worker/trainer.py:909` | `if nf4 and device.type != "cuda": return None`: NF4 is CUDA only by construction, because bitsandbytes quantises on the card. |
| Compute dtype | `worker/trainer.py:2887` | bfloat16 unless `--dtype float32`; float16 is refused for training because its gradients underflow without a scaler. |
| Attention | `worker/trainer.py:691`, `:914` | `attn_implementation="sdpa"` pinned on every load path and checked after; the profiler's activation terms are fitted to a kernel that never materialises scores. |
| CUDA calls | `worker/trainer.py:2015`, `:2848`, `:3098` | `vram_mb` returns 0 off CUDA; `synchronize` and `reset_peak_memory_stats` are already behind `device.type == "cuda"`. |
| Wire | `daemon/net/wire.py:70` | Header `!QBI` (length, kind, CRC-32); tensors go as kind 4 raw: a manifest of names, dtype codes and shapes, then 64-byte aligned bytes. Dtype codes are the wire's own (`float32`, `float16`, `bfloat16`, int types), not torch's enum. No pickle, no `torch.distributed` (D5, D30). |
| Per-token exchange | `worker/trainer.py:3862`, `:3919` | Forward: `h` and `pos`; back: `tok`. Training: `h` and `labels`, through the int8 codec when D32 applies. |
| What a stage rebuilds | `worker/trainer.py:2802`, `daemon/models/generate.py:81` | Rotary embeddings, position ids and masks come from the activation's shape and `pos`; each stage keeps its own `DynamicCache`; the last stage samples with a CPU `torch.Generator` (`generate.py:267`). |
| Outer sync | `worker/trainer.py:2458`, `daemon/models/diloco.py:20` | Each group uploads its whole adapter (LoRA) or its whole stage weights (pre-training) as safetensors in the training dtype; the coordinator forms `D = theta_outer - mean(theta_g)`, Nesterov momentum in float32, averaged by parameter name. The only check on an upload is finiteness (`Diverged`). |
| Placement | `daemon/scheduler/topology.py:374` (`_assign_layers`), `:883` (`solve`) | Memory weighted: each stage's capacity is its usable VRAM minus the embedding, head, logits and optimizer state it would hold, then layers are split in proportion and checked against capacity. |
| Speed in placement | `topology.py:778`, `worker/src/client.rs:1600` | `Peer.tflops` exists and is a sort tiebreak only; the worker reports `0.0` on purpose ("left at zero rather than guessed"). |
| Detection | `worker/src/client.rs:873` (`display_vendors`), `:912` (`no_card_reason`) | PCI vendor ids from `/sys/class/drm` or `Win32_VideoController`; a Mac is `Vendors::Mac`; AMD, Intel, Qualcomm and Apple are named in `gpu-unsupported`; a Mac gets `no-nvidia-here`. |
| Doctor | `worker/src/main.rs:835` | A machine that does not lend prints `LENDS NO GPU (it can hold a pool, chat with the pool's models and submit jobs)`. |
| Torch build | `worker/src/main.rs:5027`, `index_for` | `TORCH_VERSION = "2.13.0"`; the index is `cu126`, `cu129`, `cu130` or `cpu` from OS, compute capability and driver. `version-differs` refuses a machine running another `dscp` version. |
| Verification | `daemon/accounting/tolerance.py`, D14 | float32 rtol 1e-3; bfloat16 15% relative; commitments at float32, stage 0 only, recomputed by a Tier 1 anchor. `scripts/ops/calibrate_tolerance.py:58` already lists `mps` as a backend it can run on. |

## 4. The external draft's claims, each against evidence

### Claim 1: "Inference across vendors is easy because the wire carries plain fp16/bf16 activations; only the engine behind each stage differs"

**Half true.**
The wire is engine neutral: named tensors in a dtype the manifest declares, no pickle, no collective library, and `pos` is sent so a stage rebuilds rotary and masks itself.
What the sentence hides is that everything inside a stage is engine specific and numerically different.
The KV cache is a transformers `DynamicCache`, the attention kernel differs (Metal SDPA moves to Metal kernels only in PyTorch 2.16), bf16 rounding accumulates across stages, and the first and last stages own the tokenizer and the sampler.
Across PyTorch backends this is a device string and a calibration.
Across engines (MLX, ggml) it is a second implementation of the cache, the rotary, the mask and the adapter format.
"Easy" is right for PyTorch on MPS and wrong for anything else.

### Claim 2: "Memory-weighted layer partition like exo"

**Refuted as a gap: DSCP already does this, more exactly than exo.**
exo's ring partition gives each device layers in proportion to its share of total memory.
`_assign_layers` subtracts each position's fixed costs (embedding, head, logits, optimizer state) before weighting, checks every stage against its capacity, and pins the submitter's prefix (D12).
What is missing is not memory weighting but a speed term.
`tflops` is reported as 0.0 and used as a tiebreak, so a stage 10x slower is given the same layers as its neighbours, and a pipeline runs at its slowest stage.

### Claim 3: "DiLoCo tolerates vendor clusters because only pseudo-gradients cross the outer sync"

**Refuted on the mechanism; the conclusion holds for a different reason.**
Whole weights cross, not pseudo-gradients: `outer_sync` uploads the adapter or the stage weights in bf16 or float32, and the coordinator derives `D`.
Nothing at the outer sync compares groups within a tolerance, so a Mac group would not be flagged there.
It would be averaged in, exactly as Spike 4 averaged groups that were "not bit-exact, and correctly so".
D14's tolerance applies elsewhere: to a spot-checked boundary commitment of stage 0, recomputed on an NVIDIA anchor at float32.
Spike 8 measured CPU against an RTX 3060 at 2.15e-06, 144x the cross-CPU figure.
Metal against CUDA has never been measured, and until it is, a Mac stage 0 could be falsely rejected or dishonestly passed.
The rule that follows is in section 6.

### Claim 4: "PyTorch MPS can run bf16 LoRA on a 7B in 16-24 GB unified memory"

**Refuted at 16 GB, unproven at 24 GB.**
bf16 is a first-class MPS dtype on Apple Silicon since about PyTorch 2.6 (not on Intel Macs), and PyTorch 2.15 (2026-10-20) ships faster bf16 linear layers and fp8 on MPS, and requires macOS 15 or later (the owner's M4 runs 26.7).
But a 7B's bf16 weights are about 15 GB, and Metal's working-set ceiling on a 16 GB Mac is about two thirds of memory.
A controlled study on a 16 GB Mac (2026-09-27) found PyTorch MPS LoRA "tops out around 1.5B" at 2k context and did not attempt 3B because loading fp16 weights alone needs about 12 GB.
Apple's own MLX guidance for a Mistral-7B LoRA names an M1 Max with 32 GB, 4 trainable layers and batch 1 at about 250 tokens/s.
NF4 on MPS: bitsandbytes 0.50's README marks 4-bit on Metal as supported with a note that it may lack performance optimisations (kernels from the Hub, a pure-PyTorch fallback otherwise; issue #2011, 2026-07-17), and 8-bit optimizers as planned.
`torch.compile` on MPS works through Inductor's Metal codegen, with open bf16 bugs in October 2026 nightlies (#200545).
`torch.distributed` has no MPS backend (#160732, #189853), which does not matter here because D5 never used it.
Missing operators still fall back to the CPU per call behind `PYTORCH_ENABLE_MPS_FALLBACK=1` (tracker #141287).

### Claim 5: "MLX is faster than PyTorch MPS for inference and for LoRA"

**True for inference, unproven for LoRA.**
Op-level benchmarks put MLX ahead of MPS on most operations, and Ollama's MLX backend (0.19, 2026-03-30) doubled decode on an M5 Max from 58 to 112 tokens/s.
For training the evidence contradicts itself.
A controlled full-weight run on an M5 Air measured MLX at 1.3x (fp32) and 2.5x (bf16) PyTorch MPS.
The 16 GB LoRA study above measured PyTorch MPS 2.2x to 5.7x faster in steps per second at matched model size, with different ranks and optimizers.
Its author and another project (ForgeLM #1032) both say no controlled LoRA comparison exists.
MLX also writes its own adapter format, not PEFT's, and `diloco.py` averages by PEFT key names, so an MLX stage would have to emit PEFT-named safetensors.
Together with D37's rejection of a second engine, MLX is not a path for the trainer.

### Claim 6: "llama.cpp rpc-server gives a vendor-agnostic pipeline today"

**Refuted.**
ggml's own README calls the RPC backend "a proof-of-concept development stage", "fragile and insecure", and says "Never run the RPC server on an open network".
It is not a layer pipeline: the client ships tensor operations to remote devices op by op, splits by memory proportion (`--tensor-split`), moves weights over the wire unless cached (`-c`), and runs GGUF (quantised) models only.
Measured on an M2 Ultra plus a DGX Spark over 10 GbE: Qwen2.5-7B Q4_K_M decode fell from 91.8 to 52.7 tokens/s when split, and a 72B from 11.1 to 5.9.
Its author's conclusion is that RPC's value is capacity, not speed.
Its protocol has nothing in common with DSCP's named-tensor frames, so no interoperation is possible, and D37 rejected serving through a second engine.
It remains a one-afternoon way to measure how much a Mac's GPU adds to a CUDA box, as an experiment and nothing more.

### Claim 7: "AMD ROCm PyTorch works on Linux only; Windows ROCm PyTorch is preview" and "Intel Arc via torch XPU"

**Stale on AMD, right on Intel.**
AMD ships PyTorch on Windows natively since ROCm 6.4.4's preview (September 2025) and as a supported product with ROCm 7.2 (release notes 2026-01-21) and 7.2.1.
That support is Windows 11 only, PyTorch only, from AMD's own driver package, for the RX 9070 and 9060 XT, RX 7900 XTX, W7900, and the Ryzen AI Max 385 to 395 and AI 9 365 to HX 375 APUs.
Upstream pytorch.org Windows ROCm wheels are still an open RFC (#159520).
Linux covers the same "9000 and select 7000" series on Ubuntu and RHEL 10.1, with WSL through ROCDXG.
No mobile Radeon (RX 7000M, 8000M) and no 780M, 880M or 890M integrated GPU is on either list.
ROCm torch exposes the card as `torch.cuda`, so the trainer's device code runs unchanged there, and bitsandbytes marks 4-bit and 8-bit optimizers as supported on ROCm, Linux and Windows.
Intel: `torch.xpu` is in stock PyTorch since 2.5 and still labelled "Prototype" in the 2.13 notes.
It covers Arc A and B discrete cards and the integrated Arc of Core Ultra (Meteor Lake-H, Arrow Lake-H, Lunar Lake, Panther Lake), on Windows 11 and Ubuntu, from `download.pytorch.org/whl/xpu`, with `torch.compile` on Windows since 2.7.
IPEX reaches end of life in March 2026, and bitsandbytes marks 4-bit on XPU as supported.

### Claim 8: the GPU shares in a student cohort

**Unknown for this cohort; proxies exist.**
No survey of university students' laptop GPUs was found.
Amazon's top-1000 best-selling laptops (LaptopMedia) put Apple at 37.9%, Intel at 36.3%, AMD at 14.7% and NVIDIA at 6.8% of units in November 2025.
The same ranking in September 2026 put Apple at 55.6% against NVIDIA at 4.9%, and Apple at 80.2% against NVIDIA at 11.4% of laptops over $999.
Integrated graphics held about 62% of the laptop GPU market in 2025 (Mordor).
`REQUIREMENTS.md` assumes Tier 2 is RTX 3060/4060/5060 laptops, which the proxies say is the minority.
The honest figure is one question to the first cohort, and it is phase 0 below.

## 5. The matrix: vendor x OS x role

Roles: coordinate; serve (a pipeline stage for inference); LoRA (a fine-tuning stage); pretrain (a full-weight stage).
"Works today" is what runs on master; "engine" names the PyTorch backend a role would need.

| Machine | Coordinate | Serve | LoRA | Pretrain | Main blocker |
|---|---|---|---|---|---|
| NVIDIA, Linux x86_64 and aarch64 | works today | works today | works today | works today | none; Maxwell to Volta end with PyTorch 2.15 |
| NVIDIA, Windows native or WSL2 | works today | built, untested on a real card | same | same | PLATFORMS step 8: a laptop with a card |
| Apple Silicon, macOS 15+ | works today | possible, PyTorch MPS | possible at 32 GB+, or NF4 via bitsandbytes-MPS (slow) | not worth it | no `mps` in the trainer; speed 6-15x behind a 5090 laptop; Metal never calibrated for D14 |
| Intel Mac | works today | not worth it | not worth it | not worth it | no bf16 on MPS, no MLX, Apple stopped the line |
| AMD RX 7900 / RX 9000 desktop, Linux | works today | possible, ROCm PyTorch (`torch.cuda` surface) | possible, bitsandbytes ROCm | not worth it | no machine in reach; AMD's own wheels, not pytorch.org's on Windows |
| AMD RX 7900 / RX 9000, Windows 11 | works today | possible, AMD's PyTorch on Windows package | possible | not worth it | AMD's installer, not pip; short device list |
| AMD laptop (RX 7000M/8000M, 780M-890M iGPU) | works today | not worth it | not worth it | not worth it | not on AMD's support list for PyTorch |
| AMD Strix Point / Strix Halo APU laptop | works today | possible, ROCm PyTorch | possible on Strix Halo (up to 128 GB) | not worth it | no machine in reach; shared memory bandwidth |
| Intel Arc A/B discrete, Linux or Windows | works today | possible, `torch.xpu` (prototype) | possible, bitsandbytes XPU | not worth it | prototype label; no machine in reach |
| Intel Core Ultra integrated Arc laptop | works today | possible, `torch.xpu`, low value | not worth it | not worth it | a few TFLOPS on system RAM; the most numerous laptop and the least compute |
| Windows on Arm (Qualcomm) | works today | not worth it | not worth it | not worth it | no PyTorch GPU backend |
| Jetson | works today | not yet | not yet | not worth it | NVIDIA's own wheels (PLATFORMS) |

Two rows carry the owner's question.
Apple Silicon serve is the one that is both large in share and cheap to try.
The AMD and Intel rows are "possible" in the sense that the same PyTorch code would run.
Each needs a machine the project does not have, and the laptop versions that students actually own are not on the vendors' lists.

## 6. What "every compute used" would need in DSCP

### An engine seam in the trainer, not an engine abstraction

The trainer is PyTorch on every path this plan keeps, so the seam is a device policy, not a second engine.
`device_for(args)` returns `cuda` (CUDA and ROCm alike), `mps` or `xpu`.
`vram_mb` and the `settle` hook get a per-backend form (`torch.mps.synchronize`, `torch.xpu.synchronize`).
The NF4 guard widens to the backends bitsandbytes supports, and float32 is refused as a training dtype on MPS only where a kernel is missing.
The supervisor sets `PYTORCH_ENABLE_MPS_FALLBACK=1` so a missing op costs a round trip instead of a crash, and the ops that fell back are counted in the account (D38).
MLX and ggml stay out: each would be a second cache, rotary, mask and adapter format beside the first, which D37 refused for serving and D1 for training.

### Detection and doctor per vendor

`display_vendors` already names AMD, Intel and Apple; what changes is the sentence.
`gpu-unsupported` becomes a `cannot-run` only for vendors with no backend.
A new `HostFacts` source per backend reports memory: Metal's `recommendedMaxWorkingSetSize` (the ceiling PyTorch and llama.cpp both honour, not `hw.memsize`), and ROCm's and XPU's free memory from torch.
A measured `tflops` from a one-second bf16 matmul at provisioning fills the planner's zero with a measurement rather than a guess.
`doctor` says `LENDS GPU (serve)` on a machine whose backend has earned only that role.

### A speed term in the planner

`_assign_layers` stays memory weighted.
`solve` gains a per-stage time estimate (layers x per-layer cost / tflops) and refuses, or re-balances, a pipeline whose slowest stage is more than a bound behind the rest, because a 5070 waiting on an M4 is two machines doing one machine's work.
D35's rates already absorb a slow group at the outer barrier; this is the same idea inside a group.
Each peer carries roles: a backend starts as `serve` only and earns `lora` when phase 2's measurement passes.

### Tolerance rules for mixed vendors

A backend pair has no tolerance until `calibrate_tolerance.py --merge` has produced one, and `tolerance.py` is keyed by (dtype, backend pair) instead of dtype alone.
Until Metal against CUDA is calibrated, a non-CUDA stage is never stage 0, so it is never spot-checked and never falsely rejected, and D12's pinned prefix stays on an NVIDIA machine.
A verifier stays a Tier 1 NVIDIA anchor (D14); it never runs on MPS.

### The one-version rule with several backends

The rule becomes: one `dscp` version, one `TORCH_VERSION` and one transformers version per pool, whatever the backend build (cu126, cu129, cu130, ROCm, XPU, macOS arm64 from PyPI).
It can hold because the wire carries bytes with its own dtype codes and the model code is the same transformers on every machine.
An engine that is not torch would break the rule, which is the second reason MLX stays out.
The pinned torch must exist for every backend the pool admits, so the pin moves only when all its indexes carry the new version, and AMD's Windows package decides for the pool when it may move.

### The installer

`index_for` gains a vendor.
macOS arm64 takes PyPI's default torch (MPS is in the default build); Linux AMD takes `whl/rocm<ver>`; Intel takes `whl/xpu` plus the Intel GPU driver.
Windows AMD takes AMD's package, which is not a pip index and is the one install that needs the person to run a vendor installer first.
Each row is a line in the runtime table and a CI runner that builds it, as PLATFORMS step 1 did for CUDA.

## 7. Phases, effort, risk and the measurement that gates each

Each phase ends with a measurement the next one depends on, as Spikes 1 to 4 did.
A phase whose gate fails stops the line, and the result is still a finding.

### Phase 0: the Mac stage spike (2 to 4 days)

By hand from sources on the M4, like Spike 2b: let `--device` accept `mps`, run `generate` as the middle stage of Qwen2.5-7B-Instruct between node-c (layers 0 to k) and node-a over Tailscale.
Run `calibrate_tolerance.py` on the Mac and merge with node-a's file; the script already lists `mps`.
The owner's survey question goes to the first cohort the same week.
Gates: tokens/s against the two-NVIDIA G6 baseline (42 to 44 tokens/s was the Wi-Fi figure for this model at nf4 on 2026-09-29; G6's bf16 figure over Tailscale is measured on 2026-11-07), the per-stage account showing where the Mac's time goes, and a Metal-against-CUDA divergence at float32 that fits in a band the pool can accept.
Risk: low cost, high information; the likely surprise is a missing operator in the cache path or a slow Metal SDPA before 2.16.
One known trap: MPS `scaled_dot_product_attention` with `is_causal=True` leaks future tokens in float16 and bfloat16 (pytorch #195910, 2026-09); DSCP passes an explicit mask from `_causal_mask` rather than `is_causal`, so the spike must assert the Mac stage's prefill matches CUDA's for the same prompt before any token is trusted.

### Phase 1: a Mac serves (1 to 2 weeks)

The device seam, `HostFacts` from Metal, a macOS arm64 row in the runtime table built on the macOS runner, `doctor` saying `LENDS GPU (serve)`, the `tflops` measurement, the speed term in `solve`, and the stage-0 rule.
Gate: a chat through the pool across node-c, the Mac and node-a with a 7B, tokens/s within 2x of the all-NVIDIA run, and `test_pages` and the route tests green.
Risk: medium; the planner change touches every job, so `netns_pilot.py` runs after it.

### Phase 2: a Mac fine-tunes (2 to 3 weeks, only if phase 1 passed)

LoRA on MPS at bf16 for a base that fits, NF4 through bitsandbytes-MPS measured against it, the outer sync unchanged, the tolerance table keyed by backend pair.
Gate: Qwen3-4B LoRA with one group holding a Mac stage, loss tracking the all-NVIDIA run within a bound of Spike 4's kind (0.68% of distance travelled), step time reported honestly, and no `Diverged` at any outer close.
Risk: high; the likely outcome on a 16 or 24 GB Mac is "serve only", and that outcome is still worth having in writing.

### Phase 3: AMD and Intel (1 to 2 weeks each, when a machine exists)

ROCm first because the trainer runs unchanged on its `torch.cuda` surface; then XPU.
Each starts as its own phase 0: a boundary run and a calibration on the real machine.
Gate: the same as phase 1 on that machine.
Risk: medium code, high availability; neither vendor's laptop GPUs are supported, so the machine that unblocks this is a desktop or a Strix Halo.

### Not planned, and why

- Pre-training on any non-NVIDIA backend: FLOP bound, 8-bit optimizers absent on MPS, and a slow stage paces its group.
- MLX: a second engine with a different adapter format that breaks the one-torch rule; revisit only if phase 1 measures MPS as unusably slow after PyTorch 2.16's Metal attention.
- llama.cpp RPC: proof of concept, insecure by its own README, per-op offload, slower than local.
- Petals: no commit in over two years, its public swarm down since May 2025.

## 8. Recommended order and why

1. Phase 0 on the owner's M4 now: the machine is on the LAN, the model is on node-a, the trainer needs a one-word change to try it, and the calibration script already knows `mps`.
2. Apple before AMD and Intel: it is the largest non-NVIDIA share in every proxy, it is one PyTorch, and it is the only vendor whose machine the project can reach today.
3. Serve before LoRA: the role with the lightest memory, no optimizer, no verification exposure, and the one real users meet first (G6).
4. AMD and Intel when a cohort machine appears, and only the SKUs on the vendors' lists; a student's RX 7600M or 780M is told `gpu-unsupported` honestly, as today.
5. Pre-training stays NVIDIA, which D21's arithmetic already implies.

## 9. Proposed D41 text

## D41. One PyTorch on every backend it supports; a backend earns a role by measurement

**Decided (date), by the owner.** Amends D40.

**What is decided:**
- Training and serving stay on PyTorch and on the same trainer; no second engine (MLX, ggml, llama.cpp) runs a stage. D1 and D37 stand.
- A machine may lend a GPU through any PyTorch backend the pool has measured: CUDA today; MPS on Apple Silicon (macOS 15 or later, PyTorch 2.15's floor) when phase 1's gate passes; ROCm on AMD cards and APUs on AMD's support list, and XPU on Intel Arc, when a real machine has passed the same gate.
- A backend holds a role it has earned: `serve` after a measured chat across it; `lora` after a measured fine-tune that tracks the NVIDIA run; `pretrain` on NVIDIA only.
- A backend pair has a tolerance only once `calibrate_tolerance.py` has produced one; until then a stage on that backend is never stage 0, and a verifier is always an NVIDIA anchor.
- The pool runs one `dscp` version, one torch version and one transformers version on every backend; the torch pin moves only when every backend the pool admits has it.
- A machine whose GPU is on no backend's list is told so in one sentence, as D40 says, and still coordinates, runs the app, chats and submits.

**Why:**
The wire carries named tensors with its own dtype codes and no collective library, so a second PyTorch backend costs a device policy and a calibration, where a second engine costs a second cache, rotary, mask and adapter format.
Apple Silicon is the largest share of laptops students buy and the only non-NVIDIA machine the project can reach today.
Roles are earned by measurement because a Mac's compute is a fraction of an RTX's and a slow stage paces its group, so the planner must know what it is placing before a student's laptop is given a job.

**Rejected:** MLX as a trainer engine; llama.cpp RPC as a pipeline; pre-training on any non-NVIDIA backend; admitting a vendor's laptop GPUs the vendor itself does not support.

**Revisit if:** PyTorch 2.16's Metal attention changes the MPS measurement by more than 2x; bitsandbytes ships 8-bit optimizers on MPS; AMD lists mobile Radeon GPUs for PyTorch; the cohort survey finds NVIDIA laptops are the majority after all.

## 10. Sources

Project (read at `c2d4b90a`): `docs/DECISIONS.md` D3, D5, D14, D21, D30, D37, D40 and the spikes list; `docs/research/PLATFORMS_2026-11.md`; `docs/research/TENSOR_VS_PIPELINE.md`; `docs/research/REAL_USERS_2026-11.md`; `docs/spikes/SPIKE8_RESULTS.md`; `daemon/models/generate.py`; `daemon/models/profiler.py`; `daemon/models/diloco.py`; `daemon/scheduler/topology.py`; `daemon/net/wire.py`; `daemon/accounting/tolerance.py`; `scripts/ops/calibrate_tolerance.py`; `worker/trainer.py`; `worker/src/client.rs`; `worker/src/main.rs`; `daemon/problems.json`.

External (all read 2026-11-07):
- Hermes config: https://huggingface.co/NousResearch/Hermes-2-Pro-Mistral-7B/raw/main/config.json
- MPS in PyTorch 2.15 (2026-10-20): https://huggingface.co/blog/mps-pytorch-2-15
- MPS SDPA causal leak in bf16: https://github.com/pytorch/pytorch/issues/195910; SDPA on Metal in 2.16: https://github.com/pytorch/pytorch/pull/202957
- CUDA 12.6 wheels gone in 2.15 (Maxwell, Pascal, Volta): https://github.com/pytorch/pytorch/issues/190385
- MPS bf16 and compile issues: https://github.com/pytorch/pytorch/issues/141864, https://github.com/pytorch/pytorch/issues/200545, https://github.com/pytorch/pytorch/issues/201630
- MPS operator coverage: https://github.com/pytorch/pytorch/issues/77764, https://github.com/pytorch/pytorch/issues/141287
- No MPS collective backend: https://github.com/pytorch/pytorch/issues/160732, https://github.com/pytorch/pytorch/issues/189853
- MPS memory ceiling: https://docs.pytorch.org/docs/2.5/_sources/mps_environment_variables.rst.txt, https://discuss.pytorch.org/t/mps-backend-out-of-memory/183879
- bitsandbytes backends and MPS: https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/README.md, https://github.com/bitsandbytes-foundation/bitsandbytes/issues/2011, https://github.com/bitsandbytes-foundation/bitsandbytes/issues/252
- LoRA on a 16 GB Mac, MPS against MLX (2026-09-27): https://huggingface.co/blog/harshitkgupta/fine-tuning-coding-agents-on-mac-pytorch-mps-mlx
- Full-weight training, MLX against MPS on M5: https://github.com/khooeee/training-mlx-vs-mps
- No controlled LoRA comparison: https://github.com/HodeTech/ForgeLM/issues/1032
- MLX LoRA guidance: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md
- MLX distributed and JACCL (WWDC 2026): https://developer.apple.com/videos/play/wwdc2026/233/
- llama.cpp RPC: https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md, https://github.com/kjaiswal/llama-cpp-distributed-benchmarks
- exo: https://github.com/exo-explore/exo, https://github.com/exo-explore/ex-exo
- Petals: https://github.com/bigscience-workshop/petals, https://sharedllm.org/blog/sharedllm-vs-petals-vs-exo.html
- AMD ROCm on Radeon and Ryzen (7.2.1): https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/index.html, https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-7-2.html, https://github.com/pytorch/pytorch/issues/159520, https://www.techpowerup.com/341329/amd-enables-pytorch-on-radeon-rx-7000-9000-gpus-with-windows-and-linux-preview
- Intel XPU: https://docs.pytorch.org/docs/2.13/notes/get_start_xpu.html, https://pytorch.org/blog/intel-gpu-support-pytorch-2-5/, https://github.com/intel/intel-extension-for-pytorch/releases
- Laptop GPU shares: https://laptopmedia.com/highlights/november-2025-global-ranking-of-best-selling-laptop-gpus-on-amazon-apples-m4-dominates-rtx-5060-holds-the-gaming-crown/, https://laptopmedia.com/highlights/september-2026-global-ranking-of-best-selling-laptop-gpus-on-amazon-apples-m5-chip-obliterates-nvidia-in-premium-laptops-but-the-rtx-5060-is-the-only-dedicated-gpu-to-crack-the-top-10/, https://www.mordorintelligence.com/industry-reports/laptop-gpu-market
