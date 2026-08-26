# Audit: what is missing, 2026-08-26

Written after the three-GPU run, to answer "what would it take for anyone to use this".
Three research passes: an internal gap and fault-tolerance audit, a model-coverage and
full-training study, and a prior-art comparison.
Findings marked **[verified]** were reproduced by running the code, not read from it.

The headline is uncomfortable and worth stating first.
**The system trains correctly and recovers from almost nothing.**
Every mechanism in D13 exists, is tested in isolation, and is unreachable in the cases that
actually happen.

---

## 1. Recovery is unreachable for every realistic failure [verified]

`worker/trainer.py:750` catches every exception and emits `{"event": "error"}` before re-raising.
`JobProgress.accept` records `state = "error"`.
`JobQueue.record_progress` then goes terminal at once:

```python
if job.progress.failed:                      # daemon/scheduler/jobs.py:333
    job.state = JobState.FAILED
```

and `Dispatcher.tick` skips terminal jobs before any recovery runs:

```python
if job.state in (JobState.REJECTED, JobState.DONE, JobState.FAILED):   # dispatch.py:131
    continue
```

So `freeze_checkpoint`, re-plan, `resume_step` and `MAX_RESTARTS` fire only when a machine goes
**silent without its supervisor forwarding anything** - a closed laptop lid.
They do not fire for CUDA OOM, a peer socket closing, a bad tensor, a transformers exception, or
a disk error, because the supervisor faithfully forwards the error first.

Reproduced with two stages holding a complete step-40 checkpoint and a spare machine idle:
the job went to `failed`, `restarts` stayed at 0, credits settled, and three dispatcher ticks
recovered nothing.

`dispatch.py:203` even builds a message for "a trainer that died without taking its supervisor
with it", but the supervisor always reports first, so that branch is dead in practice.

## 2. An orchestrator restart kills every running job [verified]

`_tend_running` checks liveness before any grace period, and the worker heartbeats every 30 s
while the dispatcher ticks every 10 s.
So there is a guaranteed window after a restart in which every stage of every restored job reads
as gone, and the job is failed and settled inside it.

`jobs.py:_restore` claims the opposite in as many words: "a run genuinely continues across an
orchestrator restart".
It does not, and `record_progress` then discards the continuing run's reports because the job is
already terminal.

## 3. The documented Docker deployment cannot store an adapter

`daemon/api/server.py:272` mounts the orchestrator router and never calls `orchestrator.start()`.
The only caller in the repo is `scripts/ops/orchestrator.py:61`.
So on `docker compose up daemon-bootstrap` - the first entry in CLAUDE.md's Commands section -
`_store` stays `None`, there is no dispatcher thread, and every adapter upload returns 503.
The integration suite cannot catch it: `ASGITransport` does not run the lifespan.

## 4. There is no dataset

`worker/trainer.py:475` trains every job on three hardcoded sentences, and `fixed_batches`
tokenises `CORPUS * 64`.
There is no `--dataset` argument, no field on `Job`, no storage, and no delivery path.
`grep -rn "dataset" worker/trainer.py daemon/scheduler/jobs.py daemon/api/orchestrator.py`
returns nothing.

So the loss curves are a correctness signal - proof the pipeline computes what one process would -
and not a learning signal.
Everything downstream is mechanically right and semantically empty.

**And attaching a real dataset breaks D12 as written.**
For causal LM the labels are the inputs shifted by one, so the labels *are* the raw text.
Only the last stage computes the loss, and under D12 the submitter is pinned to the *first* k
layers.
So D12 protects the submitter's data from activation reconstruction while handing the same data
to the last stage in plaintext.
The comment at `trainer.py:485` claiming "the submitter's raw data stays put" is true only
because `CORPUS` is public.

## 5. G > 1 produces plans that cannot run or be assembled [verified]

The solver emits `n_groups = len(peers) // stages_per_group` with no warning.
Four Tier 1 machines and a small model give four groups of one stage.
Nothing all-reduces - DiLoCo is specified in D6 and unbuilt - so the groups train the same
hardcoded corpus and diverge into four adapters.
`merge()` then refuses them: *"layer 0 is in shards from both lab0 and lab1; one set of weights
would silently win"*.
`GET /jobs/{id}/adapter` 409s forever and `freeze_checkpoint` returns -1, so the job cannot be
recovered either.

One line (`max_groups=1`) holds this shut until DiLoCo exists.

## 6. `SUPPORTED_MODEL_TYPES` is an assertion, not a test

Of the 15 real entries: 4 have been run, 3 crash, 2 are **silently wrong**, 3 are mis-sized, and
one matches no model that exists.

| | models | failure |
|---|---|---|
| run | llama, qwen2, qwen3, mixtral | - |
| crash | gemma3_text, phi3, deepseek_v2/v3 | dual-RoPE dict; fused `qkv_proj`; MLA has no `v_proj` |
| **silently wrong** | gemma2, cohere | post-`lm_head` transforms dropped |
| mis-sized | starcoder2, qwen2_moe, qwen3_moe | non-gated MLP counted as gated; shared experts uncounted |
| dead | `smollm` | no model emits it |

The silent cases are the dangerous ones.
`run_epilogue` does `norm = getattr(model.model, "norm", None)` and skips the final norm when it
is absent, and stops at `model.lm_head(hidden)` - so Gemma 2's `final_logit_softcapping` and
Cohere's `logit_scale` never apply.
Those runs produce a plausible loss curve and are not training that model.
It is the one place in this codebase where a wrong architecture does not fail loudly.

`LORA_TARGETS = ("q_proj", "v_proj")` is hardcoded and reached by literal attribute name, so
Phi-3 raises `AttributeError` *after* the model is fully resident on the GPU.

Spike 7 is already the right shape of test - build tiny from config, run profile, split, LoRA,
boundary, epilogue, backward, no downloads.
Running it once per entry would have caught all ten.

## 7. Anyone on the network can do anything

There are no credentials on any of the 22 `/api/v1` routes, and the data plane binds `0.0.0.0`
and accepts whoever connects first.
The rate limiter and `trusted_peers` allowlist exist but are wired only to the superseded
inference surface.

Register as Tier 1 and receive other students' activations; re-register an existing `node_id` and
have peers dial you instead, which is a full MITM on the activation stream; fabricate link
throughput to steer the topology; evict any worker; download any adapter; forge progress events,
which multiply straight into credits; submit unlimited jobs.
`POST /jobs/{id}/adapter` reads the whole body before checking the size cap.

An enrolment secret plus a per-node token bound to `node_id` closes eight of the ten.

## 8. Full fine-tuning costs 8-32x memory and breaks D2's ownership model

Unfrozen, a parameter costs 16 bytes at bf16-mixed against 2 for a frozen base, and 32x a
QLoRA nf4 base - which full training forbids outright.
Qwen3-4B needs **64 GB** of state, or 24 GB with 8-bit Adam and no fp32 master.
The measured pool has 23.9 GB.
It then pays twice, because a deeper pipeline raises `in_flight = P - i` and the solver walks to
`len(peers)` and raises.

Worse than the arithmetic: D2 is a trust decision, not a performance one.
A frozen base means the submitter owns the artefact, verification can recompute against a public
checkpoint, the model cache is shareable, and warm standbys can pre-page.
Full training breaks all four - the trained weights live in VRAM on classmates' machines,
checkpoints go from 1.86 MB to 8 GB, and D14 verification would require being handed the very
weights it is meant to check.

**The middle path is DoRA, or LoRA on all-linear targets, or LoRA plus trainable norms.**
More capacity than rank-8 q/v, a small owned artefact, frozen base, D2 unchanged.
It should be tried before full fine-tuning is attempted.

## 9. Pre-training is the lowest value per unit effort

Derived from the real run rather than a datasheet: 239 tokens/s per GPU on a 4B model, about
4 TFLOPS sustained, under 10% MFU.
A 1B model at Chinchilla-optimal 20B tokens is 1.2e20 FLOPs: **3.5 days on 100 GPUs, 317 days on
three**.
D2's own estimate survives contact with the measurement, which is a good sign for the estimate.

The thing to be honest about is not the compute.
A 1B model trained on a departmental corpus for a week will be worse at everything than a 4B
open-weights model a student can LoRA on the same pool in an hour.

## 10. Operational gaps

- ~~**No logging on the training path at all.**~~ Fixed (#15). `daemon/utils/logging.py` gives
  every module a logger whose events carry fields rather than sentences, and `dscp.audit` carries
  the lifecycle and settlement trail: every job state change, every credit entry with its node,
  FLOPs and verification status. A job's row in the store is overwritten on each transition, so
  the audit channel is the only record of *how* a job reached the state it is in. Point
  `--log-file` at a path and it is JSON lines on disk whatever the console format is.
- ~~**`/health` is a hardcoded 200.**~~ Fixed (#15). `GET /api/v1/health` pings the store's file
  and asks whether the dispatcher is completing passes, and answers **503** when either is
  broken. `scripts/ops/orchestrator.py` serves the same check at `/health`, which is the path
  `pool.sh` and every other `curl -f` already use.
- ~~**No metrics on `/api/v1`.**~~ Fixed (#15). `GET /api/v1/metrics` and
  `/api/v1/metrics/prometheus`: jobs by state, queue depth, restarts, workers by tier and by D13
  health, dispatcher ticks and wedged-ness, and settled credit per node.
- **Torch is not pinned**, contradicting D14's premise. `provision` runs `pip install torch` with
  no version and early-returns if any torch imports, so two machines provisioned a month apart
  silently run different builds. DEPLOYMENT.md asserts the opposite and explains why it matters.
- **No cancellation anywhere.** No `DELETE /jobs/{id}`, no abort on the assignment poll, and
  `launch_trainer` spawns a child with no `Drop` guard - so killing the supervisor orphans a
  trainer holding several GB of VRAM.
- **The worker exits after one job.** No loop, no systemd unit, no `Restart=always`. A department
  pool goes idle after one job per machine.
- **No release signature.** D4 says the binary is signed. It ships `SHA256SUMS` and no signature.
- **No protocol version anywhere**, and the failure mode is named in the code: if `microbatches`
  ever fails to deserialise it defaults to 1, and two stages that disagree wait forever.
- **No locking.** `JobQueue`, `WorkerRegistry` and `JobProgress` are plain mutable objects
  mutated from both the request threadpool and the dispatcher thread.
- **A data-plane partition hangs indefinitely.** `dial()` clears the socket timeout after
  connect, so a blackhole gives `tcp_retries2` or forever, while the heartbeat keeps the node
  reading healthy.
- **No frame checksum.** A corrupt-but-well-formed tensor deserialises cleanly into wrong
  gradients, and D14's tolerance module - built and calibrated in Spike 8 - has no production
  caller.

## 11. Dead weight

Zero production callers: `daemon/execution/checkpoint.py`, `execution/sandbox.py`,
`models/registry.py`, `scheduler/fault.py` (kept alive only by its own test).

`daemon/accounting/ledger.py` computes `gpu_seconds * price_per_gpu_second`, **exactly what D14
rejects**, and is still served live at `GET /credits`. Two credit systems in two different units
in one process.

`daemon/cli.py` is 1419 lines and makes **zero** `/api/v1` calls - there is no command-line path
to the training system at all.

`docs/reference/API.md` documents 56 inference endpoints and none of the 22 the worker and
dashboard actually use.

## 12. Test coverage is lopsided

981 test functions, and the one file that computes gradients has none.
`worker/trainer.py` is 756 lines with zero tests, and `worker/` is neither copied into the test
image nor mounted by `test.sh`, so a test could not run there if one existed.
`worker/src/` is 1446 lines of Rust with three tests covering one boolean.
The `gpu` extra is never installed, so the whole ML path is uncovered.
`dashboard/` has no test runner at all.

Meanwhile `tests/integration/test_api.py` holds 444 tests - 45% of the suite - for the superseded
inference surface.

---

# Part 2: what the prior art says, judged against our own numbers

Every verdict below is against the three-GPU run, not against generic advice.

**The load-bearing derivation.** A middle stage moves 20.97 MB each way per step.
At the measured 55 MB/s that is 0.76 s against a 5.36 s step - 14% serialized, ~7% with the
duplex `Channel` overlapping.
At Spike 1's *worst* Wi-Fi link (9.8 MB/s) the same traffic is 4.3 s - **80%**.

**DSCP is compute-bound on a good LAN and communication-bound on a bad Wi-Fi link, and the gap
between those regimes is 5.5x.** Almost every verdict follows from that.

## 13. Gradient checkpointing, with two corrections to the obvious version

Checkpointing stores each block's input (`hidden x compute_bytes` = 5,120 B/token) instead of the
166,912 B/token the planner charges - a **32.6x cut**.
node-c's middle stage goes from 3.08 GB of activations to about 180 MB, and `batch 2 x seq 2048`
goes from an impossible 12.3 GB to ~1.06 GB.

Two things the literature will mislead you about:

- **It costs ~50% here, not the usual ~33%.** With a frozen base, autograd computes grad-input
  and not grad-weight, so backward is ~1x forward rather than 2x. A step is ~2x forward, so
  adding a recompute forward is half again, not a third.
- **`use_reentrant=False` is mandatory.** Stage 0 builds its input from a frozen embedding, so
  `x.requires_grad` is False while the LoRA params inside the block do require grad. The reentrant
  checkpoint silently returns `requires_grad=False` outputs in exactly that configuration - the
  most-reported PEFT-plus-checkpointing bug there is. Stages 1+ already call `requires_grad_(True)`
  on the received activation, so a reentrant implementation would fail **on stage 0 only**, which
  is the worst way to find out.

**Better still, checkpoint only the MLP.** Of the fitted `6*hidden + 7*inter` elements per token
per layer, `7*inter` is **82%** and lives in the MLP. Recomputing only that recovers most of the
memory for a fraction of the FLOPs. That is Megatron's selective recomputation, derived from our
own coefficients.

**And a consequence for D6.** Checkpointing attacks exactly the `in_flight = P - i` multiplier.
Once the per-microbatch cost drops 30x, the *memory* argument for shallow pipelines largely
dissolves. The *bandwidth* argument from Spike 1 does not. D6 should be restated on bandwidth
grounds alone.

## 14. What is not worth doing, and why

- **Paged optimizers, 8-bit optimizers, optimizer CPU offload: no.** All three exist to shrink
  optimizer state. Ours is **23.6 MB** - LoRA rank 8 on q/v is 2.95M params. ZeRO-Offload's own
  numbers show a measured 14x step-time cost. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  instead: it attacks allocator fragmentation, which is the real OOM mechanism on cards we share
  with other people's work.
- **Installing FlashAttention: actively harmful.** We already get FA-class kernels through SDPA,
  which is why the fitted coefficients show no attention-score term. `flash-attn` 2.x **does not
  build for sm_120**, and node-c is a 5070. The free win is to pass `attn_implementation="sdpa"`
  explicitly and fail loudly if it is unavailable - the entire memory model is fitted to a default
  that `transformers>=4.40.0` does not pin.
- **Sequence / context parallelism: no.** Ring attention moves K/V per layer per step: ~400-600 MB
  per microbatch against pipeline parallelism's ~21 MB per boundary, 20-30x more traffic. It
  solves the long-context problem that gradient checkpointing solves, at 20-30x the network cost.
- **Zero-bubble pipeline schedules: no.** ZB-H1/H2 work by deferring the weight-gradient pass into
  idle time. A frozen base has almost no weight-gradient work to defer.
- **Compression: build the hook, leave it off.** 7-14% of step time on the LAN. But 80% on the
  worst measured Wi-Fi link, so it is insurance against the 5.5x spread rather than an
  optimization. Use TAH-Quant's shape, not AQ-SGD's - AQ-SGD needs a full-precision activation
  buffer per training example, which is infeasible single-epoch.

## 15. Restart-with-replacement is the industry baseline, not a deficit

TorchElastic, DeepSpeed, Ray Train and Determined all restart the whole job.
TorchElastic's own docs: *"On failures or membership changes ALL surviving workers are killed
immediately."* DeepSpeed's elasticity is a batch-size calculator and refuses model parallelism
outright.

Only four systems are genuinely elastic mid-run, and two of them point straight at us:

- **TorchFT** shipped our exact G x P topology and deliberately did **not** make the pipeline
  fault-tolerant. PP lives *inside* a replica group; a stage death restarts that group while the
  other G-1 keep training. Measured on 300 L40S: **82.3% step efficiency at a failure every
  60 seconds**, over 1100 failures, with no checkpoints - a recovering group pulls weights
  peer-to-peer in 0.56 s.
- **Petals** beats restart *using our exact ownership model*. On a backward failure the client
  re-runs the forward for **just that span** against a replacement. Measured at 1% request
  failure: **3.38 steps/s with replay against 0.18 with restart - 19x.** Our Petals-style split
  already provides the hard part, because nothing trained lives on the worker. This is the highest
  value-per-line item in the whole report.

**Nobody has demonstrated live pipeline re-stitching at our bandwidth.** ReCycle, Oobleck and
Gemini were all measured on interconnects 450-1400x faster. SWARM trains at ~500 Mb/s by making
membership redundant, not by repairing pipelines.

## 16. Churn is the design driver, not hardware failure

At 20 nodes over 6 hours, hardware failure is a **1-10%** event.
Enterprise desktop-grid availability intervals are under 3 hours on weekdays, which at 20 nodes is
**a departure roughly every 9 minutes**.
And BOINC's 330k-host study puts mean host on-fraction at 0.81, so requiring 20 simultaneously is
`0.81^20` = **1.5%** - which is D16's gang-scheduling argument in one number.

**This also gives D13 a better justification than the one written down.** Only **21%** of
volunteer hosts have memoryless availability; the rest are strongly hour-of-day dependent. A fixed
threshold tuned to a mean is wrong at 9am and wrong at 2am in opposite directions. That is why
phi-accrual, not "it detects faster".

## 17. Things not in the repo at all

- **LoRA on q/v at rank 8 will produce weak adapters.** QLoRA's own conclusion is that LoRA on
  *all* linear layers is required to match full fine-tuning, and that adapter count matters more
  than rank. The machinery is correct and the result will underperform - which, once a real
  dataset lands, becomes the reason students say it does not work.
- **No LR schedule, no warmup, no gradient clipping, no LoRA dropout.** Invisible against a
  hardcoded corpus, not invisible at `lr=1e-3` on real data.
- **Nothing evaluates the adapter.** No held-out split, no metric, no eval endpoint. A pool that
  cannot tell a user whether their fine-tune worked will not get a second job.
- **mLoRA is the strongest unexploited structural fit.** Running several students' adapters
  through one pipeline over one shared frozen base means microbatches from *different jobs* fill
  the bubble, because different adapters never synchronise gradients. Measured: **zero pipeline
  bubble, 75% higher throughput.** Our ownership split is exactly its precondition, and a
  department is exactly its workload.
- **TOPLOC makes D14 buildable.** Instead of computing every microbatch twice, commit to the top-k
  of a hidden-state tensor and spot-check sampled batches: **~1% throughput cost**, and because
  the worker cannot know which batches get checked, honesty is incentivised on all of them. Our
  boundary tensors are already the right object, and Spike 8 already calibrated the tolerance.
- **cu130 is 275 MiB smaller than cu128** for the same torch. `torch_index()` should prefer it.

## 18. Packaging, from systems that ship to non-experts

- **The Windows Service plan is probably wrong.** `DISTRIBUTION_STRATEGY.md` says the Windows
  worker registers a Service. CUDA cannot run in Session 0 under WDDM, and TCC mode is unavailable
  on GeForce - which is the entire Tier 2 pool. Ollama and Syncthing independently chose a
  per-user logon task instead.
- **The runtime fetch must be atomic and resumable.** LTX-Desktop's release counts show roughly
  **a quarter of users who start the runtime download never fetch its second part**, and
  llama.cpp loses about a third at its separate `cudart` zip. Our own node-b download stalled
  twice and stopped at 6.3 GB of 8.06. Never a link in a README.
- **A release signature costs nothing.** Syncthing compiles its signing public key into the
  binary and verifies any upgrade against it before applying. That closes the "no signature" gap
  with no CA and no money. Paying for an EV certificate to dodge SmartScreen has not worked since
  2024, by Microsoft's own statement.
- **Petals is unmaintained** - last commit August 2024 - and `PRIOR_ART.md` treats it as live.

---

# Part 3: gradient checkpointing, built and measured

Both research passes put this first. It is built, off by default, and measured.

`run_layers(..., recompute=True)` wraps each block in `torch.utils.checkpoint.checkpoint`.
`gradient_checkpointing` is a job field, planned against, persisted, and carried in the
assignment - the same route `batch` and `microbatches` take, and for the same reason: a stage that
disagrees with the plan about its own memory is a stage the plan cannot size.

Qwen3-4B bf16, 36 layers, one stage, batch 2 x seq 256, m=4, on the RTX 5070:

| | without | with |
|---|---|---|
| planner | 11.47 GB | 8.49 GB |
| **measured peak** | **11509 MB** | **9228 MB** |
| per step | 754 ms | 1001 ms |
| first loss | 1.000875 | 1.000875 |

**2281 MB saved, 19.8%, for 32.8% more time.**

Both predicted figures were wrong, in opposite directions, and the measurement is what the
planner now uses.

- **Memory.** Theory says a recomputing block keeps its input alone - `hidden * compute_bytes`, a
  32x cut, 2981 MB saved. It saved 2281. About **a quarter of the stored activation survives**,
  in the transient recompute of the block being backpropagated, in what the non-reentrant
  checkpoint saves anyway, and in fragmentation. `RECOMPUTE_KEPT = 0.26` is fitted to that one
  point, and the planner now predicts 9236 MB against 9228 measured - 0.09%.
- **Time.** The frozen-base argument says backward is one forward, so a step is two and adding a
  recompute forward costs 50%. It cost 33%, which says backward here is nearer two forwards than
  one: grad-input still flows through every frozen matmul, and every layer carries LoRA
  parameters whose weight gradients are real work.

The first loss is identical to the digit, which is the evidence that recomputation changed the
schedule and not the arithmetic.

`use_reentrant=False` is load-bearing rather than stylistic, and the failure it avoids is silent.
Stage 0 builds its input from a frozen embedding, so `hidden.requires_grad` is False while the
LoRA parameters inside the block do require grad, and the reentrant implementation returns
`requires_grad=False` outputs in exactly that case.
Stages after the first call `requires_grad_(True)` on what they receive, so the reentrant version
would break **the first stage only** - and produce an adapter of untouched zeros rather than an
error.

**Still on the table, and cheaper:** of the fitted `6*hidden + 7*intermediate` elements, the
`7*intermediate` term is 82% and lives entirely in the MLP.
Recomputing only the MLP should recover most of this memory for a fraction of the 33%.
