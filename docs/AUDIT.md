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

- **No logging on the training path at all.** Zero `logger.` calls across the orchestrator,
  scheduler, store, accounting and adapter modules, and one swallowed `print`. A job being
  rejected, failed, recovered or settled leaves no trace. There is no audit trail for credit
  settlement, which is the one thing a shared department resource is eventually asked for.
- **`/health` is a hardcoded 200.** It checks neither the store nor the dispatcher thread, so a
  wedged dispatcher and a healthy process are indistinguishable.
- **No metrics on `/api/v1`.** The 28 Prometheus gauges cover inference only.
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
