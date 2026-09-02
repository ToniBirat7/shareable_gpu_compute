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
- ~~**No release signature.**~~ Fixed (#28). See 10g.
- **No protocol version anywhere**, and the failure mode is named in the code: if `microbatches`
  ever fails to deserialise it defaults to 1, and two stages that disagree wait forever.
- ~~**No locking.**~~ Fixed (#18). One reentrant lock, created by `WorkerRegistry` and taken
  from it by the `JobQueue` and the `Dispatcher` built on it, applied through the `@guarded`
  decorator in `daemon/utils/locking.py` to every public method of both classes plus
  `Dispatcher.tick`, `assignments_for_plan` and the API's `_job_json`. One lock rather than one
  per class because the interesting operations span objects: a dispatcher pass reads liveness,
  decides, and mutates a job, and per-object locks would make that three individually-consistent
  steps adding up to nothing. The race is reproduced by a test that fails without it, with the
  symptom it has in production: `KeyError: lab0 holds no stage of this job`, which the endpoint
  answers as a 409 to a worker that legitimately holds that stage.
  `POST /jobs/{id}/adapter` now caps the body **while reading** rather than after buffering it.
- ~~**A data-plane partition hangs indefinitely.**~~ Fixed (#17). `wire.harden()` sets
  `SO_KEEPALIVE` (30 s idle, 10 s interval, 3 probes) and `TCP_USER_TIMEOUT` at 60 s, applied in
  both `listen_once` and `dial`. Deliberately **not** a socket timeout: a data deadline short
  enough to catch a partition is short enough to kill a cold start, and did once. The
  distinction the application cannot make - silent because busy versus silent because gone - is
  one the kernel can, because a peer's TCP stack answers probes while its Python is still
  importing torch. Every option is set individually and every failure ignored: these are Linux
  names and this runs on whatever a student has.
- ~~**No frame checksum.**~~ Fixed (#17). The header is `!QBI` - length, kind, and a CRC-32
  over **the kind byte and the payload**. The kind is covered because it decides which decoder
  the payload reaches, so a flipped bit there is not a harmless corruption. The length cannot
  be: it has to be trusted to know how much to read, and a corrupt one desynchronises the stream,
  which the next frame's checksum catches. Measured at 0.86 ms on a real 4.19 MB activation
  against 158 ms to put the same bytes on the fastest link Spike 1 found - half a percent.
  A NaN/Inf check after decoding is not this check and does not replace it: a flipped mantissa
  bit yields a finite wrong number, and a diverging run legitimately produces an Inf.
  D14's tolerance module still has no production caller, which is #33.

## 10b. Architecture support, as of 2026-08-30

**Fixed (#22, #21).** `SUPPORTED_MODEL_TYPES` was 15 entries of which four had
ever been run. `tests/unit/test_architectures.py` now builds every entry tiny from
`AutoConfig.for_model` - no downloads - and requires the split path to reproduce
the model's **own forward**. That check is differential rather than a checklist,
so it catches tail transforms nobody wrote down, including the next one a
transformers release adds.

What it found and what changed:

| | was | now |
|---|---|---|
| gemma2 | `final_logit_softcapping` skipped, silently | applied; the harness fails without it |
| cohere | `logit_scale` skipped - Command-R's is 0.0625, so the loss ran at 16x temperature | applied |
| gemma3_text | crashed: rotary is per attention type | per-layer rotary **and** per-layer masks; it interleaves sliding and full attention and needs both |
| phi3 | `apply_lora` raised on the fused `qkv_proj` | targets discovered by module type |
| starcoder2 | non-gated MLP charged as gated: 26% over on the whole layer | `NON_GATED_MLP` table, verified against the real module |
| qwen2_moe, qwen3_moe | shared experts and `decoder_sparse_step` uncounted: 29% under | both counted |
| smollm | dead - no model emits this `model_type` | removed |
| deepseek_v2, deepseek_v3 | accepted, mis-sized, wrong split | **removed** - see below |

Every remaining entry sizes to within **2%** of the real module, and the harness
holds it there.

**DeepSeek was removed rather than fixed.** Multi-head Latent Attention is a
different mechanism, not a variation: q and k split into `qk_nope_head_dim` plus
`qk_rope_head_dim`, v has its own `v_head_dim`, and the KV path compresses
through `kv_lora_rank`. The profiler models none of it, and the harness cannot
build one at toy scale to measure how wrong. Per D19, refusing an architecture we
cannot size beats a plausible loss curve on a bad split. Restoring it is real
work on the profiler, not a config entry.

**The one place a wrong architecture stayed quiet is gone.**
`getattr(model.model, "norm", None)` turned *"this architecture nests its norm
elsewhere"* into *"train without the final norm"*. `find_final_norm` now
discovers it and raises `EpilogueError` when it cannot, which is what D19 asks
for.

**The kernel the model rests on is pinned (#26).** The coefficients have no
attention-score term, which is only true of a kernel that never materialises the
`seq x seq` matrix - a *default* of SDPA, not a contract, with `transformers`
declared `>=4.40.0` and no upper bound. `load_stage` now asks for
`attn_implementation="sdpa"` on both load paths and **checks it got it**,
refusing to run otherwise, because eager attention costs memory quadratic in
sequence length that nothing charges for. The harness proves all 15 architectures
accept it. Not flash-attn: it does not build for sm_120, and node-c is an
RTX 5070.

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set by both the supervisor
and the trainer. Fragmentation rather than exhaustion is what OOMs a card shared
with somebody else's work - the failure is no free *contiguous* block - and both
node-a and node-c were shared during the three-GPU run.

**The memory model was refitted on a live GPU (Spike 9, 2026-08-31)**, and the
prediction I wrote here was wrong in both magnitude and sign. It said the
planner would understate a stage; it overstated the per-layer term by 22% and
understated the *whole stage* by 24%, for reasons that had nothing to do with
all-linear LoRA.

Three errors, found by sweeping layers and tokens together and taking the mixed
difference - which removes weights, logits, the optimiser and fragmentation,
because none of them depends on both axes:

| | was | is | why |
|---|---|---|---|
| activation term | `6*hidden + 7*inter` | `7*attn_width + 5*inter` | fitted on two models that both have `heads*head_dim == hidden`; Qwen3-4B's attention is 1.6x wider and was underpredicted by 14.3% |
| embedding | charged at nf4 | charged at compute precision | bitsandbytes replaces `nn.Linear` only, so a 194 MB charge was 778 MB of card |
| logits | `vocab * cb * 2` | `vocab * (2*cb + 8)` | measured 11.9, 11.5 and 11.8 bytes per vocab entry against the 4 charged - the biggest tensor in the run, under-modelled 3x |
| `RECOMPUTE_KEPT` | 0.26 | 0.05 | the 0.26 divided a *total peak* saving by a *claimed activation term*; theory said 0.037 and measurement says 0.038 |
| `RESERVED_VRAM_GB` | 0.5 | 0.7 | 595 MB is the least that leaves none of 13 measured peaks underpredicted |

Validated against 13 peaks across three architectures, and then against a real
two-stage pipeline: **+12.0% and +1.5%**, both over. Cross-validated against the
older RTX 5070 bfloat16 q/v measurements, which it reproduces within 1%.

The `RECOMPUTE_KEPT` correction is the one worth reading twice. The old comment
concluded that theory was wrong by 8.4x and set a conservative constant on that
basis. Theory was right; the measurement had divided two different quantities.

## 10c. There is a dataset now (#19, #20)

**Fixed.** `grep -rn "dataset" daemon/` used to return zero hits, and every job
ever run trained on three hardcoded sentences. The loss curve that produced was a
correctness signal - real proof three machines compute what one process would -
and never a learning signal.

`daemon/data/corpus.py` is packing, shuffling, sharding, splitting and loss
masking, all arithmetic over lists of integers and all tested in the fast image.
`daemon/data/source.py` is the two sources and the record formats.
The tokeniser-facing code between them has nothing in it but I/O.

What each piece is for, since none of it is decorative:

| | why |
|---|---|
| EOS between documents | a stream with no boundaries teaches the model that documents run into each other |
| drop the trailing window | padding would need an attention mask through every stage boundary |
| `IGNORE_INDEX` on the prompt | training a model to predict its own prompt teaches it to write prompts |
| tokenise prompt and completion separately | a tokeniser merges the characters at the seam, so an offset-computed boundary lands inside a token |
| hold out by hash | by position, every example changes sides when a document is added, and the number stops being comparable |
| shard by position | no message says which group got what, so two groups cannot be handed the same window |
| seeded permutation | a resumed run, or one taken over by a replacement, must reproduce the original order |
| content-hash ids | `file:<id>` cannot come to mean different bytes later |

**Only the first stage reads data.** That fell out of #20: the labels now travel
with the activation, so the last stage no longer recomputes the same batches. It
is the reason dataset delivery is one machine's problem rather than two, and the
machine is the one the submitter's own node holds.

**Still open here:** nothing evaluates the held-out set yet (#24). The split is
produced and reported and then not scored, which is half of a thing rather than a
thing. `hf:` streaming needs the `datasets` package from the `gpu` extra; the
`file:` path needs nothing beyond the stdlib, deliberately, because a lab machine
behind a proxy has to be able to train.

## 10d. G>1 produces an artefact now (#12)

**Fixed 2026-08-31, and v0.2.0 closes with it.** A job split into more than one
data-parallel group could not produce an adapter *or* be recovered: `merge()`
saw every group's shards for the same layers and refused, so
`GET /jobs/{id}/adapter` answered 409 forever and `freeze_checkpoint` returned
-1, which is what `_recover` requires.

The artefact is now assembled from one group, group 0 by preference so the bytes
are reproducible, and the others are **reported** - on the job, on the dashboard,
and in `dscp.audit` with the redundant machines named. Silently wasting half a
pool is a different bug from silently producing an unassemblable plan, but it is
still a silent one.

The waste is real and is the accepted cost: clamping to one group would have
avoided it and broken D16's promise that volunteers get used once a job is
anchored, leaving lab machines idle instead. It disappears when DiLoCo (#31)
gives the second group something to do.

## 10e. The pool has credentials now (#27)

**Fixed 2026-08-31**, and it is the first issue of v0.4.0 rather than the last of
v0.3.0 because it is what makes the rest of that milestone mean anything.

Every row of #27's table is closed except the last. Three roles - a shared
enrolment secret that buys only the right to register, a per-node token bound to
the `node_id` it was minted for, and an operator token for the dashboard and CLI.
The binding is the substance: a token stolen from one laptop cannot heartbeat as
an anchor, forge `ready` events whose `tokens_per_step` multiplies into D14
credit, or upload over another stage's adapter shard.

Tokens are HMACs rather than rows. The salt is per process, so a restart rotates
every credential and workers re-register on their own; `DELETE /workers/{id}`
revokes immediately by bumping that node's epoch.

**The data plane too.** `srv.bind(("0.0.0.0", port))` with no check meant
whoever reached the port first was the upstream stage. The dialler now proves
which job and group it belongs to before a tensor is read, using a token derived
from fields both ends already hold - no extra wire field, no second channel.
Verified on real sockets: a peer with the wrong secret is refused with *"it is
not a stage of this job"*.

**Off unless configured, and `/health` reports which.** Turning it on silently
would lock every existing deployment out of its own orchestrator on upgrade.

**What it does not do, and these are real:** no TLS, so the activation stream is
authenticated at connect and then in the clear. No quota or rate limit on
`/api/v1`, so an enrolled node can still monopolise the pool - the one row of
the table left open. And enrolment is one shared secret, so a worker that leaves
with it can rejoin until it is rotated.

## 10f. A worker fetches its own weights (#30, D15)

**Fixed 2026-08-31.** `launch_trainer` errored with *"no weights at {}"* and the
fetch was entirely manual, so a job could be planned onto a machine with no way
to run it. D15's capped, LRU-evicted, visible cache did not exist at all.

Resumable now: partial files are `.part` and continued with a `Range` header,
which is what the three-GPU run needed when node-b stopped at 6.3 GB of 8.06 on
the office uplink. The digest is taken over the finished file rather than the
new part, because a resume is only correct if what is already there came from
the same revision - concatenating two produces a file of the right length that
loads and is wrong.

**The hashes are not where the obvious answer says.**
`model.safetensors.index.json` has none; it is a tensor-to-shard map and a
`total_size`. The digests come from the Hub API's `lfs.sha256` and are stored in
a `manifest.json` beside the weights. The index is kept as an independent second
opinion on which shards must exist.

D15 has both limits it needs: a cap a person agrees to, and a 10% disk floor,
because a 40 GB cap on a machine with 12 GB free would honour the cap and fill
the disk. Eviction is by last **use**, and if an empty cache still would not fit,
nothing is deleted at all.

`dscp-worker doctor` reports disk, cap and per-model integrity - and a model
with no manifest reads **"present, unverified"** rather than "verified", because
every model on this pool arrived by hand and claiming a check that did not run is
the failure the probe exists to replace.

**Still open:** no relay (D8, #34), so thirty laptops still pull from the Hub
independently unless `DSCP_MODEL_MIRROR` points them somewhere closer.

## 10g. The release is signed, and the runtime fetch is atomic (#28, D4)

**Done 2026-09-01.**

D4 said the binary was signed since the day it was written.
It was not.
`release.sh` produced `SHA256SUMS` and the installer checked it, which sounds
like the same thing and is not: that file is served from the same GitHub release
as the binary it describes, so whoever can replace one can replace the other.
It detects a truncated download.
It authenticates nothing.

An Ed25519 signature over `SHA256SUMS` now covers every asset by digest, and the
public key travels with the *code* rather than with the download - compiled into
`dscp-worker` and embedded in `install.sh`, both written by
`release.sh keygen` in one step so they cannot drift.

The distinction the tests are built around: **swapping the binary is caught by
the checksum; swapping the binary *and* the checksum together is caught only by
the signature.** That second case is the realistic one, and it is the case the
old code passed cleanly.

`DSCP_INSECURE=1` exists for the release published before any of this, and it
deliberately does not cover a signature that is present and wrong - every other
refusal is something absent, and that one is the only case where installing
anyway is precisely the wrong response.
The installer refuses rather than warning, because the old behaviour printed
"the binary was NOT verified" and carried on, into a pipe nobody reads.

Not a paid certificate, and not for lack of looking: Microsoft stated in 2024
that an EV certificate no longer bypasses SmartScreen; SmartScreen reputation
needs weeks and hundreds of installs from a wide audience that a department
rollout will never reach; Azure Artifact Signing needs three years of tax
history with no exception process.
SignPath Foundation is free for qualifying open source and is the upgrade path
if this goes public - on top of this, not instead of it.

**The runtime fetch is now one operation that cannot be half-completed.** It was
two: a bash script made the venv and `provision` filled it, so the documented
setup had a step a user could skip and the machine looked provisioned either
way. And `provision` pip-installed into the *live* runtime, so a network drop
part-way through left a directory importing some of what it needs.

It now builds at `runtime/.staging-<pid>`, proves itself there - pinned torch
version, imports, and a real matmul on the card, because `cuda.is_available()`
returning true is exactly what a wheel with no kernels for this architecture
also does - and only then renames into place.
Verified by breaking it on purpose: a provision pointed at a nonexistent wheel
index retried four times, failed, left no staging directory, and left a working
runtime still importing torch 2.13.0.

**Still open:** `upgrade` with no argument cannot work while the repository is
private, because GitHub answers an unauthenticated request for an invisible
repository with a 404 and this binary carries no token.
`DSCP_RELEASE_BASE` points it at a mirror instead, which is what a closed campus
network needs anyway; the signature still has to verify, so a mirror can
withhold an upgrade but cannot supply one.
And nothing yet upgrades a pool as a unit - the wire format is versioned by
deployment discipline, not by a handshake (#28 does not close the
"no protocol version anywhere" item above).

## 10h. A second group is data parallelism now (#31, D6)

**Done 2026-09-01.**

D6 made DiLoCo between groups the load-bearing idea and it was never built.

**What that cost was not what `#12` reports.** `corpus.shard()` splits the
corpus by group and the trainer calls it, so the groups never trained the same
data - a G=2 job trained group 0 on half the corpus, and `#12` ships group 0's
adapter. What the other group learned was discarded, not duplicated, and the
warning users saw said the opposite. Measured: one group 0.0929 held-out, two
unsynced groups **0.3154**.

With averaging every 10 steps, two groups reach 0.0876 and four reach 0.0703 -
monotone in the number of groups, which is D6's actual claim and the thing that
makes a second lab machine worth having.

**The paper's outer momentum did not survive contact.** DiLoCo uses Nesterov
momentum 0.9; here that measured consistently worse than plain averaging, and
the shipped default is now 0. Degradation is monotone in the momentum (0.0 ->
0.0876, 0.3 -> 0.0882, 0.6 -> 0.1141, 0.9 -> 0.1811), and plain averaging won at
every interval tried and at every run length including 400 outer steps - so the
first hypothesis, that our runs are too short for momentum to warm up, was
wrong. The likely reason is the workload: with a small corpus the groups
converge toward different optima, so the pseudo-gradient is dominated by
disagreement rather than by consistent progress, and momentum accumulates the
disagreement. DiLoCo was measured on LLM pre-training, where nothing overfits.

**The design decision that is easy to get wrong.** `topology._assign_layers`
runs once per group against each machine's own free VRAM, so two groups on
unlike hardware split the model in different places - 24 GB and 20 GB anchors
give `[0,23)` against `[0,21)`. Averaging by stage index would pair layer 23
with layer 21 and produce a file that loads, trains onward, and is not the model
anyone asked for. The average is by PEFT parameter name, which carries the
layer.

**Still open.** The evidence is one synthetic linear problem, not a language
model, and it has not run on more than one GPU. A real multi-GPU run should
confirm both the group scaling and the momentum finding before either is treated
as settled. #32 is what makes a group's *failure* survivable; today a group that
dies still fails the job.

## 10i. The group is the failure domain now (#32)

**Done 2026-09-01.**

A stage that dies takes its own data-parallel group down and nothing else. The
other groups keep training, keep their machines, keep their step counts and
keep their shards; the broken group is replaced on spare capacity and rejoins at
the next outer sync.

This is TorchFT's design, and the reason it is reachable here is #31: **groups
exchange adapters, not activations.** A replacement group has no peer waiting on
a tensor from the one it replaced - it only has to be present at the next
barrier, and the barrier already closes over whoever arrived once its deadline
passes. Meta measured 82.3% step efficiency at a failure every 60 seconds over
1100 failures on this topology.

Three things gate it, and each is a real condition rather than a technicality:

- **Outer sync must have completed at least once.** The global weights are what
  a replacement starts from. Without them it would begin at the base model and
  drag the average back toward it at the next step, so before the first sync the
  whole-job restart is the honest answer.
- **Some group must be healthy.** Replacing the only group is a whole-job
  restart under another name, and that path already does it correctly.
- **The replacement must be different machines.** Otherwise the interval since
  the last sync is lost again, and again.

Two smaller changes follow from it. A completed outer sync now counts as a
checkpoint, so a job that has synced is recoverable even when no stage has
uploaded an adapter checkpoint of its own - which is the common case early on,
since `checkpoint_every` and the sync interval are both 20 steps and the sync
writes first. And `/jobs/{id}/resume` hands back the global weights when they
are newer than the frozen checkpoint, because that is the state the surviving
groups went on training from.

**A replacement group may have a different number of stages and a different
layer split from the one it replaced.** That is deliberate and it is the payoff
for averaging by parameter name rather than by stage index: a group has to come
back on whatever is spare, not only on machines shaped like the ones that died.

### Not built, and why

**Petals' per-span replay** - re-running the forward for one span against a
replacement instead of restarting - is the other idea in #32, and its measured
value is the highest in the whole audit (3.38 steps/s against 0.18 with restart,
19x at 1% request failure). It is a different mechanism from this one: intra-
group, mid-step, and it needs a standby that already holds the span's layers. It
deserves its own issue rather than being half-done inside this one.

**Live pipeline re-stitching stays out**, as #32 asks. ReCycle, Oobleck and
Gemini all achieve it and all were measured on interconnects 450 to 1400 times
faster than ours; nobody has shown it at ~500 Mb/s. SWARM trains at that
bandwidth by making membership redundant rather than by repairing pipelines,
which is the approach taken here.

**No periodic rebalancing.** SWARM's 32-hour preemption trace shows a pipeline
drifting to 45% of optimal within a day without it. D17 makes a placed topology
immutable, so a long run here will drift the same way: every replacement is
placed against the pool as it is at that moment, and nothing ever revisits an
arrangement that was good when it was made. This is a known limitation of D17 on
long runs rather than something #32 introduced, and it has not been measured on
this pool - our runs are hours, not days.

## 10j. A campus mirror for model weights (#34 in part, D8)

**Done 2026-09-01, and it is one third of #34.**

Thirty laptops fine-tuning the same 8B model each pulled the same ~5 GB from
huggingface.co over the same campus uplink: 150 GB of identical bytes to fetch
one model. `DSCP_MODEL_MIRROR` existed and pointed at nothing. Now the
orchestrator serves it.

Two paths, shaped like the Hub's, so `daemon/models/fetch.py` needed no new code
path and the mirror needed no protocol of its own -
`DSCP_MODEL_MIRROR=http://orchestrator:8000/mirror` is the entire change on a
worker.

**The orchestrator serves this rather than a peer**, and that is D8's absence
showing. A worker that already holds the weights is the better source at scale,
but the measured pool is not fully connected - node-a cannot dial node-b at all,
node-c cannot dial anyone - so a peer-to-peer mirror reaches whoever happens to
be dialable. The orchestrator is the one host every worker demonstrably reaches,
because it handed out the assignment. The relay does not become unnecessary; it
becomes an optimisation over a path that already works.

**The mirror is trusted for nothing.** The worker checks every file against the
sha256 in the manifest, so a mirror can withhold a model but cannot substitute
one - the property `DSCP_RELEASE_BASE` has in #28. It matters more here, because
"an operator put the wrong weights in the cache" is a likelier accident than an
attack.

A cold model is **503 with Retry-After**, not 404, and the fetcher waits: 404
would fail a job over a model that is on its way. Warming deliberately -
`python -m daemon.models.mirror warm <repo>` - makes the cold path rare, and a
pre-seeded directory is the whole story on a network with no route to the Hub.

**One bug worth recording**, because it was found by a test that timed out
rather than failed. The mirror is itself a client of the Hub, and it was reading
`DSCP_MODEL_MIRROR` to decide where to look - so it asked *itself* for anything
it did not have. On an orchestrator host where an operator set that variable
once for everything, the first request for an uncached model hangs until it
times out. The mirror's upstream is now its own variable.

**Also fixed:** `make_room`'s disk floor was a default argument, so it was bound
at import and could not be changed by anything afterwards. That made the floor
untestable except against whatever the developer's disk had free - and on a
machine above 90% full, every model-fetch test failed with a message about
gigabytes while trying to fetch four kilobytes.

### The two thirds of #34 still open

**D8's relay itself.** The tensor data plane still has no relay, so a pool
without at least one machine everybody can dial cannot form a pipeline at all.
That is the part D8 actually decided - headscale plus a DERP relay on a
university VPS - and it is a deployment and an adoption, not code to hand-roll;
D8 rejected hand-rolled STUN/TURN explicitly.

**Per-port reachability** was the other, and it is done - see 10k below.

## 10k. Reachability is per port now (#34 in part)

**Done 2026-09-01.**

`node-b -> node-a` works on 47600 and nowhere else. A boundary `j` binds
`base + j`, so that pair is usable at boundary 0 and dead at boundary 1 - which
a pair-level model cannot express. The link was therefore deliberately not
recorded at all, and a link that works was thrown away to avoid a plan that
hangs on connect.

Three states, and the third is what keeps every existing pool behaving exactly
as it did:

| | meaning |
|---|---|
| recorded **open** | usable |
| recorded **closed** | not usable |
| **never tried** | assumed usable |

The third is not laziness. Absence of a measurement has never been treated as
evidence anywhere else in this scheduler - `unmeasured_pairs` and
`has_unmeasured_links` both exist to say "unknown, not zero" - and doing it here
would re-plan every deployment that has not probed a port. It is also why
`record_port` stores **both** answers: "open on 47600" alone constrains nothing,
because nobody tried 47601. Only a blocked result can rule a boundary out.

Two places read this and they have to agree. The planner asks whether *either*
end could answer a boundary (`boundary_is_workable`); `_link_owners` picks which
one does. An order the planner accepted because one end could answer, handed to
an owner-picker that chose the other, is a stage hanging on connect - so both
call `carries()`.

A blocked port outranks every other term in the ordering, including D16's tier
preference. That preference exists to *predict* reachability; a measurement is
reachability observed, so it wins where the two disagree - and only ever swaps
away from a port measured closed and toward one that is not.

**The test that matters** builds a case where bandwidth actively favours the
unusable arrangement, and asserts the old ordering really is unusable before
asserting the new one is not. The first version of it passed against both
models, because the greedy happened to avoid that adjacency anyway - a test that
would have reported this feature working if it had never been written.

## 10l. "Verified" can mean the arithmetic now (#33, D14)

**Done 2026-09-01, and the loop has one link missing - stated at the end.**

D14 meters *verified* work. What `corroborated_steps` checked was whether a
stage's step count matched its group's median, which is a real check on a real
lie and not a check on any arithmetic; its own docstring said so. Meanwhile
`tolerance.py` had been built and calibrated across two GPU architectures since
Spike 8 and had **no caller at all**.

`daemon/accounting/commit.py` is the piece between them, and it is TOPLOC's
design: commit to a small summary of a boundary activation, then recompute only
**sampled** claims. About 1% throughput, and because a stage cannot know which
of its claims will be checked, honesty is incentivised on all of them.

### The three checks, and why one is not enough

A verifier recomputes the tensor and asks three things. Each catches something
the others cannot, and the tests are written as the attacks:

1. **The committed values are right**, looked up at *the prover's own indices*.
   Using the prover's indices rather than the verifier's is what makes near-ties
   harmless: two honest peers may order nearly-equal values differently, and
   demanding the same index set would fail them for running on different
   hardware - which is the exact failure D14 rejects hashing to avoid.
2. **They really are the largest.** Otherwise check 1 is circular: a prover that
   committed to k positions it had computed carefully passes it completely. This
   catches that, because those values are not the tensor's top-k.
3. **The rest of the tensor exists**, by L2 norm. A prover that computed the k
   largest honestly and filled the rest with noise passes 1 and 2 - a norm is a
   whole-tensor property and no partial computation produces one.

None is sufficient alone and the combination is not a proof. It raises the cost
of faking a microbatch above the cost of computing it, which is what an
incentive scheme needs, and it is not zkML - which D14 already records as
non-viable at these overheads.

### Two constraints that shaped it, both real

**A commitment is only checkable if the weights at that step still exist.** A
LoRA adapter changes every step; the pool keeps a checkpoint every 20 and an
outer sync every 20, not one per step. So a claim at an unreconstructable step
is not offered as a challenge - and is not counted against the node either.
**Unverifiable is not failed**, and a ledger that conflated them would punish a
stage for the orchestrator's checkpoint interval.

**Commitments are made at float32 even in a bfloat16 run.** `tolerance.py` says
a bfloat16 comparison needs a 15% relative bound and that 15% "admits a great
deal of dishonest work too". Upcasting a 32-element summary costs nothing and is
the difference between a check that means something and one that does not.

### Who is allowed to do what

A stage commits only as itself; the orchestrator takes the node from the
authenticated token rather than the payload, because committing as another stage
is a way to have somebody else's credit marked unverified - a cheaper attack
than doing the work badly. The *sampling* is the orchestrator's, or a verifier
could agree to check only its friends. The *judgement* is the orchestrator's
too: a verifier sends the tensor it computed and nothing else, so it can decline
to answer but cannot condemn a stage that did its work. And a stage cannot rule
on its own commitment.

`meter()` now marks an entry verified only when the step counts agreed **and**
no spot-check failed. A node nobody sampled keeps the old meaning, reported as
`None` rather than `True` - which is the distinction the whole feature rests on.

### Two implementations of one selection

The trainer computes commitments with `torch.topk`, because a pure-Python top-k
over the ~650k elements of a real activation once per micro-batch would cost
more than the step it summarises. The orchestrator has no tensor library and
uses the pure one. `test_trainer.py` runs both over the same data and requires
them to agree, because a disagreement here rejects honest work.

### The verifier exists, and it is a Tier 1 anchor

`dscp-worker`'s trainer gained a verify mode: it loads the claim's layers, loads
the adapter **as it was at the challenged step**, rebuilds the same micro-batch
from the same shard, runs the forward at float32 and reports what it came to.
`GET /verify/work` hands out challenges across every running job.

**Tier 1 only, and that is D16 rather than convenience.** A verdict decides
whether somebody is paid, so it comes from a machine an administrator controls
rather than from a volunteer laptop - which could be the very node being
checked.

**Stage 0 only, and that is not a shortcut either.** A stage's activation is a
function of its input; for the first stage that input is the tokens, which a
verifier can reconstruct. For any later stage it is the previous stage's output,
so checking one means recomputing the whole prefix `[0, layer_end)` - affordable
for a 1% sample, a different amount of work, and needing VRAM for the prefix
rather than for one stage. A later stage is **refused rather than
approximated**: a verifier that guessed at the missing prefix would produce a
tensor that disagrees with an honest claim, and the node it condemned would have
done nothing wrong.

**The verifier reports evidence, not the tensor.** A real boundary activation is
around a million floats, so posting it would be ~20 MB per spot-check and would
turn a 1% sampling scheme into a bandwidth problem on the network this project
exists to work around. Four small things cross the wire: the values at the
claim's positions, the verifier's own top-k magnitudes, the norm and the count -
one per check, plus the shape.

**A challenge carries the claim's indices and not its values.** A verifier
handed the committed values could echo them back and pass everything without
computing anything, which is the cheapest possible way to be a useless verifier.

**A failed spot-check is not paid.** `meter()` emits a `rejected` entry worth
zero credits and `dscp.audit` records what the node would have earned. Not "paid
and flagged": D14 meters verified work, and paying for work a recomputation says
was not done is what this decision exists to refuse. Unchecked work is still
paid - refusing would make credit depend on the orchestrator's sampling rate
rather than on the work.

### The loop is closed

`dscp-worker agent` asks for a spot-check whenever it has no assignment, runs
it, and posts what it computed. **Only when idle**, and that is the throughput
argument: a verifier does a full forward over a stage's layers, so a machine
that stopped training to audit somebody else would be trading the pool's work
for its own honesty check. A Tier 2 machine gets a 403 and reports it as nothing
to do rather than logging a refusal every five seconds for doing exactly what
D16 says it should.

A check the verifier could not run - no local copy of the model, no runtime -
is reported as *not completed*, never as a failure. "Could not verify" and "did
not verify" are different findings about different machines, and only one of
them is about the node being checked.

**Still open:** later stages are unverifiable until somebody decides the prefix
recomputation is worth its cost, which wants a real run to measure against
rather than a guess.

**A dishonest verifier can still condemn.** It sends numbers, and the
orchestrator judges them, so it cannot *decide* a verdict - but it can send
wrong numbers. Tier 1 is the answer today, and a second opinion before a
rejection sticks is the answer if that stops being enough.

## 10m. D18's yield guards have a producer now (#35)

**Done 2026-09-02.**

`HeartbeatBody.yielded` reached `PhiDetector.YIELDED` and the dashboard rendered
it, and the only caller of `heartbeat()` passed `None`.
The front page promised *"guards: battery, thermal, gaming"* and shipped a field
that was always null, so a student who installed this and opened a game got a
stuttering game.
`worker/src/guard.rs` is the producer.

**Why it mattered more than the size of the gap suggests.**
§16 already says churn is the design driver: enterprise desktop-grid
availability intervals run under three hours on a weekday, so at twenty nodes
somebody leaves roughly every nine minutes.
A yield is a departure the pool is *warned about*, which is the difference
between draining a stage and finding out two minutes later that one stopped
answering.
D13 keeps the two apart deliberately - a quiet node is suspected, a yielded node
is known - and until now nothing ever put a node in the second state.

**The four signals, and which of them is honest.**

- **Battery** reads `/sys/class/power_supply`. Two file reads, no dependency.
  A machine with no `Mains` supply is a desktop and the guard does not apply, so
  a lab machine needs no configuration to opt out of a laptop's guard.
- **Thermal** takes a threshold *and* the card's own throttle reasons. The
  threshold alone is a magic number; the throttle reason alone fires only once
  the throughput is already gone. `[N/A]` is not `Active` - an RTX 3060 on the
  current driver reports `[N/A]` for `temperature.gpu.tlimit`, and reading a
  missing counter as a firing one would yield that card permanently.
- **Fullscreen**, D18's primary, over Hyprland and sway IPC and X11 `xprop`.
  Hyprland's `fullscreen` field is `eFullscreenMode` from its own header:
  `FSMODE_NONE = 0`, `FSMODE_MAXIMIZED`, `FSMODE_FULLSCREEN`. **Maximized is not
  fullscreen.** A maximized editor is somebody working, and yielding for it
  would take a lab machine out of the pool for a working day.
- **Foreign GPU load**, D18's secondary, is the one with a real limit. D18's own
  implementation correction records that `nvmlDeviceGetProcessUtilization`
  returns `NVML_VALUE_NOT_AVAILABLE` under WDDM. It is worse than that:
  `nvidia-smi pmon` on Linux reports `-` for the `sm` column of a *graphics*
  process too, verified on this machine, so per-process attribution is missing
  on the platform D18 assumed was fine. So it fires only while our own trainer
  is not running, where attribution needs no per-process data at all. That is
  the case that matters most anyway - it is what stops the orchestrator placing
  a job on a machine whose GPU is already busy.

**"No session" and "a session that will not answer" are different answers.**
A headless lab machine has nothing to yield to, and that is `Some(false)`.
A Wayland compositor whose IPC we do not speak is `None`, and `None` never fires
a guard: Wayland deliberately does not let a client ask what is focused, and
guessing would be worse than saying so. `doctor` prints which of the two this
machine is, because the person installing it on a laptop is the only one who can
do anything about it and that is the only moment they are looking.

**The hysteresis is asymmetric, and that is the design.**
Firing takes four seconds - D18 asks for "more than 3 consecutive seconds".
Releasing takes a minute of continuous quiet.
Yielding costs the pool one node for a while; un-yielding costs a model load,
and a game alt-tabbed for five seconds is not a game that has finished.

**A yield that only reports itself is the cosmetic version.**
The guard thread holds the running trainer, so a guard firing mid-job sends the
heartbeat *first* and then stops the trainer - told before acted on, so the
stage that goes quiet a moment later is a known departure and not a suspected
one, which is the difference between #32 replanning the group and D13 waiting
out a phi threshold. While yielded the agent stops polling for work entirely,
including for #33 spot-checks, which are GPU work too.

**The reason travels with the yield.** `yielded` alone cannot tell a room of
unplugged laptops from a rack that is overheating, and both are the same amber
chip on the fleet page. `yield_reason` is free text, not an enum: it is
displayed and never branched on, so a worker one release ahead can name a guard
this orchestrator has not heard of instead of being rejected for it. It is
cleared on release, because a machine taking work again that still says
"battery" reads as one that is still on battery.

**On both tiers, except fullscreen.** D18 is written about Tier 2, but battery and thermal are
about the hardware and belong on a lab machine too. Fullscreen is not: Tier 1 is what D16 anchors
and verifies on, and a student watching a video would take it out of the anchor set for the length
of the video. `DSCP_GUARD_FULLSCREEN=1` enables it where a lab machine shares a desk, and `doctor`
prints which way round this machine is.

**Still open: Windows.** The release builds `x86_64-unknown-linux-gnu` only, so
every probe here is Linux. D20 already settled that a Windows worker runs as a
logon task precisely so it *can* see the foreground window; writing the
`GetForegroundWindow` half waits for a Windows target to exist to run it on.

## 11. Dead weight

**Cleared 2026-08-31 (#39).** `execution/checkpoint.py`, `execution/sandbox.py`,
`models/registry.py` and `scheduler/fault.py` are deleted - 270 lines with zero
production callers, the last kept alive only by its own test.

**The two credit systems are still two, and now say so.** `accounting/ledger.py`
computes `gpu_seconds * price_per_gpu_second`, which D14 rejects for training,
and it is *not* dead: it serves the live inference surface, which 444 tests
cover. Deleting it would be a far larger change than consolidation needs.

What consolidation actually needs is that the two cannot be confused, so both
responses now carry `unit` and `surface`, `/credits` carries
`superseded_by: /api/v1/credits`, and the CLI says which one it is reading. A
number that means one thing and reads like another is worse than a missing one.

**The CLI reaches the training surface.** It was 1419 lines making zero
`/api/v1` calls. `dscp jobs`, `dscp job <id>`, `dscp workers` and
`dscp pool-credits` now do, and `dscp job` draws the training and held-out
curves side by side - which is the comparison that says whether a fine-tune
worked.

`docs/reference/API.md` leads with `/api/v1` and files the 56 inference
endpoints under a heading that says they are superseded.

## 12. Test coverage is lopsided

**Partly fixed (#40).** The headline finding was that 981 test functions covered everything
except the one file that computes gradients. `worker/trainer.py` now has 25, and `worker/` is
both copied into the test image and mounted by `test.sh`, so they can run at all - which they
could not before, whatever anyone wrote.

Testing it needs torch, because it imports torch at module scope. Rather than put a 175 MB wheel
in a 300 MB image everyone runs all day, there is a second target: `test-torch` adds a CPU-only
torch, and `./scripts/ops/test.sh --torch` uses it. That image runs **1166 tests against the
fast image's 1137**, the difference being the trainer plus the five torch-gated tests that had
always skipped.

What those 25 cover is the composition rather than the pieces - the five daemon modules the
trainer builds on were already tested. Specifically: the PEFT key convention that decides whether
the artefact loads anywhere else, checked against the daemon's own parser rather than a second
copy of the same convention; the layer-index seeding that decides whether a stage holding layers
20-30 builds the adapters it would have built in a single process; and the argument handling that
decides whether the process starts at all. `load_stage` and `fixed_batches` are still uncovered:
they need transformers and a real checkpoint, which is an integration concern.

`create_app`'s lifespan and `scripts/ops/orchestrator.py`'s are both exercised now. Neither ever
had been, which is exactly how the Docker deployment shipped with no store behind 22 endpoints
(#11): `httpx.ASGITransport` does not run the lifespan, so the integration suite could not see
it. `TestClient` used as a context manager does.

`scripts/ops/verify.sh` is the answer to "runs somewhere automatic". CI was removed in August
2026, which is defensible for a project with three machines and no runners, but it only works if
there is one command: before this, `cargo test` ran in no automation at all. It runs ruff, mypy,
both pytest images, `cargo build`/`test`/`clippy` and `tsc`, continues past a failure, and prints
which stages failed at the end.

Still open: `worker/src/` is 1669 lines of Rust with three tests covering one boolean, and
`client.rs` has none. `dashboard/` has no test runner. And
`tests/integration/test_api.py` still holds 444 tests - 42% of the suite - for the superseded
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

- ~~**The Windows Service plan is probably wrong.**~~ Resolved 2026-09-01 (#29) as **D20**, and
  the reasoning moved: the decisive argument is not NVIDIA's but Windows'. A Session 0 process
  cannot see the interactive session's foreground window, so D18's primary yield signal cannot
  work from a Service at all - documented behaviour since Vista, not a driver quirk. The CUDA
  claim turned out murkier than this line stated: it *was* documented as impossible, a driver
  change around r361 apparently lifted it, and the current CUDA Windows guide does not mention
  Session 0 either way. TCC being unavailable on GeForce is confirmed and still current.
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
