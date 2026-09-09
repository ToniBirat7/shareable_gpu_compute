# DSCP - Decentralized Shareable Compute Protocol

Pool a university department's idle GPUs (lab workstations + student laptops) for distributed
LoRA fine-tuning. Nvidia first; Apple Silicon in v2. Start with `docs/design/REQUIREMENTS.md`, then
`docs/DECISIONS.md`.

## Direction (current)
Read `docs/DECISIONS.md` (27 locked decisions) before changing anything.
- **Goal:** distributed LoRA/QLoRA fine-tuning across a university's lab machines + student laptops.
- **Worker** = Rust supervisor + embedded Python/PyTorch runtime. Not yet written.
- **Orchestrator** = the existing Python `daemon/`. Keep.
- **Tier 1 first** (headless lab-machine service), Tier 2 tray client later.
- Topology = G data-parallel groups x P pipeline stages. Never one deep pipeline.
- Distribute at **layer boundaries**, never at the CUDA driver level (rCUDA rule).

## Key docs
**Start at [`docs/README.md`](docs/README.md)** - it indexes every document, maps how they relate,
and says which to read for which question. Not duplicated here so the two cannot drift.

`docs/DECISIONS.md` is the authority. If anything contradicts it, the other thing is stale.

## Commands (Python orchestrator)
- **Everything: `./scripts/ops/verify.sh`** (ruff, mypy, both test images, cargo, tsc; `--fast` skips
  the torch image and the dashboard). CI was removed, so this is the only thing that runs cargo.
- Tests: `./scripts/ops/test.sh` (wraps the compose run with every mount the suite needs).
  `--torch` swaps in an image with a CPU torch - without it the 25 trainer tests all skip.
- Lint / types: `./scripts/ops/test.sh uv run ruff check daemon/ tests/ scripts/` / `... uv run mypy daemon/`
- Run: `docker compose up daemon-bootstrap` (8000), `dashboard` (3000)
- Orchestrator only (no GPU, no hivemind): `uv run scripts/ops/orchestrator.py --db data/orchestrator.db`
- Worker release + installer: `./scripts/ops/release.sh` (static; see `docs/reference/DEPLOYMENT.md`)
- 2-node: `docker compose up -d daemon-bootstrap && ./scripts/ops/bootstrap-maddr.sh && docker compose up daemon-peer`

## Gotchas
- **Adding a `SUPPORTED_MODEL_TYPES` entry means adding it to
  `tests/unit/test_architectures.py`**, which builds it tiny and requires the split path to
  reproduce the model's own forward. An entry the harness does not cover is a claim nothing
  checks. DeepSeek is out because MLA cannot be sized, not because it was forgotten.
- **The frame header is `!QBI`** (length, kind, CRC-32 over kind+payload). Changing it breaks the
  wire, and an old stage talking to a new one fails as `FrameTooLarge`, not as a mismatch - so
  `deploy.sh` moving the binary, trainer and daemon together is load-bearing, not tidiness.
- **`@guarded` is not optional on a new `JobQueue`/`WorkerRegistry` method.** One shared RLock
  (`daemon/utils/locking.py`); forgetting it is the only way to reintroduce the races, and
  `test_every_public_method_of_the_shared_state_takes_the_lock` is what catches that.
- A changed Dockerfile does not rebuild on `docker compose run`. `docker compose build test-torch`
  first, or you test the last image - the same false green the mounts exist to prevent.
- **Always mount `daemon/` and `tests/` when testing.** The Dockerfile bakes source at build time,
  so an unmounted run silently tests the last-built image and reports a false green.
- **The release key has three committed public copies** (`scripts/release-key.pub`,
  `worker/release-key.hex`, inline in `scripts/install.sh`) plus a signature fixture
  (`worker/release-key.selftest.sig`). Only `./scripts/ops/release.sh keygen` writes them, and it
  writes all four together. Editing one by hand makes every install and every `upgrade` reject
  every release; `cargo test` and `tests/integration/test_install.sh` are what catch it.
- **A new directory under `$DSCP_HOME/runtime/` starting with `.` is invisible to the worker.**
  That is deliberate - `provision` stages at `.staging-<pid>` and `.staging-` sorts before `py312` -
  so a runtime placed by hand must not be dot-prefixed.
- **A job's `model_name` is used verbatim as a path** under `models/`. Submitting
  `HuggingFaceTB/SmolLM2-360M` makes the worker look in `models/HuggingFaceTB/SmolLM2-360M`;
  the directories are named by basename. Submit `SmolLM2-360M`.
- **node-a's `DSCP_HOME` and the cargo `target-dir` are on the NVMe data partition**, not the
  external USB drive. That drive disconnected twice in four days and came back under a different
  device node, taking every open handle with it - and with them the trainer *and* its supervisor,
  mid-run, silently. Nothing a run or a build depends on lives there now. The partition is mounted
  at `New Volume`, so **the path contains a space**: `pool.sh` builds its launch env as an array
  because `env $env` word-splits.
- CI was removed Aug 2026. Verification is local only.
- `ruff format --check` fails under ruff >= 0.16: code was formatted with 0.4.4 (pinned in
  `.pre-commit-config.yaml`) while `pyproject.toml` leaves `ruff>=0.4.4` unpinned.
- `get_settings()` is `lru_cache`'d; set env vars before first import. Tests override via
  `app.dependency_overrides[get_settings]`, not env vars (pydantic-settings JSON-parses list fields).
- `_state.inference_history` / `_state.shard_history` are set on the singleton after class
  definition. The autouse fixture clears them. `max_concurrent_tasks`, `min_peers`, `remote_peers`,
  `inference_timeout_s` live on `_state`, not cfg.
- Pydantic models used as FastAPI body params must be module level.
- `DSCP_LOAD_MODEL=0` skips GPU load in tests.

## Data path (D21)
The corpus is a file, not a list. `daemon/data/prepare.py` tokenises once into a cached
`daemon/data/store.py` corpus keyed by a hash of (spec, tokeniser identity, vocab, width);
`training_batches` opens it and reads windows by arithmetic. Measured 0.18 bytes/token resident
against 16.1 for `list[Window]`.

A stage gets a **contiguous span of positions** in a global order that is a pure function of
`(window count, seed, epoch)` - `daemon/data/schedule.py:permute`, a Feistel network, never
materialised. **There is no group count to pass it, and that is the point.** `corpus.shard()`'s
`windows[g::G]` made the mapping a function of `G` and silently re-served 379 windows and skipped 45
going from `G=2` to `G=3`; `order`, `shard` and `split_holdout` are superseded and kept only so
`tests/unit/test_schedule.py` can pin that failure against the replacement. Do not add callers.

Held-out windows are chosen by **window id**, not contents, so every group evaluates on the same
ones. A content hash also cannot split a repeated document, and repetition is what a corpus has.

## Building a corpus (D21 step 1)

`prepare()` writes the corpus **streaming** - measured 2.4 MB peak for 4M tokens and 2.4 MB for
100M, against the 33.9 bytes/token the old build path held. It runs on the worker, so the build
cost was the ceiling on how much data a run could have, not the disk.

`cache_key` hashes the tokeniser's **`get_vocab()`**, not its `name_or_path`. That is what makes
the name portable: **build a corpus once with `scripts/ops/ingest.py` and copy the `.bin` into
another node's `datasets/corpora/`, and it is a cache hit there.** Neither GPU node has the
`datasets` package, so that copy is how a streamed Hugging Face corpus reaches them at all.
`BUILD` is in the key; bump it when the bytes change for unchanged inputs.

A corpus is keyed by `seq_len + 1`, so one built for `seq_len: 1024` is not reused at 2048.

**A recorded cache key is not a recoverable corpus.** `docs/RESUME.md` records the 127M-token
FineWeb-Edu corpus as `318eaf495654bdcf9c54528cfbc06988` and does *not* record the submit body that
produced it. Rebuilding from the spec that document describes produces
`08bfce3335cc8d4ae4d9cb784b8fe303` - and the two files are **byte-identical**, checked with `cmp`.
So the 254 MB on disk was a corpus no job could ever hit again, and the promise that a `.bin` copied
between nodes is a cache hit there holds only if the *spec* travels with it.
Record the dataset block, not the digest.

`pack` **tiles** (`ids[:width]`, `ids[width:]`); windows overlap by one only when they are *read*.
Flattening pack's output with `[:stride]` discarded one token in every `width`, which is what
`BUILD = 2` marks.

## Full-weight training (D21 step 2)
`--mode pretrain` trains the stage's own blocks instead of adapters over a frozen base;
`unfreeze_stage` unfreezes **only this stage's layers**, because every stage holds the whole model
object and unfreezing the embedding/head everywhere would put one tensor in several shards, which
`daemon/models/merger.py` refuses. Only the first/last stage writes embedding/head.
`--optimizer adamw8bit` is 2 bytes per parameter of moments against 8 - the difference between a 2B
run fitting the pool and not - and is **refused, never silently downgraded**, because a run that
asked for it and got 32-bit OOMs minutes later on another machine.
`--mode pretrain` refuses a quantised base: a quantised weight has no gradient to take.

`merger.py` streams (peak memory is one 8 MB buffer, not one model) and refuses a missing layer, an
overlap, or a truncated shard - each of which otherwise produces a file that *loads*.

## Loss-spike rollback (D21 step 3)
`daemon/scheduler/spike.py` is the rule, run on both sides so worker and orchestrator agree:
non-finite fires at any step with no warmup (a NaN is the absence of a number and propagates to
every gradient it touches); a finite loss fires at 3x the EMA after 50 steps of warmup, because
from-scratch loss falls from `ln(vocab)` steeply and a ratio test there fires on ordinary progress.
**A spiking step is never folded into the EMA** - letting it in raises the baseline by ~alpha*threshold
and a diverging run walks its own detector upward until nothing fires.

The trainer **skips the optimiser step on a non-finite loss** (no later rollback can undo NaN
weights) and reports; the orchestrator decides. `loss` crosses the wire as `null` for non-finite,
because `json.dumps(nan)` writes a bare NaN token a strict parser refuses - losing the whole batch
including the report of what went wrong.

`JobQueue.rollback_spiked_groups` rewinds **per group** to the last checkpoint and sets
`group_skip`, which reaches the worker as `--skip-steps`. `Dispatcher.tick` calls it before the
failure paths, because a spike is the one condition where nothing is broken. The stage is told to
restart via `restart_at` on the **progress response** - not the assignment - because a training
stage polls for nothing: its supervisor is blocked reading stdout. That is the same channel
`cancel` uses, and the reason is the same. `restart_at` is derived, not stored, so it clears itself
when the group reports from the step it was rewound to.
`--init random` builds from `config.json` with no trained weights, skips the streaming loader
(there is no checkpoint to stream), and is refused without `--mode pretrain`. The watermark is `group_spiked_at`, not
`group_resume`: rewinding to step 20 does not make a spike at step 44 history, and using the resume
point makes a job rewind to the same place forever. Refuses with no checkpoint (rewinding to -1 is
restarting the run, not a rollback) and caps at `MAX_ROLLBACKS`.

## A job field has to cross five boundaries (learned the hard way)

`SubmitBody` -> `JobQueue.submit` -> `Job` -> sqlite (column + migration + upsert + restore) ->
`Assignment` -> **the assignment JSON** -> the Rust `Assignment` -> the trainer's command line.
Miss the JSON and the Rust struct's `#[serde(default)]` silently supplies a plausible wrong
answer. That is how `mode`/`init`/`optimizer` and `sync_every` each sat on both sides of the wire
while no job could pretrain and **DiLoCo had never once run** - the orchestrator reported
`sync.enabled: true, every: 20` the whole time, which is what made it look wired.
`tests/integration/test_orchestrator_api.py` asserts the assignment reply carries them; a new
field needs the same.

## D21 limits that are real, not oversights

- **A full-weight shard exceeds `MAX_ADAPTER_BYTES` (256 MB) by construction.** 135M params at
  float32 is 538 MB, and the same cap governs the DiLoCo sync upload. It is not an arbitrary
  number: `_read_capped` buffers into memory and node-c has 7 GB of RAM. Fixing it means
  streaming to disk, which changes the endpoint's contract. Until then a pre-training job larger
  than ~65M parameters cannot checkpoint or sync.
- **`profiler` has no full-weight term.** It sized the live 135M run at 1.60 GB against a measured
  2.25 GB, 29% under. Harmless there, not at 1-2B.
- `save_weights` writes float32 whatever the run trains in, which doubles a bf16 checkpoint.

## What a live multi-group run cost, and what now guards it

- **`diloco.apply` must never run under the shared lock.** 13.7 s measured for a 33.4M model
  across three groups, linear in parameters. Heartbeats are metronome-regular, so the phi-accrual
  detector reads a 14 s stall as every machine dying at once; recovery then re-plans against an
  empty registry and rejects a healthy job. `accept_sync` is a **module-level function** for this
  reason - every `JobQueue` method takes the lock, so the expensive half cannot live on the class.
- **A `Default` impl is as dangerous as `#[serde(default)]`.** `Reply` derived it, giving
  `restart_at: 0` where the "not rewound" sentinel is `-1`, and `flush` returns that default on
  any failed progress POST. One dropped report rewound a run to step 0.
- **`_positional` is exhaustive on purpose.** Every parameter outside a decoder block belongs to
  one end - embedding side if named like one, head side otherwise. The old positive-match list
  silently dropped `model.norm`, which then loaded from the artefact at its `1.0` init.
  `test_a_from_scratch_artefact_holds_every_parameter` asserts the written set equals
  `named_parameters()`, so a new architecture is covered without anyone remembering.
- **A pre-training stage resumes through `load_weights`, not `load_adapter`.** The resume was
  gated on `not pretrain`, so recovery, rollback and replacement each rebuilt the model untrained
  while reporting from `--start-step`.

## Where a whole model may not be held (the streaming rule)

The orchestrator is node-c: **7 GB of RAM behind a 12 GB card**. Every path that once held a
whole model now streams, and each was found by a live run rather than by a test:

- both uploads stream to disk (`_stream_to_file`), and the row keeps a path
- `diloco.apply_to` chunks **inside** a tensor - per-tensor is not enough, 135M's embedding alone
  is 679 MB of working copies at G=3. `apply` measures **9.1x the model**.
- global weights, momentum and the frozen resume point are files, not SQLite rows
- `merger.merge_to` for the artefact and the checkpoint freeze; `FileResponse` for both downloads

**`_stream_outer_step` locates its inputs by path, so an ingress left un-streamed silently
disables all of it.** That happened: `upload_sync` was missed for an hour, every outer step took
the in-memory route, and the only symptom was the orchestrator at 4.45 GB of RSS until
phi-accrual declared the whole pool dead. The fallback logs which shards are not files now.

**`adapter_shards()` returns models. Call it only where models are used.** Four callers wanted
*facts* about the shards - who has arrived, which groups are complete, what step they are for -
and got every byte. The worst was `sync_open`, the stall-clock check: it asked "is anyone waiting
at the barrier?" by loading three 269 MB shards, and the dispatcher asks that **every tick**. On
the live 135M run that was 807 MB allocated and discarded every ten seconds for a boolean, and it
rejected a healthy job at outer step 2 while the averaging beside it was streaming correctly.
Ask `adapter_meta` (names, steps, sizes) unless the weights themselves are the answer.

**Test these through the endpoint.** The unit test for streamed averaging pre-wrote its shards via
`store.put_adapter(path=...)` and passed while every real upload buffered. A test that constructs
the state it wants to observe proves nothing about the path that normally produces it.

`MAX_ADAPTER_BYTES` is 1 GB, sized by what is left: `download_sync` still slices the global
weights in memory, which is one model.

## Live-hardware facts no test can hold

- **node-b's driver reports `sw_thermal_slowdown: Active` at 55 C and 13 W idle**, flickering in
  lockstep with `sw_power_cap`. D18's guard believed it and that machine yielded within twenty
  seconds of every job. `Gpu::is_hot` now requires the thermometer within `THROTTLE_MARGIN_C` of
  the threshold before a *reported* throttle counts.
- `pool.sh` kills the supervisor and leaves its trainer holding the card. Clear orphans with
  **`kill -TERM`, never `-9`** - SIGKILL wedges the GPU until the machine reboots.
- node-b has no `bitsandbytes` unless installed by hand; `--optimizer adamw8bit` refuses rather
  than downgrading, which is the design working.

## Measured, unfixed (2026-09-04)

- **The planner over-estimates a full-weight stage by 60%**: `needs 5.14 GB but only 5.09 GB is
  usable` against a measured 3.222 GB. It misses by 50 MB and plans a 2-stage pipeline, which has
  one group and therefore no DiLoCo. At 360M on this pool **batch 3 plans G=2 x P=1, batch 4 does
  not**, and nothing says why.
- A plan deeper than `p_min` blames "pinning 0 layers to the submitter" even when nothing is
  pinned; the real reason is in `last_error` and is discarded.
- **The orchestrator is unreachable for 1-2 minutes during every outer step.** Nothing breaks -
  the stall clock and the liveness check both allow the whole exchange now - but that is why those
  allowances exist, and it will get worse with more groups.

## Two numbers in different languages (the 2026-09-04 shape)

- **`POOL_IDLE_TIMEOUT` must stay below `KEEPALIVE_S`.** uvicorn closes an idle connection at 5 s,
  reqwest pooled it for 90, so every request slower than 5 s got a closed socket and reported
  `error sending request for url`. A Rust test reads `KEEPALIVE_S` out of `orchestrator.py`.
- **`sync_meta`, never `get_sync`, to ask about the outer step.** `get_sync` reads both blobs -
  1.45 GB at 360M - and six of nine callers wanted `outer_step`. `download_sync` must return 202
  on `None` (step open) and only fall through to `sync_fetch` on `-1` (legacy blob).
- **Read optimiser state from `opt.state`, never from `opt.state_dict()`.** For bitsandbytes they
  are different: `opt.state[p]` holds `state1`/`state2`/`qmap`/`absmax` as tensors, while
  `state_dict()` packs them into one opaque `__bnb_optimizer_quant_state__`. Reading the state dict
  captured the step and nothing else, wrote 17 KB for a 135M stage, and reported success.
- **Which merge runs is decided by size.** `adapter.merge` is in memory, `merger.merge_to` streams,
  and a 360M checkpoint takes the second. Anything a merge has to carry - `MERGED_METADATA`, the
  optimiser's scalars - has to be added to both, or it survives on small models and vanishes on
  large ones, which fails where nothing is watching.
- **A scalar's Python type is load-bearing.** bitsandbytes' kernel declares `int step` and refuses
  a float; `torch.optim.AdamW` accepts either, so every unit test passed while a live resume died
  on its first optimiser step.
- **Optimiser state is keyed by canonical parameter path and is optimiser-agnostic.** It used to
  walk `named_modules()` for `LoRALinear` and look for `exp_avg`/`exp_avg_sq`, so a `pretrain`
  stage wrote nothing and `adamw8bit` wrote nothing in either mode, silently. Tensors keep their
  own dtype on load: casting to the parameter's dtype destroys a quantised buffer. A pre-training
  stage now uploads real bytes for this - 724 MB at 362M with `adamw8bit`, and past
  `MAX_ADAPTER_BYTES` with plain `adamw` on bf16.
- **`_reject` settles before it clears the plan.** `meter` reads each stage's layer range out of
  `job.plan` and returns nothing without one, so settling after that line pays nobody and looks
  exactly like settling correctly. Recovery is the caller that matters: a job whose pool went away
  has usually trained for hours, and `_reject` was the only terminal transition that did not pay.
- **A job's step target is `job.steps` on the payload, not `stages[].steps`.** The latter is null
  until a trainer reports it, so anything drawing progress against it shows a full bar on a job
  that has not started.
- **Do not condemn a machine while an outer step is in flight.** `sync_open` covers the barrier;
  `_at_a_sync_boundary` covers the averaging and the fetch after it closes.

## What shrink cost, and what now guards it (2026-09-08)

- **The barrier's deadline was only evaluated by an upload**, and the group that has not uploaded
  is the one that left. An open outer step is also what forbids condemning a quiet machine, so the
  two rules wedged each other and `G` could never drop. The symptom was not a stall: each trainer
  hit its own 600 s `--sync-timeout` and carried on with its own weights, so **the run kept
  stepping and had quietly stopped being data-parallel**. `close_stalled_sync` fires from
  `download_sync` - the waiting stages are the ones that want the answer, and `Dispatcher.tick` is
  `@guarded`, so the dispatcher can never be the one to average.
- **Closing an outer step is a compare-and-set.** Two callers can both pass the "this can close"
  test and both average, which `accept_sync` called harmless and was, until `_outer_step_closed`
  gained a miss count, a lease renewal and group admission. Measured at 2m25s apart on one disk.
  **`drift` of exactly 0.0 on a step that is not the first is the signature of a duplicate close.**
- **Pay a machine before you delete the rows it is paid from.** `meter` reads
  `job.progress.stages` and `job.plan`; `drop_group` and `replan_group` clear both, so a departing
  machine was not paid zero, it was absent from the ledger. `settle_departed` is the call, and it
  goes before the deletion.
- **Two trainers on one machine share a corpus cache key**, so they shared `.partial` too and the
  first rename killed the others. `.partial-<pid>`, like `provision`'s `.staging-<pid>`.

## A shield needs a duration (2026-09-08, and the third of these)

- **`_room` declined to act while an outer step was open, and neither half of that condition can
  expire once the room is gone.** `sync_open` stays true for a group that will never upload;
  `_at_a_sync_boundary` reads a step count only a report can move. A room empties *mid-interval*,
  so the ordinary case was a job **rejected** rather than hibernated, which is the outcome D23
  exists to prevent. `last_report_at` is the discriminator, on the dispatcher's monotonic clock.
- The pattern, now three times: Sprint D's barrier deadlock, the double-close, and this. **A rule
  that is correct in isolation, wedged by another rule that is also correct.** None was visible to
  a unit test, and two of the three had a test that passed through the fix because its setup
  contradicted its own docstring.
- **A checkpoint outlives its topology**, verified: `G=3, P=1` at step 60 loaded at `G=2, P=2`,
  each stage reading 137 tensors and writing its own 136, merging back to exactly 272 per group.
  **Read overlap is not write overlap** - every stage holds the whole model object, so reading one
  tensor twice is normal; writing it twice is what `merger.plan` refuses.

## Device identity (D24, Sprint F)

- **The key is the identity; the fingerprint is metadata bound to it, never the reverse.**
  `device_id = blake2b(public_key, 16)` is *derived*, so two orchestrators reach the same answer
  and a device names itself before anybody has heard of it. A fingerprint is a claim a machine
  makes about itself, and anything a worker computes a worker can forge.
- **Two languages compute both numbers**, so `worker/src/identity.rs` and
  `daemon/models/identity.py` are pinned against each other **on the digests, not just the block
  text**: identical text with a different blake2b digest size passes a text comparison and still
  gives one laptop two identities. Change one side and both tests fail, which is the point.
- **`GPU-XXXX`'s four characters are not the protection.** 32^4 is about a million. Single use, a
  five-minute TTL and the rate limit are, which makes `RateLimit` load-bearing rather than a nicety.
- **A nonce is spent even when the signature is wrong**, or single use is only single *success*.
- The private key is a 0600 file, **not** the OS keystore the design asks for, and the code says so
  rather than implying a protection it does not have.
- The device-to-session binding stops the naive claim and nothing stronger: anyone with the
  enrolment secret can still register under another node's label. `/devices/resume` is the strong
  path.
- **`dscp-worker identity`** prints the block and the digest, which is how O5 is measured. Measured
  2026-09-09: stable across repeated runs on node-a and node-c, and **`chassis_uuid` is empty on
  both** - `/sys/class/dmi/id/product_uuid` is root-only and the worker is not root.
- **Publishing to the event hub never happens under the shared lock.** Every publish is at a call
  site after the locked work returned, and `Dispatcher.on_tick` exists so the loop's own publishes
  happen after `tick` releases it. `daemon/api/events.py` cannot take that lock and does not know
  it exists.
- **Do not test an SSE endpoint with `client.stream`.** The body never ends and httpx's ASGI
  transport runs the application to completion, so the suite hangs rather than failing. Ask the
  `StreamingResponse` for its headers instead.
- **`cargo build --manifest-path worker/Cargo.toml` from the repo root ignores
  `worker/.cargo/config.toml`**: cargo reads that config relative to the working directory, so the
  target-dir redirect silently does not apply. `verify.sh` did exactly this and built a second
  2.1 GB tree inside the repo while the config's own comment said there was one. It exports
  `CARGO_TARGET_DIR`, read out of the config, now. `release.sh` does `(cd worker && ...)` instead.

## What an outer step actually costs (O2, measured 2026-09-09)

`scripts/ops/bench_sync.py` - real shards, real endpoint, no GPU.

- **362M, two groups: 107.9 s.** Which is the "unreachable for one to two minutes per outer step"
  field note, reproduced synthetically. Four groups is 178.5 s; growth is sublinear, about
  `N^0.72`, so **ten groups extrapolates to ~344 s**.
- **RSS 58 -> 66 MB, and flat from two groups to eight.** Memory is not what stops this scaling;
  the streaming rule already did its job.
- **The averaging is 105 s of that 108 s. Every non-closing upload together is 3.0 s, so I/O is
  2.9% of the window** - 290 ns per float, which is what an interpreted loop costs.
- **int8 pseudo-gradients therefore do not fix it.** They cut bytes fourfold, and bytes are 2.9%.
  What would fix it is not doing the loop in interpreted Python, which collides with the reason
  there is no tensor library on the orchestrator. `_advance` is one function shared by both paths,
  so whatever replaces it replaces it once.
- **The averaging happens inside the last upload**, not after it: `accept_sync` closes the step on
  the POST that completes the barrier. Timing uploads as a block measures nothing and reports a
  closed window of 0.0 s.

## A new job field needs the *binary* deployed, not just `daemon/` (2026-09-09)

`rsync daemon/` and `cp trainer.py` are two thirds of a deploy. The workers run
`$DSCP_HOME/bin/dscp-worker`, so a field that crosses the assignment JSON still needs the **Rust
struct that parses it**, which means the installed binary. Symptom: `warmup_steps` reached the
assignment reply, `--warmup-steps` never reached the command line, and the run trained at peak
learning rate from step 0 while every surface reported the warmup it had asked for. Check the
trainer's own argv, not the API's reply.

Also: **build from inside `worker/`**. `cargo build --manifest-path worker/Cargo.toml` from the
repo root ignores `worker/.cargo/config.toml` and writes to a different tree, so the binary you
then copy is the one you did not just build.

## The loss-spike rollback rewound forwards (found by O1, 2026-09-09)

- **`checkpoint_step(job)` returns the *latest* checkpoint, and checkpoints land on their own
  schedule**, so the newest is routinely *after* the step that spiked. `rollback_spiked_groups`
  took it unconditionally, so a group spiking at 101 was rewound to 119 - back into the weights
  that spiked, which it re-detected at once. The loop ran until `MAX_ROLLBACKS` was spent going
  nowhere. It takes `before=` now.
- **And there is nowhere earlier to go.** `put_adapter` is `INSERT OR REPLACE` keyed by
  `(job_id, node_id, kind)`: a stage keeps exactly one checkpoint and each destroys the last. So
  PaLM's mitigation - re-run the same batches from an *earlier* checkpoint - is only available when
  the single surviving checkpoint happens to predate the spike. Refusing is the whole of the fix
  without checkpoint history, and history is a separate decision with a disk cost.
- **Every test in `test_rollback.py` stubbed `checkpoint_step` with a constant**, which is exactly
  why a bug in *choosing* the checkpoint survived all of them. The stub honours `before` now, and
  one test uses the real thing.

## Two ways one experiment measured itself (O1's second attempt, 2026-09-09)

- **A stage that finished the run is not a stage whose trainer died**, and at
  `assignment_for` they are identical: the supervisor polls again either way,
  because its trainer exited. RUNNING is allowed there so the second can rejoin,
  so the first was handed the same assignment back with `resume_step` of -1 and
  trained the whole run again from random init, into the same eval curve, under
  a job reading `running` with `restarts: 0`. **With `G > 1` this is the normal
  case, not an edge** - the groups finish minutes apart by construction, so the
  faster one restarts every time.
- **A second DSCP worker on the machine read as foreign GPU load.**
  `ForeignGpu` fires only while `training()` is false, which was true for the
  minute between accepting an assignment and having a trainer - provisioning and
  a cold model load. Two workers on one laptop each yielded during the other's
  step; the orchestrator excused the yielded group, and four of ten barriers
  averaged one group while the run went on reporting as data-parallel. The guard
  is committed from assignment acceptance now. For an experiment that owns the
  machine, `DSCP_GUARD_GPU=0` is the switch.
- **Both were invisible in the job payload and loud in the orchestrator log.**
  `excused_groups`, `group_restarts` and the closed outer-step count are what
  say whether a run is comparable, and a held-out loss without them is a number
  that looks like a measurement. `o1_momentum.py` records them beside every
  result and prints NOT COMPARABLE when either is non-empty.

## The dashboard's contrast is measured (2026-09-09)

`scripts/ops/contrast.py` parses `dashboard/app/globals.css`, resolves both
themes and computes WCAG ratios for the pairs the components actually render;
`verify.sh` runs it, including under `--fast`. **The pair list is read off the
components, not generated** - a cross product reports combinations nothing draws
and had the signal chip wrong (it is `--signal-ink` on `--signal-soft`, never
`--signal`). Light is authored separately, so `--hot` on `--hot-soft` failed
there at 3.84:1 while passing in dark. `.focusable` is no longer opt-in: the
ring is on every interactive element, because a class you have to remember gets
forgotten on exactly the screens nobody tabs through.

## The scan guard was sized on the lease (found by O1, 2026-09-09)

- **`Batches._guard` was `4 * batch + width_of_span // count`** - windows-of-span
  per window-requested. About 1 while a lease covered the whole run, and
  **exactly 0 once D25 made a lease one outer-sync interval long**: 200 positions
  against a 2000-window run floors to zero. So **every job with `sync_every` set
  has run with `4 * batch` windows of slack**, and dies the first time that many
  held-out windows fall together - one position in 10,000 at holdout 0.1 and
  batch 1, against about 2,000 positions read per group per run. A coin flip
  whether a run survives, which is why it looked intermittent. `scan_guard`
  sizes it on the holdout, which is what it steps over, and a lease renewal no
  longer recomputes it.
- The message it died with named the two things that were not true: "the corpus
  is too small or almost all of it is held out", on 124,267 windows with 256
  held out.
- **A `SystemExit` with a message forwards no `error` event.** So
  `job.progress.failed` is never set, the dispatcher never recovers the group,
  `group_resume` stays unwritten, and the assignment falls through to
  `job.resume_step` - which is -1, and -1 means random init. One dead trainer
  cost the whole run, silently, with its own checkpoint on disk. A stage asking
  again mid-run resumes at **its own group's** checkpoint now, not the best
  complete group's: another group's further-on checkpoint is weights it never
  trained toward.

## Known-stale in `daemon/` (documented, not fixed)
`POST /shard` has zero callers - pipeline parallelism is specified, not wired. The `gpu` extra is
never installed in the test image, so the whole ML path has zero automated coverage;
`daemon/models/boundary.py` and `daemon/net/wire.py` are each split so the half that does not need
torch is still unit tested. `allocate_layers()` is the *inference* dispatcher's allocator and is
still called by `dispatcher.plan()`; `daemon/scheduler/topology.py` supersedes it for training but
does not replace it, so it is live code, not an orphan.

`runner.py`'s base64 is not a bug to fix in place: a JSON body cannot carry raw bytes. The tensor
path is `daemon/net/wire.py` over a socket (D7), which measures 33.3% smaller on a real
activation. `POST /shard` stays JSON because it is control, not data.

Fixed in Spike 5: `runner.py` called `layers[i](hidden)` without `position_embeddings`. The real
contract is `position_embeddings`, `position_ids`, `use_cache` and nothing else - a stage rebuilds
all of it from the activation's shape, so only the tensor crosses the wire.

## Conventions
- `uv` for Python, never pip. No agent co-author in commits. No em dash. One sentence per line in
  long markdown. Don't hand-edit `.pulse/state.json` or `.wiki-*`.
- Logging goes through `daemon/utils/logging.py`: `get_logger(__name__)`, then
  `log.info("event name", field=value)`. Never `print()`. Lifecycle and money go to `dscp.audit`,
  which `JobQueue._persist` writes every job state change to - so a new state change path needs
  no new log line, but bypassing `_persist` loses the audit trail.
