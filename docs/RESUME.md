# Where we stopped: 2026-09-04

Read [`DECISIONS.md`](DECISIONS.md) for what is settled and why.
Read [`ROADMAP.md`](ROADMAP.md) for what is left.
Read [`reference/GOTCHAS.md`](reference/GOTCHAS.md) before touching the pool.

## One sentence

**A 362M model trained from scratch on 127M tokens of real text, and two data-parallel groups
completed a DiLoCo outer step at that size** - and getting the second of those to happen cost six
defects, every one of which fired only with more than one machine and a model big enough for the
orchestrator to be busy.

## What ran

**Single group, 600 steps, completed.** Job `17709bc742f8`, SmolLM2-360M, `--mode pretrain --init
random --dtype bfloat16 --optimizer adamw8bit`, seq 1024, batch 3 x 4 micro-batches, on node-c.

    600 steps in 16.0 min, peak 3002 MB VRAM, 1.0 s/step
    train      10.939 -> 5.968   (min 5.719)
    held-out    6.745 -> 6.271 -> 6.040 -> 5.971,  monotonic

`ln(49152) = 10.80`, so step 0 is a genuine random initialisation. This is the first run on a
corpus large enough for the loss curve to mean anything.

**Two groups, first outer step, completed.** node-c and node-a both reached step 149 of a
`sync_every` of 150, the barrier closed (`outer_step: 1`, `drift: 0.0000`, which is correct for a
first step that seeds from the mean), both fetched their averaged slices, and both resumed - node-a
149 -> 239, node-c on to the next barrier at 299.

The job is still marked `rejected` when that happens, for a reason that is now well understood and
is written up under "What is still wrong" below. The training and the averaging are not what fails.

## The corpus

**127,249,409 tokens** of `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, revision
`87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, 120,000 documents, 0 skipped. 124,267 windows,
254 MB, cache key `318eaf495654bdcf9c54528cfbc06988`. Built in 4.2 minutes at **2.4 MB of peak
memory**, against the 4.3 GB the old build path would have needed.

It is keyed to `seq_len: 1024` and to SmolLM2's 49,152-token vocabulary. Build one with
`scripts/ops/ingest.py` and copy the `.bin` between nodes - the cache key is a pure function of the
corpus's inputs now, so it is a cache hit anywhere, which is what lets a node with no `datasets`
package train on a streamed Hugging Face corpus at all. Neither GPU node has one.

## The lesson, again, in a new place

Last time it was **a field present on both sides of a boundary and crossing neither**. This time it
was **two numbers in different languages, neither of which mentioned the other**:

- `uvicorn.run` closes an idle keep-alive connection after **5 s**; reqwest holds a pooled
  connection for **90 s**. Every request slower than five seconds - which is every assignment poll -
  was handed a socket the orchestrator had already closed, and reqwest reported it as
  `error sending request for url`, which reads like a dead network on a network that is idle and
  fine. Measured from node-a on one connection: 0 s -> 200, 3 s -> 200, **8 s -> RemoteDisconnected**.
- `get_sync` reads both blobs unconditionally, and since the bytes moved to disk that is
  `Path.read_bytes()` on the global weights *and* the float32 momentum - 1.45 GB at 360M. Six of its
  nine callers wanted `outer_step` and nothing else, and one of them answers `GET /jobs/{id}`. The
  orchestrator reached **1.81 GB RSS with swap at 1,681 MB** on a 7.7 GB machine that was also
  running a trainer. It is 50 MB now, flat across a whole run.

Both are the `adapter_shards` mistake in a new costume: **ask for facts about the state, not for
the state.**

## What is still wrong

- **A re-plan of a running job sizes against free VRAM that excludes the job's own footprint.**
  `nothing left that can hold this job: stage 1 on node-a needs 2.27 GB but only 1.80 GB is usable`
  - node-a was *training*, holding 3 GB, and reported what was left. So recovery of a healthy
  running job can never succeed on the machines already running it, and every attempt ends in a
  rejection rather than a re-plan.
- **The planner over-estimates a full-weight stage by 60%**: `needs 5.14 GB but only 5.09 GB is
  usable` against a measured 3.222 GB for that exact stage. It misses by 50 MB and plans a two-stage
  pipeline instead, which has one group and therefore no DiLoCo at all. At 360M on this pool
  **batch 3 plans G=2 x P=1 and batch 4 does not.**
- **D18's thermal default and full-weight training are in conflict on a laptop.** node-a's RTX 3060
  reaches **85 C at 104 W and 97-100% utilisation** under this workload, with no throttle reported.
  `DEFAULT_TEMP_C` is 85. The guard was right; the workload is simply hotter than the default
  assumes. `DSCP_GUARD_TEMP_C` is the operator's dial.

## Verify with one command

`./scripts/ops/verify.sh` - ruff, mypy, both test images, cargo build/test/clippy, install.sh,
upgrade, tsc. Export `CARGO_TARGET_DIR` if node-a's external drive is absent:
`worker/.cargo/config.toml` hardcodes `target-dir` onto it, and nothing cargo does works without it.

## Before the next run

**Deploy as a unit.** `scripts/ops/deploy.sh` moves the binary, the trainer and `daemon/` together,
and it builds what it deploys.

**Nothing may hold a whole model on the orchestrator**, and that now includes *asking questions
about* one. See the streaming rule in `reference/GOTCHAS.md`. The orchestrator logs
`averaging in memory` when the streamed outer step falls back, and that line means something is
wrong rather than merely slow.

**Clear `~/.dscp/data/shards/*` when no job is running.** A 360M job leaves about 4.8 GB behind;
six runs in one afternoon left 23 GB and filled the orchestrator's disk.
