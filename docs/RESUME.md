# Where we stopped: 2026-09-09

Read [`DECISIONS.md`](DECISIONS.md) for what is settled and why.
Read [`ROADMAP.md`](ROADMAP.md) for what is left.
Read [`reference/GOTCHAS.md`](reference/GOTCHAS.md) before touching the pool.

## 2026-09-09: O1 is running, and getting it to run found four defects

Sprints A-G are done and pushed; v0.6.0 is released with signed assets. O2 is answered and in
`research/RESEARCH_REGISTER.md`: **362M across two groups is 107.9 s per outer step, of which the
averaging is 105 s**, so int8 pseudo-gradients would not help and the interpreted loop is what
costs.

O1 - does outer momentum help on a real language model - is the last thing outstanding before
Sprint H can be designed, because the staleness rule scores a late contribution by its cosine to
the momentum vector and that vector is identically zero at the project's own default.

**Three attempts were thrown away, and each was thrown away for a different defect.** Every one of
them was loud in the orchestrator's log and silent in the job's own report, which is the pattern
worth carrying forward:

1. **No warmup existed.** `--warmup-steps` was on the trainer and reachable by no job, so every
   from-scratch run this project has done trained at peak learning rate from step 0. Both spikes in
   the first attempt were the step immediately after an outer sync. Wired through all five
   boundaries; with `warmup_steps 50` and `microbatches 4` the run has no spikes at all.
2. **A stage that finished was handed the run again from random init**, because a trainer that
   completes exits exactly like one that died and `assignment_for` allowed RUNNING so the second
   could rejoin. With `G > 1` the groups finish minutes apart by construction, so the faster one
   restarted every time. Its held-out curve was two runs concatenated.
3. **A second worker on the machine read as foreign GPU load**, so each yielded during the other's
   step and four of ten barriers averaged one group. `DSCP_GUARD_GPU=0` for an experiment that owns
   the machine; the guard is committed from assignment acceptance now.
4. **The corpus scan guard was sized on the lease**, which D25 made one interval long, so
   `width_of_span // count` floored to zero and **every job with `sync_every` set ran with four
   windows of slack**. It dies the first time four held-out windows fall together - one position in
   10,000, against 2,000 read per group per run. A coin flip whether a run survives.

### How to pick it up

    ./scripts/ops/o1_momentum.py --steps 500 --sync-every 50 --eval-every 50 \
        --patience 5400 --shards "$DATA/dscp/data/shards"

Two workers on node-a (`o1-a`, `o1-b` homes, both symlinking `dscp/repo`), started with
`DSCP_GUARD_GPU=0` and `DSCP_GUARD_TEMP_C=89`, against an orchestrator run from the repo on
`dscp/data/o1.db`. The runner writes `research/o1-results.json` **after every run**, not at the
end, and records what makes a run comparable beside its number: closed outer steps, excused groups,
per-group restarts. It prints `NOT COMPARABLE` when any of those is non-empty.

**A held-out loss without those fields is a number that looks like a measurement.** That is the
whole lesson of the day.

## One sentence

**A 362M model trained from scratch on 127M tokens of real text across two data-parallel groups,
with three DiLoCo outer steps and no restarts** - and getting there cost nine defects, every one
of which needed more than one machine and a model big enough for the orchestrator to have real
work to do.

## What ran

Job `7d4b12ab66ee`, SmolLM2-360M, `--mode pretrain --init random --dtype bfloat16 --optimizer
adamw8bit`, seq 1024, batch 3 x 4 micro-batches, `recompute block`, 600 steps, `sync_every` 150.
Two groups of one stage: node-c and node-a. **Finished `done` with `restarts: 0`.**

    node-c  g0  3002 MB  10.3 min   train 10.939 -> 5.915   held-out 6.7921 -> 5.9159
    node-a  g1  2952 MB  48.6 min   train 10.959 -> 5.912   held-out 6.7577 -> 5.9203

`ln(49152) = 10.80`, so step 0 is a genuine random initialisation.

**The two held-out losses land within 0.0044 of each other**, across disjoint corpus spans. That
gap is the outer sync, measured: the groups see different data and would otherwise drift apart.
The drift the orchestrator reports says the same thing from the other side -
**0.0000, then 0.0077, then 0.0045** - zero on the first step by construction, because it seeds
from the mean and has nothing to compare against, then falling as the groups converge.

node-a takes 4.7x as long per step as node-c, and the barrier is what that costs: node-c spends
most of the run parked at a boundary waiting. A pool of unequal machines pays for its slowest
group, which is the trade D17 accepts on purpose.

**The model is still not the result.** 127M tokens against the ~7.2B a 362M model wants is 57x
short of Chinchilla. The stack is the result.

## The corpus

**127,249,409 tokens** of `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, revision
`87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, 120,000 documents, 0 skipped. 124,267 windows,
254 MB, cache key `318eaf495654bdcf9c54528cfbc06988`. Built in 4.2 minutes at **2.4 MB of peak
memory**, against the 4.3 GB the old build path would have needed.

**The key above is stale, and the spec is what should have been written down.** Rebuilding on
2026-09-09 from the description in this section produced `08bfce3335cc8d4ae4d9cb784b8fe303` - a
**byte-identical** file under a different name, checked with `cmp` - so nothing since could hit the
recorded key and every node rebuilt. The submit body that reproduces it is:

```json
{"source": "hf:HuggingFaceFW/fineweb-edu", "config": "sample-10BT",
 "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
 "max_documents": 120000, "holdout": 0.1}
```

at `seq_len: 1024` with SmolLM2's tokeniser. A digest identifies a corpus; only the spec reproduces
one.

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

- **The planner over-estimates a full-weight stage by 60%**: `needs 5.14 GB but only 5.09 GB is
  usable` against a measured 3.222 GB for that exact stage. It misses by 50 MB and plans a
  two-stage pipeline instead, which has one group and therefore no DiLoCo at all. At 360M on this
  pool **batch 3 plans G=2 x P=1 and batch 4 does not**, and nothing says why.
- A plan deeper than `p_min` blames "pinning 0 layers to the submitter" even when nothing is
  pinned. The real reason is in `last_error` and is discarded.
- **The orchestrator is unreachable for one to two minutes during each outer step.** Every worker
  sees `error sending request` and the dashboard stops answering. Nothing now *breaks* because of
  it - the stall clock and the liveness check both allow the whole exchange - but it is the reason
  those allowances have to exist, and it will get worse with more groups. node-c is the
  orchestrator, a worker holding 3 GB on its card, and the machine doing the averaging, on 7.7 GB
  of RAM.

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
