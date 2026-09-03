# Where we stopped: 2026-09-03

Read [`DECISIONS.md`](DECISIONS.md) for what is settled and why.
Read [`ROADMAP.md`](ROADMAP.md) for what is left.
Read [`reference/GOTCHAS.md`](reference/GOTCHAS.md) before touching the pool.

## One sentence

**D21's first workload ran end to end on three GPUs.** SmolLM2-135M, from scratch, three
data-parallel groups, nine DiLoCo outer steps, and an artefact that loads and generates - and
getting there cost eighteen defects that no test could have found, because every one of them was
a value that was correct on both sides of a boundary and crossed neither.

## What ran

Job `80517fa859eb`, SmolLM2-135M, bfloat16, `--mode pretrain --init random --optimizer adamw8bit`,
3 groups x 1 stage, batch 2 x seq 512, 2 micro-batches, 200 steps, sync every 20.

    node-c  g0  2246 MB  94.6 ms/step   train 11.2650 -> 6.2991   held-out 7.0702 -> 6.3510
    node-a  g1  2196 MB  205.5 ms/step  train 11.4426 -> 6.1583   held-out 7.1038 -> 6.3422
    node-b  g2  2196 MB  252.6 ms/step  train 11.3485 -> 6.0154   held-out 7.0733 -> 6.3442

Planned 2140 MB against 2246 measured: **5% under**, from 29% before the full-weight term.

The three held-out losses land within **0.009 of each other** across disjoint corpus spans. That
spread is the outer sync, measured: without it the groups train on different data and drift.

The artefact is 269 MB of bf16, 272 tensors, 134.5M parameters, layers 0..29 complete, and it
loads into `AutoModelForCausalLM` with nothing missing but the tied `lm_head`.

**The model is not the result.** 4.3M tokens against the ~2.7B a 135M model wants is 600x short of
Chinchilla, so it has learned unigram frequency and little else. The stack is the result.

## The one lesson worth carrying

Eighteen defects, and almost all of them had the same shape: **a field present on both sides of a
boundary and crossing neither**, or a value read eagerly that nobody needed.

`mode`, `init`, `optimizer` and `sync_every` each sat on the Job and on the trainer's command line
with nothing carrying them between - so no submitted job could ever pre-train, and **DiLoCo had
never once run** while the orchestrator reported an outer schedule the whole time. `Reply` derived
`Default`, giving `restart_at: 0` where the "not rewound" sentinel is `-1`, so one dropped progress
POST rewound a live run to step 0. And `adapter_shards()` returns models: `sync_open` called it to
ask whether anybody had arrived at the barrier, which on the 135M run was **807 MB read and
discarded every ten seconds for a boolean**.

The unit suite was green through every one of them.

## Verify with one command

`./scripts/ops/verify.sh` - ruff, mypy, both test images, cargo build/test/clippy, install.sh,
upgrade, tsc. 1461 Python tests in the fast image, more with a CPU torch, 39 in Rust.

## Before the next run

**Deploy as a unit.** `scripts/ops/deploy.sh` moves the binary, the trainer and `daemon/` together,
and it now *builds* what it deploys: it used to read `target/<triple>/release/`, which a plain
`cargo build --release` does not write, so it shipped a day-old binary and printed success.

**Nothing may hold a whole model on the orchestrator.** node-c is 7 GB of RAM behind a 12 GB card.
Every path that once did now streams - see the streaming rule in `reference/GOTCHAS.md`. The
orchestrator logs `averaging in memory` when any of it falls back, and that line is the signal
that something is wrong rather than merely slow.
