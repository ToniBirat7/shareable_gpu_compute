# Where we stopped: 2026-08-30

Read [`ROADMAP.md`](ROADMAP.md) for what is next and what is blocked on a decision.
Read [`spikes/GOLDEN_RUN.md`](spikes/GOLDEN_RUN.md) for the evidence behind the run below.

## One sentence

**The three-node pipeline ran, and v0.2.0 closed around it.** Qwen3-4B across all three GPUs, and
then the work that makes it survivable: recovery, cancellation, restart, logging, a health check
that can fail, a frame checksum, a lock, and tests for the trainer.

## Since 2026-08-26

Ten issues closed. In the order they landed:

| | |
|---|---|
| #9, #11 | recovery fires for reported errors; the Docker entry point starts the orchestrator |
| #13 | a job can be cancelled, and the stop reaches a stage that is training |
| #15 | structured logging, a `dscp.audit` channel, `/api/v1/health` that answers 503, `/api/v1/metrics` |
| #17 | CRC-32 in the frame header; keepalive and `TCP_USER_TIMEOUT` instead of a socket timeout |
| #18 | one reentrant lock across the registry, queue and dispatcher; the upload caps while reading |
| #40 | `worker/` in the test image, 25 trainer tests, both lifespans exercised, `verify.sh` |

**Verify with one command:** `./scripts/ops/verify.sh` - ruff, mypy, both test images, cargo
build/test/clippy, tsc. 1137 tests in the fast image, 1166 with a CPU torch, 3 in Rust.

**One thing to know before the next run.** #17 changed the wire format (`!QB` to `!QBI`). An old
stage talking to a new one fails as `FrameTooLarge`, not as a version mismatch, so the pool has to
be redeployed as a unit: `scripts/ops/deploy.sh` moves the binary, the trainer and `daemon/`
together, and that is now load-bearing rather than tidiness.

## What ran

Job `691fcdd6f3c4`, Qwen3-4B bfloat16, 1 group x **3 stages**, batch 2 x seq 256, 4 micro-batches.

    node-a  [0:9]   embedding  planned 4.91 GB  peak 4441 MB  5390 ms/step  251.7 MB each way
    node-c  [9:27]  middle     planned 6.73 GB  peak 6171 MB  5362 ms/step  503.3 MB each way
    node-b  [27:36] head       planned 3.68 GB  peak 4175 MB  5315 ms/step  251.7 MB each way
    loss 1.000471 -> 0.039341, merged adapter 144 tensors over layers 0..35
    credits 0.26789 / 0.53578 / 0.26789 - 1:1:2 against a 9:9:18 split

The middle stage moved exactly twice the bytes of either end, which is two boundaries against
one, and the credits arrive at the same ratio by a different route. Both are the run checking
itself.

Earlier the same day, two stages on node-c and node-b: job `c3f99879c762`, 11.62/4.27 GB planned
against 10483/4841 MB peak, loss 0.799459 -> 0.025360.

## To resume

**1. Bring the stack up.** Full runbook in [`reference/DEPLOYMENT.md`](reference/DEPLOYMENT.md).
Orchestrator on node-c bound to `0.0.0.0`, dashboard on node-a pointed at
`http://192.168.10.233:8000`, one agent per machine. Kill the old orchestrator **by pid** first:
`nohup` on a bound port fails silently and leaves the old process serving, which looks like a
change that will not take effect.

**2. The three-stage run needs node-a's GPU.** Qwen3-4B at float32 is 16.13 GB and needs all
three. Under honest accounting the pool cannot hold it at batch 2 x 256; it plans only at
batch 1 x 128 with two micro-batches, and even then node-c sits at 10.77 GB of 11.27. Ask before
running it - node-a's GPU is shared with a Speech-to-Text service holding about 2.4 GB.

**3. Tier is a deliberate choice here.** node-b runs as `DSCP_TIER=1` in the test bed, standing
in for a second lab machine. A pool with one anchor can never run a pipeline (see below), and a
real department has several. Do not read it as a claim that a volunteer laptop is infrastructure.

## The two findings worth carrying forward

**The planner was 42% under on memory.** It counted weights and a KV proxy and no training memory
at all. Now calibrated to three measurements, reproducing them to 0.4%. Activations live at the
*compute* precision, so a QLoRA job's are bfloat16 even though its weights are half a byte; and
1F1B keeps `P - i` micro-batches alive at stage `i`, so the first stage is the expensive one.

**One Tier 1 machine can never run a pipeline.** `admit()` sizes against the anchors alone (D16)
and `solve()` splits only when a model does not fit (D6). If it fits the anchor it gets one stage;
if it does not, admission refuses it. Neither decision says this alone. It means the binding
constraint on a deployment is the number of anchors, not the total VRAM.

## Open, in the order they matter

Full reasoning and the dependency graph are in [`ROADMAP.md`](ROADMAP.md). In short:

**Four decisions are waiting on a person**, and three of them block v0.3.0 entirely.
How the loss sees the labels (#20 - it changes D12's text), where the data comes from (#19), what
G>1 does until DiLoCo exists (#12 - the last thing holding v0.2.0 open), and whether all-linear
LoRA becomes the default (#21).

**Three things need no decision and can start now.**

1. **#22, the architecture harness.** Four of fifteen entries in `SUPPORTED_MODEL_TYPES` have ever
   been run. Two are *silently wrong* rather than crashing - gemma2's logit softcapping and
   cohere's `logit_scale`, which on Command-R is 0.0625, so the loss temperature is 16x off. They
   produce a plausible loss curve while not training that model.
2. **#21, discover LoRA targets by module type** rather than literal attribute name. Fixes the
   adapter-quality problem and two architectures at once - Phi-3's fused `qkv_proj` and DeepSeek's
   MLA, which has no `v_proj`. Add a schedule while there: today it is `AdamW(lr)` and nothing
   else, no warmup, no clipping, no dropout.
3. **#26, pin `attn_implementation`.** The fitted memory model has no attention-score term, which
   is what an SDPA kernel that never materialises them looks like. A silent fallback to eager
   attention makes the planner wrong by a quadratic term.

Still true and still unfixed: the activation coefficients are fitted to one architecture; the
planner models neither host RAM nor disk; D14 corroborates step counts rather than arithmetic
(#33); `POST /shard` has no callers and D8's relay is unbuilt (#34); the repo is private so the
one-line installer 404s and `DSCP_DIST=<dir>` is the working route.

## Machine state

Everything lives under one `DSCP_HOME` per machine, so `scripts/ops/teardown.sh` removes it all.

    node-a  /run/media/tonibirat/TOSHIBA_EXT/dscp   Tier 2, GPU shared - leave alone
    node-b  ~/dscp                                  Tier 1 in the test bed, disk tight
    node-c  ~/.dscp                                 Tier 1 anchor, orchestrator lives here

All three hold Qwen3-4B (8.05 GB, 3 shards) and today's binary and trainer.
