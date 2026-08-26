# Where we stopped: 2026-08-26

Read [`spikes/GOLDEN_RUN.md`](spikes/GOLDEN_RUN.md) first - it is the evidence behind all of this.

## One sentence

**The three-node pipeline ran.** Qwen3-4B across all three GPUs with four micro-batches, a merged
adapter at the end, and it took three planner fixes to get there: training memory, position costs,
and reachability.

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

1. **Three stages**, which needs node-a's GPU free.
2. **Selective (MLP-only) recomputation.** Whole-block gradient checkpointing is built and
   measured: 2281 MB saved for 33% more time. The `7*intermediate` term is 82% of the stored
   activation and lives in the MLP, so recomputing only that should recover most of the memory
   for a fraction of the time.
3. **The activation coefficients are fitted to one architecture.** A differently shaped block
   will be mis-sized, and the failure is an OOM the planner did not predict.
4. **The planner does not model reachability, host RAM, or disk.** An unreachable pair reads as
   unmeasured and unmeasured is treated as free.
5. **Nothing verifies arithmetic.** D14 settles on group corroboration, which is agreement, not
   correctness. Real verification needs the same micro-batch computed twice.
6. `POST /shard` still has no callers. D8's relay is specified and unbuilt. The repo is private,
   so the one-line installer 404s; `DSCP_DIST=<dir>` is the working route.

## Machine state

Everything lives under one `DSCP_HOME` per machine, so `scripts/ops/teardown.sh` removes it all.

    node-a  /run/media/tonibirat/TOSHIBA_EXT/dscp   Tier 2, GPU shared - leave alone
    node-b  ~/dscp                                  Tier 1 in the test bed, disk tight
    node-c  ~/.dscp                                 Tier 1 anchor, orchestrator lives here

All three hold Qwen3-4B (8.05 GB, 3 shards) and today's binary and trainer.
