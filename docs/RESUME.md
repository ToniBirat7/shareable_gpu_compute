# Where we stopped: 2026-08-26

Read [`spikes/GOLDEN_RUN.md`](spikes/GOLDEN_RUN.md) first - it is the evidence behind all of this.

## One sentence

A real two-stage pipeline ran across two machines with four micro-batches and produced a merged
adapter; the third machine was deliberately left out because its GPU is in use, and the planner
now sizes jobs by what training actually costs rather than by what the weights weigh.

## What ran

Job `c3f99879c762`, Qwen3-4B bfloat16, 1 group x 2 stages, batch 2 x seq 320, 4 micro-batches.

    node-c  layers [0:26]  planned 11.62 GB  peak 10483 MB  5355 ms/step
    node-b  layers [26:36] planned  4.27 GB  peak  4841 MB  5320 ms/step
    314.6 MB across the wire each way per stage
    loss 0.799459 -> 0.025360, merged adapter 144 tensors over layers 0..35
    credits node-c 0.96738 / node-b 0.37207, both verified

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
2. **Gradient checkpointing.** There is none. It is why a 2 x 2048 micro-batch costs 0.9 GB per
   layer on Qwen3-8B and is now correctly refused on 8 GB cards. The largest remaining lever on
   model size by a wide margin.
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
