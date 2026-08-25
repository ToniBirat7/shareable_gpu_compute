# The Golden Run: the real trainer, the real orchestrator, real hardware

2026-08-25. Horizon 1, partially completed. Everything the control plane does was verified
end to end on real GPUs for the first time; the three-node pipeline was set up and blocked on
a model download, not on the system.

Until now every "live" check used a stand-in process emitting the same JSON lines the trainer
emits. This is the first run where `worker/trainer.py` itself trained on a GPU, reported through
`dscp-worker` to a real orchestrator, and produced a downloadable adapter.

## The pool

| node | GPU | VRAM | host RAM | role | reached by |
|---|---|---|---|---|---|
| node-a | RTX 3060 Laptop, sm_86 | 6.4 GB | 30 GB | Tier 2 volunteer | local |
| node-b | RTX 3060 Laptop, sm_86 | 6.1 GB | 31 GB | Tier 2 volunteer | Oracle jump, LAN 192.168.10.22 |
| node-c | RTX 5070, sm_120 | 12.8 GB | **7 GB** | Tier 1 anchor | LAN 192.168.10.233 |

## What ran

Job `b0c5e0325954`, SmolLM2-135M at float32, 1 group x 1 stage on node-c, 24 steps.

    loss 1.089517 -> 0.262929      24 points, stride 1
    peak VRAM 1585.3 MB            wall 1.11 s
    adapter 120 tensors, 1858832 bytes, rank 8, alpha 16, q_proj/v_proj, layers [0,30]
    merged adapter downloadable at 1858744 bytes
    credits 0.00783, 7.83 TFLOPs, settled and verified

Registration, phi health, planning, assignment, trainer launch, progress forwarding, the loss
curve, checkpoint upload at step 19, final upload at step 23, merge, and settlement all worked
without intervention. The dashboard served all four pages against it.

## Three things the run found that no test could

### The anchor was being parked at the end of the pipeline

`_link_owners` gives a boundary to a Tier 1 machine when one is adjacent, and that is correct.
But nothing made the *ordering* put the anchor where it touches the most boundaries. On this pool
the anchor sorted to stage 0, so it answered one boundary and the other joined two volunteer
laptops - the single case D16 exists to prevent.

It is not theoretical. The resulting plan asked node-a to answer on port 47601, and node-a's ufw
opens 47600 and nothing else. The run would have hung on connect, which is the worst place for a
planning error to surface.

`_order_by_link` now scores anchor placement above throughput: fewest volunteer-to-volunteer
boundaries first, then maximin bandwidth. On this pool that puts node-c in the middle, where it
answers both boundaries, and every dial goes toward the one machine every peer can reach.

A preference, not a guarantee. With more volunteers than interior positions some boundary must
still join two of them, and **nothing here measures whether a pair can actually connect**. The
planner models throughput, and an unreachable pair is not slow, it is impossible. That gap is
still open.

### Host RAM, not VRAM, was the real ceiling

`load_stage` called `from_pretrained` and only then replaced unowned layers with `nn.Identity`.
The whole model is built in host memory before it can be sliced, so a stage cost the full model
in RAM no matter how few layers it held.

node-c is the proof: **12.8 GB of VRAM behind 7 GB of RAM**. The machine with the most VRAM in
the pool could not take any job needing three stages, and the planner had no idea, because it
sizes against VRAM alone.

The loader now builds on the meta device, drops unowned layers there, and streams only the
surviving tensors from the mmap'd safetensors straight to the device. Peak host memory is one
tensor rather than one model. Verified against the old path on real weights: 93 state_dict
tensors and 2 buffers, **worst |diff| exactly 0.000e+00**, and a middle stage's forward output
identical to the byte.

### A middle stage was carrying a vocabulary it never used

The planner charges `embedding_bytes` to stage 0 and `lm_head_bytes` to the last stage, and adds
the embedding again to the last stage when weights are tied. The old loader kept both on *every*
stage, because only the layer list was ever pruned. So a middle stage silently held a whole
vocabulary the plan had not budgeted - 1.56 GB on Qwen3-4B at float32.

`embed_tokens` runs only when `first` and `run_epilogue` only when `last`, so a middle stage
genuinely needs neither. The streaming loader now leaves both on meta, at zero bytes, and the
loader's arithmetic matches the planner's again. It also skips any checkpoint shard holding
nothing the stage owns, so a stage can run against the share of a checkpoint its own layers
live in.

## A fourth: the pipeline never pipelined

`launch_trainer` never passed `--microbatches`, so every stage ran the trainer's default of 1.
With one micro-batch a P-stage pipeline is P GPUs doing the work of one, in sequence. Spike 6
saw this and recorded it as "real speedup needs microbatching"; nothing had wired it.

It could not be an environment variable, because `stage_schedule` is built from it and two stages
that disagree deadlock waiting for sends the other will never make. `steps` and `microbatches`
are now part of the job: submitted once, stored, planned, carried in the assignment, and passed
to every stage from the same source.

## What is still unfinished

The three-node pipeline run itself. Qwen3-4B at float32 is the job it was built for: 14.86 GB of
VRAM, which needs all three machines, against 8.06 GB on disk, because upcasting a bfloat16
checkpoint doubles VRAM without doubling the download. node-a and node-c hold the weights;
node-b's download stalled twice on the office uplink and stopped at 6.3 GB of 8.06.

Everything else is in place and verified: the plan, the port arithmetic, the reachability, the
binary, the runtimes, the orchestrator, the dashboard.
