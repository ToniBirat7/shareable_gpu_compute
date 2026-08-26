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

---

# Day two: a real pipeline, and what the planner was not counting

2026-08-26. The multi-stage run happened. It is two machines rather than three, because
the user's own GPU was in use by another service and was deliberately left alone.

## The run

Job `c3f99879c762`, Qwen3-4B at bfloat16, 36 layers, **1 group x 2 pipeline stages**,
batch 2 x sequence 320, **4 micro-batches**, 24 steps.

| | node-c (RTX 5070, sm_120) | node-b (RTX 3060 Laptop, sm_86) |
|---|---|---|
| layers | [0:26], holds embedding | [26:36], holds head |
| planned | 11.62 GB | 4.27 GB |
| peak VRAM | 10483 MB | 4841 MB |
| per step | 5355 ms | 5320 ms |
| across the wire | 314.6 MB sent, 314.6 MB received | 314.6 MB sent, 314.6 MB received |
| adapter | 104 tensors | 40 tensors |

    loss 0.799459 -> 0.025360 over 24 steps
    merged adapter 144 tensors, layers 0..35 contiguous, PEFT convention
    credits node-c 0.96738, node-b 0.37207, both verified

The credit split is 72/28 against a 26/10 layer split, which is the same number twice.
Both stages ran within 35 ms of each other per step, which is what a pipeline in lockstep
looks like when neither end is starved.

## The planner was 42% under, and now it is not

The single-stage run of the same model measured **11509.3 MB** against a plan of **8.08 GB**.
The profiler counted weights and a KV-cache proxy, and modelled no training memory at all: no
activations kept for the backward pass, no logits, nothing. Every tight plan before this was
tight against the wrong number.

Three measurements on node-c, one stage, isolating the terms:

| batch x seq | micro-batches | tokens per micro-batch | peak |
|---|---|---|---|
| 2 x 256 | 4 | 512 | 11509.3 MB |
| 2 x 256 | 1 | 512 | 11503.4 MB |
| 1 x 128 | 4 | 128 | 9009.3 MB |

Two things fall straight out. **Micro-batches cost nothing on a single stage** - 5.9 MB between
m=1 and m=4 - because 1F1B on one stage is F, B, F, B and only one is ever alive. And memory is
**linear in tokens per micro-batch**: 6.51 MB per token, of which 0.6077 is exactly
`vocab x 2 bytes x 2`, the logits and the copy cross-entropy holds while it computes log-softmax.
Attention scores never appear, which is what an SDPA kernel that does not materialise them looks
like.

That gives the model now in `profile_config`:

    activation_bytes_per_token = (6 * hidden + 7 * intermediate) * compute_bytes   # per layer
    logit_bytes_per_token      = vocab * compute_bytes * 2                         # last stage

`compute_bytes`, not storage bytes: a quantised base still computes in bfloat16, so sizing a
QLoRA job's activations at nf4's half byte would understate them fourfold on the part of the job
quantisation does not shrink. It reproduces all three measurements to within 0.4%.

Against the two-stage run it came out **11% over on node-c and 13% under on node-b** - the last
stage holds more than one micro-batch's logits, because the trainer accumulates `held_loss`
across the schedule. Still worth having: 13% is a margin, 42% is an OOM.

## What a stage is charged now

- weights and the KV proxy, as before
- `layers x activation_bytes_per_token x tokens x in_flight`, where `in_flight = P - i`, because
  1F1B keeps that many micro-batches alive at stage `i` and the backward pass has to read all of
  them. Charging one understated a first stage by a factor of P.
- `logit_bytes_per_token x tokens`, last stage only

The last two come off each peer's capacity *before* layers are dealt, for the same reason the
vocabulary does: a fixed cost added after a proportional split is a cost the split never saw.

## One anchor can never run a pipeline

The job was rejected before it ever planned:

    Tier 1 alone cannot hold this job: stage 0 on node-c needs 12.33 GB but only 11.85 is usable

That is D16 working. `admit()` sizes against the Tier 1 machines alone, so a job must be
completable by the anchors without any volunteer. Put that beside D6, which splits only when a
model does not fit, and the two compose into something neither says on its own:

**A pool with one Tier 1 machine can never run a multi-stage job.** If the model fits the anchor,
D6 gives it one stage. If it does not, D16 refuses it. There is no model in between.

Not a bug in either decision - it is what they mean together, and it says the binding constraint
on a deployment is the number of anchors, not the total VRAM. The run above needed node-b
declared Tier 1, which is a **test-bed stand-in for a second lab machine**, not a claim that a
volunteer laptop is departmental infrastructure. A real department has several lab machines and
would not notice this; a three-machine test bed with one office VM notices immediately.

## Still open

- **Three stages.** Qwen3-4B at float32 is 16.13 GB and needs all three machines. Under honest
  accounting the pool cannot hold it at batch 2 x 256; it plans only at batch 1 x 128 with two
  micro-batches, and then node-c sits at 10.77 GB of 11.27. It needs the third GPU free.
- **Gradient checkpointing.** There is none, which is why a 2 x 2048 micro-batch costs 0.9 GB per
  layer on Qwen3-8B and the planner now correctly refuses it on 8 GB cards. This is the single
  largest lever left on model size.
- The activation coefficients are fitted to **one architecture**. A block shaped differently will
  be mis-sized, and the failure mode is an OOM the planner did not predict.

---

# Three nodes, three GPUs, one pipeline

2026-08-26, later. Node A's GPU came free, and the run went across all three machines.

Job `691fcdd6f3c4`, Qwen3-4B at bfloat16, **1 group x 3 pipeline stages**, batch 2 x sequence
256, **4 micro-batches**, 24 steps.

| | node-a (RTX 3060) | node-c (RTX 5070) | node-b (RTX 3060) |
|---|---|---|---|
| stage | 0, holds embedding | 1, middle | 2, holds head |
| layers | [0:9] | [9:27] | [27:36] |
| planned | 4.91 GB | 6.73 GB | 3.68 GB |
| peak VRAM | 4441 MB (-9.6%) | 6171 MB (-8.3%) | 4175 MB (+13.5%) |
| per step | 5390 ms | 5362 ms | 5315 ms |
| across the wire | 251.7 MB each way | **503.3 MB each way** | 251.7 MB each way |
| adapter tensors | 36 | 72 | 36 |

    loss 1.000471 -> 0.039341 over 24 steps
    merged adapter 144 tensors, layers 0..35 contiguous
    credits node-a 0.26789, node-c 0.53578, node-b 0.26789 - all verified

Two numbers check the whole thing against itself. **The middle stage moved exactly twice the
bytes of either end** - 503.3 against 251.7 - because it has two boundaries and they have one.
And the credits came out 1:1:2 against a 9:9:18 layer split, which is the same ratio arriving by
a completely different route. All three stages stayed within 75 ms of each other per step.

## Reachability had to be modelled first

The obvious plan - node-c, then node-b, then node-a - cannot be wired at all. Measured:

| dials -> | node-a | node-b | node-c |
|---|---|---|---|
| **node-a** | - | blocked, every port | open |
| **node-b** | open, **47600 only** | - | open |
| **node-c** | blocked | blocked | - |

**node-a and node-b can never be adjacent.** A->B is blocked outright, and B->A works only on
47600 while boundary `j` binds `base + j`, so B->A is unusable at any boundary past the first.
Node-c is the only machine every peer can dial, so node-c must be the middle stage - and nothing
in the planner could express that. `_order_by_link` ranked by anchor placement and throughput, and
`_link_owners` chose a listener by tier, which is a *proxy* for having a reachable address rather
than the fact itself.

Both now consult measured links, and both only ever act on positive evidence:

- **Ordering** counts boundaries where neither peer has been measured reaching the other, and
  minimises them ahead of anchor placement and ahead of bandwidth. A boundary nobody can open is
  not a slow boundary, it is a stage hanging on connect forever.
- **Link ownership** keeps the tier's choice unless nobody has been measured reaching it *and*
  somebody has been measured reaching the other end. Then the other end answers.

With nothing measured, every order and every listener comes out exactly as before, so this
changed no plan that was already being made. With the two real links recorded -
`node-a -> node-c` at 59.97 MB/s and `node-b -> node-c` at 53.91 - the solver put node-c in the
middle on its own and handed it both boundaries, on 47600 and 47601, which is what the firewalls
allow.

`node-b -> node-a` is deliberately **not** recorded. It works, but only on 47600, and the planner
models reachability per pair rather than per port. Recording it would let the solver put node-a
and node-b adjacent at a boundary whose port that link cannot carry. Per-port reachability is the
honest version of this and does not exist yet.

## What the pool looked like

Both other GPUs in the building were busy and were left alone: a Speech-to-Text service on
node-a earlier in the day, and `nepali-v5` holding 2456 MB on node-c throughout this run. The
plan above is against 9.26 GB of usable VRAM on the 5070, not its 11.85. Qwen3-4B at **float32**
is 16.13 GB and was refused for exactly that reason - it needs the third of node-c that
`nepali-v5` was using.

All three machines were declared Tier 1, which is a **test-bed stand-in for three lab machines**.
Without it D16 refuses the job outright, per the one-anchor result above.
