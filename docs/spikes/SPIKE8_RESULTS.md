# Spike 8: cross-hardware tolerance calibration

**Question.** D14 verifies work within a tolerance rather than by hashing. What
should the tolerance be?

**Answer so far.** Wider than anyone had assumed. The same computation on an
RTX 3060 and the same machine's x86 CPU diverges by **2.15e-06** at float32,
which is **144x** Spike 2b's cross-CPU 1.49e-08. Verification at bfloat16 is
weak enough to be worth saying out loud.

## Reproduce

```
python3 scripts/ops/calibrate_tolerance.py --out mine.json
python3 scripts/ops/calibrate_tolerance.py --merge mine.json theirs.json
```

Nothing is downloaded. A small Llama decoder is built from config, the same seed
builds the same weights and the same activation on every backend, and the thing
compared is the **gradient of the stage input**, because that is what crosses
the wire and what a verifier would recompute. Comparing the loss instead would
hide divergence inside the backward pass, which is where the reductions that
differ actually live.

**No single machine can answer this question.** It is about differences between
architectures, and a laptop has one GPU. The output is JSON and `--merge`
combines runs from different machines, so the table below is a start rather than
a result.

## Measured

Two architectures, four decoder layers, 16384 gradient elements, torch 2.13.0 on
both. **Each GPU is compared against its own machine's CPU**, which is the point
of the design: the CPU is the control, so the two rows can be compared to each
other even though the GPUs are never in the same box.

| GPU | CUDA build | dtype | max abs | max rel |
|---|---|---|---|---|
| RTX 3060 Laptop, sm_86 (Ampere) | cu126 | float32 | 2.146e-06 | 4.081e-04 |
| RTX 5070, sm_120 (Blackwell) | cu129 | float32 | **1.669e-06** | 2.838e-04 |
| RTX 3060 Laptop, sm_86 | cu126 | bfloat16 | 3.125e-02 | 1.000e+00 |
| RTX 5070, sm_120 | cu129 | bfloat16 | **2.344e-02** | 2.000e+00 |

For comparison, Spike 2b, two consumer x86 CPUs at float32: **1.49e-08**.

### The cross-architecture result

**The tolerance is architecture-stable at this magnitude.** Ampere and Blackwell
land within 30% of each other against their own CPUs, 1.67e-06 against 2.15e-06,
and Blackwell is the *closer* of the two. A tolerance calibrated on one
architecture therefore admits the other, which is the property D14 needs and had
no evidence for.

That is the useful finding, and it is narrow on purpose: two architectures, one
vendor, one torch version, gradients from four decoder layers. It says nothing
about Apple Metal, about AMD, or about what happens at 36 layers instead of 4.

## What changed as a result

`daemon/accounting/tolerance.py` was calibrated on Spike 2b's cross-CPU figure
and both pairings failed it. The defaults are now measured:

| dtype | atol | rtol |
|---|---|---|
| float32 | 1.0e-06 | 1.0e-03 |
| bfloat16 | 2.0e-02 | 1.5e-01 |

Each is roughly double what the measurement required, because a maximum from one
pairing is a sample and not a bound.

## Two things worth taking seriously

**A GPU is not a fast CPU, for this purpose.** Two consumer x86 chips
disagreeing by 0.125 ULP is the mildest pairing in the whole design space. A GPU
rearranges reductions far more aggressively, across warps and shared memory, and
144x is what that costs. D14's "expect more again across CUDA architectures" is
now a number rather than an expectation, and it is still only one architecture
against one CPU.

**Verification at bfloat16 is weak, and the format is why.** Eight explicit
mantissa bits leave about three decimal digits. Admitting honest CPU-vs-GPU
disagreement takes a 15% relative tolerance, and a 15% tolerance admits a great
deal of dishonest work as well. A pool that cares about verification should
spot-check at float32 even when it trains at bfloat16. That is a real cost and
it should be a decision rather than a surprise.

## What this does not show

**The two GPUs were never compared directly**, only each against its own CPU.
That is a deliberate design and also a limit: it establishes that both sit the
same distance from a common reference, not that they agree with each other. A
direct comparison needs the same microbatch computed on both machines and its
gradients shipped, which is the redundancy path below.

**The CUDA builds differ**, cu126 on Ampere and cu129 on Blackwell, because
cu126 has no `sm_120` kernels at all. So the two rows differ in two variables
rather than one. Using each machine's own CPU as the control is what keeps that
from ruining the comparison, but it does not eliminate it.

**MPS is untested.** D3 puts Apple Silicon in v2, and the harness detects and
runs it, but no Apple machine has been available.

**Nothing verifies anything yet.** This calibrates the comparison; using it
needs the same microbatch computed twice on different machines, which is the
redundancy path, and that is not built. Credits currently record `verified` as
"corroborated by the stage's own group", which is a different and weaker claim,
and the two are kept distinct in the data on purpose.
