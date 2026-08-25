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

RTX 3060 Laptop (sm_86) against the same machine's x86_64 CPU, torch 2.13.0+cu126,
four decoder layers, 16384 gradient elements:

| dtype | pairing | max abs | max rel | elements outside the old tolerance |
|---|---|---|---|---|
| float32 | cpu vs cuda | 2.146e-06 | 4.081e-04 | 55 / 16384 |
| bfloat16 | cpu vs cuda | 3.125e-02 | 1.000e+00 | 2 / 16384 |

For comparison, Spike 2b, two consumer x86 CPUs at float32: **1.49e-08**.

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

**No two GPUs have been compared**, which is the pairing production actually
cares about. Both machines in this test bed are RTX 3060s, so cross-architecture
CUDA divergence is still unmeasured. The harness exists so that anyone with an
Ada or Hopper card can take the measurement and merge it in.

**MPS is untested.** D3 puts Apple Silicon in v2, and the harness detects and
runs it, but no Apple machine has been available.

**Nothing verifies anything yet.** This calibrates the comparison; using it
needs the same microbatch computed twice on different machines, which is the
redundancy path, and that is not built. Credits currently record `verified` as
"corroborated by the stage's own group", which is a different and weaker claim,
and the two are kept distinct in the data on purpose.
