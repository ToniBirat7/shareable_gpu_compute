---
type: synthesis
title: "Fault Tolerance Findings"
domain: fault-tolerance
created: 2026-06-11
---

# Fault Tolerance Domain Findings

## Key finding

For a 2-node, 30s-max-job pipeline, per-job restart with client-side activation checkpointing (Petals model) dominates per-layer disk checkpointing on every cost axis: the overhead of writing safetensors per layer exceeds the restart cost for short jobs, and the hardware data shows interconnect failure (MTBE 800 node hours) is the dominant failure mode, not mid-job GPU memory errors (MTBE 26,093 node hours) — meaning jobs almost always fail at dispatch or handoff, not mid-layer.

## Recovery strategy

Phase 1 MVP recovery strategy: (1) Fix run_with_redundancy() drain bug immediately — add `await asyncio.gather(*pending, return_exceptions=True)` after cancel loop, and wrap `done.pop().result()` in a try/except to skip fast-failing exceptions and walk remaining done tasks for a valid result. (2) Use client-side activation checkpointing (checkpoint.py already exists) only at the pipeline stage boundary (node 1 output / node 2 input), not per-layer — one save per job, not N saves. (3) Set timeout at 10s for a 2-node pipeline: literature MTBE for interconnect is 800 node hours, but empirical slow-node detection should trigger well before the 30s job ceiling; 10s gives 3x the expected TinyLlama forward-pass latency on consumer GPU and still leaves 20s for a retry within the job budget. (4) run_with_redundancy() covers whole-job failures only; it cannot cover partial pipeline failures (node 1 succeeds, node 2 fails mid-forward) without plumbing the stage-boundary activation checkpoint into the retry path — that is Phase 2 scope.

## Checkpoint granularity

One checkpoint per job at the pipeline stage boundary (node 1 output tensor), stored client-side. Not per-layer. checkpoint.py already supports this; it just needs to be called at the right point in dispatcher.py.

## Timeout recommendation

10 seconds. This is 3-4x the expected TinyLlama forward-pass latency on consumer GPU, leaves 20s for a retry within the 30s job budget, and aligns with the interconnect-dominant failure mode where dead nodes fail fast rather than slow.

## Feasibility verdict

Achievable in Phase 1 with two targeted fixes to fault.py and one checkpoint call added at the stage boundary in dispatcher.py. No new infrastructure required.

## Synthesis

# Fault-Tolerance Synthesis — DSCP Phase 1 MVP

## Core Question: Per-Layer Checkpoint vs Per-Job Restart

For jobs capped at 30 seconds on a 2-node pipeline, **per-layer checkpointing is net-negative overhead**. A TinyLlama 1.1B model has 22 transformer layers; writing a safetensors file per layer adds 22 disk I/O operations per job on consumer NVMe (~1-3 ms each = up to 66 ms overhead, plus CUDA .cpu() transfer). The hardware failure data makes the tradeoff clear: GPU memory errors occur at MTBE 26,093 node hours — you will not encounter a mid-layer memory fault in Phase 1 testing. The dominant failure mode is interconnect/node failure at MTBE 800 node hours, which kills the entire node, not a single layer. A dead node means the activation at layer K is lost regardless of whether it was checkpointed to disk on that node.

The Petals model points to the right design: **one checkpoint per pipeline stage boundary, stored in client RAM** (or local disk), not per layer and not on the failing node. DSCP's existing `checkpoint.py` already does this — `save_checkpoint()` saves the full activation tensor at a given `layer_reached`. The correct Phase 1 usage is one save at the handoff point between node 1 and node 2.

## Recovery Decision Tree

```
Job dispatched
    │
    ├─ Node fails before first token ──► run_with_redundancy() catches via asyncio.wait
    │                                    Retry on alternate node, no checkpoint needed
    │
    ├─ Node 1 completes, activation in flight to Node 2
    │       │
    │       ├─ Node 2 fails ─────────► Load stage-boundary checkpoint
    │       │                           Replay to replacement node (O(1) comm round)
    │       │
    │       └─ Node 2 slow (>timeout) ► run_with_redundancy() cancel + drain
    │                                   Re-dispatch from checkpoint
    │
    └─ All nodes timeout ─────────────► TimeoutError, job fails, client retries full job
```

## Bug Fixes Required Before Phase 1 Ship

`run_with_redundancy()` in `daemon/scheduler/fault.py` has two bugs that must be fixed:

1. Missing drain after cancel: the `for t in pending: t.cancel()` block must be followed by `await asyncio.gather(*pending, return_exceptions=True)` — without this, cancelled tasks generate `task destroyed but pending` warnings and may leak CUDA memory.

2. Exception propagation from fast-failing tasks: `done.pop().result()` raises immediately if the first-completed task raised an exception (e.g., connection refused). The fix is to iterate all `done` tasks, collect exceptions, and only raise if no successful result exists.

## Timeout Recommendation

**Set `timeout_seconds=10.0`** for the 2-node pipeline. Rationale: TinyLlama on a consumer GPU (RTX 3060, ~10 TFLOPS FP16) runs a forward pass in roughly 2-3 seconds at batch size 1. A 10s timeout is 3-4x that latency, giving headroom for quantization overhead and PCIe transfer, while staying well inside the 30s job budget and leaving 20s for a single retry within the same job window. The current default of 30s means a failed node blocks the full job budget before the timeout fires.

## Phase 1 Scope Boundary

`run_with_redundancy()` handles **whole-job failures** — both replicas race, first success wins. It does not handle **partial pipeline failures** (node 1 succeeds, node 2 fails mid-forward). Covering that case requires threading the stage-boundary checkpoint path into the retry dispatch loop in `dispatcher.py`. This is the correct Phase 2 fault-tolerance milestone, not Phase 1. For Phase 1, document the partial failure mode as a known gap and let the client retry the full job.


## Bugs to fix

1. `daemon/scheduler/fault.py`: cancel + await losing tasks in `run_with_redundancy()`
2. `daemon/execution/checkpoint.py`: per-request checkpoint (not per-layer)

## Checklist

- [x] Petals fault model studied
- [x] Coroutine leak in fault.py identified
- [x] Activation caching pattern documented
- [x] Checkpoint granularity: per-request
- [x] Timeout: 30s per stage
