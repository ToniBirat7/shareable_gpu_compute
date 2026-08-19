---
type: synthesis
title: "Pipeline Parallelism Findings"
domain: pipeline-parallelism
created: 2026-06-11
---

# Pipeline Parallelism Domain Findings

## Key finding

Two-node TinyLlama-1.1B pipeline parallelism is feasible at interactive speed: single-token decode latency is ~5.4 ms per step (memory-bandwidth-dominated at 0.245 ms/layer), network transfer costs only 32 µs per decode step, and the M=1 bubble penalty doubles wall-clock time but still stays well within interactive thresholds — the real constraint is per-step RTT on WAN, not bandwidth.

## Activation tensor sizes

```json
{
  "seq_len=1 (decode, bf16)": "4,096 bytes = 4 KB",
  "seq_len=128 (short prefill, bf16)": "524,288 bytes = 512 KB",
  "seq_len=512 (long prefill, bf16)": "2,097,152 bytes = 2 MB"
}
```

## Pipeline bubble

For K=2 pipeline stages and M=1 micro-batch (single interactive request), the GPipe bubble fraction formula gives (K-1)/(M+K-1) = 1/1 = 50%. Node A runs its 11 layers, then sits idle while Node B runs its 11 layers; Node B is idle during Node A's pass. Wall-clock latency equals the sum of both nodes' compute — no overlap is possible for a single request. With M=8 concurrent requests treated as micro-batches, bubble drops to (2-1)/(8+2-1) = 1/9 = 11.1%, recovering most of the throughput efficiency.

## TTFT estimate

~5.4 ms per decode step: Node A (layers 0-10) = 11 × 0.245 ms = 2.69 ms; network transfer of 4 KB at 125 MB/s = 0.033 ms; Node B (layers 11-21) = 11 × 0.245 ms = 2.69 ms. Compute time dominates — the 32 µs transfer is 0.6% of total latency. For prefill at seq=128, the 512 KB transfer adds 4.2 ms (~30% of prefill compute), making network non-negligible for prompt-heavy workloads above seq_len=64.

## Bandwidth per token

0.039 MB/s at 10 tokens/sec (40 KB/s), which is 0.033% of a 1 Gbps link. Formula: 2048 hidden_dim × 1 token × 2 bytes (bf16) = 4 KB per decode step per step crossing the node boundary. Link saturation would require 30,518 tokens/sec — physically impossible for a single model stream. Bandwidth is a non-constraint for decode on any link faster than ~1 Mbps.

## Feasibility verdict

CONDITIONAL GO. Two-node TinyLlama pipeline parallelism is technically feasible and delivers interactive-speed decode (~185 tok/s theoretical, ~30–60 tok/s visible on LAN with M=1). The 50% pipeline bubble for single-request mode is the primary efficiency cost — not network bandwidth, which is negligible for decode. Conditions: (1) nodes must be on LAN or low-RTT WAN (RTT below ~20 ms keeps step latency under 30 ms); (2) the DSCP scheduler must pipeline multiple concurrent user requests as micro-batches to recover throughput efficiency; (3) for prefill with seq_len > 64, the network transfer cost (4.2 ms at seq=128) becomes significant and should factor into node selection in scheduler/pipeline.py. The implementation in daemon/scheduler/pipeline.py and daemon/execution/runner.py needs tensor serialization at the layer boundary and RTT-aware node selection — both tractable engineering tasks with no fundamental blockers.

## Synthesis

# Pipeline Parallelism: TinyLlama-1.1B on Two RTX 3060 Nodes

## Configuration

- Model: TinyLlama-1.1B (22 transformer layers, hidden_dim=2048, GQA 32Q/4KV, FFN intermediate=5632, bf16)
- Split: Node A = layers 0–10 (11 layers), Node B = layers 11–21 (11 layers)
- Hardware: RTX 3060 × 2, memory bandwidth 360 GB/s each, connected via 1 Gbps LAN

## Activation Tensor at the Node Boundary

The only data crossing the network is the hidden-state tensor output at layer 10, shape `[seq_len, 2048]` in bf16.

| seq_len | Tensor size (bf16) | Transfer time @ 1 Gbps |
|---------|-------------------|------------------------|
| 1 (decode) | 4 KB | 32.8 µs |
| 128 (short prefill) | 512 KB | 4.2 ms |
| 512 (long prefill) | 2 MB | 16.8 ms |
| 2048 (max context) | 8 MB | 67.1 ms |

For autoregressive decode the tensor is trivially small — 4 KB is a single Ethernet frame.

## Per-Layer Compute Budget

Decode (single token) is memory-bandwidth-limited on the RTX 3060. FLOPs per token (~46M per layer) are negligible against 12.74 TFLOPS peak; the real cost is reading weights from VRAM:

- Attention weights per layer: Q(2048×2048) + K(2048×256) + V(2048×256) + O(2048×2048) = 18 MB bf16
- FFN weights per layer: gate+up(2048×5632×2) + down(5632×2048) = 66 MB bf16
- Total weight bytes loaded per layer: **84 MB**
- At 360 GB/s bandwidth: **84 MB / 360 GB/s = 0.245 ms per layer**

## TTFT End-to-End (Single Decode Step, LAN)

```
Node A:   11 layers × 0.245 ms  =  2.69 ms
Transfer: 4 KB at 125 MB/s      =  0.033 ms  (0.6% of total)
Node B:   11 layers × 0.245 ms  =  2.69 ms
─────────────────────────────────────────────
Total:                           ≈  5.4 ms per decode step
```

At 5.4 ms/step, sustained throughput is ~185 tokens/sec for a single stream on this 2-node split — well within interactive thresholds (typical LLM UX targets 30–60 tokens/sec visible output). Even with the M=1 pipeline bubble doubling the theoretical minimum, the absolute latency stays comfortable.

## Pipeline Bubble (M=1)

GPipe formula: `bubble_fraction = (K-1) / (M + K-1)` with K=2 stages, M=1:

```
bubble = (2-1) / (1 + 2-1) = 1/2 = 50%
```

For a single request there is no overlap — Node B is idle during Node A's forward pass and vice versa. The 50% bubble is a wall-clock doubling of the theoretical compute-only minimum. This is the dominant cost, not the network.

Recovery: with M=8 concurrent requests pipelined as micro-batches, bubble drops to 11.1%. DSCP should pipeline multiple user requests when available; single-user latency is acceptable but efficiency is low.

## Bandwidth Per Token

```
4 KB/token × 10 tokens/sec = 40 KB/s = 0.039 MB/s
```

This is 0.033% of 1 Gbps. The link would saturate only at ~30,500 tokens/sec. **Bandwidth is not a constraint for decode.** For prefill at seq_len > 64, transfer time becomes non-trivial (4.2 ms at seq=128); the pipeline planner in `scheduler/pipeline.py` should flag this regime and prefer nodes with lower RTT for prompt-heavy workloads.

## WAN Considerations

On a WAN link with 30 ms RTT, the per-step round-trip adds 30 ms to every decode step, converting 5.4 ms LAN latency into ~35 ms — still interactive (28 tokens/sec) but noticeably slower. The bandwidth requirement is still trivial at any WAN speed above 1 Mbps.

## Key Numbers at a Glance

| Metric | Value |
|--------|-------|
| Activation tensor (decode) | 4 KB |
| Transfer time (decode, 1 Gbps) | 32.8 µs |
| Compute per layer (decode) | 0.245 ms |
| TTFT per decode step (LAN) | ~5.4 ms |
| Pipeline bubble (M=1) | 50% |
| Bandwidth @ 10 tok/s | 0.039 MB/s |
| Link saturation point | ~30,500 tok/s |

## Checklist

- [x] 4 KB activation at seq=1 calculated
- [x] 50% bubble at batch=1, p=2 confirmed
- [x] ~5.4 ms/token decode latency estimated
- [x] Network overhead negligible on LAN
