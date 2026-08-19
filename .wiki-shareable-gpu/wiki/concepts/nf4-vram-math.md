---
type: concept
title: "NF4 VRAM Math"
tags: [quantization, vram]
domain: quantization
merged_from: research/quantization
---

# NF4 VRAM Math

| Config | bytes/param | 1.1B total | 11-layer shard |
|--------|-------------|------------|----------------|
| BF16 | 2.0 | 2.2 GB | 1.1 GB |
| INT8 | 1.0 | 1.1 GB | 0.55 GB |
| NF4 | 0.50 | 0.55 GB | 0.275 GB |
| NF4+dq | **0.32** | **0.35 GB** | **0.175 GB** |

KV cache 2048 ctx: ~0.19 GB per shard. Total: **~0.37 GB** vs 5.5 GB budget.
