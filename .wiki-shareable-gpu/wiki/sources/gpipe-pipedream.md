---
type: source
title: "GPipe and PipeDream"
tags: [pipeline-parallelism]
created: 2026-06-11
domain: pipeline-parallelism
merged_from: research/pipeline-parallelism
---

# GPipe and PipeDream

- Bubble formula: (p-1)/(m+p-1). At p=2,m=1: **50% bubble**
- TinyLlama activation at layer 11→12, seq=1, bf16: **4 KB**
- LAN transfer at seq=1: **<0.1 ms** (negligible)
- Per-layer decode on RTX 3060: ~0.245 ms → 11 layers = **2.7 ms/stage**
