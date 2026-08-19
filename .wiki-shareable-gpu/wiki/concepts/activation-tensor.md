---
type: concept
title: "Inter-Node Activation Tensor"
tags: [pipeline-parallelism, tensor-transport]
domain: pipeline-parallelism
merged_from: research/pipeline-parallelism
---

# Activation Tensor

| seq_len | Size (bf16) | LAN time |
|---------|------------|----------|
| 1 | 4 KB | <0.1 ms |
| 512 | 2 MB | 16 ms |
| 2048 | 8 MB | 64 ms |

Decode step seq=1: network not the bottleneck.
