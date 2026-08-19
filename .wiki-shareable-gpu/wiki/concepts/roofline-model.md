---
type: concept
title: "Roofline Model for LLM Decode"
tags: [hardware-benchmarks]
domain: hardware-benchmarks
merged_from: research/hardware-benchmarks
---

# Roofline Model

Decode arithmetic intensity ≈ 1-2 FLOPs/byte. Memory-bandwidth-bound at batch=1.
RTX 3060 ridge point ≈ 141 FLOPs/byte. Decode is 70-140x below ridgeline.

Throughput scales with bandwidth, not FLOP count.

RTX 3060 6GB ceiling for TinyLlama 11-layer shard:
336 GB/s / 0.275 GB ≈ **1222 tok/s ceiling** (actual: 250-400 tok/s at 60-70% efficiency)
