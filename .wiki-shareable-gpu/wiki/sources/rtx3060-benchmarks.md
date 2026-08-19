---
type: source
title: "RTX 3060 LLM Inference Benchmarks"
tags: [hardware-benchmarks, rtx3060]
created: 2026-06-11
domain: hardware-benchmarks
merged_from: research/hardware-benchmarks
---

# RTX 3060 Benchmarks

## Key numbers

- Desktop RTX 3060: 12 GB GDDR6, 360 GB/s bandwidth, 3584 CUDA cores, 13 TFLOPS FP32, 51 TFLOPS FP16 dense, 102 TFLOPS FP16 sparse, 170 W TDP
- Laptop RTX 3060: 6 GB GDDR6, 336 GB/s bandwidth, 3840 CUDA cores, 9.9–13.1 TFLOPS FP32 (TGP-dependent), same tensor core perf as desktop
- TinyLlama-1.1B 4-bit on RTX 3060: ~150–250 tokens/sec estimated; closest hard benchmark is Llama-3.2-1B-Q8_0 at 212 tokens/sec on RTX 3060 12GB via llama.cpp
- RTX 3060 desktop: 12 GB GDDR6, 360 GB/s bandwidth, 192-bit bus, 25.48 TFLOPS FP16 dense (101.9 TFLOPS sparse tensor core)
- RTX 3060 mobile: 6 GB GDDR6, ~336 GB/s bandwidth, 192-bit bus, 80–115 W TDP depending on laptop vendor
- VRAM formula: M (GB) = P_billions × (Q_bits / 8) × 1.2 — the 1.2x accounts for KV cache and activation overhead
- VRAM formula: M = P × (Q/8) × 1.2 GB (20% overhead for KV cache + activations)
- Q4_K_M: 0.57 bytes/param | INT8: 1.0 bytes/param | FP16: 2.0 bytes/param | INT4 pure: 0.5 bytes/param
- TinyLlama-1.1B Q4_K_M total VRAM: ~0.75 GB (0.63 GB weights + 20% overhead)
- RTX 3060 desktop: 360 GB/s memory bandwidth, 12 GB GDDR6, 192-bit bus, 51 TFLOPS FP16 dense / 102 TFLOPS sparse, 170 W TDP, 1777 MHz boost
- RTX 3060 laptop: 336 GB/s memory bandwidth, 6 GB GDDR6, 192-bit bus, ~34–40 TFLOPS FP16 dense (TGP-dependent), 60–140 W TGP range
- Roofline ridgeline RTX 3060 desktop: 51,000 GFLOPS / 0.360 TB/s = 141.7 OPs/byte
