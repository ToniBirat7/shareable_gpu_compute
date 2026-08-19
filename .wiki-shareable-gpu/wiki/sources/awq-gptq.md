---
type: source
title: "AWQ and GPTQ"
tags: [quantization, awq, gptq]
created: 2026-06-11
domain: quantization
merged_from: research/quantization
---

# AWQ and GPTQ

- AWQ + Marlin kernels: 2.7-3.9x speedup vs FP16
- GPTQ: layer-by-layer, compatible with pipeline sharding
- Phase 2 recommendation: AWQ for production throughput
- Phase 1: NF4 (no calibration dataset needed)
