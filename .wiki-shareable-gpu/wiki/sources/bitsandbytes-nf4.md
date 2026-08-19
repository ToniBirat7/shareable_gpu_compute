---
type: source
title: "bitsandbytes NF4 + Double Quantization"
tags: [quantization, nf4]
created: 2026-06-11
domain: quantization
merged_from: research/quantization
---

# bitsandbytes NF4

- TinyLlama NF4+dq: **~0.35 GB** total, **~0.175 GB** per 11-layer shard
- Quality: MMLU/HellaSwag within **0.3-0.8%** of BF16
- Throughput penalty: ~87.5% vs BF16 (dequant overhead)
- Pipeline sharding workaround: load BF16 → shard → quantize each shard
