---
type: source
title: "safetensors Format"
tags: [tensor-transport, safetensors]
created: 2026-06-11
domain: tensor-transport
merged_from: research/tensor-transport
---

# safetensors

- In-memory: `save(tensors)` / `load(buf)` — sub-ms for 4 KB activation
- Format overhead: ~30 KB header (<0.01% of data)
- Base64 adds **+33% size** when embedded in JSON
- Direct binary transport eliminates overhead
