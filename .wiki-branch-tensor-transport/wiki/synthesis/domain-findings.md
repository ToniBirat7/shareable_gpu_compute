---
type: synthesis
title: "Tensor Serialization & Inter-Node Transport — Domain Findings"
tags: ['networking', 'inference', 'benchmark']
created: 2026-06-11
updated: 2026-06-11
sources: []
---

# Tensor Serialization & Inter-Node Transport — Domain Findings

**Key finding:** *(pending research)*

---

## Key Questions Status

- [ ] Bytes per token across the 11→12 layer boundary: seq_len × 2048 × 2 (bf16)?
- [ ] Base64 overhead in safetensors HTTP transport vs raw binary gRPC?
- [ ] Should we use HTTP/REST (current) or gRPC/ZMQ for inter-node activation passing?
- [ ] Can zstd compression reduce activation tensor size without adding >10ms latency?

---

## Summary

*(populated after ingesting sources)*

## Recommendation for DSCP

*(populated after research is complete)*

## Open Questions

*(questions that remain unanswered after research)*
