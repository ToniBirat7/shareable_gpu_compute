---
type: source
title: "Petals Fault Tolerance"
tags: [fault-tolerance, petals]
created: 2026-06-11
domain: fault-tolerance
merged_from: research/fault-tolerance
---

# Petals Fault Tolerance

- Client caches activations at each boundary
- On failure at stage K: resume from cached K-1 state
- Zero overhead on happy path
- Timeout: 30s per stage
- No disk I/O during inference
