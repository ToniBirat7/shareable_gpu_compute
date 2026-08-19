---
type: concept
title: "Greedy Routing"
tags: [prior-art, routing]
domain: prior-art
merged_from: research/prior-art
---

# Greedy Routing

Sort peers by RTT, greedily assign layers. VRAM-first, latency-second for Phase 1.
`daemon/scheduler/pipeline.py` already implements VRAM-aware greedy allocation.
