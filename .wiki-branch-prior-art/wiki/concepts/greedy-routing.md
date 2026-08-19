---
type: concept
title: "Greedy Routing"
tags: [prior-art, routing]
---

# Greedy Routing

Sort peers by RTT, greedily assign layers. VRAM-first, latency-second for Phase 1.
`daemon/scheduler/pipeline.py` already implements VRAM-aware greedy allocation.
