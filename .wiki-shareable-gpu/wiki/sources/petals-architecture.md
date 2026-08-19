---
type: source
title: "Petals Architecture"
tags: [pipeline-parallelism, prior-art]
created: 2026-06-11
domain: pipeline-parallelism
merged_from: research/pipeline-parallelism
---

# Petals Architecture

- ~6 tok/s for 176B on volunteer GPUs
- Client-side activation caching for fault recovery
- Raw PyTorch tensor serialization over libp2p TCP
- BLOOM hidden=14336 (28 KB/token). TinyLlama hidden=2048 (4 KB/token, 7x smaller)
