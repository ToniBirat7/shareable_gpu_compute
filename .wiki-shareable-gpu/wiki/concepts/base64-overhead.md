---
type: concept
title: "Base64 Transport Overhead"
tags: [tensor-transport]
domain: tensor-transport
merged_from: research/tensor-transport
---

# Base64 Overhead

+33% size overhead. At seq=1: 4 KB → 5.3 KB (acceptable for Phase 1).

| seq | Raw | +b64 | LAN |
|-----|-----|------|-----|
| 1 | 4 KB | 5.3 KB | <0.1 ms |
| 512 | 2 MB | 2.67 MB | 21 ms |
| 2048 | 8 MB | 10.7 MB | 86 ms |

Phase 2: replace b64 with binary transport.
