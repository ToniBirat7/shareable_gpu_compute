---
type: source
title: "gRPC vs HTTP for Tensor Transport"
tags: [tensor-transport, grpc, http]
created: 2026-06-11
domain: tensor-transport
merged_from: research/tensor-transport
---

# gRPC vs HTTP REST

- Pre-serialized: gRPC 3.4x faster throughput
- Large payload p99: gRPC 11x lower latency
- BUT: numpy→protobuf conversion erases advantage for tensor data
- 5 GB file: gRPC ≈ REST (<1% difference)
- Phase 1: HTTP+safetensors+b64 (simpler)
- Phase 2: gRPC+raw bytes (faster)
