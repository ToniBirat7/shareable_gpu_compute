---
type: synthesis
title: "Tensor Transport Findings"
domain: tensor-transport
created: 2026-06-11
---

# Tensor Transport Domain Findings

## Key finding

Current HTTP/REST+base64+safetensors pipeline adds 33% bandwidth overhead and 2–8 ms per-boundary latency on LAN; gRPC+raw bytes eliminates both, reducing transfer overhead to under 0.5 ms at seq_len=1 and under 2 ms at seq_len=128.

## Recommended transport

gRPC with raw binary tensor payloads (no base64). Reasoning: Protobuf framing is 6.5x faster to encode and 7.5x faster to decode than JSON. HTTP/2 multiplexing eliminates per-request TCP handshakes. Most importantly, gRPC accepts raw bytes fields — the safetensors buffer is passed directly without base64 wrapping, saving the 33% bandwidth inflation and two Python stdlib codec passes per boundary crossing. ZMQ is faster for same-host IPC (under 20 µs) but adds a non-HTTP dependency and complicates NAT traversal for the peer-to-peer case, which is the dominant DSCP topology. For the current FastAPI stack, the migration path is grpcio + grpcio-tools generating a TensorShard proto, with the existing safetensors buffer dropped into a bytes field verbatim.

## Base64 verdict

Drop it. Base64 inflates every activation transfer by exactly 33.33% (4 bytes out per 3 in) with no structural benefit over HTTP/1.1 — FastAPI can serve binary responses with media_type="application/octet-stream". The Python stdlib encoder runs at ~2,642 MB/s, so at seq_len=128 the 512 KB tensor adds ~0.2 ms of pure CPU work per boundary just for encoding, plus another 0.2 ms on the receiving side. Over 22 layer boundaries in TinyLlama that is ~8.8 ms of avoidable CPU time per inference request. Even without switching to gRPC, replacing base64 with a binary HTTP endpoint (POST /shard, Content-Type: application/octet-stream, body = raw safetensors bytes) is a zero-dependency improvement achievable today.

## Bandwidth model

```json
"Bytes per token boundary (bf16, hidden_dim=2048): raw = seq_len \u00d7 2048 \u00d7 2. seq_len=1: 4,096 bytes raw \u2192 5,461 bytes base64. seq_len=128: 524,288 bytes raw \u2192 699,051 bytes base64. Transfer time on 1 Gbps LAN (125 MB/s wire): seq_len=1 raw ~0.03 ms, base64 ~0.04 ms; seq_len=128 raw ~4.2 ms, base64 ~5.6 ms. Add HTTP/1.1 round-trip overhead (header parsing, JSON body buffering): +0.5\u20132 ms per call. Effective latency per boundary today: 0.5\u20132.5 ms (seq_len=1), 6\u20138 ms (seq_len=128). With gRPC binary: ~0.1\u20130.4 ms (seq_len=1), ~1.5\u20132.5 ms (seq_len=128). With ZMQ IPC same-host: under 0.1 ms at any seq_len. End-to-end TinyLlama (22 boundaries, seq_len=128): current ~132\u2013176 ms transport overhead; gRPC target ~33\u201355 ms; ZMQ same-host ~2 ms."
```

## Feasibility verdict

Feasible in Phase 1 Core (issues #7/#8). Two-step migration: (1) immediate — replace base64 with raw binary HTTP in runner.py (encode_tensor returns bytes, TaskRequest carries bytes field, POST body is octet-stream); this alone cuts bandwidth 25% and removes 2 CPU codec passes. (2) Phase 1 completion — add grpcio dependency, define TensorShard.proto, wire a gRPC servicer alongside the existing FastAPI server on a second port. The existing safetensors serialization stays unchanged; only the transport envelope changes. Risk is low: safetensors already validates tensor integrity via header checksums, so the binary-over-HTTP and gRPC paths are equally safe. NAT traversal for consumer peers is the only complication — ZMQ PUSH/PULL with a relay node is a fallback worth noting for Phase 2 when the DHT handles peer routing, but gRPC covers the LAN and same-datacenter cases that matter for the integration test in issue #16.

## Synthesis

## Tensor-Transport Synthesis — DSCP / TinyLlama

### Current State

`daemon/execution/runner.py` implements `encode_tensor` / `decode_tensor` using `safetensors.torch.save` into a `BytesIO` buffer followed by `base64.b64encode`, embedded as a JSON string field in `TaskRequest` / `TaskResult`. The FastAPI HTTP/1.1 server carries these payloads over REST.

### Bandwidth Model

| Scenario | Raw bytes | Over-wire (base64) | LAN transfer (1 Gbps) |
|---|---|---|---|
| seq_len=1, bf16 | 4,096 B | 5,461 B | ~0.04 ms |
| seq_len=128, bf16 | 524,288 B | 698,968 B | ~5.6 ms |
| 22 boundaries, seq_len=128 | 11.5 MB | 15.4 MB | ~123 ms |

HTTP/1.1 round-trip overhead (header parsing, JSON body buffering, no pipelining) adds 0.5–2 ms per call, giving an effective per-boundary cost of 6–8 ms at seq_len=128 and total transport overhead of roughly 132–176 ms per TinyLlama inference pass.

### Protocol Comparison

| Transport | Framing overhead | Binary payloads | Encode latency (512 KB) | LAN boundary cost | P2P / NAT |
|---|---|---|---|---|---|
| HTTP/1.1 + base64 (current) | JSON headers + 33% inflation | No | ~0.4 ms (encode + decode) | 6–8 ms | Easy |
| HTTP/1.1 + octet-stream | HTTP headers only | Yes | ~0 ms | 4.5–6 ms | Easy |
| gRPC / HTTP/2 | Protobuf (6.5x faster encode) | Yes (bytes field) | ~0.04 ms | 1.5–2.5 ms | Easy |
| ZMQ PUSH/PULL, LAN | Near-zero | Yes | ~0.01 ms | ~4–6 ms* | Requires relay |
| ZMQ IPC, same-host | Near-zero | Yes | ~0.01 ms | under 0.1 ms | N/A |

*ZMQ LAN roundtrip for 64 KB is ~866 µs; 512 KB extrapolates to ~4–6 ms — comparable to raw HTTP for cross-host, but adds relay complexity for NAT.

### Recommended Migration Path

**Step 1 (now, zero new deps):** Change `encode_tensor` to return `bytes` and `TaskRequest.input_tensor_b64` to `bytes`. Expose a binary endpoint `POST /shard` with `Content-Type: application/octet-stream`. This eliminates the 33% bandwidth inflation and ~0.4 ms CPU overhead per boundary immediately.

**Step 2 (Phase 1 Core, issues #7/#8):** Add `grpcio` and define a `TensorShard.proto` with a `bytes activations` field. The safetensors buffer drops in verbatim. gRPC HTTP/2 multiplexing eliminates per-request TCP setup and drops per-boundary latency from 6–8 ms to 1.5–2.5 ms — a 3–4x improvement on the integration test path.

**Step 3 (Phase 2, P2P):** For consumer peers behind NAT, add a ZMQ PUSH/PULL relay node or evaluate libp2p streams. Same-host shard co-location should use ZMQ IPC (under 0.1 ms), bypassing all network overhead.

### Base64 Verdict

Remove unconditionally. The 33.33% bandwidth inflation is structural and unavoidable. Over 22 TinyLlama boundaries at seq_len=128, it adds ~3.9 MB of wasted wire traffic and ~8.8 ms of avoidable CPU per inference call. The Python stdlib codec provides no safety guarantee that safetensors header validation does not already provide.

### Feasibility

High. The safetensors layer is already correct and stays unchanged. Only the envelope changes. The two-step migration (binary HTTP now, gRPC in #7/#8) fits the existing FastAPI codebase without architectural disruption and is directly testable by the two-node integration test in issue #16.

## Checklist

- [x] Bandwidth cost per seq_len calculated
- [x] Base64 overhead quantified (33%)
- [x] gRPC vs HTTP documented
- [x] Phase 1/2 transport path decided
