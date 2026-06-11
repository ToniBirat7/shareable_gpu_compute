---
type: synthesis
title: "DSCP Architecture Decision Records"
tags: [adr, synthesis, architecture]
created: 2026-06-11
---

# DSCP Architecture Decision Records

Derived from research phase (10 domain wikis). See [[feasibility-report.md]] for go/no-go.

---

## ADR-001: Quantization Strategy — NF4 (Phase 1) → AWQ (Phase 2)

**Context:**  
TinyLlama-1.1B must fit in 6 GB VRAM nodes split across 2 nodes (11 layers each).
Multiple 4-bit quantization schemes available: NF4 (bitsandbytes), GPTQ, AWQ.

**Decision:**  
Use NF4 + double-quantization (bitsandbytes) for Phase 1 Core. Migrate to AWQ+Marlin
kernels for Phase 2 when throughput matters.

**Rationale:**  
- NF4+dq: ~0.175 GB per 11-layer shard — 5.1 GB headroom in 6 GB budget
- `daemon/models/loader.py` already implements `BitsAndBytesConfig(bnb_4bit_quant_type="nf4")`
- Quality: MMLU within 0.8% of BF16 — sufficient for interactive chat
- NF4 requires no calibration dataset (AWQ does)
- Throughput penalty (~87.5% vs BF16) acceptable since network latency dominates

**Consequences:**  
- Phase 2: replace with AWQ+Marlin (2.7-3.9x speedup on A100-class; ~2x on RTX 3060)
- Pipeline sharding workaround needed: load BF16 → shard → quantize each shard

**Source domain:** [[.wiki-branch-quantization]], [[.wiki-branch-hardware-benchmarks]]

---

## ADR-002: Inter-Node Transport — HTTP+safetensors Phase 1 → gRPC+raw Phase 2

**Context:**  
Activation tensors must be passed between pipeline stages over LAN. Options: HTTP+JSON
(current), gRPC+protobuf, ZMQ, raw TCP.

**Decision:**  
Phase 1: keep HTTP/REST with safetensors + base64 encoding.  
Phase 2: migrate to gRPC with raw binary tensor field.

**Rationale:**  
- At decode step (seq=1): activation = 4 KB, base64 adds 1.3 KB → 5.3 KB total
- LAN transfer time: <0.1 ms (negligible vs 2.7 ms compute per stage)
- base64 +33% overhead only matters at seq_len > 512 (prompt prefill, not decode)
- HTTP migration to gRPC is well-defined (protobuf schema + grpc.aio)
- gRPC 3.4x throughput advantage only materializes for pre-serialized tensors, not numpy

**Consequences:**  
- Phase 1: no changes to runner.py encode_tensor()/decode_tensor() base64 implementation
- Phase 2: replace with binary body; define `.proto` for TaskRequest/TaskResult

**Source domain:** [[.wiki-branch-tensor-transport]]

---

## ADR-003: DHT Bootstrap Strategy — Public VPS + use_auto_relay=True

**Context:**  
Consumer nodes behind NAT cannot directly connect to each other in ~30% of cases
(symmetric NAT, carrier-grade NAT). Hivemind DHT requires bootstrap coordination.

**Decision:**  
Deploy ≥1 public VPS bootstrap node. Add `use_auto_relay=True` to `create_dht_node()`
to enable Circuit Relay v2 as fallback for NATted peers.

**Rationale:**  
- DCUtR hole-punch: ~70% success on residential NAT (libp2p protocol)
- Circuit Relay v2: covers remaining ~30% who can't punch through
- `use_auto_relay=True` is a single parameter addition to Hivemind DHT init
- Without it: nodes behind symmetric NAT are permanently excluded

**Bug fix required:**  
```python
# daemon/node/registry.py
dht = hivemind.DHT(
    initial_peers=bootstrap_peers,
    use_auto_relay=True,          # FIX: was missing
    client_mode=(role == "peer"), # FIX: was missing
    start=True,
)
```

**Consequences:**  
- Bootstrap VPS requirement: ~$5-10/month (single VPS is sufficient)
- Without `client_mode=True` for peers: non-bootstrap nodes may try to route DHT traffic

**Source domain:** [[.wiki-branch-p2p-networking]]

---

## ADR-004: Fault Recovery — Client-Side Activation Caching (Petals Model)

**Context:**  
Nodes can fail mid-inference. Per-layer disk checkpointing in `checkpoint.py` adds
overhead on every forward pass. Need a recovery strategy with minimal happy-path cost.

**Decision:**  
Use client-side activation caching at pipeline stage boundaries (Petals model).
Checkpoint granularity: per-request, not per-layer.

**Rationale:**  
- Petals proof: activation caching works at scale (176B model on volunteer hardware)
- Zero disk I/O on happy path (in-memory only)
- Recovery: re-execute only failed stages from cached input activation
- For 2-node pipeline: cache the layer-11 activation after node 1 completes
- Timeout: 30s per stage (Petals default, matches 5s TTFT budget with retries)

**Bug fix required:**  
```python
# daemon/scheduler/fault.py — run_with_redundancy()
# Current code abandons losing coroutines (resource leak)
# Fix: cancel and await all non-winners
winner, *pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
for t in pending:
    t.cancel()
await asyncio.gather(*pending, return_exceptions=True)
```

**Consequences:**  
- `checkpoint.py` save interval: change from per-layer to per-request (2-min interval)
- `dispatcher.py`: add activation cache dict keyed by (job_id, stage_index)

**Source domain:** [[.wiki-branch-fault-tolerance]], [[.wiki-branch-prior-art]]

---

## ADR-005: Phase 1 Security Posture — Trusted Peers + Tier 1 Sandbox

**Context:**  
`daemon/execution/sandbox.py` uses application-level Python isolation (bypassable via
`__subclasses__()` traversal, same class as CVE-2024-28397). DHT capability records
are unsigned. Adversarial activation injection is proven feasible (arxiv 2503.09022).

**Decision:**  
Phase 1: trusted-peers-only network + Tier 1 sandbox hardening.  
Phase 2: seccomp-BPF allowlist + signed DHT records + TOPLOC activation verification.

**Tier 1 sandbox controls (required before Phase 1 public beta):**
```python
import resource
resource.setrlimit(resource.RLIMIT_CPU, (30, 60))       # max 30s CPU per inference
resource.setrlimit(resource.RLIMIT_AS, (8 * 2**30, ...)) # 8 GB address space limit
resource.setrlimit(resource.RLIMIT_FSIZE, (100 * 2**20, ...)) # 100 MB file write limit
# Run as non-root UID; strip environment variables before exec
```

**Rationale:**  
- Python-level sandbox is fundamentally bypassable — kernel boundary is the correct layer
- Tier 1 controls add <1% overhead, prevent runaway resource consumption
- Full gVisor/seccomp-BPF (Tier 2-3) deferred: adds complexity before MVP
- Activation poisoning and Sybil attacks are real but require adversarial peers
- Phase 1 trust model: known operators only (no public peer admission)

**Consequences:**  
- No public peer admission until Tier 2 sandbox implemented
- TOPLOC activation verification deferred to Phase 2 (0.26 ms/token overhead, manageable)
- zkML (cryptographic proof-of-work) remains impractical for 2025-2026 consumer GPU inference

**Source domain:** [[.wiki-branch-security-model]], [[.wiki-branch-incentive-design]]

---

## ADR-006: Proof of Computation — Output Hash + 5% Spot-Check

**Context:**  
Cryptographic proof-of-computation (zkML) adds 10,000-100,000x compute overhead.
Phase 1 needs a viable but imperfect solution.

**Decision:**  
Phase 1: SHA-256 output hash commitment + 5% random spot-check re-execution.  
Phase 2: TOPLOC integration + on-chain settlement.

**Implementation:**
```python
# daemon/accounting/ledger.py — extend TaskRecord
output_hash: str  # sha256(prompt_hash + output_tokens)
spot_check_passed: Optional[bool] = None
spot_check_node_id: Optional[str] = None
```

**Rationale:**  
- zkML (DeepProve, zkLLM): verified GPT-2 class; Llama-3 = 150s/token — infeasible
- Output hash: raises cheating cost from zero to "must generate valid output"
- 5% spot-check: probabilistic detection without constant overhead
- Economic deterrent sufficient for Phase 1 trusted-peer network

**Source domain:** [[.wiki-branch-incentive-design]], [[.wiki-branch-security-model]]

---

## ADR-007: Dashboard Transport — SWR (cards) + useSWRSubscription (sparkline)

**Context:**  
Next.js 14 App Router cannot handle WebSocket upgrades in Route Handlers.
Dashboard needs real-time GPU metrics.

**Decision:**  
- Status cards: `useSWR` polling `GET /metrics` at 2s interval
- GPU utilization sparkline: `useSWRSubscription` connecting to `ws://localhost:8000/ws/metrics`
- Connect directly to daemon WS endpoint (no Next.js API route proxy)

**Rationale:**  
- App Router WS limitation: Route Handlers only handle HTTP
- SWR at 2s: 0.9 MB/hr per client — negligible bandwidth
- `useSWRSubscription` wraps WS in SWR cache model — deduplication + error handling built-in
- No custom Express server needed for this approach

**Consequences:**  
- Dashboard hardcodes daemon URL (configurable via env var `NEXT_PUBLIC_DAEMON_URL`)
- CORS must be configured on daemon FastAPI for dashboard origin

**Source domain:** [[.wiki-branch-dashboard-ux]]
