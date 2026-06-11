---
type: synthesis
title: "DSCP Feasibility Report — 2-Node TinyLlama MVP"
tags: [feasibility, adr, synthesis]
created: 2026-06-11
---

# DSCP Feasibility Report — 2-Node TinyLlama MVP

## Key finding: **GO** (with 3 conditions)

Two RTX 3060 nodes (6 GB VRAM each) can cooperatively serve TinyLlama-1.1B via
pipeline parallelism over Hivemind DHT. All four feasibility gate questions are
answered affirmatively, with known fixes for the blocking issues.

---

## Feasibility Gate Results

| Question | Answer | Confidence | Source domain |
|----------|--------|------------|---------------|
| TTFT < 5s on LAN for 2-node pipeline? | **YES** — ~5.4 ms/token decode, prefill <<5s | HIGH | pipeline-parallelism, hardware-benchmarks |
| VRAM fits 11-layer TinyLlama shard at 4-bit? | **YES** — 408 MB (5.1 GB headroom) | HIGH | hardware-benchmarks, quantization |
| NAT traversal works for home users? | **PARTIAL** → YES with one-line fix | MEDIUM | p2p-networking |
| 4-bit NF4 quality sufficient for interactive chat? | **YES** — MMLU within 0.8% of BF16 | HIGH | quantization |

---

## Go/No-Go Per Domain

| Domain | Verdict | Blocking issues |
|--------|---------|----------------|
| prior-art | ✅ GO | None — Petals proves the architecture works |
| hardware-benchmarks | ✅ GO | None — 408 MB VRAM, 250-400 tok/s |
| quantization | ✅ GO | None — NF4+dq already in loader.py |
| pipeline-parallelism | ✅ GO (conditional) | Needs Dispatcher.dispatch() wired |
| tensor-transport | ✅ GO (Phase 1) | base64 overhead acceptable; gRPC Phase 2 |
| fault-tolerance | ✅ GO (with fixes) | coroutine leak in fault.py must be fixed |
| p2p-networking | ✅ GO (with fix) | `use_auto_relay=True` missing in registry.py |
| dashboard-ux | ✅ GO | SWR+useSWRSubscription pattern clear |
| security-model | ⚠️ GO (trusted peers only) | sandbox.py needs Tier 1 hardening before public beta |
| incentive-design | ✅ GO | SQLite ledger + 5% spot-check sufficient for Phase 1 |

---

## GO Conditions (must complete before public beta)

### Condition 1: NAT traversal fix (1 line, registry.py)
```python
# daemon/node/registry.py — create_dht_node()
dht = hivemind.DHT(
    initial_peers=bootstrap_peers,
    use_auto_relay=True,          # ← add this
    client_mode=(role == "peer"), # ← add this
    start=True,
)
```
Impact: Enables ~30% of residential users behind symmetric NAT.
Requires: ≥1 public bootstrap VPS (no NAT).

### Condition 2: fault.py coroutine leak fix
```python
# daemon/scheduler/fault.py — run_with_redundancy()
winner, *pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
for t in pending:
    t.cancel()
await asyncio.gather(*pending, return_exceptions=True)  # ← add this
```

### Condition 3: Tier 1 sandbox hardening (before public beta)
Add to `daemon/execution/sandbox.py`:
- `resource.setrlimit(RLIMIT_CPU, (30, 60))`
- `resource.setrlimit(RLIMIT_AS, (8 * GB, 8 * GB))`
- Run subprocess as non-root UID
- Strip env vars before exec

---

## Risk Register

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Symmetric NAT blocks 30% of peers | HIGH | HIGH | Circuit Relay v2 via `use_auto_relay=True` + bootstrap VPS |
| bitsandbytes NF4 pipeline sharding unsupported natively | MEDIUM | MEDIUM | Load BF16 → shard → quantize each shard separately |
| fault.py coroutine leak on production load | MEDIUM | HIGH | Fix `run_with_redundancy()` before Phase 1 Core |
| sandbox.py __subclasses__() bypass | LOW (trusted peers) | HIGH | Tier 1 hardening before public beta |
| Activation poisoning from adversarial peer | LOW (trusted peers) | HIGH | Defer TOPLOC verification to Phase 2 |
| Fake hardware claims in DHT | MEDIUM (public beta) | MEDIUM | Signed DHT records + challenge-response Phase 2 |
| zkML proof-of-computation infeasible | CONFIRMED | LOW | Use output hash + 5% spot-check in Phase 1 |
| Pipeline bubble 50% at batch=1 | CONFIRMED | LOW | Acceptable — 5.4 ms/token still interactive |
| Thermal throttling on thin-and-light laptops | LOW-MEDIUM | MEDIUM | Document minimum TGP requirement (≥80W) |
| base64 +33% bandwidth at large seq_len | CONFIRMED | LOW | Acceptable for Phase 1; gRPC Phase 2 |

---

## Key Numbers

| Metric | Value | Source |
|--------|-------|--------|
| VRAM for 11-layer TinyLlama shard (NF4+dq) | **408 MB** | hardware-benchmarks |
| VRAM headroom per 6 GB node | **5.1 GB** | hardware-benchmarks |
| Estimated decode throughput per node | **250-400 tok/s** | hardware-benchmarks |
| Inter-node activation tensor (seq=1, bf16) | **4 KB** | pipeline-parallelism |
| LAN transfer time for 4 KB activation | **<0.1 ms** | tensor-transport |
| Per-token decode latency (both nodes) | **~5.4 ms** | pipeline-parallelism |
| Pipeline bubble ratio (batch=1, 2-stage) | **50%** | pipeline-parallelism |
| NF4 quality vs BF16 (MMLU) | **<0.8% degradation** | quantization |
| DCUtR NAT hole-punch success | **~70%** | p2p-networking |
| Circuit Relay v2 coverage (remaining) | **~30%** | p2p-networking |
| zkML overhead (infeasibility proof) | **10,000-100,000x** | incentive-design |

---

## Architecture Decisions Summary

See [[architecture-decisions.md]] for full ADRs.

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Quantization | NF4 + double-quant | Already in loader.py; 0.35 GB total; Phase 2 → AWQ |
| Inter-node transport | HTTP+safetensors+b64 Phase 1 → gRPC Phase 2 | Simpler first; upgrade clear |
| DHT bootstrap | Public VPS + `use_auto_relay=True` | Covers 100% of NAT scenarios |
| Fault recovery | Client-side activation caching (Petals model) | Zero overhead on happy path |
| Phase 1 security | Trusted peers + Tier 1 sandbox | Public beta needs Tier 2 |
| Proof of computation | Output hash + 5% spot-check | zkML infeasible for Phase 1 |
| Dashboard | SWR 2s for cards + useSWRSubscription for sparkline | App Router WS limitation |
