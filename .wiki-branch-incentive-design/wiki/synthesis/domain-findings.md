---
type: synthesis
title: "Incentive Design Findings"
domain: incentive-design
created: 2026-06-11
---

# Incentive Design Domain Findings

## Key finding

zkML proof overhead (10,000x–100,000x vs inference) makes cryptographic proof-of-computation infeasible for Phase 1; output hash commitment + spot-check re-execution is the correct interim approach. SQLite ledger is sufficient for the 2-node LAN test but needs a node_id FK added to TaskRecord before any multi-peer accounting is meaningful.

## Phase 1 recommendation

Keep the SQLite ledger; add node_id to TaskRecord; implement output-hash commitment (SHA-256 of logits tensor) stored per job; add a 10% spot-check re-execution flag in Dispatcher. No on-chain settlement, no PoRep, no auction mechanism in Phase 1. The single Sybil-resistance step needed even for a 2-node test is capability attestation: record declared VRAM and model name at task-acceptance time so post-hoc audits can flag mismatches against actual gpu_seconds.

## Proof of computation verdict

Full zkML (zkPyTorch / EZKL) is not viable: ~150s per token for Llama-3, circuit size O(10^8) constraints. opML interactive bisection is the best medium-term path — O(log N) on-chain dispute rounds, fraud-proof only on challenge, ~1–2% overhead at runtime. For Phase 1 use output-hash commitment: hash the top-K logits of the final token, store in TaskRecord.output_hash, enable optional re-execution on dispute. This costs ~0.1ms and zero circuit complexity.

## Sybil resistance

Two Sybil planes matter: identity-plane (DHT eclipse) and capability-plane (fake VRAM/model claims). For Phase 1 (LAN, 2 trusted nodes): no DHT Sybil resistance needed. Capability attestation is the minimum viable step — record declared_vram_gb and model_name in TaskRecord at job acceptance, compare against HardwareProfile.available_vram at completion. For Phase 2 open network: stake-weighted peer scoring (Helium sigmoid model) + reverse-Dutch-auction provider selection (Akash pattern) + hardware fingerprinting (GPU UUID via nvidia-smi) as lightweight capability proof before zkML is practical.

## Synthesis

# Incentive Design Synthesis — DSCP

## Comparison: Production Network Approaches

| System | Proof Mechanism | Settlement | Sybil Defense | Overhead |
|---|---|---|---|---|
| Filecoin | PoRep / Groth16 zk-SNARK (BLS12-381, ~10^8 constraints) | On-chain FIL | Stake + sealing cost | Hours per sector seal |
| Helium PoC | RF physics (RSSI/SNR plausibility) + sigmoid peer scoring | On-chain HNT | Stake + witness corroboration | ~seconds, RF-bound |
| Akash | Reverse Dutch auction; Kubernetes off-chain execution | On-chain AKT/USDC (1–4% take) | Stake + reputation score | <1s auction round |
| opML (ORA) | Interactive bisection dispute; O(log N) on-chain rounds | EVM fraud proof | Stake slashing on dispute | ~1–2% runtime overhead |
| zkML (2025) | Full zk circuit over inference graph | On-chain verifier | Cryptographic soundness | 10,000–100,000x inference time |

## Phase 1 Status: What DSCP Has

The current ledger (`daemon/accounting/ledger.py`) records `task_type`, `model_name`, `gpu_seconds`, and a `validated: bool` column that is never written. `_CREDITS_PER_GPU_SECOND = 0.001` is a placeholder with no market mechanism. Critically, `TaskRecord` has no `node_id` field — multi-peer accounting is not yet meaningful even if two nodes run simultaneously.

## Answers

**1. Is SQLite sufficient for Phase 1?** Yes, unconditionally. The 2-node LAN test has no adversarial parties and no settlement finality requirement. The only gap is adding `node_id` to `TaskRecord` so per-peer credit totals are auditable. Keep the ledger; fix the schema.

**2. Minimum Sybil resistance for 2-node test?** One step: capability attestation. Record `declared_vram_gb` and `model_name` at job-acceptance time (pulled from the peer's advertised `HardwareProfile`). Compare against `gpu_seconds` at completion. This creates an audit trail for post-hoc mismatch detection at zero runtime cost — important because the io.net incident (1.8M fake GPU nodes) showed capability-plane fraud scales before identity-plane fraud does.

**3. Feasible proof-of-computation without re-running inference?** Output-hash commitment: SHA-256 of the top-K logits tensor from the final forward pass, stored as `output_hash` in `TaskRecord`. Cost is ~0.1ms. This enables dispute-driven spot-check re-execution (opML pattern) without the 10,000x zkML overhead. Full zkML remains impractical for LLMs through at least 2026 — VGG-16 is now feasible at 2.2s, but GELU/Softmax non-linearities make transformer circuits ~50x larger.

**4. Phase 2 on-chain path?** Three-stage migration: (a) add stake deposit + slashing to the FastAPI node registration flow using an EVM sidechain or Cosmos SDK module; (b) replace SQLite credits with an opML-style fraud-proof dispute layer — jobs hash-committed on-chain, disputes trigger bisection re-execution; (c) introduce a reverse-Dutch-auction provider selection (Akash model) once more than ~10 nodes exist. Helium's sigmoid peer scoring is well-suited to weight underperforming nodes back into selection rather than permanently excluding them, which matters for consumer GPU churn.

## Immediate Action for Phase 1

Add `node_id: str` and `output_hash: Optional[str]` to `TaskRecord`. Wire `node_id` from `InferenceJob.node_path` in `Dispatcher.dispatch()`. Set `output_hash` in `run_shard()` after the forward pass. The `validated` field already exists and can flip to `True` on spot-check re-execution match. No other incentive infrastructure is needed before the 2-node integration test (issue #16).

## Phase 1 implementation

1. Keep `_CREDITS_PER_GPU_SECOND = 0.001`
2. Add `output_hash = sha256(prompt + output)` to TaskRecord
3. 5% spot-check re-execution in dispatcher.py
4. SQLite ledger authoritative

## Checklist

- [x] zkML overhead quantified (10,000-100,000x — infeasible)
- [x] Output hash + spot-check design documented
- [x] SQLite ledger Phase 1 sufficient
- [x] Helium burn-and-mint Phase 2 path documented
