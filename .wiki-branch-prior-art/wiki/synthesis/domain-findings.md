---
type: synthesis
title: "Prior Art Findings"
domain: prior-art
created: 2026-06-11
---

# Prior Art Domain Findings

## Key finding

Pipeline-parallel inference over Hivemind DHT is proven viable on consumer hardware (Petals: ~6 tok/s for 70B on volunteer GPUs), but DSCP's TinyLlama-1.1B target on two RTX 3060 nodes is a tractable subset of that problem — the primary unsolved challenges are not transport or quantization, both of which are validated, but straggler eviction, geographic-latency-aware placement, and an incentive model that does not trigger the token-velocity death spiral documented in every prior DePIN compute network.

## Proven patterns

- Hivemind Kademlia DHT for P2P peer discovery traverses internet NAT and is production-proven by Petals for swarm formation and layer-range advertisement (DSCP daemon/node/registry.py already inherits this).
- Contiguous block-interval assignment per peer (each node holds a fixed range of transformer layers) keeps each node's forward pass a simple sequential operation and avoids cross-server tensor parallelism complexity — validated by both Petals and Exo.
- Greedy VRAM-aware layer allocation (allocate_layers proportional to free VRAM) assembles a covering chain and is the right baseline — Petals and Exo both use this pattern, and DSCP's pipeline.py already implements it.
- bitsandbytes quantization (8-bit LLM.int8 in Petals, NF4 4-bit in DSCP) reduces VRAM requirements sufficiently to make consumer GPUs viable; Petals showed 8-bit cuts required swarm nodes ~50% for BLOOM-176B.
- Activation-tensor-only inter-node transport (a few KB per token at typical hidden dimensions) keeps bandwidth requirements tractable over consumer broadband — Petals validated this; vLLM's KV-cache-bulk-transfer approach requires 4.5+ GB/s and is unsuitable for internet links.
- Coordinator-worker topology (single stateful orchestrator, stateless compute workers) is a proven deployment pattern validated by llama.cpp RPC on Graviton4, Jetson, and Ryzen AI clusters — mirrors DSCP's Dispatcher + peer node design.
- Staking plus spot re-execution sampling (~10% of requests) is the pragmatic verification approach that avoids both blind trust and prohibitively expensive full redundant execution — no prior project has made ZK proofs or TEE/SGX work at LLM model sizes.
- Multi-request throughput (not single-request latency) is the correct metric to demonstrate pipeline parallelism value: Exo showed 2.2x throughput gain for 3 nodes on concurrent requests even while single-request latency degraded 10-20% per hop.

## Failure modes

- Token-velocity death spiral: inflationary bootstrap rewards that collapse when token price falls, triggering provider exit then user exit — documented identically in Golem (GLM peaked $0.86, near-zero activity by 2025), Akash (GPU usage -46% QoQ Q4 2025), Render (DAUs 1500 to below 100), and io.net pre-IDE. The io.net Incentive Dynamic Engine (utilization-proportional emission + fee burn) is the only operationally validated fix.
- Memory-pooling trap (llama.cpp RPC): splitting weights/KV-cache proportionally across nodes enables models larger than a single node but does NOT parallelize computation — adding workers to a model that already fits one machine causes ~2.5x throughput regression.
- LAN-only scope (Exo): mDNS/UDP broadcast peer discovery cannot traverse Layer 3 boundaries; Exo's entire architecture assumes a trusted home LAN, making it irrelevant for a public internet P2P network.
- Zero fault tolerance with long orphaned-state leaks: Exo fails the entire request on a single node dropout with a 900-second state leak; llama.cpp RPC has no recovery mechanism either — both are acceptable for home LANs but unacceptable for a public network with constant node churn.
- Straggler dominance in pipeline parallelism: one slow-but-alive node sets the latency floor for the full pipeline; Petals can rebalance on node drop but cannot evict a degraded live node — Parallax measured a 3.6x throughput gap (0.11 vs 0.40 req/s) between greedy and optimal placement.
- Cross-region network latency exceeding GPU compute time: inter-node latency in pipeline-parallel inference must be bounded; geographic locality in stage placement is not optional for acceptable throughput.
- Unauthenticated plaintext transport in a trustless network: llama.cpp RPC and Exo both use no-TLS, no-auth TCP, resulting in active RCE CVEs (CVE-2026-34159 CVSS 9.8) and trivial man-in-the-middle attacks — unacceptable for DSCP where nodes are anonymous volunteers.
- SGX/TEE verification theater (iExec): SGX EPC memory limits conflict with LLM model sizes, attestation overhead adds per-call latency, and developer complexity severely limited adoption — full cryptographic proof of correct LLM execution is not yet operationally viable.
- BOINC client-pull architecture is structurally incompatible with synchronous pipeline parallelism: no inter-worker communication means AllReduce and barrier operations are impossible; only embarrassingly-parallel tasks work.
- Homogeneous-backend assumption causing severe serialization overhead: Exo's MLX+tinygrad mixed cluster suffered ~90% throughput regression from repeated GPU-to-CPU tensor conversion across layer boundaries.

## DSCP recommendations

- Add geographic latency probing to daemon/node/registry.py and incorporate measured per-node round-trip latency into allocate_layers() scoring in daemon/scheduler/pipeline.py alongside VRAM — Parallax demonstrated a 3.6x throughput gap between greedy (VRAM-only) and latency-aware optimal placement for Petals-style pipelines.
- Implement client-side activation caching in daemon/scheduler/dispatcher.py for session recovery: cache the activation tensor sent to each pipeline stage at each decoding step so that on stage failure a replacement node can replay cached activations to reconstruct its KV-cache — this is Petals' dual-cache design and is required for stateful multi-turn inference; DSCP's current run_with_redundancy() race pattern in daemon/scheduler/fault.py only covers stateless single requests.
- Add a timeout-based straggler eviction mechanism per pipeline stage: a node that consistently exceeds a latency threshold should be replaced even if it has not dropped — DSCP's fault.py run_with_redundancy() handles hard failures but not the slow-but-alive straggler problem that Parallax measured as the dominant throughput limiter in Petals.
- Design the future incentive layer around the io.net Incentive Dynamic Engine pattern (utilization-proportional token emission + fee burn on actual compute spend + split availability/usage reward pools) rather than inflationary bootstrap rewards — this is the only model that has survived a token-velocity death spiral cycle and must be the baseline spec for daemon/accounting/ledger.py's credit model extension.
- Define a pluggable TransportConnector interface for daemon/execution/runner.py's inter-node tensor passing (following vLLM's nine-connector pattern) so asyncio TCP works today and QUIC or RDMA can be added without touching scheduler logic; wire the interface with a version-pinned handshake (following llama.cpp RPC_CMD_HELLO) to surface protocol mismatches as hard errors rather than silent compute corruption.

## Synthesis

# Prior Art Synthesis — DSCP

## Key Finding

Pipeline-parallel inference over Hivemind DHT is production-proven on consumer hardware (Petals: ~6 tok/s for Llama-2-70B across volunteer GPUs), and DSCP's TinyLlama-1.1B target on two RTX 3060 nodes is a tractable subset of that problem. The architecture is validated. The unsolved challenges are straggler eviction, geographic-latency-aware placement, and an incentive model that avoids the token-velocity death spiral documented across every prior DePIN compute network.

---

## Prior Systems Comparison

| System | Peer Discovery | Parallelism Model | Fault Tolerance | Incentive Layer | Internet-Scale |
|---|---|---|---|---|---|
| **Petals** | Hivemind Kademlia DHT | Pipeline (layer blocks) | Client activation cache + re-route | None (volunteer) | Yes |
| **Exo** | mDNS / UDP broadcast | Pipeline (ring topology) | None (900s leak) | None | LAN only |
| **llama.cpp RPC** | Manual / static | Memory pooling (not pipeline) | None | None | LAN only |
| **vLLM disaggregated** | Static Ray config | Pipeline + tensor (datacenter) | None for PP | None | No (InfiniBand required) |
| **Golem / DePIN** | Custom DHT / central | Task burst (batch) | Varies | Token (failed) | Yes (but died) |
| **DSCP (target)** | Hivemind DHT | Pipeline (layer blocks) | race + checkpoint | Credit ledger | Yes |

---

## What Works — Validated by Prior Art

**Hivemind DHT** (Petals) is production-proven for P2P swarm formation across the internet. DSCP's `daemon/node/registry.py` already inherits this and should be considered the most de-risked component in the stack.

**Contiguous block-interval assignment per peer** (Petals, Exo) keeps each node's forward pass a simple sequential operation. Both systems independently converged on this design; DSCP's `pipeline.py` is correct.

**Activation-tensor-only transport** (Petals) passes only the hidden-state vector between stages — a few KB per token — making the design viable over consumer broadband without datacenter fabric. This is the correct wire primitive for DSCP's `runner.py`.

**bitsandbytes quantization** (Petals 8-bit, DSCP 4-bit NF4) is the right library; Petals showed it halves required swarm nodes. DSCP's 4-bit default is the more aggressive and correct choice for 6 GB VRAM nodes.

**Multi-request throughput framing** (Exo benchmark data) shows 2.2x gain for 3 nodes on concurrent requests even as single-request latency degrades. DSCP should adopt this framing in benchmarks — single-request latency will always look worse in a distributed setup.

---

## What to Avoid

**Memory-pooling architecture** (llama.cpp RPC): splitting weights across nodes without pipeline-parallel execution adds ~2.5x latency when the model fits on one machine. DSCP's layer-range-per-peer design already avoids this.

**Token-velocity death spirals** (Golem, Akash, Render, io.net pre-IDE): inflationary bootstrap rewards collapse on token price decline. The io.net Incentive Dynamic Engine — utilization-proportional emission plus fee burn — is the only validated fix. When DSCP introduces an incentive layer, this must be the baseline, not a fixed-emission bootstrap.

**Zero-auth plaintext transport** (llama.cpp RPC, Exo): llama.cpp has an active CVSS 9.8 RCE (CVE-2026-34159) via deserialize_tensor. DSCP operates over the open internet with untrusted nodes; `daemon/execution/sandbox.py` exists for this reason and must be completed before public launch.

**VRAM-only greedy placement** (Petals): Parallax measured a 3.6x throughput gap (0.11 vs 0.40 req/s) between greedy and optimal placement. The fix is adding measured round-trip latency to the scoring function in `pipeline.py`.

**LAN-scoped peer discovery** (Exo): mDNS cannot traverse Layer 3. DSCP's Hivemind DHT solves this already and is the single most important architectural difference from Exo.

---

## Recommendations for DSCP

1. **Add latency probes to peer scoring.** Extend `registry.py` to record measured RTT per peer and weight `allocate_layers()` by both free VRAM and per-hop latency. Petals' Parallax analysis quantifies the payoff.

2. **Implement client-side activation caching in `dispatcher.py`.** Cache the activation tensor at each pipeline stage so stage failure allows replay-based KV-cache reconstruction on a replacement node. This is Petals' dual-cache design and is required for multi-turn inference. The current `run_with_redundancy()` race only covers stateless requests.

3. **Add straggler eviction.** A per-stage timeout that replaces a slow-but-alive node closes the dominant throughput gap Parallax measured. `fault.py` handles hard failures; slow-but-alive is the harder case.

4. **Design the incentive layer on io.net IDE economics.** Utilization-proportional emission plus fee burn plus split availability/usage pools is the only pattern that survived a death spiral. Make this the spec for `ledger.py`'s credit model extension before introducing a token.

5. **Define a pluggable `TransportConnector` interface.** Following vLLM's connector pattern, decouple `runner.py`'s tensor passing from the underlying transport. Add a version-pinned handshake (following llama.cpp `RPC_CMD_HELLO`) to surface protocol mismatches as hard errors.

## Checklist

- [x] Petals, Exo, llama.cpp distributed analyzed
- [x] Golem/BOINC failure lessons extracted
- [x] Greedy routing pattern documented
- [x] Client-side activation caching pattern documented
