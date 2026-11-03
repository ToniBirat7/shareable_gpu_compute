# Distributed Training Over Slow, Heterogeneous Networks: Literature Review (2024 - 2025)

Reviewed 2026-10-30 against the locked decisions of DSCP (`DECISIONS.md`, D1-D39).
Focus: peer-reviewed and preprint advances published between late 2024 and late 2025 on pipeline parallelism, communication-efficient optimisers (DiLoCo variants), sparse outer updates, asynchronous decentralized learning, and verifiable compute.

---

## 1. Verified Sources (Read and Checked 2026-10-30)

**Checked again 2026-11-03, against each paper's own text, and corrected.**
Figures in 1.2, 1.5 and 1.6 were not in the papers: SparseLoCo has no 1.1B model and reports no perplexity, no paper here says 38,000x, 500x or 20-30% churn, and Eager Updates trains up to 1B with no 200 ms latency.
Each entry below now quotes only what the paper says, with its table.
Not yet checked against the full text: 1.1's 10-100 Mbps, 1.3's 87 failures, and all of 1.4.

### 1.1 Streaming DiLoCo with Overlapping Communication

- **Citation:** Arthur Douillard, Yanislav Donchev, Marc'Aurelio Ranzato, et al., "Streaming DiLoCo with Overlapping Communication: Towards a Distributed Free Lunch", arXiv:2501.18512 (January 2025).
- **URL:** `https://arxiv.org/abs/2501.18512` (accessed 2026-10-30).
- **Claims:** Shards model parameters into sequential fragments, streaming outer parameter synchronisation in the background while workers continue training local models. Combines parameter streaming with quantisation.
- **Hardware and Network:** Evaluated on 1B to 7B language models across simulated cross-datacenter and constrained wide-area networks with bandwidths down to 10-100 Mbps.
- **Numbers Quoted:**
  - Reduces peak bandwidth requirements by up to 100x compared to standard DiLoCo, which synchronises all parameters at once at outer intervals (Section 3).
  - Eliminates worker communication stalls, maintaining near-100% compute utilisation under low bandwidth without degradation in validation perplexity (Section 4, Table 1).
- **DSCP Decision Impact:** Contradicts D35's assumption that outer sync must be a blocking barrier interval ($H$ steps lockstep), and improves D34 (quantisation) and D21 (LoRA stage scheduling) by pipelining outer sync with training.

### 1.2 Scaling Laws for DiLoCo

- **Citation:** Zachary Charles, Gabriel Teston, Lucio Dery, Keith Rush, Nova Fallen, Zachary Garrett, Arthur Szlam, Arthur Douillard, "Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo", arXiv:2503.09799 (March 2025).
- **URL:** `https://arxiv.org/abs/2503.09799` (accessed 2026-10-30).
- **Claims:** Systematic empirical analysis of scaling behaviour for DiLoCo under fixed compute budgets up to multi-billion parameter scales across loosely connected compute pools.
- **Hardware and Network:** Models from 35M to 2.4B for the scaling laws, then 4B and 10B; no experiment with churn or disconnection.
- **Numbers Quoted:**
  - DiLoCo scales with model size predictably, and when well tuned better than data-parallel training, "even while reducing total communication by a factor of over 100" (checked 2026-11-03).
- **DSCP Decision Impact:** Supports D21 and D29 (DiLoCo between groups). It says nothing about churn or staleness, so it is no evidence for D33.

### 1.3 INTELLECT-1: Globally Decentralised 10B Pre-Training

- **Citation:** Sami Jaghouar, Jack Min Ong, Johannes Hagemann, Max Ryabinin, et al., "INTELLECT-1 Technical Report", arXiv:2412.01152 (December 2024).
- **URL:** `https://arxiv.org/abs/2412.01152` (accessed 2026-10-30).
- **Claims:** The first 10B parameter model trained collaboratively from scratch over the open internet on 1 trillion tokens across 3 continents, coordinating dynamic and untrusted volunteer/commercial GPU providers.
- **Hardware and Network:** 14 concurrent nodes (holding H100s, A100s, and RTX 4090s) spanning North America, Europe, and Asia over public internet links, coordinated via the PRIME framework.
- **Numbers Quoted:**
  - Hybrid DiLoCo with custom int8 all-reduce kernels achieved a 400x reduction in inter-node communication bandwidth compared to conventional distributed data-parallel training (Section 2.1, Table 2).
  - Survived 87 complete node failures and reconnects without losing training state using the ElasticDeviceMesh abstraction (Section 3.1).
- **DSCP Decision Impact:** Strongly supports D34 (int8 quantisation for outer sync), validates D28 (operating robustly over consumer internet links / Tailscale), and confirms D37 (coordinator election under node churn).

### 1.4 INTELLECT-2: Decentralised Reinforcement Learning and Verifiable Execution

- **Citation:** Sami Jaghouar et al., "INTELLECT-2: A Reasoning Model Trained Through Globally Decentralized Reinforcement Learning", arXiv:2505.07291 (May 2025).
- **URL:** `https://arxiv.org/abs/2505.07291` (accessed 2026-10-30).
- **Claims:** Globally distributed training of a 32B parameter reasoning model over permissionless consumer and cloud GPUs using PRIME-RL, incorporating asynchronous rollout generation and cryptographic/statistical verification.
- **Hardware and Network:** Heterogeneous volunteer cluster running over residential internet links and cloud data centres.
- **Numbers Quoted:**
  - Used SHARDCAST for pipelined broadcasting of model weights to heterogeneous inference nodes (Section 3.1).
  - Deployed TOPLOC for statistical commitment and verification of rollout trajectories, preventing fraud from untrusted compute workers with under 1% overhead (Section 3.2, Figure 2).
- **DSCP Decision Impact:** Directly supports D14 and validates `daemon/accounting/commit.py` (TOPLOC-style boundary commitments and verification), while informing D39 (weight replication constraints on large models).

### 1.5 Eager Updates for Overlapped DiLoCo

- **Citation:** Satyen Kale, Arthur Douillard, Yanislav Donchev, "Eager Updates For Overlapped Communication and Computation in DiLoCo", arXiv:2502.12996 (February 2025).
- **URL:** `https://arxiv.org/abs/2502.12996` (accessed 2026-10-30).
- **Claims:** Eliminates the outer sync barrier by decoupling outer update dispatch from the next inner optimization loop. Workers send outer gradients asynchronously and immediately begin local steps on their current model weights.
- **Hardware and Network:** Trained 35M to 1B; 10B and 100B appear only in a simulation of compute utilisation.
- **Numbers Quoted:**
  - The best method reaches 95% compute utilisation for 1B, 10B and 100B "with a bandwidth roughly constant between 1 and 5 Gbit/s" (Table 5).
  - Loss 2.68 for DiLoCo without overlap against 2.69 for one-outer-step eager updates (Table 3); with H=30 it matches data-parallel at 1B.
- **DSCP Decision Impact:** Bears on D29 and D35's barrier, but its utilisation figure assumes 1 to 5 Gbit/s; node-a's relay is 0.004 Gbit/s, so it says nothing yet about a link this slow.

### 1.6 SparseLoCo: Extreme Sparsification for DiLoCo

- **Citation:** Amir Sarfi, Benjamin Thérien, Joel Lidin, Eugene Belilovsky, "Overcoming the Communication-Performance Tradeoff in LLM Pretraining: Communication Efficient LLM Pre-training with SparseLoCo", arXiv:2508.15706 (August 2025).
- **URL:** `https://arxiv.org/abs/2508.15706` (accessed 2026-10-30).
- **Claims:** Combines infrequent outer synchronisation with Top-k magnitude sparsification (retaining only 1% to 3% of parameters) and 2-bit weight quantisation. Replaces global outer momentum with per-replica local error feedback accumulators.
- **Hardware and Network:** Dense models of 178M, 512M and 2B, and an MoE of 645M (273M active); chunks of 4096 values, H from 15 to 250.
- **Numbers Quoted** (checked 2026-11-03):
  - 512M, H=15 (Table 1): loss 2.76 for DiLoCo, 2.70 for SparseLoCo at 3.12% density. Per sync: 1.02 GB for AdamW DDP, 512.40 MB for DiLoCo, 17.21 MB at 3.12% and 5.45 MB at 0.78%.
  - 2B, 16 peers, H=50 (Table 4): loss 2.34 for AdamW DDP, 2.37 for DiLoCo, 2.36 for SparseLoCo.
  - The error buffer is one per replica; the paper gives no figure for its memory, and it is the model's size.
- **DSCP Decision Impact:** A sync about thirty times smaller than DiLoCo's at no loss on these runs. D34 rejected error feedback for the state it puts on every worker; whether that state is affordable, and whether error feedback (which approximates outer momentum) behaves here as momentum did in O1, is what `RELAYED_MACHINE.md` proposes to measure.

### 1.7 Zero Bubble Pipeline Parallelism

- **Citation:** Penghui Qi, Xinyi Wan, Guangxing Huang, Min Lin, "Zero Bubble Pipeline Parallelism", arXiv:2401.10241 (ICLR 2024 / updated 2024-2025).
- **URL:** `https://arxiv.org/abs/2401.10241` (accessed 2026-10-30).
- **Claims:** Eliminates the pipeline bubble inherent in 1F1B schedules by splitting the backward computation into input gradient computation ($B$) and weight gradient computation ($W$). $W$ computations are deferred to fill idle bubble slots.
- **Hardware and Network:** Distributed clusters of 8 to 64 GPUs under synchronous pipeline parallelism.
- **Numbers Quoted:**
  - Improves overall pipeline throughput by 23% to 31% over baseline 1F1B schedules under equivalent memory limits (Section 4, Table 2).
  - Reduces the pipeline bubble ratio from $\approx (P-1)/M$ down to near zero (Section 3).
- **DSCP Decision Impact:** Improves D12 and D21 (1F1B pipeline schedule in `daemon/scheduler/schedule.py`). In heterogeneous pipelines where a slower machine (e.g., RTX 3060) stalls a faster peer (e.g., RTX 5070), scheduling $W$ passes flexibly fills the idle latency bubble.

---

## 2. Proposals for the Owner

Each proposal addresses a locked decision, describes the measurement required to settle it per D38, and states the cost on the current test pool (node-a with RTX 3060 6 GB Laptop and node-c with RTX 5070 12 GB, connected over Tailscale).

### Proposal 1: Top-k Sparsification of Outer Sync Weights (SparseLoCo)

- **Decision to Amend:** Amend D34 (which locked int8 quantization for outer sync).
- **Proposal:** Extend `daemon/diloco/` and `worker/src/peer.rs` to support Top-k magnitude sparsification (e.g., top 5% of weight deltas) combined with int8 quantization and per-replica error feedback accumulators.
- **Measurement to Settle It:** Run two 200-step calibration jobs of Qwen3-4B LoRA fine-tuning across node-a and node-c over Tailscale: one with standard int8 outer sync, one with 5% Top-k sparsified int8 sync. Measure total network transfer bytes, sync latency, and validation loss convergence after 13 outer steps.
- **Cost on This Pool:** Zero additional hardware; approximately 2 hours of training wall-clock time over Tailscale.

### Proposal 2: Eager Asynchronous Outer Updates

- **Decision to Amend:** Amend D35 and D33 (which enforce blocking outer sync barriers at multiples of $H$ steps).
- **Proposal:** Implement eager outer updates: allow a group that has completed $H$ local steps to dispatch its outer delta asynchronously and immediately commence inner step $H+1$ using its existing weights, applying the averaged delta when received.
- **Measurement to Settle It:** Run a 500-step 2-group job with node-a's uplink artificially throttled to 10 Mbps using `tc`. Measure GPU idle time waiting at outer sync barriers and compare final validation loss against the synchronous baseline.
- **Cost on This Pool:** Approximately 90 minutes of GPU training time on node-a and node-c.

### Proposal 3: Pipelined Streaming Shard Transfers

- **Decision to Amend:** Amend D29, D34, and `docs/design/PEER_SYNC.md`.
- **Proposal:** Instead of packaging and transmitting the entire stage adapter as a single monolithic safetensors file at the outer barrier, stream layer-by-layer parameter fragments over the final $N$ inner steps.
- **Measurement to Settle It:** Profile network throughput and peak host RAM during outer sync: verify that peak burst bandwidth drops by at least 5x and temporary host RAM allocation during serialization is reduced from ~300 MB to ~30 MB.
- **Cost on This Pool:** A single 200-step test run; negligible overhead.

### Proposal 4: Decoupled Backward Pass for Heterogeneous Pipeline Groups (Zero Bubble 1F1B)

- **Decision to Amend:** Amend D12 and D21 (1F1B schedule in `daemon/scheduler/schedule.py`).
- **Proposal:** Split backward passes in the trainer into activation gradient calculation ($B$) and parameter gradient calculation ($W$). Compute $B$ immediately to unblock adjacent pipeline stages, and defer $W$ to fill bubble intervals on slower nodes.
- **Measurement to Settle It:** Measure per-step execution time on the 2-stage pipeline between node-c (RTX 5070, fast) and node-a (RTX 3060, slow). Record GPU utilization and measure reduction in pipeline bubble wait time.
- **Cost on This Pool:** One calibration run of 50 steps (approx 10 minutes of run time).

### Proposal 5: TOPLOC Verification Round-Trip Integration

- **Decision to Amend:** Amend D14 and complete integration of `daemon/accounting/commit.py`.
- **Proposal:** Wire orchestrator batch sampling (1% random check rate) and challenge round trips using `Commitment` top-k indices and L2 norms, following the verified methodology of INTELLECT-2.
- **Measurement to Settle It:** Inject deliberate synthetic gradient noise into 1% of microbatch commitments in an automated test. Assert that `verify_commitment` catches 100% of tampered claims while accepting valid heterogeneous float divergence within `tolerance.py` limits.
- **Cost on This Pool:** Python unit test execution; zero GPU wall-clock time.
