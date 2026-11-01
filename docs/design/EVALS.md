# Small-model evaluation and quality guards

**Design note, 2026-10-31** (branch `ag/evals`). Evaluation methodology, memory budgets, regression testing, and post-job verification for DSCP.

## 1. Context and Problem

Today a DSCP job is judged during training only by held-out loss per stage at each interval (the trainer's `eval` event, `worker/trainer.py`).
Nothing measures what the finished model or adapter actually learned on a downstream task.
Nothing catches a software release or dependency bump that trains worse than the previous one.
Without an automated evaluation and quality guard:
1. A silent numerical bug (e.g. gradient scaling drift, rotary embedding precision truncation, or broken barrier averaging) can produce a model that converges poorly while reporting successful completion.
2. A user who submits a fine-tuning job cannot objectively verify whether the resulting adapter improved task capability or simply memorized the training split.
3. Continuous integration (`verify.sh`) lacks a deterministic mathematical regression test to ensure training mechanics remain bit-level or tolerance-level sound across updates.

This document designs two distinct systems:
- **A Regression Eval**: A fast, deterministic, fixed-seed micro-job integrated into `verify.sh` that asserts loss trajectories remain within a calibrated tolerance band measured from reference baselines.
- **A Finished-Job Eval**: An automated post-training evaluation that scores the assembled model or adapter on held-out perplexity and a curated multiple-choice benchmark, recording results in the coordinator and flagging regressions with problem codes in `daemon/problems.json`.

---

## 2. Research: Cheap and Honest Evaluation Methodologies

### 2.1 Perplexity over Fixed Held-Out Tokens

Perplexity ($\text{PPL}$) measures the average branching factor of the language model when predicting the next token over an unseen text corpus.
Formally, given a sequence of $N$ tokens $W = (w_1, w_2, \dots, w_N)$:

$$\mathcal{L}_{\text{CE}} = -\frac{1}{N} \sum_{i=1}^N \ln P(w_i \mid w_1, \dots, w_{i-1})$$

$$\text{PPL} = \exp(\mathcal{L}_{\text{CE}})$$

#### Strengths
- High sensitivity: Perplexity captures tiny shifts in model quality, calibration, and numerical precision that coarse task accuracy obscures.
- Exact and continuous: Does not depend on arbitrary prompt templates, parser regexes, or generation sampling hyperparameters.
- Zero extra dependencies: Can be computed directly from standard cross-entropy loss already implemented in `worker/trainer.py` (`chunked_loss`).

#### Honest Measurement Pitfalls
1. **Vocabulary normalisation**: Perplexity cannot be compared across different tokenizers (e.g. Byte-level BPE 32k vs 128k) because smaller vocabularies artificially reduce per-token entropy. For comparisons across different tokenizers, bits-per-byte ($\text{BPB}$) must be used:

   $$\text{BPB} = \frac{\mathcal{L}_{\text{CE}} \times N_{\text{tokens}}}{\ln(2) \times N_{\text{bytes}}}$$

   Within DSCP, jobs evaluated against the same base model (e.g. SmolLM2-135M or Llama-3-8B) share identical tokenizers, making per-token cross-entropy loss and perplexity strictly comparable.
2. **Context window edge effects**: Splitting a continuous document into disjoint fixed-length windows introduces context starvation at window boundaries. DSCP's leased corpus architecture (D25) produces aligned windows with overlapping strides or document boundaries, ensuring evaluation windows remain consistent across groups.

### 2.2 Multiple-Choice Evaluation via Log-Likelihood

Standard benchmarks (ARC, HellaSwag, MMLU, PIQA) structure evaluation as multiple-choice questions.
A question consists of a prompt/context $C$ and $K$ candidate completions $A_1, A_2, \dots, A_K$.

For each candidate completion $A_k = (a_{k,1}, a_{k,2}, \dots, a_{k,|A_k|})$, the unnormalized log-likelihood is:

$$\text{LL}(A_k \mid C) = \sum_{t=1}^{|A_k|} \ln P(a_{k,t} \mid C, a_{k,<t})$$

Because shorter completions contain fewer negative log-probability terms, unnormalized log-likelihood exhibits a strong bias toward shorter strings (Holtzman et al., 2021).
EleutherAI's `lm-evaluation-harness` resolves this using length-normalized accuracy (`acc_norm`):

$$\text{LL}_{\text{norm}}(A_k \mid C) = \frac{1}{|A_k|^\alpha} \sum_{t=1}^{|A_k|} \ln P(a_{k,t} \mid C, a_{k,<t})$$

where $\alpha = 1.0$ represents standard length normalization.
The model selects:

$$\hat{k} = \arg\max_{k \in \{1, \dots, K\}} \text{LL}_{\text{norm}}(A_k \mid C)$$

#### Why Log-Likelihood Beats Autoregressive Generation for Small Models
1. **Computational cost**: Autoregressive decoding requires $M$ serial forward passes for $M$ generated tokens, bottlenecked by GPU memory bandwidth. Log-likelihood evaluation concatenates $C$ and $A_k$ into a single sequence and scores all candidate tokens in one parallel forward pass.
2. **Determinism**: Forward-only scoring is strictly deterministic across GPU and CPU backends, eliminating generation temperature artifacts, repetition loops, and sampling noise.
3. **Parse robustness**: Generative evaluation requires parsing free-form model output (e.g. matching "The answer is (B)"). Models under 2B parameters frequently fail prompt adherence or generate repetitive text, causing false negative zero scores despite possessing the underlying knowledge.

### 2.3 What `lm-evaluation-harness` Does vs Minimal DSCP Design

EleutherAI's `lm-evaluation-harness` is the standard library for LLM evaluation.
It implements:
- Three core request types: `loglikelihood`, `loglikelihood_rolling`, and `generate_until`.
- Hugging Face `datasets` integration, requiring external network access to fetch gigabytes of benchmark data.
- Heavy dependencies: `evaluate`, `sacrebleu`, `rouge-score`, `nltk`, `pycountry`.

**DSCP Design Rule**: DSCP cannot vendor heavy external dependencies or require external internet access on worker nodes during training (D36 zero-setup).
Instead, DSCP implements a clean, standalone evaluator (`daemon/evals/` and `worker/evals.py`):
- A minimal Python scoring function implementing `loglikelihood_norm` using PyTorch tensor operations.
- A bundled, static, offline validation dataset: `daemon/evals/benchmarks/micro_eval.json` containing 100 curated items (50 ARC-Easy, 50 HellaSwag) totaling under 250 KB.
- Completely offline, reproducible, zero-network execution.

### 2.4 Dataset Licences and Redistribution Terms

Because benchmark questions are vendored directly in the repository and carried into deployment assets, their licences must permit distribution without restrictive non-commercial or proprietary clauses.

1. **ARC-Easy (AI2 Reasoning Challenge)**:
   - Source: Clark et al. (2018), Allen Institute for Artificial Intelligence.
   - Licence: **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**.
   - Hugging Face dataset card: https://huggingface.co/datasets/allenai/ai2_arc
   - Quoted terms:
     > "You are free to: Share - copy and redistribute the material in any medium or format; Adapt - remix, transform, and build upon the material for any purpose, even commercially... Under the following terms: Attribution - You must give appropriate credit... ShareAlike - If you remix, transform, or build upon the material, you must distribute your contributions under the same license as the original."
   - Compliance: Full attribution is included in `daemon/evals/benchmarks/LICENSE.txt`, and distribution is compatible.
2. **HellaSwag**:
   - Source: Zellers et al. (2019), University of Washington / Allen Institute for AI.
   - Licence: **MIT License**.
   - Source repository: https://github.com/rowanz/hellaswag
   - Hugging Face dataset card: https://huggingface.co/datasets/Rowan/hellaswag
   - Quoted terms:
     > "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the 'Software'), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so..."
   - Compliance: Standard MIT permissiveness allows arbitrary vendoring and distribution.

### 2.5 Published Benchmark Scores and Chance Baselines

To ensure finished-job evaluation distinguishes real task capability from random chance guessing, scoring is calibrated against published baseline numbers from the official SmolLM2 model cards (Allal et al., 2025):

| Benchmark | Choice Count | Random Chance | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B) |
|---|---|---|---|---|---|
| ARC (Easy+Challenge average, card) | 4-choice | 25.0% | 43.9% | 53.0% | 60.5% |
| HellaSwag | 4-choice | 25.0% | 42.1% | 54.5% | 68.7% |
| **Composite Average** | - | **25.0%** | **43.0%** | **53.8%** | **64.6%** |

The official model cards report ARC as an average across ARC-Easy and ARC-Challenge; our curated ARC-Easy-only subset will score higher than the reported ARC card average.
Scores on our curated 100-item validation subset (50 ARC-Easy, 50 HellaSwag) provide internal regression and sanity signals and are not numerically comparable to published scores evaluated over full benchmark suites.
Early or undertrained checkpoints (e.g. < 500M tokens from scratch) typically score between 26% and 32% on ARC/HellaSwag.
Therefore:
- **Held-out perplexity** serves as the primary, continuous signal across all stages and early checkpoints.
- **Multiple-choice accuracy** serves as the secondary signal confirming semantic emergence on converged models.

### 2.6 References and Literature Citations
- Shannon, C. E. (1951). "Prediction and entropy of printed English." *Bell System Technical Journal*, 30(1), 50-64.
- Radford, A., et al. (2019). "Language Models are Unsupervised Multitask Learners." *OpenAI Technical Report*.
- Hendrycks, D., et al. (2020). "Measuring Massive Multitask Language Understanding." *NeurIPS 2020*.
- Clark, P., et al. (2018). "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge." *arXiv:1803.05457*.
- Zellers, R., et al. (2019). "HellaSwag: Can a Machine Really Finish Your Sentence?" *ACL 2019*.
- Gao, L., et al. (2021). "A framework for few-shot language model evaluation." *EleutherAI / Zenodo*.
- Holtzman, A., et al. (2021). "Surface Form Competition: Why the Highest Probability Answer Isn't Always Right." *EMNLP 2021*.
- Biderman, S., et al. (2023). "Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling." *ICML 2023*.
- Allal, L. B., et al. (2025). "SmolLM2: When Small is Mighty." *Hugging Face Technical Report*.

---

## 3. Hardware Arithmetic and 6 GB VRAM Budget

A baseline consumer machine (e.g. node-a, node-c) features an NVIDIA RTX 3060 Laptop GPU with 6,144 MiB VRAM.
Under Linux with a Wayland desktop compositor (Hyprland / GNOME), the host display consumes 300-800 MiB VRAM.
The usable VRAM budget for DSCP evaluation is:

$$\text{VRAM}_{\text{available}} \le 5,200 \text{ MiB}$$

### 3.1 Evaluation Memory Components

In forward-only evaluation mode (`torch.no_grad()`, `model.eval()`):
1. **Optimizer states**: 0 bytes (no AdamW first/second moments, saving 8-16 bytes per parameter).
2. **Gradients**: 0 bytes.
3. **Backward activations**: 0 bytes (intermediate layer activations are dropped immediately after each layer computes).
4. **KV Cache**: 0 bytes (log-likelihood evaluation scores prompt and completion in a single parallel forward pass).
5. **Model weights**: $\text{params} \times \text{bytes\_per\_weight}$.
6. **Hidden state activations**: $B \times S \times H \times 2\text{ bytes}$ (e.g. $1 \times 1024 \times 576 \times 2 \approx 1.2\text{ MB}$ on SmolLM2-135M).
7. **Output projection and logits peak**:
   The peak memory allocation occurs when projecting hidden states $H$ to vocabulary dimension $V$ to compute logits:
   $$\text{Peak Logits} = B \times S \times V \times 4\text{ bytes}$$
   For SmolLM2 ($V = 49,152, S = 1024, B = 1$), unchunked logits require $1 \times 1024 \times 49152 \times 4\text{ bytes} \approx 192\text{ MiB}$ (plus an additional buffer during softmax).
   For Llama-3 ($V = 128,256, S = 1024, B = 1$), unchunked logits require $1 \times 1024 \times 128256 \times 4\text{ bytes} \approx 501\text{ MiB}$.
   Using the trainer's chunked loss path (`loss_chunk`, default $C = 128$), logits are projected in slices of $C$ positions:
   $$\text{Peak Logits}_{\text{chunked}} = B \times C \times V \times 4\text{ bytes}$$
   Chunking at $C = 128$ reduces peak logits memory to $24\text{ MiB}$ for SmolLM2 and $64\text{ MiB}$ for Llama-3.

### 3.2 Sizing against D21 Workloads

D21 establishes two distinct workloads:
1. **Pre-training from scratch at 1-2B parameters**.
2. **LoRA / QLoRA fine-tuning at 7-40B parameters**.

| Workload | Parameters | Precision / Quant | Weights Memory | Peak Logits (Unchunked) | Peak Logits (Chunked C=128) | Total Eval VRAM (Chunked) | Fits 6 GB Card? |
|---|---|---|---|---|---|---|---|
| SmolLM2-135M | 135M | bfloat16 (2 B) | 270 MiB | 192 MiB | 24 MiB | **295 MiB** | Yes (trivial) |
| SmolLM2-360M | 360M | bfloat16 (2 B) | 720 MiB | 192 MiB | 24 MiB | **745 MiB** | Yes (trivial) |
| SmolLM2-1.7B | 1.7B | bfloat16 (2 B) | 3,400 MiB | 192 MiB | 24 MiB | **3,425 MiB** | Yes (comfortably) |
| Qwen2.5-1.5B | 1.54B | bfloat16 (2 B) | 3,080 MiB | 594 MiB | 74 MiB | **3,155 MiB** | Yes (comfortably) |
| Llama-3-8B LoRA | 8.0B | NF4 (0.5 B) + LoRA | 4,000 MiB + 16 MiB | 501 MiB | 64 MiB | **4,080 MiB** | Yes (< 4.2 GB) |
| Llama-3-8B LoRA | 8.0B | bfloat16 (2 B) | 16,000 MiB | 501 MiB | 64 MiB | 16,065 MiB | No (exceeds single card) |
| Qwen2.5-32B LoRA | 32.5B | NF4 (0.5 B) + LoRA | 16,250 MiB + 48 MiB | 594 MiB | 74 MiB | 16,325 MiB | No (exceeds single card) |

### 3.3 Architectural Conclusion for Model Evaluation
1. **Single-Machine Evaluation First**:
   Every pre-training target (0.5B, 1B, 1.7B) in bfloat16 and the primary fine-tuning target (8B LoRA in NF4) fits within a single 6 GB GPU in forward-only mode ($< 4.1\text{ GB}$).
   Single-machine evaluation is built first, avoiding multi-stage coordination overhead for all initial targets.
2. **Deferred Multi-Stage Path (> 8B)**:
   For models exceeding 8B (e.g. 13B-32B), single-card VRAM is exceeded.
   Evaluating these models across pipeline stages is deferred, with the architecture detailed in Section 7.

---

## 4. Component 1: Regression Eval for `verify.sh`

### 4.1 Purpose
Catches any code change, dependency update, or refactoring that degrades training mechanics or causes numerical divergence.
Runs as part of `./scripts/ops/verify.sh` in the test suite.

### 4.2 Specifications
- **Execution time**: $< 12$ seconds on CPU, $< 4$ seconds on CUDA.
- **Model**: Fixed synthetic 4-layer LLaMA architecture ($H=256, I=512, L=4, A=8, V=256$).
- **Seed**: 1234 (fixed weight initialization, fixed input token batches).
- **Training schedule**: 15 steps with AdamW, learning rate 1e-3, batch size 2, sequence length 64.
- **Assertion**:
  Step-by-step training loss must match golden reference loss values within calibrated hardware tolerances (D14):

$$|\mathcal{L}_{\text{actual}}(t) - \mathcal{L}_{\text{golden}}(t)| \le \text{atol} + \text{rtol} \times \mathcal{L}_{\text{golden}}(t)$$

where $\text{atol} = 1\text{e-}4, \text{rtol} = 5\text{e-}3$.
If loss diverges, NaN is encountered, or final loss fails to decrease by at least 15%, the check fails with an explicit trace.

### 4.3 CLI Integration
```bash
# Standalone execution
python3 scripts/ops/regression_eval.py

# In verify.sh
./scripts/ops/test.sh uv run python scripts/ops/regression_eval.py
```

---

## 5. Component 2: Finished-Job Eval

### 5.1 Lifecycle and Execution Flow
1. **Trigger**: When all stages complete the planned steps (`JobState.DONE`), before final settlement and cleanup.
2. **Evaluator Selection and Assignment**:
   - In a multi-stage pipeline, no individual worker holds the entire model: Group 0 Stage 0 holds only the initial layers.
   - The coordinator assembles the final merged adapter from every stage's upload (`GET /jobs/{id}/adapter`).
   - When a job reaches `JobState.DONE`, the coordinator selects evaluator candidates from participant machines via `_select_eval_candidates`.
   - Tier 1 machines are prioritized ahead of Tier 2 machines to minimize preemption risk.
   - Machines are chosen based on total GPU memory fitting the forward-only estimate from `fixed_bytes`.
   - A machine that does not fit by total VRAM is never named.
   - The primary candidate is persisted on the job as `job.evaluator` alongside alternate candidates in `job.eval_candidates`.
   - While named, the evaluator is held busy in `busy_nodes()` and `evaluators()`.
   - The coordinator excludes active evaluators from job planning and group admission to prevent stage collocation.
   - Worker assignment polling returns `kind: "eval"` with exact LoRA hyperparameters (`lora_rank`, `lora_alpha`, `lora_mode`, `dtype`) read from uploaded shard configs.
3. **Evidence for Moving On**:
   - The coordinator advances to the next candidate only upon concrete evidence rather than guesswork.
   - Evidence includes departure from the worker registry (`report is None`).
   - Evidence includes failure detector status reaching `NodeHealth.DRAINING` from missed heartbeats.
   - Evidence includes an explicit failure report posted to `POST /api/v1/jobs/{job_id}/eval/failed`.
   - Evidence includes wall-clock expiration of `job.eval_deadline`.
   - Workers in `NodeHealth.YIELDED` or `NodeHealth.SUSPECT` wait within the deadline without premature handover.
   - If all candidates fail or depart, the coordinator sets `eval_unavailable = "no machine could finish the evaluation"`.
4. **Dynamic Deadline Calculation**:
   - The deadline is computed from work items via `JobQueue._eval_deadline_seconds(job, node_id)`.
   - Benchmark choices are counted dynamically from `load_micro_eval_questions()` and added to requested held-out batches.
   - Execution time uses the machine's measured step duration during training with a floor of 0.1 seconds.
   - A fixed 120-second load budget is allocated for loading base weights and the adapter.
   - The final deadline is bounded below by a 180-second floor.
   - A large model loading from a slow mechanical disk or fragmented storage can exceed this 120-second budget and cause an unnecessary handover.
5. **Worker Execution and Evaluation**:
   - The worker fetches the merged adapter via `GET /api/v1/jobs/{job_id}/eval/adapter`.
   - The worker invokes `trainer.py --eval` with base model and merged adapter using chunked loss (`loss_chunk = 128`).
   - The trainer verifies that loaded weights equal twice the number of LoRA linear modules.
   - The evaluator executes:
     1. **Held-out Perplexity**: Evaluated over the dataset's held-out window span using `select_held_out` when `holdout > 0`.
     2. **Task Accuracy**: Evaluated over `daemon/evals/benchmarks/micro_eval.json` (100 curated items: 50 ARC-Easy, 50 HellaSwag).
   - If the trainer encounters an exception or fails to load weights, it exits non-zero and the worker reports the failure immediately.
   - The worker marks `diverged: true` only if computed loss is non-finite or exceeds 50.0.
6. **Payload Reporting**:
   - The worker posts evaluation results to `POST /api/v1/jobs/{job_id}/eval`.
   - The payload sends count-based metrics bounded by schema:
   ```json
   {
     "node_id": "node-a",
     "eval_loss": 2.4512,
     "perplexity": 11.602,
     "micro_eval": {
       "correct": 43,
       "total": 100,
       "by_benchmark": {
         "arc_easy": {"correct": 23, "total": 50},
         "hellaswag": {"correct": 20, "total": 50}
       }
     },
     "eval_duration_s": 6.8
   }
   ```
   - The coordinator computes percentage accuracies from raw counts and persists them.
7. **Reasons for `eval_unavailable`**:
   - When post-training evaluation cannot be performed, `job.eval_unavailable` records the exact cause.
   - Pre-training jobs (`mode == "pretrain"`) record `"full-weight evaluation is not built yet"`.
   - Failed or crashed candidate pools record `"no machine could finish the evaluation"`.
   - Corrupted or unparseable adapter configs record `"cannot read adapter config: {exc}"`.
   - Pools lacking sufficient GPU memory record `"no machine has enough VRAM for evaluation"`.
   - Text-generation jobs (`mode == "generate"`) perform no evaluation and show no evaluation lines on dashboard pages.
8. **Storage and Credit Metering (D14)**:
   - Recorded in SQLite database table `jobs`: `eval_loss`, `eval_perplexity`, `eval_accuracy`, `eval_benchmarks`, `eval_unavailable`.
   - Post-training evaluation is unmetered: it is part of the job's agreed cost and earns no credit.
9. **Quality Gate and Problem Codes**:
   - Catastrophic divergence records problem code `eval-diverged` (`kind: "one-action"`).
   - Degraded accuracy below chance minus two standard errors records problem code `eval-degraded` (`kind: "one-action"`).

### 5.2 API Routes and Ownership
Following ZERO_SETUP 4.15 and `tests/integration/test_route_owners.py`:

| Method | Path | Owner | Purpose |
|---|---|---|---|
| `POST` | `/api/v1/jobs/{job_id}/eval` | `DEVICE` | Worker posts completed evaluation scores |
| `GET` | `/api/v1/jobs/{job_id}/eval` | `OWNER` / `DEVICE` | Reads evaluation scores for display |
| `POST` | `/api/v1/jobs/{job_id}/eval/failed` | `DEVICE` | Named evaluator reports failure to trigger candidate handover |
| `GET` | `/api/v1/jobs/{job_id}/eval/adapter` | `DEVICE` | Named evaluator fetches merged adapter shard with `node_id` query parameter |

Every new route is registered in `OWNERS` in `tests/integration/test_route_owners.py`.

---

## 6. Resolved Decisions

1. **Benchmark Suite Composition**:
   Agreed on 100 items: 50 ARC-Easy and 50 HellaSwag.
   Held-out perplexity on a fixed set remains the primary signal.
   Both benchmark datasets carry permissive open-source licences (CC BY-SA 4.0, MIT) quoted in Section 2.4.
2. **Evaluation Cost Metering (D14)**:
   Post-training evaluation is unmetered: it is part of the job's agreed cost and earns no credit.
3. **Architecture Phasing**:
   Single-machine evaluation is implemented first.
   All D21 targets up to 8B NF4 evaluate forward-only on one 6 GB card.
   Multi-stage distributed evaluation for > 8B is deferred.

---

## 7. Open Architecture: Multi-Stage Distributed Evaluation for > 8B

When evaluating models exceeding 8B parameters (e.g. 13B-40B LoRA) across a pool of 6 GB GPUs:
1. **Pipeline Reuse**:
   Rather than serializing weights to CPU or reassembling shards across NVMe, the pool keeps the active $P$ pipeline stages intact upon reaching step $N$.
2. **Distributed Forward Pass**:
   The coordinator triggers an evaluation epoch.
   Stage 0 feeds question tokens from `micro_eval.jsonl` through its layers and streams boundary activations $h$ to Stage 1 over TCP via `codec.outgoing` (reusing `evaluate()` in `worker/trainer.py`).
   The final stage $P-1$ computes length-normalized log-likelihood across completion candidates and accumulates task accuracy.
3. **Teardown**:
   Once the eval batch finishes, Stage $P-1$ reports the final score to the coordinator, and all workers detach cleanly.

