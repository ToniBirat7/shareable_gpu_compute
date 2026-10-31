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
- A bundled, static, offline validation dataset: `daemon/evals/benchmarks/micro_eval.jsonl` containing 150 curated items (50 ARC-Easy, 50 HellaSwag, 50 MMLU-STEM) totaling under 350 KB.
- Completely offline, reproducible, zero-network execution.

### 2.4 References and Literature Citations
- Shannon, C. E. (1951). "Prediction and entropy of printed English." *Bell System Technical Journal*, 30(1), 50-64.
- Radford, A., et al. (2019). "Language Models are Unsupervised Multitask Learners." *OpenAI Technical Report*.
- Hendrycks, D., et al. (2020). "Measuring Massive Multitask Language Understanding." *NeurIPS 2020*.
- Clark, P., et al. (2018). "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge." *arXiv:1803.05457*.
- Zellers, R., et al. (2019). "HellaSwag: Can a Machine Really Finish Your Sentence?" *ACL 2019*.
- Bisk, Y., et al. (2020). "PIQA: Reasoning about Physical Commonsense in Natural Language." *AAAI 2020*.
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
3. **Backward activations**: 0 bytes (intermediate layer activations are freed immediately after the layer's forward computation).
4. **KV Cache**: 0 bytes (log-likelihood scoring processes prompt and completion together in a single forward pass).
5. **Model weights**: $\text{params} \times \text{bytes\_per\_weight}$.
6. **Peak forward activation**: $B \times S \times H \times 4 \text{ bytes}$. For $B=1, S=1024, H=2048$, this is $\approx 8 \text{ MB}$.

### 3.2 Sizing against D21 Workloads

D21 establishes two distinct workloads:
1. **Pre-training from scratch at 1-2B parameters**.
2. **LoRA / QLoRA fine-tuning at 7-40B parameters**.

| Workload | Parameters | Precision / Quant | Weights Memory | Peak Activation | Total Eval VRAM | Fits 6 GB Card? |
|---|---|---|---|---|---|---|
| SmolLM2-135M | 135M | bfloat16 (2 B) | 270 MiB | 4 MiB | **274 MiB** | Yes (trivial) |
| SmolLM2-360M | 360M | bfloat16 (2 B) | 720 MiB | 8 MiB | **728 MiB** | Yes (trivial) |
| SmolLM2-1.7B | 1.7B | bfloat16 (2 B) | 3,400 MiB | 24 MiB | **3,424 MiB** | Yes (comfortably) |
| Qwen2.5-1.5B | 1.54B | bfloat16 (2 B) | 3,080 MiB | 20 MiB | **3,100 MiB** | Yes (comfortably) |
| Llama-3-8B LoRA | 8.0B | NF4 (0.5 B) + LoRA | 4,000 MiB + 16 MiB | 40 MiB | **4,056 MiB** | Yes (< 4.2 GB) |
| Llama-3-8B LoRA | 8.0B | bfloat16 (2 B) | 16,000 MiB | 40 MiB | 16,040 MiB | No (exceeds single card) |
| Qwen2.5-32B LoRA | 32.5B | NF4 (0.5 B) + LoRA | 16,250 MiB + 48 MiB | 80 MiB | 16,378 MiB | No (exceeds single card) |

### 3.3 Architectural Conclusion for Model Evaluation
1. **Models $\le$ 2B (All Pre-training Targets)**:
   The assembled model fits entirely within a single 6 GB GPU in native `bfloat16` precision (maximum 3.4 GB).
   Evaluation runs on a single node without pipeline coordination.
2. **Models 7-8B (LoRA Target 1)**:
   When loaded in NF4 4-bit quantization, base weights plus LoRA adapters occupy 4.05 GB, fitting within a single 6 GB GPU.
3. **Models 13-40B (LoRA Target 2)**:
   An assembled 13-40B model exceeds 6 GB even in 4-bit precision (16.4 GB for 32B NF4).
   Therefore, evaluating 13-40B models requires one of two paths:
   - **Path A (Distributed Pipeline Eval)**: Workers evaluate the model across the existing pipeline stages ($P$ stages) before detaching, using the distributed forward pass already implemented in `worker/trainer.py` (`evaluate()`). Each stage holds only $1/P$ of the layers ($\approx 4 \text{ GB}$ per stage for 32B across 4 stages).
   - **Path B (Sequential CPU Offload / Sharded Inference)**: Evaluated layer-by-layer offloading weights from host RAM to GPU.
   
   **Decision**: For 1-2B pre-training and $\le$ 8B NF4 fine-tuning, evaluate on a single worker node.
   For $> 8\text{B}$ multi-stage jobs, evaluate using the distributed pipeline forward pass prior to stage teardown.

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
1. **Trigger**: When all stages complete the planned steps (`done`), before final settlement and cleanup.
2. **Evaluator Execution**:
   - The coordinator assigns the post-job evaluation task.
   - For single-stage models ($\le 2\text{B}$ or 8B NF4), the lead worker runs the eval pass using `worker/evals.py`.
   - The pass evaluates:
     1. **Held-out Perplexity**: Evaluates over the dataset's held-out window span (D25).
     2. **Task Accuracy**: Evaluates over `daemon/evals/benchmarks/micro_eval.jsonl` (150 multiple-choice questions).
3. **Payload Reporting**:
   The worker posts evaluation results to the coordinator endpoint:
   `POST /api/v1/jobs/{job_id}/eval`
   Payload:
   ```json
   {
     "eval_loss": 2.4512,
     "perplexity": 11.602,
     "benchmarks": {
       "micro_eval": {
         "accuracy": 0.426,
         "correct": 64,
         "total": 150
       }
     },
     "eval_duration_s": 6.8
   }
   ```
4. **Storage**:
   Recorded in the SQLite database (`daemon/store/sqlite.py`):
   Table `jobs` updated with columns: `eval_loss`, `eval_perplexity`, `eval_accuracy`.
5. **Quality Gate & Problem Codes**:
   If evaluation reveals catastrophic failure, the coordinator flags the job state with a problem code in `daemon/problems.json`:
   - `eval-diverged`: Loss increased by $> 50\%$ relative to initial loss, or outputted NaN/inf.
   - `eval-degraded`: Final task accuracy dropped significantly below random choice chance ($< 0.20$ on 4-choice MCQ).

### 5.2 API Routes and Ownership
Following ZERO_SETUP 4.15 and `tests/integration/test_route_owners.py`:

| Method | Path | Owner | Purpose |
|---|---|---|---|
| `POST` | `/api/v1/jobs/{job_id}/eval` | `DEVICE` | Worker posts completed evaluation scores |
| `GET` | `/api/v1/jobs/{job_id}/eval` | `OWNER` / `DEVICE` | Reads evaluation scores for display |

Every new route is registered in `OWNERS` in `tests/integration/test_route_owners.py`.

---

## 6. Open Questions for Alignment

1. **Benchmark Selection for Small Models**:
   Public benchmarks like MMLU are challenging for 135M-360M models (which often score near random chance, 25%).
   Should `micro_eval.jsonl` prioritize commonsense reasoning (PIQA, HellaSwag, ARC-Easy) where 135M-1.7B models demonstrate measurable discriminative signal above chance?
   *(Recommendation: Yes, 50 ARC-Easy, 50 HellaSwag, and 50 PIQA items).*
2. **Evaluation Cost Metering (D14)**:
   Should the post-job evaluation pass accrue credit for the worker that computes it, or is evaluation considered a mandatory verification step bundled into the job's agreed cost?
   *(Recommendation: Treat as part of the job's agreed cost; evaluation takes $< 10$ seconds, negligible compared to interval training).*
3. **Pipelined Evaluation for $> 8\text{B}$**:
   For jobs split across 2-4 pipeline stages (e.g. 13B-40B LoRA), should post-job eval run distributed across the existing pipeline stages before workers detach, or defer multi-node eval to a separate command?
   *(Recommendation: Distributed pipeline forward pass prior to worker detachment, using existing `evaluate()` links).*
