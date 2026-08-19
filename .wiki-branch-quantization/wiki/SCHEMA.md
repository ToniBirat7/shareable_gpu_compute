# Wiki Schema — LLM Quantization for Consumer GPUs

**Domain:** `quantization`
**Branch:** `research/quantization`
**Purpose:** Determine the best quantization strategy for fitting TinyLlama shards in 6 GB VRAM with acceptable quality.

This wiki lives inside `.wiki-branch-quantization/` on the `research/quantization` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-quantization/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. Does 4-bit NF4 (bitsandbytes) preserve chat quality for TinyLlama-1.1B?
2. Exact VRAM math: TinyLlama 11-layer shard at 4-bit vs 8-bit vs bf16?
3. GPTQ vs NF4 vs AWQ: which gives fastest decode on RTX 3060?
4. Does double quantization overhead measurably reduce tokens/sec?

## Primary entities to cover

bitsandbytes NF4, GPTQ, AWQ, SmoothQuant, QLoRA, TinyLlama-1.1B

## Primary sources to ingest

QLoRA paper (NF4 definition), bitsandbytes docs, GPTQ paper, AWQ paper, mlabonne quant guide

## Page types

- `source` → `wiki/sources/` — one page per ingested source
- `entity` → `wiki/entities/` — specific tools, papers, implementations
- `concept` → `wiki/concepts/` — ideas, methods, frameworks
- `synthesis` → `wiki/synthesis/` — findings and recommendations

## Tag taxonomy (domain-specific)

- `inference`
- `benchmark`
- `feasibility`
- `open-question` — unresolved question that needs more research
- `benchmark` — quantitative data with numbers

## Frontmatter requirements

Every page: `type`, `title`, `tags`, `created`, `updated`
Source pages: also `authors`, `url`, `raw`, `ingested`
Non-source pages: also `sources`

## User preferences

- Always include a "Why it matters for DSCP" section on concept pages.
- Synthesis pages: lead with a **Key finding** one-liner.
- Benchmark pages: include a "Raw numbers" table with sources.

## Workflow

1. Drop source material (PDFs, clippings) into `raw/`.
2. Ingest each source into `wiki/sources/`.
3. Extract entities and concepts into their subdirectories.
4. Write `wiki/synthesis/domain-findings.md` last, answering the key questions above.
5. Commit + push → PR to master.
