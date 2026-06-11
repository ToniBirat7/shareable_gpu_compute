# Wiki Schema — Pipeline Parallelism for LLM Inference

**Domain:** `pipeline-parallelism`
**Branch:** `research/pipeline-parallelism`
**Purpose:** Quantify the real cost (latency, memory, complexity) of splitting TinyLlama-1.1B across 2 nodes.

This wiki lives inside `.wiki-branch-pipeline-parallelism/` on the `research/pipeline-parallelism` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-pipeline-parallelism/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. What is the activation tensor size at layer 11→12 boundary? (seq_len × 2048 × dtype bytes)
2. What pipeline bubble overhead is expected for a 2-stage split at interactive batch size (b=1)?
3. How does TTFT (time-to-first-token) scale with number of pipeline stages?
4. Is micro-batching necessary for interactive inference workloads?

## Primary entities to cover

GPipe, PipeDream, TinyLlama-1.1B, Petals pipeline, DeepSpeed pipeline

## Primary sources to ingest

GPipe paper (2018), PipeDream paper (2019), Petals architecture paper, TinyLlama model card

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
