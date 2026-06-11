# Wiki Schema — Prior Art — P2P LLM Inference

**Domain:** `prior-art`
**Branch:** `research/prior-art`
**Purpose:** Survey existing distributed LLM inference systems to learn what works, what failed, and what DSCP can reuse.

This wiki lives inside `.wiki-branch-prior-art/` on the `research/prior-art` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-prior-art/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. What does Petals (BigScience) do for pipeline parallelism across volunteer nodes?
2. How does Exo (Apple) coordinate multi-device inference differently from our approach?
3. What caused past P2P compute projects (Golem, BOINC-ML) to fail or stall?
4. Which coordination primitives from existing systems can we reuse directly?

## Primary entities to cover

Petals, Exo, llama.cpp distributed, vLLM, DeepSpeed-MII, Golem, BOINC, Vast.ai, RunPod

## Primary sources to ingest

Petals paper (2022), Exo GitHub/blog, llama.cpp server docs, vLLM disaggregated serving RFC

## Page types

- `source` → `wiki/sources/` — one page per ingested source
- `entity` → `wiki/entities/` — specific tools, papers, implementations
- `concept` → `wiki/concepts/` — ideas, methods, frameworks
- `synthesis` → `wiki/synthesis/` — findings and recommendations

## Tag taxonomy (domain-specific)

- `prior-art`
- `feasibility`
- `inference`
- `networking`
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
