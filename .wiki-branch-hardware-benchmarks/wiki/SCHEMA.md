# Wiki Schema — Consumer GPU Hardware Benchmarks

**Domain:** `hardware-benchmarks`
**Branch:** `research/hardware-benchmarks`
**Purpose:** Reality-check: can RTX 3060 (6 GB VRAM, 360 GB/s bandwidth) serve an 11-layer TinyLlama shard at interactive speed?

This wiki lives inside `.wiki-branch-hardware-benchmarks/` on the `research/hardware-benchmarks` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-hardware-benchmarks/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. What is the roofline-model prediction for tokens/sec on RTX 3060 at 4-bit inference?
2. Does an 11-layer TinyLlama shard fit in ≤5.5 GB VRAM at 4-bit NF4?
3. What inter-node latency budget preserves TTFT < 5 seconds end-to-end?
4. Does sustained inference cause thermal throttling on RTX 3060 Laptop GPU?

## Primary entities to cover

RTX 3060, RTX 3060 Laptop, RTX 3070, RTX 4090, TinyLlama-1.1B, llama.cpp

## Primary sources to ingest

llama.cpp benchmarks wiki, Tim Dettmers GPU guide, MLPerf consumer results, HuggingFace LLM Perf leaderboard

## Page types

- `source` → `wiki/sources/` — one page per ingested source
- `entity` → `wiki/entities/` — specific tools, papers, implementations
- `concept` → `wiki/concepts/` — ideas, methods, frameworks
- `synthesis` → `wiki/synthesis/` — findings and recommendations

## Tag taxonomy (domain-specific)

- `benchmark`
- `feasibility`
- `inference`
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
