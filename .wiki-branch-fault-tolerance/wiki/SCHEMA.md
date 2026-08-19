# Wiki Schema — Fault Tolerance & Recovery in Distributed Inference

**Domain:** `fault-tolerance`
**Branch:** `research/fault-tolerance`
**Purpose:** Design a recovery strategy for mid-inference node failures that avoids full job restart.

This wiki lives inside `.wiki-branch-fault-tolerance/` on the `research/fault-tolerance` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-fault-tolerance/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. What is the probability of node failure within a 30-second inference window?
2. Can run_with_redundancy() race pattern extend to handle partial pipeline failures?
3. Per-layer vs per-N-layers checkpoint granularity: what is the overhead tradeoff?
4. What timeout distinguishes a slow node from a failed node?

## Primary entities to cover

asyncio cancellation, safetensors checkpointing, Chandy-Lamport, Petals fault model

## Primary sources to ingest

Chandy-Lamport snapshot paper, Petals fault model docs, asyncio task documentation

## Page types

- `source` → `wiki/sources/` — one page per ingested source
- `entity` → `wiki/entities/` — specific tools, papers, implementations
- `concept` → `wiki/concepts/` — ideas, methods, frameworks
- `synthesis` → `wiki/synthesis/` — findings and recommendations

## Tag taxonomy (domain-specific)

- `feasibility`
- `open-question`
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
