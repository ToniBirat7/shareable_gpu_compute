# Wiki Schema — Incentive & Credit System Design

**Domain:** `incentive-design`
**Branch:** `research/incentive-design`
**Purpose:** Design a Sybil-resistant credit system with verifiable proof-of-computation for Phase 1 and beyond.

This wiki lives inside `.wiki-branch-incentive-design/` on the `research/incentive-design` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-incentive-design/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. What proof-of-computation is verifiable without re-running the full inference?
2. Is the current off-chain SQLite ledger sufficient for Phase 1?
3. What Sybil attack surface exists in our DHT capability advertisement?
4. How does Helium/Filecoin/Akash solve the free-rider and false-claim problems?

## Primary entities to cover

Filecoin proof-of-spacetime, Truebit, Helium Network, Akash Network, TCR, game theory

## Primary sources to ingest

Filecoin whitepaper, Truebit paper, Helium docs, Roughgarden computation market theory, Akash whitepaper

## Page types

- `source` → `wiki/sources/` — one page per ingested source
- `entity` → `wiki/entities/` — specific tools, papers, implementations
- `concept` → `wiki/concepts/` — ideas, methods, frameworks
- `synthesis` → `wiki/synthesis/` — findings and recommendations

## Tag taxonomy (domain-specific)

- `incentive`
- `risk`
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
