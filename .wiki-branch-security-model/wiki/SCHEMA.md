# Wiki Schema — Security Model for Decentralized Inference

**Domain:** `security-model`
**Branch:** `research/security-model`
**Purpose:** Identify attack vectors, define minimum viable security guarantees, and evaluate our current sandbox.py isolation.

This wiki lives inside `.wiki-branch-security-model/` on the `research/security-model` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-security-model/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. Can a malicious peer inject adversarial activations that corrupt inference output silently?
2. What isolation does subprocess sandbox.py actually provide (seccomp? namespace? none)?
3. How do we prevent false hardware capability claims in DHT capability advertisement?
4. What is the threat model for prompt injection across the pipeline boundary?

## Primary entities to cover

seccomp, gVisor, capability attestation, adversarial activations, HuggingFace supply chain

## Primary sources to ingest

seccomp docs, gVisor paper, activation poisoning literature, HuggingFace model security guide

## Page types

- `source` → `wiki/sources/` — one page per ingested source
- `entity` → `wiki/entities/` — specific tools, papers, implementations
- `concept` → `wiki/concepts/` — ideas, methods, frameworks
- `synthesis` → `wiki/synthesis/` — findings and recommendations

## Tag taxonomy (domain-specific)

- `security`
- `risk`
- `open-question`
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
