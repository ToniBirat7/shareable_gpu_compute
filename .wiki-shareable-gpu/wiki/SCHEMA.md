# Wiki Schema — DSCP Feasibility Research

**Project:** Decentralized Shareable Compute Protocol (DSCP)
**Purpose:** Consolidated feasibility research base. Aggregates findings from 10 domain-branch wikis. Final synthesis lives in `wiki/synthesis/`.
**Entry point:** `wiki/index.md`
**Domain branches:** See `wiki/synthesis/domain-index.md` for the full map.

This file is the configuration for this wiki. The LLM reads it first. Conventions here override `llm-wiki` skill defaults.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-shareable-gpu/`)
- Raw sources: `raw/` (papers, PDFs, benchmark data, clippings)
- Asset/image storage: `raw/assets/`
- **Domain branch wikis:** `.wiki-branch-<domain>/` directories on their respective `research/<domain>` branches

## Page types

This wiki uses these page types, each with a dedicated subdirectory:

- `source` (in `wiki/sources/`) — one summary page per ingested source.
- `entity` (in `wiki/entities/`) — pages about specific things: people, papers, products, places, organizations.
- `concept` (in `wiki/concepts/`) — pages about ideas, methods, frameworks, abstractions.
- `synthesis` (in `wiki/synthesis/`) — cross-cutting analyses, comparisons, query answers filed back.

Add additional types here as the wiki evolves.

## Tag taxonomy

- `feasibility` — pages directly bearing on the MVP go/no-go verdict.
- `open-question` — unresolved questions that block implementation decisions.
- `contested` — sources that contradict each other; flag for deeper review.
- `prior-art` — pages about existing systems (Petals, Exo, llama.cpp, etc.).
- `benchmark` — quantitative performance data (tokens/sec, VRAM, latency).
- `adr` — architecture decision records derived from research.
- `risk` — identified technical or economic risks.
- `networking` — DHT, NAT, peer discovery, transport topics.
- `inference` — pipeline parallelism, quantization, tensor passing.
- `incentive` — credit systems, proof-of-computation, Sybil resistance.
- `security` — sandboxing, adversarial nodes, trust model.

## Page sizing

- Soft cap: 400 lines / ~2,000 words. Consider splitting beyond this.
- Hard cap: 800 lines. Must split.

## Frontmatter requirements

Every page must have:
- `type`
- `title`
- `tags`
- `created`
- `updated`

Plus type-specific:
- `source` pages: `authors`, `url` (if applicable), `raw`, `ingested`
- Non-source pages: `sources` listing the source-summary pages drawn from

## Optional graph metadata

Pages may declare typed graph metadata under a top-level `graph:` key. This is the source of truth for the compiled knowledge graph under `wiki/graph/`. Markdown remains canonical; the graph is a regenerable index. Pages without `graph:` still appear as nodes (derived from `type`/`kind`) and still contribute `mentions` edges from body `[[wikilinks]]`.

```yaml
graph:
  node_id: person:praney-behl       # optional; default <node_type>:<slug>
  node_type: person                  # optional; default mapped from type/kind via ontology
  canonical: true                    # mark as canonical when multiple slugs alias the same entity
  aliases: [Praney, praney@example.com]
  relationships:
    - predicate: founded
      object: company:seedblocks
      source: praney-founder-context-dump   # source-page slug
      evidence: "Solo technical founder and sole director..."
      confidence: high               # high | medium | low
      status: current                # current | historical | proposed | disputed | superseded
      # optional:
      # valid_from: 2025-01-15
      # valid_to: 2026-03-01
      # notes: "..."
      # raw_ref: "raw/founder-dump.md#L42"
      # contradicts: edge-id-or-source-slug
      # supersedes: edge-id-or-source-slug
```

Required fields on every relationship: `predicate`, `object`, `source`, `evidence`, `confidence`, `status`. Predicates and the subject/object types they accept are declared in `wiki/graph/ontology.yaml`. Typed semantic edges must be supported by an explicit source — never emit one inferred from training data alone.

## Index structure

(Update this section when sharding.)

Currently flat: a single `wiki/index.md` listing all pages.

When the wiki passes ~150 pages or `index.md` exceeds 300 lines, shard into `wiki/indexes/<type>.md` and update this section.

## Graph layer

The wiki has an optional compiled graph layer under `wiki/graph/`:

- `wiki/graph/ontology.yaml` — declares node types and predicates. **Tracked.** Edit this when you introduce new predicates or domain types.
- `wiki/graph/nodes.jsonl`, `wiki/graph/edges.jsonl` — generated. Track in git only if you want graph diffs in PRs.
- `wiki/graph/graph.sqlite` — generated. Gitignored by default.
- `wiki/graph/graph.graphml` — generated. Track only if you want to diff it.

Generation is reproducible from markdown via `scripts/wiki_graph_extract.py`. The graph can be deleted at any time and rebuilt without losing knowledge — markdown is canonical.

## Workflow customizations

- **Domain merge workflow:** When a `research/<domain>` branch PR is merged, add a one-paragraph summary to `wiki/synthesis/domain-index.md` and update `wiki/index.md`.
- **Feasibility verdict gate:** Before writing `wiki/synthesis/feasibility-report.md`, all 10 domain synthesis pages must exist.
- **ADR format:** Each ADR in `wiki/synthesis/architecture-decisions.md` must answer: (1) context, (2) decision, (3) consequences, (4) source domain wiki that drove it.

## User preferences

- Prefer comparative tables over bullet lists in synthesis pages.
- Always include a "Key finding" one-liner at the top of every synthesis page.
- On concept pages, include a "Why it matters for DSCP" section.
- On benchmark pages, include a "Raw numbers" table with sources cited.

## Lint cadence

- Structural lint: after every 5 ingests.
- Semantic lint: weekly or after every 20 ingests.
- Gap-finding: monthly.
- Graph lint + extract: after every ingest that adds typed `graph.relationships`.

Adjust based on the wiki's growth rate.
