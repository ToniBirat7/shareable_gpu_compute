# Wiki Schema — Dashboard & Monitoring UX

**Domain:** `dashboard-ux`
**Branch:** `research/dashboard-ux`
**Purpose:** Design the minimum viable Next.js 14 monitoring dashboard for the DSCP swarm.

This wiki lives inside `.wiki-branch-dashboard-ux/` on the `research/dashboard-ux` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-dashboard-ux/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. What are the 3 minimum panels for a useful swarm monitoring dashboard?
2. SWR polling vs WebSocket vs SSE: which is best for 2s GPU metric refresh?
3. What swarm topology visualization (graph vs list vs heatmap) suits 2–20 nodes?
4. Which exact shadcn/ui + Recharts components cover NodeStatus + MetricsChart?

## Primary entities to cover

Next.js 14 App Router, shadcn/ui, Recharts, SWR, WebSocket, Kubernetes Dashboard, Grafana

## Primary sources to ingest

Next.js 14 docs, shadcn/ui component catalog, Recharts streaming examples, Grafana UX patterns

## Page types

- `source` → `wiki/sources/` — one page per ingested source
- `entity` → `wiki/entities/` — specific tools, papers, implementations
- `concept` → `wiki/concepts/` — ideas, methods, frameworks
- `synthesis` → `wiki/synthesis/` — findings and recommendations

## Tag taxonomy (domain-specific)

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
