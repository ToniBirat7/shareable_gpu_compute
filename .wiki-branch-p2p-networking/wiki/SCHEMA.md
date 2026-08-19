# Wiki Schema — P2P Networking — Hivemind DHT & NAT Traversal

**Domain:** `p2p-networking`
**Branch:** `research/p2p-networking`
**Purpose:** Determine whether Hivemind DHT can connect consumer nodes across NAT/firewalls without manual port configuration.

This wiki lives inside `.wiki-branch-p2p-networking/` on the `research/p2p-networking` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-p2p-networking/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. Can Hivemind's QUIC transport hole-punch through consumer NAT automatically?
2. What is the expected DHT handshake latency for two previously-unseen peers?
3. What are the hard limits on Hivemind swarm size (routing table, bandwidth)?
4. Does Hivemind require a public bootstrap peer, or can two private peers find each other?

## Primary entities to cover

Hivemind DHT, libp2p, Kademlia, ICE/STUN/TURN, QUIC

## Primary sources to ingest

Hivemind paper, Hivemind GitHub docs, libp2p NAT traversal docs, QUIC RFC 9000

## Page types

- `source` → `wiki/sources/` — one page per ingested source
- `entity` → `wiki/entities/` — specific tools, papers, implementations
- `concept` → `wiki/concepts/` — ideas, methods, frameworks
- `synthesis` → `wiki/synthesis/` — findings and recommendations

## Tag taxonomy (domain-specific)

- `networking`
- `feasibility`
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
