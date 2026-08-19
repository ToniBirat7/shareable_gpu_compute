# Wiki Schema — Tensor Serialization & Inter-Node Transport

**Domain:** `tensor-transport`
**Branch:** `research/tensor-transport`
**Purpose:** Model the bandwidth cost of passing activation tensors between pipeline stages, and choose the optimal transport.

This wiki lives inside `.wiki-branch-tensor-transport/` on the `research/tensor-transport` branch.
After research is complete, key findings merge into `.wiki-shareable-gpu/` on master.

## Wiki location

- Wiki root: `wiki/` (inside `.wiki-branch-tensor-transport/`)
- Raw sources: `raw/`

## Key questions this wiki must answer

1. Bytes per token across the 11→12 layer boundary: seq_len × 2048 × 2 (bf16)?
2. Base64 overhead in safetensors HTTP transport vs raw binary gRPC?
3. Should we use HTTP/REST (current) or gRPC/ZMQ for inter-node activation passing?
4. Can zstd compression reduce activation tensor size without adding >10ms latency?

## Primary entities to cover

safetensors, gRPC, ZeroMQ, msgpack, zstd, HTTP/2, websockets

## Primary sources to ingest

safetensors format spec, gRPC vs HTTP/2 benchmarks, Petals msgpack transport, ZMQ guide

## Page types

- `source` → `wiki/sources/` — one page per ingested source
- `entity` → `wiki/entities/` — specific tools, papers, implementations
- `concept` → `wiki/concepts/` — ideas, methods, frameworks
- `synthesis` → `wiki/synthesis/` — findings and recommendations

## Tag taxonomy (domain-specific)

- `networking`
- `inference`
- `benchmark`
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
