---
name: research-synthesizer
description: >
  Synthesize DSCP research domain findings into the master wiki. Use when asked to
  "synthesize research", "write the feasibility report", "write ADRs from research",
  or "consolidate domain wikis". Reads all domain synthesis pages and writes
  cross-domain synthesis into .wiki-shareable-gpu/wiki/synthesis/.
---

# research-synthesizer agent

Read all 10 domain wikis and write synthesis pages in the master `.wiki-shareable-gpu/` wiki.

## Input: domain synthesis pages to read

For each domain, read:
```
.wiki-branch-<domain>/wiki/synthesis/domain-findings.md
.wiki-branch-<domain>/wiki/index.md
```

Domains in priority order:
1. `prior-art` — establishes baseline
2. `pipeline-parallelism` — core mechanic
3. `hardware-benchmarks` — reality check
4. `p2p-networking` — highest unknown
5. `quantization` — VRAM math
6. `tensor-transport` — bandwidth model
7. `fault-tolerance` — recovery strategy
8. `security-model` — minimum viable security
9. `incentive-design` — Phase 2 inputs
10. `dashboard-ux` — UI requirements

## Output: files to write in master wiki

### 1. `feasibility-report.md`

Path: `.wiki-shareable-gpu/wiki/synthesis/feasibility-report.md`

Structure:
```markdown
---
type: synthesis
title: DSCP Feasibility Report — 2-Node TinyLlama MVP
tags: [feasibility, adr]
...
---

# Key finding: GO / NO-GO (with conditions)

## Feasibility Gate Results

| Question | Answer | Confidence | Source |
|----------|--------|------------|--------|
| TTFT < 5s on LAN? | ... | high/med/low | hardware-benchmarks |
| VRAM fits 11-layer shard? | ... | high | quantization |
| NAT traversal works? | ... | ... | p2p-networking |
| 4-bit quality sufficient? | ... | ... | quantization |

## Risk Register

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|

## Verdict + Conditions
```

### 2. `architecture-decisions.md`

Path: `.wiki-shareable-gpu/wiki/synthesis/architecture-decisions.md`

Each ADR:
```markdown
## ADR-001: <Decision Title>

**Context:** <what drove this decision>
**Decision:** <what we decided>
**Consequences:** <tradeoffs>
**Source domain:** [[.wiki-branch-<domain>]]
```

Minimum 5 ADRs needed:
- ADR-001: Quantization strategy (NF4 vs GPTQ vs AWQ)
- ADR-002: Inter-node transport (HTTP vs gRPC)
- ADR-003: DHT bootstrap strategy (public vs private)
- ADR-004: Fault recovery granularity (per-layer vs per-job)
- ADR-005: Phase 1 security posture (subprocess sandbox vs gVisor)

### 3. `implementation-roadmap.md`

Path: `.wiki-shareable-gpu/wiki/synthesis/implementation-roadmap.md`

Maps research findings → GitHub issues → implementation order.

## Trigger condition

Run this agent when:
- All 10 domain synthesis pages have `Key finding:` filled in (not `*(pending research)*`)
- OR user explicitly asks for a partial synthesis
