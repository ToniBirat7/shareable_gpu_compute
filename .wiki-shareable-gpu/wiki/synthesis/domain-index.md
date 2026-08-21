---
type: synthesis
title: Research Domain Index
tags: [feasibility]
created: 2026-06-11
updated: 2026-06-11
sources: []
---

# Research Domain Index

**Key finding:** 10 research domains mapped to git branches. Each branch holds a `.wiki-branch-<domain>/` wiki. This page tracks status and links to per-domain synthesis findings.

> **Where the raw wikis live (2026-08-21):** the `.wiki-branch-*` directories were removed from
> `master` and exist only on their `research/*` branches, all of which are pushed. To read one:
> `git show research/prior-art:.wiki-branch-prior-art/wiki/synthesis/domain-findings.md`.
> Note also that this research predates the Aug 2026 training pivot and measured inference decode;
> see `docs/RESEARCH_FINDINGS.md` for what changed.

---

## Domain Map

| # | Domain | Branch | Wiki Folder | Status | Key Question |
|---|--------|--------|-------------|--------|--------------|
| 1 | Prior Art | `research/prior-art` | `.wiki-branch-prior-art/` | ✓ merged | Petals proves P2P LLM viable; greedy routing + activation caching are the key patterns |
| 2 | Pipeline Parallelism | `research/pipeline-parallelism` | `.wiki-branch-pipeline-parallelism/` | ✓ merged | 4 KB activation at seq=1, ~5.4 ms/token decode latency, LAN transfer negligible |
| 3 | Hardware Benchmarks | `research/hardware-benchmarks` | `.wiki-branch-hardware-benchmarks/` | ✓ merged | 408 MB VRAM for 11-layer shard; 250-400 tok/s; 5.1 GB headroom in 6 GB |
| 4 | P2P Networking | `research/p2p-networking` | `.wiki-branch-p2p-networking/` | ✓ merged | Add `use_auto_relay=True` to fix 30% NAT failure; DCUtR covers 70% |
| 5 | Quantization | `research/quantization` | `.wiki-branch-quantization/` | ✓ merged | NF4+dq: 0.175 GB/shard, MMLU within 0.8% of BF16; AWQ Phase 2 |
| 6 | Tensor Transport | `research/tensor-transport` | `.wiki-branch-tensor-transport/` | ✓ merged | base64+33% OK at seq=1 (4 KB); gRPC Phase 2; HTTP sufficient Phase 1 |
| 7 | Fault Tolerance | `research/fault-tolerance` | `.wiki-branch-fault-tolerance/` | ✓ merged | Fix coroutine leak in fault.py; client-side activation caching (Petals model) |
| 8 | Security Model | `research/security-model` | `.wiki-branch-security-model/` | ✓ merged | Tier 1 sandbox needed; trusted-peers-only Phase 1; TOPLOC Phase 2 |
| 9 | Incentive Design | `research/incentive-design` | `.wiki-branch-incentive-design/` | ✓ merged | Output hash + 5% spot-check; SQLite ledger sufficient; zkML infeasible |
| 10 | Dashboard UX | `research/dashboard-ux` | `.wiki-branch-dashboard-ux/` | ✓ merged | SWR 2s + useSWRSubscription; shadcn/ui + Recharts; 3-panel MVP |

---

## Feasibility Gate Questions

These four questions must be answered by the research before implementation resumes:

1. **Latency:** Can end-to-end TTFT stay under 5 seconds for 2-node TinyLlama on LAN?
2. **VRAM:** Do TinyLlama-1.1B layers 0–10 fit in ≤5.5 GB at 4-bit NF4 per node?
3. **NAT:** Can Hivemind DHT establish a P2P connection without manual firewall config?
4. **Quality:** Is 4-bit NF4 TinyLlama output coherent enough for interactive chat?

---

## Feasibility Gate Results (all answered ✅)

1. **Latency:** YES — ~5.4 ms/token decode, prefill << 5s on LAN
2. **VRAM:** YES — 408 MB for 11-layer shard; 5.1 GB headroom in 6 GB
3. **NAT:** YES (with fix) — `use_auto_relay=True` covers 100% of NAT scenarios
4. **Quality:** YES — NF4+dq within 0.8% of BF16 on MMLU/HellaSwag

**Verdict: GO** — see [[feasibility-report.md]] for full analysis.

## Merge Log

- 2026-06-11: All 10 domains researched via deep-research workflows, wiki branches populated
- 2026-06-11: Synthesis pages written: feasibility-report.md, architecture-decisions.md, implementation-roadmap.md
- 2026-08-19: wiki-merge steps 3-5 executed for all 10 domains. 32 pages consolidated into this
  wiki (12 concepts, 5 entities, 15 sources), each carrying `domain:` / `merged_from:` frontmatter.
  index.md Concepts/Entities/Sources sections populated.
  Note: the *content* is merged here, but the `research/<domain>` git branches themselves are not
  yet merged into master and remain unpushed (each is 1 commit ahead of its remote). Until they are
  pushed, this wiki is the only copy of the research outside the local object store.
