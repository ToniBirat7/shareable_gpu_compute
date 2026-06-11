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

---

## Domain Map

| # | Domain | Branch | Wiki Folder | Status | Key Question |
|---|--------|--------|-------------|--------|--------------|
| 1 | Prior Art | `research/prior-art` | `.wiki-branch-prior-art/` | ☐ pending | What has already been proven to work in P2P LLM inference? |
| 2 | Pipeline Parallelism | `research/pipeline-parallelism` | `.wiki-branch-pipeline-parallelism/` | ☐ pending | What is the realistic activation-tensor overhead for a 2-node TinyLlama split? |
| 3 | Hardware Benchmarks | `research/hardware-benchmarks` | `.wiki-branch-hardware-benchmarks/` | ☐ pending | Can RTX 3060 (6 GB VRAM) serve 11-layer TinyLlama shard at interactive speed? |
| 4 | P2P Networking | `research/p2p-networking` | `.wiki-branch-p2p-networking/` | ☐ pending | Can Hivemind DHT work across NAT without manual port forwarding? |
| 5 | Quantization | `research/quantization` | `.wiki-branch-quantization/` | ☐ pending | Does 4-bit NF4 preserve chat quality + fit TinyLlama in 3 GB per node? |
| 6 | Tensor Transport | `research/tensor-transport` | `.wiki-branch-tensor-transport/` | ☐ pending | What is the per-token bandwidth cost of the inter-node activation pass? |
| 7 | Fault Tolerance | `research/fault-tolerance` | `.wiki-branch-fault-tolerance/` | ☐ pending | How do we recover from mid-inference node failure without full restart? |
| 8 | Security Model | `research/security-model` | `.wiki-branch-security-model/` | ☐ pending | Can a malicious peer corrupt inference output via adversarial activations? |
| 9 | Incentive Design | `research/incentive-design` | `.wiki-branch-incentive-design/` | ☐ pending | What proof-of-computation scheme works without re-running inference? |
| 10 | Dashboard UX | `research/dashboard-ux` | `.wiki-branch-dashboard-ux/` | ☐ pending | What is the minimum viable Next.js 14 swarm monitoring dashboard? |

---

## Feasibility Gate Questions

These four questions must be answered by the research before implementation resumes:

1. **Latency:** Can end-to-end TTFT stay under 5 seconds for 2-node TinyLlama on LAN?
2. **VRAM:** Do TinyLlama-1.1B layers 0–10 fit in ≤5.5 GB at 4-bit NF4 per node?
3. **NAT:** Can Hivemind DHT establish a P2P connection without manual firewall config?
4. **Quality:** Is 4-bit NF4 TinyLlama output coherent enough for interactive chat?

---

## Merge Log

*(Each domain PR merged into master gets a one-line entry here)*
