---
type: source
title: "Activation Poisoning Attacks (2025)"
tags: [security-model, ml-security]
created: 2026-06-11
domain: security-model
merged_from: research/security-model
---

# Activation Attacks

- arxiv 2503.09022: 88.4% prompt reconstruction from activations (Llama-65B)
- arxiv 2503.09291: >90% across Llama-3.2/Phi-3.5 in Petals-style frameworks  
- TOPLOC: 0.26 ms/token overhead, 100% detection (has bypass vectors)
- TensorCommitments: 0.96% prover overhead — most practical cryptographic defense
- Phase 1 posture: trusted peers only, defer to Phase 2
