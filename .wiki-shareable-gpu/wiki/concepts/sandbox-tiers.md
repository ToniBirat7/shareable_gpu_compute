---
type: concept
title: "Sandbox Isolation Tiers"
tags: [security-model]
domain: security-model
merged_from: research/security-model
---

# Sandbox Tiers

| Tier | Controls | DSCP Phase |
|------|---------|------------|
| 1 | setrlimit, timeout, stripped env, non-root UID | Phase 1 |
| 2 | + seccomp-BPF allowlist, namespaces | Phase 1 public beta |
| 3 | gVisor (nvproxy) | Phase 2 |
| 4 | Firecracker microVM | production |
