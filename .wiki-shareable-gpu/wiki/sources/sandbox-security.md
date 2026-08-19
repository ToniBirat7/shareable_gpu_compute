---
type: source
title: "Python Sandbox Security"
tags: [security-model, sandboxing]
created: 2026-06-11
domain: security-model
merged_from: research/security-model
---

# Python Sandbox Security

- `__subclasses__()` attack bypasses builtins removal (CVE-2024-28397 class)
- Correct defense: kernel boundary (seccomp-BPF + namespaces + cgroups)
- Tier 1 minimum: setrlimit + timeout + stripped env + non-root UID
- gVisor: 70 syscalls (vs 340 raw), GPU via nvproxy since 2024
- CVE-2024-21626: runc fd leak (fixed in runc 1.1.12)
