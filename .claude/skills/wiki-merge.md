---
name: wiki-merge
description: >
  Merge domain branch research findings into the master .wiki-shareable-gpu/ wiki.
  Use when a research/<domain> PR is merged into master, or when asked to "merge
  domain findings", "update master wiki from domain", or "consolidate research".
---

# wiki-merge skill

After a `research/<domain>` PR merges into master, pull key findings into the consolidated `.wiki-shareable-gpu/` wiki.

## Step 1: Identify merged domain

```bash
git log --oneline --merges -5  # see recent merges
DOMAIN=<domain-name>
```

## Step 2: Read domain synthesis page

```bash
cat .wiki-branch-${DOMAIN}/wiki/synthesis/domain-findings.md
```

## Step 3: Extract cross-domain content

For each important concept found in the domain wiki:
- If not already in `.wiki-shareable-gpu/wiki/concepts/` → copy + attribute
- If already there → append new findings with source citation

For each important entity:
- Same pattern: copy or append to `.wiki-shareable-gpu/wiki/entities/`

For each ingested source summary:
- Copy to `.wiki-shareable-gpu/wiki/sources/` if cross-domain relevance

## Step 4: Update master index

Add to `.wiki-shareable-gpu/wiki/index.md`:
```markdown
## Sources
- [[sources/<slug>]] — summary (from research/<domain>)

## Concepts
- [[concepts/<slug>]] — summary
```

## Step 5: Update domain-index.md

In `.wiki-shareable-gpu/wiki/synthesis/domain-index.md`:
- Change `☐ pending` → `✓ merged` for the domain
- Add one-paragraph summary under "Merge Log"

## Step 6: Check feasibility gate

After each merge, check if all 4 feasibility gate questions are answered:
1. TTFT < 5s for 2-node LAN? (pipeline-parallelism + hardware-benchmarks)
2. TinyLlama shard fits ≤5.5 GB at 4-bit? (quantization)
3. Hivemind DHT works across NAT? (p2p-networking)
4. 4-bit NF4 quality sufficient? (quantization)

When all 4 answered → write `wiki/synthesis/feasibility-report.md`.

## Step 7: Commit

```bash
git add .wiki-shareable-gpu/
git commit -m "research: merge ${DOMAIN} findings into master wiki"
```
