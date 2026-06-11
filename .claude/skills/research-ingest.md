---
name: research-ingest
description: >
  Ingest a research source into a DSCP domain wiki branch. Use when asked to
  "ingest this paper", "add this source to the wiki", "research X and add to wiki",
  or "document findings from Y". Follows llm-wiki ingest workflow for the active
  research branch.
---

# research-ingest skill

Ingest a source (URL, PDF, text) into the current domain's `.wiki-branch-<domain>/` wiki.

## Step 1: Identify the active domain branch

```bash
git branch --show-current  # should be research/<domain>
ls .wiki-branch-*/         # confirm the wiki dir exists
```

## Step 2: Save source material

For URLs/web pages: fetch and save as markdown in `raw/`:
```bash
# Save clipping to raw/ (immutable — never edit after saving)
DOMAIN=$(git branch --show-current | sed 's|research/||')
mkdir -p .wiki-branch-${DOMAIN}/raw/
# Save content to .wiki-branch-${DOMAIN}/raw/<source-slug>.md
```

For PDFs: copy to `raw/` with descriptive filename.

## Step 3: Create source page in wiki/sources/

File: `.wiki-branch-${DOMAIN}/wiki/sources/<source-slug>.md`

```markdown
---
type: source
title: "<Title of Source>"
tags: [<domain-tags>]
created: <YYYY-MM-DD>
updated: <YYYY-MM-DD>
authors: [<Author 1>, <Author 2>]
url: <URL if applicable>
raw: raw/<source-slug>.md
ingested: <YYYY-MM-DD>
---

# <Title>

## Summary

<2-3 sentence summary>

## Key findings relevant to DSCP

- <finding 1>
- <finding 2>

## Why it matters for DSCP

<1 paragraph>

## Raw quotes / data

> "<exact quote if benchmark data>"
```

## Step 4: Extract entities and concepts

For each important entity (tool, paper, system):
- Create `.wiki-branch-${DOMAIN}/wiki/entities/<entity-slug>.md`

For each important concept (method, idea):
- Create `.wiki-branch-${DOMAIN}/wiki/concepts/<concept-slug>.md`

## Step 5: Update index

Add to `.wiki-branch-${DOMAIN}/wiki/index.md`:
```markdown
## Sources
- [[sources/<source-slug>]] — one-line summary
```

## Step 6: Commit

```bash
DOMAIN=$(git branch --show-current | sed 's|research/||')
git add .wiki-branch-${DOMAIN}/
git commit -m "research($DOMAIN): ingest <source-name>"
```
