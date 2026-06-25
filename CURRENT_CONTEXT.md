# CURRENT_CONTEXT.md

Last updated: 2026-06-25

## Project

Decentralized Shareable Compute Protocol (DSCP) — peer-to-peer GPU sharing for distributed LLM inference. BitTorrent for GPU compute.

## Where We Left Off

### Last Session Goal: Disk Cleanup

User asked to "Remove all caches, docker caches, builds and everything to free up space and resources."

### What Was Done

**Cleaned:**
- DSCP project: `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache` removed
- Docker build cache: ~1.5GB freed (`docker builder prune --all -f`)
- Docker dangling volumes: 2.648GB freed (mero-kalam_*, auto-blogger_*, synq_api_build* volumes)
- Docker image layers: freed ~1.5GB via `--all` prune
- Total freed: ~4GB

**Not cleaned (user decision required):**
- `~/.cache/pip` (44MB) — `rm -rf` was denied by permission system; user must run manually
- `~/.cache/huggingface` (9.4GB) — belongs to other projects (mero-kalam: whisper-large-v3-turbo, glotlid); user must decide whether to delete

**Left intact (active containers from other projects):**
- `synq-redis-1`, `synq-postgres-1`, `hermes-f6465f98`
- Volumes: `synq_redisdata`, `synq_pgdata`

### Final Disk State

```
/dev/nvme0n1p7   92G   66G   25G  73%  /
/dev/nvme0n1p5  120G  106G   15G  88%  /run/media/tonibirat/New Volume
```

### Docker State After Cleanup

```
Images:       3 active, 3.788GB, 0B reclaimable
Containers:   3 active (synq-redis, synq-postgres, hermes)
Volumes:      2 active (synq_redisdata, synq_pgdata), 115.5MB, 0B reclaimable
Build Cache:  8 active, 192.1MB, 0B reclaimable
```

## DSCP Project State

### Codebase Health

- **Tests:** 663 passing, 1 skipped
- **Lint/types:** 0 ruff errors, 0 mypy errors across 25 source files
- **Branch:** `master`
- **No DSCP Docker containers running** — all images cleaned

### Sprint Progress

The last 5 sprints completed (from CLAUDE.md):

- **Sprint 415:** `total_in_buffer` on all grouped analytics endpoints
- **Sprint 416:** spot_check_count + spot_check_pass_rate on by-hour inference endpoints
- **Sprint 417:** caller_count per bucket on all by-hour endpoints
- **Sprint 418:** model_count per bucket on all by-hour endpoints
- **Sprint 419:** caller_count + model_count on by-status endpoints

**CLAUDE.md docs update for Sprints 422-427 is pending** (not done last session).

### Pending Work

1. **CLAUDE.md update** for Sprints 422-427 (explicit request needed)
2. **Push 250+ local commits to origin/master** — requires user approval; tool-level block active
3. **Real 2-node GPU integration test** — needs `DSCP_GPU_TEST=1` with 2x RTX 3060

### Active Standing Directives

- "Plan and Continue, don't ask for my approval just keep iterating" — ship without approval gates
- `git push` requires user approval (tool-level deny rule active)
- Never skip hooks (`--no-verify`, `--no-gpg-sign`)
- Never hand-write `.pulse/state.json` — always go through `merge_state.py`
- Never touch `wiki/`, `raw/`, `.wiki-*` directories
- CAVEMAN MODE ACTIVE (full)

## API Surface Summary

Full API at 60+ endpoints. Key ones:

- `POST /inference` + `POST /inference/stream` — main inference endpoints
- `GET /diagnostics` — consolidated snapshot
- `GET /inference/history` + analytics family (by-hour/model/caller/node/status)
- `GET /shard/history` + analytics family
- `GET /tracker/scores` — peer routing diagnostics
- `GET /metrics/prometheus` — 28+ Prometheus gauges
- `PATCH /config` — live config updates (7 fields)

## File Layout (Key Files)

```
daemon/api/server.py       ← FastAPI REST + WebSocket + SSE (main API surface)
daemon/cli.py              ← dscp CLI (27 subcommands)
daemon/scheduler/peer_tracker.py  ← PeerTracker routing scores
daemon/accounting/ledger.py       ← SQLite credits ledger
tests/unit/                ← 663 passing unit + integration tests
dashboard/                 ← Next.js 14 dashboard
SKILLS.md                  ← copy-paste patterns for major subsystems
```

## Context Files

- `.context-claude/` — full Claude Code session history for this project (gitignored, 128MB)
- `.context-claude/memory/` — persistent memory across sessions
- `MEMORY.md` in memory dir — memory index

## How to Resume

```bash
# Run tests
docker compose run --rm test

# Lint + type check
docker compose run --rm test uv run ruff check daemon/ tests/
docker compose run --rm test uv run mypy daemon/

# Start nodes
docker compose up daemon-bootstrap   # port 8000
docker compose up daemon-peer        # port 8001
docker compose up dashboard          # port 3000
```
