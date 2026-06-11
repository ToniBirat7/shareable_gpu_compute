# Decentralized Shareable Compute Protocol (DSCP)

Peer-to-peer GPU sharing protocol for distributed LLM inference on consumer hardware.
Think BitTorrent for GPU compute.

## Tech Stack
Python 3.11+ (uv) · FastAPI · Uvicorn · Hivemind · PyTorch · bitsandbytes · SQLModel
Next.js 14 · TypeScript 5 · Tailwind CSS · shadcn/ui · SWR · Recharts

## Commands
- `uv sync --extra dev`: Install all Python deps
- `uv run daemon/main.py --role=bootstrap`: Start bootstrap node (DHT + API on port 8000)
- `uv run daemon/main.py --role=peer --bootstrap=<multiaddr>`: Start peer node
- `uv run pytest tests/unit/ -v`: Run unit tests (20 passing)
- `uv run pytest tests/integration/ -v`: Run integration tests
- `uv run ruff check daemon/ tests/`: Lint
- `cd dashboard && npm run dev`: Start Next.js dashboard (port 3000)

## Architecture
```
daemon/
├── config.py          ← pydantic-settings, single config source (DSCP_* env vars)
├── main.py            ← entry point, CLI args, wires everything
├── node/
│   ├── hardware.py    ← GPU/CPU/RAM profiling (HardwareProfile Pydantic model)
│   ├── registry.py    ← DHT peer discovery + capability advertisement
│   └── heartbeat.py   ← asyncio task: re-advertise every 30s
├── models/
│   ├── loader.py      ← load_quantized_model() via bitsandbytes NF4
│   └── registry.py    ← SUPPORTED_MODELS manifest (TinyLlama, Llama-2-7b)
├── scheduler/
│   ├── pipeline.py    ← allocate_layers(), build_pipeline()
│   ├── fault.py       ← run_with_redundancy() race pattern
│   └── dispatcher.py  ← Dispatcher: plan + dispatch inference jobs
├── execution/
│   ├── runner.py      ← run_shard(): forward pass + tensor serialization
│   ├── checkpoint.py  ← save/load/prune job checkpoints (safetensors)
│   └── sandbox.py     ← subprocess isolation for model code
├── api/
│   └── server.py      ← FastAPI: /health /metrics /peers /inference /ws/metrics
└── accounting/
    └── ledger.py      ← SQLite: TaskRecord, record_task(), get_total_credits()
```

## Environment Variables (.env)
```
DSCP_NODE_ID=           # auto-generated UUID if empty
DSCP_PORT=31337         # DHT port
DSCP_API_PORT=8000      # FastAPI port
DSCP_BOOTSTRAP_PEERS=   # comma-separated multiaddrs (empty = bootstrap mode)
DSCP_MODEL_CACHE_DIR=~/.cache/dscp/models
DSCP_MAX_VRAM_GB=5.5
DSCP_QUANTIZATION=4bit  # 4bit | 8bit | none
DSCP_DB_PATH=./dscp_ledger.db
DSCP_LOG_LEVEL=INFO
```

## Key Files
- `daemon/config.py`: All configuration via pydantic-settings
- `daemon/node/hardware.py`: HardwareProfile + get_hardware_profile()
- `daemon/scheduler/pipeline.py`: Greedy VRAM-aware layer allocation
- `daemon/api/server.py`: REST + WebSocket API, FastAPI lifespan wiring
- `tests/unit/`: 20 passing tests (config, hardware, pipeline, scheduler)
- `SKILLS.md`: Copy-paste patterns for all major subsystems
- `.env.example`: Template for all env vars
- `.wiki-shareable-gpu/wiki/index.md`: Research wiki entry point
- `.claude/skills/`: Project-scoped skills (dscp-run, dscp-test, research-ingest, wiki-merge, inference-pipeline)
- `.claude/agents/`: Project-scoped agents (dscp-node-monitor, research-synthesizer)

## Research Phase (Active — June 2026)

**PAUSED on Phase 1 Core.** Running deep feasibility study before wiring /inference.

### Research Wiki

- **Master wiki:** `.wiki-shareable-gpu/wiki/index.md` — start here
- **Domain map:** `.wiki-shareable-gpu/wiki/synthesis/domain-index.md`
- **Domain branches:** `research/<domain>` → `.wiki-branch-<domain>/wiki/`
- **Entry skill:** `/research-ingest` — add a source to active domain wiki
- **Merge skill:** `/wiki-merge` — pull domain findings into master wiki

### 10 Research Domains

| Domain | Branch | Priority | Status |
|--------|--------|----------|--------|
| Prior Art | `research/prior-art` | 1 | pending |
| Pipeline Parallelism | `research/pipeline-parallelism` | 2 | pending |
| Hardware Benchmarks | `research/hardware-benchmarks` | 3 | pending |
| P2P Networking | `research/p2p-networking` | 4 | pending |
| Quantization | `research/quantization` | 5 | pending |
| Tensor Transport | `research/tensor-transport` | 6 | pending |
| Fault Tolerance | `research/fault-tolerance` | 7 | pending |
| Security Model | `research/security-model` | 8 | pending |
| Incentive Design | `research/incentive-design` | 9 | pending |
| Dashboard UX | `research/dashboard-ux` | 10 | pending |

### Feasibility Gate (must answer before resuming Phase 1 Core)

1. Can TTFT stay < 5 seconds for 2-node TinyLlama on LAN?
2. Do TinyLlama layers 0–10 fit in ≤5.5 GB VRAM at 4-bit NF4?
3. Can Hivemind DHT connect across NAT without manual port config?
4. Is 4-bit NF4 TinyLlama output coherent enough for interactive chat?

## Current Status
**Done (Phase 1 Foundation — May 2026):**
- uv project + pyproject.toml (torch CUDA 12.4 index, hivemind, fastapi, sqlmodel)
- Full daemon/ scaffold: all modules implemented
- 20 unit tests passing
- CI pipeline (.github/workflows/ci.yml), pre-commit (ruff + ruff-format)
- AGENTS.md, SKILLS.md, CLAUDE.md updated
- Research wiki infrastructure: 10 domain branches + master wiki

**In Progress (Research Phase — June 2026):**
- 10-domain feasibility study (see Research Phase section above)
- `.wiki-shareable-gpu/` master wiki (consolidated findings)

**Blocked until research complete (Phase 1 Core):**
- Wire real model execution into /inference (issues #7/#8) — use `/inference-pipeline` skill
- Integration test: 2-node TinyLlama inference (issue #16)
- Next.js dashboard/ setup (issue #13)

**Not Started:**
- Private peer discovery, wallet/incentives, public beta

## Gotchas
- `uv sync` resolves PyTorch CUDA 12.4 automatically on Linux via `[tool.uv.sources]`.
- `get_settings()` is `lru_cache`'d — env vars must be set before first import.
- `/inference` is a stub; full pipeline dispatch arrives in issues #7/#8.
- Old `src/` directory is the pre-migration skeleton; safe to remove after verification.
- `tool.uv.dev-dependencies` is deprecated; move to `dependency-groups.dev` in future.

## Compaction Rules
When compacting, always preserve: full list of modified files, failing test output,
current task objective, and all commands from the Commands section above.
