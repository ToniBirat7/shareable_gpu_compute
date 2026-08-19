# Decentralized Shareable Compute Protocol (DSCP)

Peer-to-peer GPU sharing protocol for distributed LLM inference on consumer hardware.
Think BitTorrent for GPU compute.

## Tech Stack
Python 3.11+ (uv) · FastAPI · Uvicorn · Hivemind · PyTorch · bitsandbytes · SQLModel
Next.js 14 · TypeScript 5 · Tailwind CSS · shadcn/ui · SWR · Recharts

## Commands (Docker — no local deps required)
- `docker compose build`: Build daemon images (test + runtime targets)
- `docker compose run --rm test`: Run all tests — unit + integration (no GPU needed)
- `docker compose run --rm test uv run pytest tests/unit/ -v`: Unit tests only
- `docker compose run --rm test uv run ruff check daemon/ tests/`: Lint
- `docker compose run --rm test uv run mypy daemon/`: Type check
- `docker compose up daemon-bootstrap`: Start bootstrap node (DHT + API on port 8000)
- `docker compose up daemon-peer`: Start peer node (API on port 8001, joins bootstrap)
- `docker compose up`: Full 2-node pipeline stack (requires 2× GPU + NVIDIA Container Toolkit)
- `docker compose up dashboard`: Start Next.js dashboard on port 3000 (no GPU needed)

**Prerequisites for GPU services:** NVIDIA Container Toolkit installed on host (`nvidia-smi` must work).
**No local Python/Node deps needed** — everything runs inside Docker.

## Development workflow
```bash
# First-time setup
docker compose build

# Iterative test loop (source is baked into image; rebuild on code change)
docker compose run --rm test

# Live-reload testing (mount source over image copy)
docker compose run --rm -v $(pwd)/daemon:/app/daemon:ro -v $(pwd)/tests:/app/tests:ro test
```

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
│   └── server.py      ← FastAPI: REST + WebSocket + SSE — full API surface (see below)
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
DSCP_MIN_PEERS=0        # hold inference until N remote peers join DHT (0=no wait)
DSCP_MAX_CONCURRENT_TASKS=4  # cap in-flight tasks to prevent VRAM OOM (0=unlimited)
```

## Key Files
- `daemon/config.py`: All configuration via pydantic-settings
- `daemon/node/hardware.py`: HardwareProfile + get_hardware_profile()
- `daemon/scheduler/pipeline.py`: Greedy VRAM-aware layer allocation
- `daemon/api/server.py`: REST + WebSocket + SSE API, /ready + /live probes, X-Request-ID, FastAPI lifespan
- `daemon/cli.py`: `dscp` client CLI (27 subcommands: status/peers/peers-summary/peer/peer-evict/peers-refresh/metrics/models/credits/config/config-set/config-schema/infer/infer-stats/wait-ready/node-stop/shard-stats/shard-history/history/tracker/rate-limit/diagnostics/network/network-health/version; history flags: --minimal/--by-caller/--by-model/--by-node/--by-status/--by-hour/--export/--sort; infer-stats flags: --by-caller/--by-node/--by-hour/--by-model/--by-status/--by-status/--model/--sort; shard-stats flags: --by-caller/--by-layer/--by-model/--by-hour/--sort/--model; shard-history flags: --by-caller/--by-model/--by-hour/--sort/--model; peers flags: --min-vram/--max-latency/--max-failures/--min-reliability/--sort)
- `daemon/scheduler/peer_tracker.py`: PeerTracker — latency+reliability routing scores + evict()
- `tests/unit/`: 159 passing tests (config, hardware, pipeline, scheduler, streaming, CLI, tracker, rate_limiter, ledger, wallet, trusted_peers)
- `SKILLS.md`: Copy-paste patterns for all major subsystems
- `.env.example`: Template for all env vars
- `.wiki-shareable-gpu/wiki/index.md`: Research wiki entry point
- `.claude/skills/`: Project-scoped skills (dscp-run, dscp-test, research-ingest, wiki-merge, inference-pipeline)
- `.claude/agents/`: Project-scoped agents (dscp-node-monitor, research-synthesizer)

## Research Phase — COMPLETE (June 2026)

**Verdict: GO** — 2-node TinyLlama-1.1B pipeline parallelism is feasible.  
Research wiki: `.wiki-shareable-gpu/wiki/synthesis/feasibility-report.md`

### Feasibility Gate — All Answered ✅

1. **TTFT < 5s on LAN?** YES — ~5.4 ms/token decode; prefill << 5s
2. **VRAM fits 11-layer NF4 shard?** YES — 408 MB (5.1 GB headroom in 6 GB)
3. **Hivemind NAT traversal?** YES (with fix) — add `use_auto_relay=True` to registry.py
4. **NF4 quality sufficient?** YES — MMLU within 0.8% of BF16

### Research Wiki Navigation

| File | Purpose |
|------|---------|
| `.wiki-shareable-gpu/wiki/synthesis/feasibility-report.md` | Full go/no-go + risk register |
| `.wiki-shareable-gpu/wiki/synthesis/architecture-decisions.md` | 7 ADRs (quantization, transport, DHT, fault, security, incentive, dashboard) |
| `.wiki-shareable-gpu/wiki/synthesis/implementation-roadmap.md` | Sprint-by-sprint implementation order |
| `.wiki-shareable-gpu/wiki/synthesis/domain-index.md` | 10 domains → branches → key findings |

### 10 Research Domains (all complete)

| Domain | Branch | Key finding |
|--------|--------|-------------|
| Prior Art | `research/prior-art` | Petals proves P2P LLM viable; adopt greedy routing + activation caching |
| Pipeline Parallelism | `research/pipeline-parallelism` | 4 KB activation at seq=1; ~5.4 ms/token; 50% bubble acceptable |
| Hardware Benchmarks | `research/hardware-benchmarks` | RTX 3060 6GB: 408 MB for 11-layer shard, 250-400 tok/s |
| P2P Networking | `research/p2p-networking` | Add `use_auto_relay=True` to fix 30% NAT failure |
| Quantization | `research/quantization` | NF4+dq: 0.175 GB/shard, MMLU within 0.8% BF16 |
| Tensor Transport | `research/tensor-transport` | base64+33% OK at seq=1 (4 KB); gRPC Phase 2 |
| Fault Tolerance | `research/fault-tolerance` | Fix coroutine leak in fault.py; adopt Petals activation caching |
| Security Model | `research/security-model` | Tier 1 sandbox + trusted-peers-only for Phase 1 |
| Incentive Design | `research/incentive-design` | Output hash + 5% spot-check; zkML infeasible Phase 1 |
| Dashboard UX | `research/dashboard-ux` | SWR 2s + useSWRSubscription; shadcn/ui + Recharts |

### Immediate Bug Fixes (before Phase 1 Core)

```python
# Fix 1: daemon/node/registry.py — add to create_dht_node()
dht = hivemind.DHT(initial_peers=..., use_auto_relay=True, client_mode=(role=="peer"), start=True)

# Fix 2: daemon/scheduler/fault.py — cancel losing tasks
winner, *pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
for t in pending: t.cancel()
await asyncio.gather(*pending, return_exceptions=True)

# Fix 3: daemon/execution/sandbox.py — Tier 1 hardening
resource.setrlimit(resource.RLIMIT_CPU, (30, 60))
resource.setrlimit(resource.RLIMIT_AS, (8 * 2**30, 8 * 2**30))
```

## Current Status
**Done (Phase 1 Foundation — May 2026):**
- uv project + pyproject.toml (torch CUDA 12.4 index, hivemind, fastapi, sqlmodel)
- Full daemon/ scaffold: all modules implemented
- 20 unit tests passing
- CI pipeline (.github/workflows/ci.yml), pre-commit (ruff + ruff-format)
- Research phase: 10 domain wikis + feasibility report + 7 ADRs + roadmap

**Done (Phase 1 Core — June 2026):**
- Sprint 1: 3 bug fixes applied (registry.py NAT relay, fault.py coroutine leak, sandbox.py Tier 1)
- Sprint 2: /inference endpoint wired (real model dispatch via Dispatcher)
- Sprint 3: Integration tests (95 passing, 1 skipped — GPU hardware)
- Docker: multi-stage Dockerfile (test ~300MB, runtime ~5GB), docker-compose, CI updated
- Sprint 4: Next.js 14 dashboard (NodeCard + GpuSparkline + PeerList, dark mode, standalone Docker)
- Sprint 5: Ledger spot-check (output_hash + 5% re-execution, mismatch warning)
- Private peer discovery: DHT key namespacing by network_id, trusted-peers allowlist (403 gate)
- Wallet/incentives: configurable credits rate, per-caller ledger, /credits endpoint, credit statement
- Public beta hardening: sliding-window RateLimiter (429), asyncio timeout (504), enriched /health
- Sprint 6: POST /shard endpoint (raw layer execution for pipeline dispatch)
- Sprint 6B: Request-level peer routing — dispatcher proxies to best-VRAM remote peer
- Sprint 7: DHT directory-based peer discovery, AppState.remote_peers refresh loop
- Sprint 7B: Graceful /node/stop + WebSocket /ws/metrics integration test
- Sprint 8: SSE token streaming — POST /inference/stream (TextIteratorStreamer + asyncio.Queue bridge)
- Sprint 9: `dscp` client CLI — status/peers/metrics/models/infer subcommands, --stream flag
- Sprint 10: PeerTracker — latency+reliability scoring replaces raw VRAM routing
- Sprint 11: GET /models endpoint + routing_score annotation on GET /peers
- Sprint 12: GET /ready readiness probe (Kubernetes-compatible), AppState.readiness lifecycle
- Sprint 13: Enrich /metrics (vram_total, cpu_util, ram, total_tasks, readiness); fix NodeCard/GpuSparkline field names
- Sprint 14: DSCP_MIN_PEERS peer readiness gate; /inference checks readiness before model; dscp wait-ready CLI
- Sprint 15: /ready healthcheck in docker-compose (liveness vs readiness separation); DSCP_MIN_PEERS in compose; scripts/demo.sh; CI mypy flag deduplication
- Sprint 16: GET /live liveness probe; POST /node/stop wired to SIGTERM; /inference/stream readiness check parity; dscp credits CLI subcommand
- Sprint 17: Retry-After headers (429/503); X-Request-ID middleware; DSCP_MAX_CONCURRENT_TASKS cap (prevents VRAM OOM); check order: trust→rate→readiness→concurrency→model
- Sprint 18: .env.example + docker-compose updated (DSCP_MAX_CONCURRENT_TASKS, DSCP_MIN_PEERS); scripts/demo.sh; CI mypy dedup
- Sprint 19: SSE error events (structured error frame on exception); dscp node-stop CLI; max_tokens Field(ge=1,le=4096)
- Sprint 20: Dashboard credits+role fields; GpuSparkline WS auto-reconnect; fix next.config.ts→.mjs (Next.js 14); fix Dockerfile COPY public/
- Sprint 21: GET /metrics/prometheus (Prometheus text exposition, 10 gauges/counters); GET /health includes readiness field
- Fix: /inference/stream missing concurrent task cap (parity with /inference); IP-based rate limit fallback for anonymous callers
- Quality: ruff + mypy strict — 0 warnings, 0 type errors in 25 source files; 127 tests passing, 1 skipped
- Sprint 22: SSE stream proxy for remote dispatch — _proxy_to_peer_stream() yields tokens token-by-token from remote /inference/stream (was single-chunk)
- Sprint 23: Remove duplicate [tool.uv.dev-dependencies] from pyproject.toml (Dockerfile already uses --extra dev)
- Sprint 24: Persistent HTTP connection pool in Dispatcher (shared AsyncClient, 10 keepalive connections, aclose() in lifespan shutdown)
- Sprint 25: X-RateLimit-Limit/Remaining/Reset headers on /inference and /inference/stream (200 and 429 responses)
- Sprint 26: GET /config endpoint (sanitized config, no secrets/paths) + dscp config CLI subcommand
- Quality: 136 tests passing, 1 skipped; 0 ruff/mypy errors throughout
- Sprint 27: DSCP_CORS_ORIGINS configurable (replaces hardcoded `*`); security headers middleware (X-Content-Type-Options: nosniff, X-Frame-Options: DENY on every response)
- Sprint 28: X-RateLimit-* on /shard 429; /shard check order parity (concurrent before model); 3 integration tests added
- Sprint 29: Per-token idle timeout in _proxy_to_peer_stream (asyncio.timeout, 30s) — prevents stalled remote peer hanging SSE forever; _timeout_aiter() helper + 2 new streaming tests
- Sprint 30: GET /peers/{node_id} — look up single peer by node_id, 404 on miss; 2 integration tests
- Sprint 31: PATCH /config — live-update max_requests_per_minute, max_concurrent_tasks, log_level without restart; max_concurrent_tasks moved from lru_cache'd cfg to _state; ConfigPatch Pydantic model at module-level; 3 integration + fix busy test
- Sprint 32: dscp peer <node_id> (GET /peers/{node_id}) + dscp config-set key=value (PATCH /config); 4 CLI unit tests
- Sprint 33: PeerTracker.evict(node_id) + DELETE /peers/{node_id} (force-evict from tracker, returns evicted=True/False) + dscp peer-evict; 3 tracker unit + 2 integration + 1 CLI tests
- Sprint 34: POST /peers/refresh — force immediate DHT discovery; dscp peers-refresh CLI
- Sprint 35: CLAUDE.md + SKILLS.md + memory update (sprints 27-34)
- Sprint 36: GET /tracker/scores + PeerTracker.dump() + dscp tracker CLI
- Sprint 37: SKILLS.md update (security headers, live config, timeout_aiter, evict/dump patterns)
- Sprint 38: GET /inference/history ring buffer (last 100 jobs, newest first, ?limit=N) + dscp history CLI
- Sprint 39: /inference/stream records completions to inference_history (streaming=True flag)
- Sprint 40: job_id added to InferenceResponse
- Sprint 41: GET /inference/history/{job_id} — single job lookup (404 if expired from ring buffer)
- Sprint 42: GET /rate-limit/status?caller= — inspect slot usage; RateLimiter.caller_status() + all_callers()
- Sprint 43: dscp rate-limit + dscp history --job-id CLI subcommands
- Sprint 44: GET /shard/stats — shard execution counter + avg latency (for pipeline-worker nodes)
- Sprint 45: Prometheus endpoint adds dscp_shards_served_total + dscp_inference_history_count
- Sprint 46: dscp shard-stats CLI subcommand
- Sprint 47: Dashboard InferenceHistory panel (SWR 5s → GET /inference/history?limit=10, table with spot-check badges)
- Sprint 48: Dashboard TrackerPanel (SWR 10s → GET /tracker/scores, reliability progress bar per peer)
- Sprint 49: page.tsx 2-row grid layout — row 1: NodeCard+GpuSparkline+PeerList, row 2: InferenceHistory+TrackerPanel
- Sprint 50: GET /peers + GET /peers/{node_id} enriched with failures/avg_latency_ms/reliability from PeerTracker.dump()
- Sprint 51: GET /diagnostics — consolidated snapshot (version, uptime, readiness, model, tasks, peers, shards, history)
- Sprint 52: dscp diagnostics CLI subcommand
- Sprint 53: SKILLS.md — peer enrichment + diagnostics patterns
- Sprint 54: GET /inference/history/export — NDJSON ring buffer dump (oldest first); registered before /{job_id}
- Sprint 55: Prometheus adds dscp_peer_count + dscp_tracker_node_count gauges (14 metrics total)
- Sprint 56: dscp history --export flag (NDJSON dump to stdout)
- Sprint 57: Dashboard DiagnosticsPanel (SWR 30s → /diagnostics, uptime/role/tasks/peers/shards)
- Sprint 58: page.tsx 2-row grid row 2 → 3-col (InferenceHistory + TrackerPanel + DiagnosticsPanel)
- Quality: 182 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 59: GET /shard/history ring buffer (deque maxlen=50, newest first, ?limit=N); POST /shard records each execution
- Sprint 60: dscp shard-history [--limit N] CLI subcommand
- Sprint 61: GET /shard/history/export (NDJSON oldest-first); dscp shard-history --export flag
- Sprint 62: GET /inference/stats (count, avg/p50/p95 latency, jobs_by_model over ring buffer); dscp infer-stats CLI
- Sprint 63: Prometheus adds dscp_inference_p95_latency_ms + dscp_shard_history_count gauges (emitted when non-empty)
- Quality: 191 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 64: CLAUDE.md docs update (Sprints 59-63)
- Sprint 65: Prometheus dscp_inference_avg_latency_ms always-on gauge (0 when empty); dscp_shard_history_count moved to always-on block
- Sprint 66: PATCH /config supports min_peers live-update; _state.min_peers initialized from cfg; peer refresh loop reads _state.min_peers each cycle
- Sprint 67: Dashboard InferenceStats panel (SWR 10s → /inference/stats; avg/p50/p95 Progress bars; by-model breakdown; row 3 in page.tsx)
- Sprint 68: GET /shard/stats adds recent_avg_latency_ms + recent_window (sliding window from ring buffer); dscp shard-stats updated
- Sprint 69: ConfigPatch Pydantic Field bounds (max_requests_per_minute ge=1, max_concurrent_tasks ge=0, min_peers ge=0); removes silent clamp; 3 new 422 tests
- Sprint 70: GET /diagnostics adds min_peers + inference_avg_latency_ms + shard_recent_avg_latency_ms; DiagnosticsPanel shows 3 new rows
- Quality: 195 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 71: CLAUDE.md docs update (Sprints 64-70)
- Sprint 72: /inference/stats adds spot_check_count + spot_check_pass_rate; InferenceStats dashboard shows pass-rate Progress bar; dscp infer-stats shows spot-check row
- Sprint 73: Prometheus dscp_min_peers + dscp_max_concurrent_tasks always-on live config gauges
- Sprint 74: dscp diagnostics --watch N auto-refresh (ANSI clear, Ctrl-C stops); _diagnostics_once() extracted
- Sprint 75: GET /config/schema — JSON array of patchable fields with type, minimum/enum, description, current live value
- Sprint 76: dscp config-schema CLI — aligned table of field/type/bounds/current/description
- Sprint 77: GET /health adds shard_count + inference_history_count; HealthResponse model extended; NodeCard.tsx Health interface updated
- Sprint 78: GET /metrics adds shard_count + inference_history_count; MetricsResponse model extended; NodeCard.tsx Metrics interface updated
- Quality: 199 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 79: CLAUDE.md docs update (Sprints 71-78)
- Sprint 80: GET /inference/history ?model= filter (case-insensitive substring); dscp history --model SUBSTR; 3 tests
- Sprint 81: GET /network/summary (swarm-centric snapshot: peer list sorted by routing_score, best_peer, network_ready flag); dscp network CLI; autouse fixture resets _state.remote_peers; 3 tests
- Sprint 82: ?since=<unix_ts> filter on GET /inference/history + GET /shard/history (incremental log ingestion); dscp history --since TS, dscp shard-history --since TS; 2 tests
- Sprint 83: GET /version (machine-readable build info: version, python, api_endpoints); dscp version CLI; 2 tests
- Sprint 84: ruff I001 fix in test_network_summary_with_peers; 0 ruff/mypy errors in 25 source files
- Quality: 209 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 85: CLAUDE.md docs update (Sprints 79-84)
- Sprint 86: GET /inference/history ?status= filter (passed|failed|unchecked) + dscp history --status; invalid status returns 422; 3 tests
- Sprint 87: GET /shard/history ?caller= filter (caller_node_id substring); dscp shard-history --caller; 1 test
- Sprint 88: GET /peers ?min_vram= filter (vram_free_gb >= N); 1 test
- Sprint 89: GET /tracker/scores ?min_reliability= filter + dscp tracker --min-reliability; 1 test
- Quality: 215 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 90: CLAUDE.md docs update (Sprints 85-89)
- Sprint 91: GET /inference/stats ?model= scoping (aggregates for model subset); model_filter in response; fix variable shadowing (loop var model → mname)
- Sprint 92: GET /tracker/scores ?sort= (reliability|latency|failures, default reliability desc); dscp tracker --sort; invalid sort returns 422; 2 tests
- Sprint 93: GET /health adds avg_inference_latency_ms (live mean latency from ring buffer, null when empty)
- Sprint 94: GET /diagnostics adds rate_limit_enabled + rate_limit_max (avoids extra /config call for monitoring)
- Sprint 95: GET /shard/stats adds recent_p95_latency_ms; dscp shard-stats shows p95 row
- Quality: 218 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 96: CLAUDE.md docs update (Sprints 90-95)
- Sprint 97: GET /inference/history/by-hour (time-series bucketing by hour, count + avg latency per bucket); dscp history --by-hour; 2 tests
- Sprint 98: GET /peers ?sort= (routing_score|vram|latency, default routing_score desc); invalid → 422; 2 tests
- Sprint 99: GET /inference/history ?node_path= filter + dscp history --node-path (substring match on node_path list); 1 test
- Quality: 223 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 100: CLAUDE.md docs update (Sprints 96-99)
- Sprint 101: Prometheus dscp_rate_limit_enabled + dscp_shard_p95_latency_ms (conditional) gauges
- Sprint 102: PATCH /config rate_limit_enabled toggle (creates/destroys RateLimiter live)
- Sprint 103: GET /inference/history/by-model (count + avg latency per model, sorted by count desc) + dscp history --by-model
- Sprint 104: GET /shard/history ?layer_start= / ?layer_end= filters + dscp shard-history --layer-start/--layer-end
- Sprint 105: SKILLS.md update (Prometheus gauge patterns, live config toggle, by-model, layer range filter)
- Sprint 106: GET /inference/history/by-status (count by passed/failed/unchecked) + dscp history --by-status
- Sprint 107: GET /peers ?max_latency= filter (avg_latency_ms <= threshold)
- Sprint 108: GET /inference/stats adds p99_latency_ms; dscp infer-stats shows p99 row
- Quality: 237 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 109: GET /tracker/scores ?max_latency= / ?max_failures= filters + dscp tracker --max-latency/--max-failures; 4 tests
- Sprint 110: GET /inference/history/by-model adds p95_latency_ms per model row; dscp history --by-model shows p95; 1 test
- Sprint 111: GET /health adds shard_avg_latency_ms (mean from shard ring buffer, null when empty); NodeCard.tsx Health interface updated; 2 tests
- Sprint 112: GET /inference/history/by-hour adds p95_latency_ms per bucket; 1 test
- Sprint 113: GET /version adds git_commit field (subprocess git rev-parse --short HEAD, "unknown" fallback); dscp version shows commit; 1 test
- Sprint 114: GET /shard/history/by-caller (count + avg/p95 latency grouped by caller_node_id, sorted by count desc) + dscp shard-history --by-caller; 3 tests
- Quality: 248 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 115: CLAUDE.md docs update (Sprints 100-114, API surface, Gotchas)
- Sprint 116: GET /inference/history/by-node (count + avg latency grouped by pipeline node_id from node_path list) + dscp history --by-node; 3 tests
- Sprint 117: GET /shard/stats adds recent_p99_latency_ms; Prometheus adds dscp_shard_p99_latency_ms (conditional); dscp shard-stats shows p99; 2 tests
- Sprint 118: GET /network/summary adds swarm_avg_latency_ms + swarm_avg_reliability (mean across tracked peers); dscp network shows swarm stats; 2 tests
- Sprint 119: GET /inference/history ?caller= filter (caller_node_id substring, case-insensitive); dscp history --caller; 1 test
- Sprint 120: GET /inference/history/by-hour ?hours=N window filter (last N hours relative to most recent job); dscp history --hours; 1 test
- Quality: 255 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 121: CLAUDE.md docs update (Sprints 115-120)
- Sprint 122: GET /shard/history/by-hour (time-series bucketing, count + avg latency per hour bucket) + dscp shard-history --by-hour + --hours; 2 tests
- Sprint 123: GET /diagnostics/minimal (no-DB/no-ring-buffer overhead snapshot: readiness, tasks, peers, min_peers, network_ready); registered before /diagnostics; 2 tests
- Sprint 124: GET /inference/history/by-model ?min_count= filter; dscp history --by-model passes min_count; 1 test
- Sprint 125: GET /shard/history/by-caller ?min_count= filter suppresses callers with < N shards; 1 test
- Sprint 126: GET /inference/history/by-node ?min_count= filter; dscp history --min-count flag wired to both --by-node and --by-model; 1 test
- Sprint 127: Prometheus dscp_inference_p99_latency_ms conditional gauge (alongside p95); 1 test
- Sprint 128: GET /network/summary adds total_inference_jobs + total_shards_served; dscp network shows both; 1 test
- Sprint 129: PATCH /config supports inference_timeout_s (float, gt=0); /config/schema entry added; ConfigPatch Field(gt=0); /inference + /shard read _state.inference_timeout_s; autouse fixture resets to 30.0; 3 tests
- Sprint 130: GET /diagnostics + DiagnosticsPanel add inference_timeout_s field; 1 test
- Sprint 131: dscp config-set float/bool coercion (was int-or-str); inference_timeout_s=60.5 sends float; rate_limit_enabled=true sends bool; 2 CLI unit tests
- Sprint 132: by-hour endpoints (inference + shard) add total_latency_ms per bucket; 2 tests
- Sprint 133: GET /peers ?max_failures=N filter (excludes peers with failure count > N from tracker); 1 test
- Sprint 134: GET /version adds uptime_seconds; dscp version shows uptime; 1 test
- Sprint 135: GET /shard/stats adds caller_count (distinct callers in ring buffer); dscp shard-stats shows it; 1 test
- Quality: 274 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 136: CLAUDE.md docs update (Sprints 121-135), API surface + Gotchas updated
- Sprint 137: GET /inference/stats adds total_latency_ms (sum); dscp infer-stats shows it; 1 test
- Sprint 138: GET /health adds inference_timeout_s; NodeCard.tsx Health interface updated; 1 test
- Sprint 139: GET /shard/stats adds recent_min_latency_ms + recent_max_latency_ms; dscp shard-stats shows both; 1 test
- Sprint 140: GET /inference/history ?min_latency= / ?max_latency= filters; dscp history --min/max-latency; 2 tests
- Sprint 141: GET /shard/history ?min_latency= / ?max_latency= filters; dscp shard-history --min/max-latency; 2 tests
- Sprint 142: GET /inference/history/by-model adds min_latency_ms + max_latency_ms per row; 1 test
- Sprint 143: GET /network/summary adds min_reliability_peer + max_reliability_peer (best/worst reliability node_id); dscp network shows both; 1 test
- Quality: 283 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 144: CLAUDE.md docs update (Sprints 126-143)
- Sprint 145: GET /shard/history/by-caller adds min_latency_ms + max_latency_ms per caller row; 1 test
- Sprint 146: GET /version adds uptime_seconds + node_id; dscp version shows both; 2 tests
- Sprint 147: GET /tracker/scores adds best_node + worst_node fields (highest/lowest reliability node_id); 2 tests
- Sprint 148: GET /inference/history/by-model adds spot_check_count + spot_check_pass_rate per model row; 2 tests
- Sprint 149: GET /shard/history/by-caller adds p99_latency_ms per caller row; 1 test
- Sprint 150: GET /network/summary adds inference_p95_latency_ms from inference ring buffer; dscp network shows it; 2 tests
- Sprint 151: GET /peers ?min_reliability= filter (reliability >= threshold, uses tracker data); 1 test
- Sprint 152: /inference/history/by-hour + /shard/history/by-hour add p99_latency_ms per bucket; /shard/history/by-hour also adds p95_latency_ms; 2 tests
- Sprint 153: GET /diagnostics adds inference_p95_latency_ms from ring buffer; 2 tests
- Sprint 154: GET /inference/stats adds min_latency_ms + max_latency_ms; dscp infer-stats shows min/max rows; 2 tests
- Sprint 155: PATCH /config supports price_per_gpu_second live update (gt=0, stored in _state); GET /config reads from _state; /credits reads from _state; /inference uses _state.price_per_gpu_second; 3 tests
- Quality: 302 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 156: CLAUDE.md docs update (Sprints 144-155)
- Sprint 157: GET /version adds platform + arch fields (platform.system() + platform.machine()); dscp version shows "platform / arch" row; 1 test
- Sprint 158: GET /health adds tracker_node_count field (0 when no dispatcher); NodeCard.tsx Health interface updated; 2 tests
- Sprint 159: GET /inference/history/by-status adds avg_latency_ms per status bucket (avg_latency_ms_passed/failed/unchecked); None when bucket empty; 2 tests
- Sprint 160: GET /network/summary adds shard_p95_latency_ms from shard ring buffer; 2 tests
- Sprint 161: GET /inference/history/by-node adds p95/min/max latency per node row; 1 test
- Sprint 162: GET /rate-limit/status adds window_seconds=60 on disabled path (parity with enabled path); 1 test
- Sprint 163: GET /diagnostics adds shard_p95_latency_ms from ring buffer; 2 tests
- Sprint 164: POST /peers/refresh returns previous_count (peer count before refresh); 2 tests
- Sprint 165: GET /health adds min_peers field from live _state; NodeCard.tsx Health interface updated; 1 test
- Sprint 166: GET /metrics adds min_peers + inference_timeout_s live config fields; NodeCard.tsx Metrics interface updated; 1 test
- Sprint 167: GET /tracker/scores adds swarm_avg_latency_ms + swarm_avg_reliability (avg over all filtered nodes with data); empty dispatcher returns both as None; 1 test
- Quality: 318 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 168: CLAUDE.md docs update (Sprints 156-167)
- Sprint 169: GET /inference/history ?sort= param (newest|oldest|latency_asc|latency_desc); invalid → 422; 3 tests
- Sprint 170: GET /shard/history ?sort= param (newest|oldest|latency_asc|latency_desc); invalid → 422; 2 tests
- Sprint 171: GET /network/summary adds active_tasks + shard_p95_latency_ms from shard ring buffer; 2 tests
- Sprint 172: Prometheus adds dscp_price_per_gpu_second always-on live config gauge; 1 test
- Sprint 173: Prometheus adds dscp_inference_timeout_s always-on live config gauge; 1 test
- Sprint 174: GET /inference/history/minimal lightweight polling endpoint (job_id/model/status/latency_ms/timestamp only, no output/hash); registered before /{job_id}; 2 tests
- Sprint 175: dscp history --minimal flag (GET /inference/history/minimal); 1 CLI unit test
- Sprint 176: GET /shard/history/minimal lightweight polling endpoint (shard_id/caller_node_id/latency_ms/timestamp only); 1 test
- Sprint 177: GET /inference/history/by-caller groups jobs by caller_node_id (count + avg/p95/min/max latency; ?min_count=N filter); 2 tests
- Sprint 178: dscp history --by-caller CLI subcommand (GET /inference/history/by-caller); 1 CLI unit test
- Sprint 179: GET /diagnostics adds active_callers count from RateLimiter.all_callers() (0 when disabled); 2 tests
- Sprint 180: GET /diagnostics/minimal adds shard_count + inference_history_count (O(1) len() calls, no scans); 1 test
- Quality: 334 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 181: CLAUDE.md docs update (Sprints 168-180)
- Sprint 182: GET /inference/history/by-hour adds ?model= filter + model_filter in response; 1 test
- Sprint 183: GET /shard/history/by-hour adds ?caller= filter + caller_filter in response; 1 test
- Sprint 184: GET /inference/stats/by-hour time-series endpoint (count + avg/p95 per hour; ?hours=N ?model=); registered before /rate-limit/status; 2 tests
- Sprint 185: dscp infer-stats --by-hour flag (GET /inference/stats/by-hour; --hours=N --model=); p_infer_stats parser replaces simple add_parser; 1 CLI test
- Sprint 186: GET /peers/summary compact swarm health (peer_count, avg_vram_free_gb, best/worst routing-score peer, degraded_count); ?degraded_threshold=R (default 0.8); registered before /peers/{node_id}; 2 tests; mypy fix vram_vals typing
- Sprint 187: GET /inference/history/by-model adds ?since= time filter + since in response; 1 test
- Sprint 188: GET /inference/history/by-caller adds ?since= filter + since in response; 1 test
- Sprint 189: GET /inference/history/by-node adds ?since= filter + since in response; 1 test
- Sprint 190: GET /shard/history/by-caller adds ?since= filter + since in response; 1 test
- Quality: 345 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 196: GET /inference/stats/by-caller (count + avg/p95/min/max latency per caller_node_id; ?min_count=N, ?since=TS; sorted by count desc); dscp infer-stats --by-caller [--min-count N]; 3 integration + 1 CLI tests
- Sprint 197: dscp peers-summary CLI (GET /peers/summary; peer_count, avg_vram_free_gb, best/worst peer, degraded_count; --degraded-threshold R); 1 integration + 1 CLI test
- Sprint 198: GET /inference/stats/by-node (count + avg/p95/min/max latency per pipeline node from node_path; ?min_count=N, ?since=TS); dscp infer-stats --by-node [--min-count N]; 2 integration + 1 CLI tests
- Sprint 199: GET /shard/stats/by-caller (count + avg/p95/min/max latency per caller_node_id; ?min_count=N, ?since=TS); dscp shard-stats --by-caller [--min-count N]; 2 integration + 1 CLI tests
- Quality: 364 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 200: CLAUDE.md docs update (Sprints 196-199), API surface, Gotchas updated
- Sprint 201: GET /inference/stats/by-status (count + avg/p95 latency grouped by spot-check status; ?since=TS); 2 tests
- Sprint 202: GET /shard/stats/by-hour (time-series: count + avg/p95 latency per hour; ?hours=N, ?caller=SUBSTR); dscp shard-stats --by-hour; 2 integration + 1 CLI tests
- Sprint 203: GET /network/peers (raw peer list, ?min_vram=, ?sort=vram, ?limit=N; fast, no tracker enrichment); dscp network-peers CLI; 2 integration + 1 CLI tests
- Sprint 204: dscp shard-history --minimal flag (GET /shard/history/minimal); 1 CLI unit test
- Sprint 205: GET /inference/stats/summary (one-shot monitoring: count, avg/p50/p95/p99, spot-check, top_model, active_callers); dscp infer-stats --summary; 2 integration + 1 CLI tests
- Sprint 206: GET /shard/stats/summary (count, avg/p95/p99/min/max latency, top_caller, total_shards_served); dscp shard-stats --summary; 2 integration + 1 CLI tests
- Quality: 381 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 207: GET /inference/stats/by-model (count + avg/p95/min/max latency per model; ?min_count=N, ?since=TS); dscp infer-stats --by-model [--min-count N]; 2 integration + 1 CLI tests
- Sprint 208: GET /inference/stats/by-model adds spot_check_count + spot_check_pass_rate per model row; 2 tests
- Sprint 209: GET /inference/history/by-status adds p95_latency_ms per status bucket (p95_latency_ms_passed/failed/unchecked); 1 test
- Sprint 210: GET /inference/stats/by-hour adds p99_latency_ms per bucket; 1 test
- Sprint 211: GET /shard/stats/by-hour adds min_latency_ms + max_latency_ms per bucket; 1 test
- Sprint 212: GET /inference/stats/by-hour adds min_latency_ms + max_latency_ms + total_latency_ms per bucket; 1 test
- Sprint 213: add p99_latency_ms to /inference/stats/by-caller, /inference/stats/by-node, /shard/stats/by-caller; 3 tests
- Quality: 393 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 214: CLAUDE.md docs update (Sprints 200-213)
- Sprint 215: GET /inference/stats/by-model adds p99_latency_ms per row; 1 test
- Sprint 216: GET /shard/stats/by-hour adds p99_latency_ms per bucket; 1 test
- Sprint 217: add p99_latency_ms to /inference/history/by-node + /inference/history/by-caller; 2 tests
- Sprint 218: GET /inference/history/by-model adds p99_latency_ms per model row; 1 test
- Sprint 219: GET /inference/history/by-hour adds min_latency_ms + max_latency_ms per bucket; 1 test
- Sprint 220: GET /shard/history/by-hour adds min_latency_ms + max_latency_ms per bucket; 1 test
- Sprint 221: GET /inference/stats/by-model adds ?model= substring filter + model_filter in response; 1 test
- Sprint 222: GET /inference/stats/by-caller adds ?sort=count|latency (default count desc); invalid → 422; 2 tests
- Sprint 223: GET /inference/stats/by-node adds ?sort=count|latency; invalid → 422; 2 tests
- Sprint 224: GET /shard/stats/by-caller adds ?sort=count|latency; invalid → 422; 2 tests
- Sprint 225: GET /inference/stats/by-model adds ?sort=count|latency; invalid → 422; 2 tests
- Quality: 409 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 226: CLAUDE.md docs update (Sprints 214-225); API surface entries for /inference/stats/by-model, /shard/stats/summary, /inference/stats/summary; Gotchas updated
- Sprint 227: GET /shard/history/by-caller adds ?sort=count|latency; invalid → 422; 2 tests
- Sprint 228: GET /inference/history/by-caller adds ?sort=count|latency; invalid → 422; 2 tests
- Sprint 229: GET /inference/history/by-node adds ?sort=count|latency; invalid → 422; 2 tests
- Sprint 230: GET /diagnostics adds inference_p99_latency_ms + shard_p99_latency_ms; 2 tests
- Sprint 231: GET /network/summary adds inference_p99_latency_ms + shard_p99_latency_ms; 2 tests
- Sprint 232: GET /health adds inference_p99_latency_ms; NodeCard.tsx Health interface updated; 2 tests
- Sprint 233: GET /metrics adds inference_p99_latency_ms; NodeCard.tsx Metrics interface updated; 1 test
- Sprint 234: GET /shard/stats adds recent_p50_latency_ms; dscp shard-stats shows p50; 1 test
- Sprint 235: GET /shard/stats/by-layer adds p99/min/max latency per range row; dscp shard-stats --by-layer shows all; 1 test
- Sprint 236: GET /shard/stats/by-hour adds total_latency_ms per bucket; 1 test
- Sprint 237: GET /inference/stats/by-caller adds p50_latency_ms per caller row; 1 test
- Sprint 238: GET /inference/stats/by-node adds p50_latency_ms per node row; 1 test
- Sprint 239: GET /shard/stats/by-caller adds p50_latency_ms per caller row; 1 test
- Sprint 240: GET /shard/stats/by-hour adds p50_latency_ms per bucket; 1 test
- Sprint 241: GET /inference/history/by-hour + /shard/history/by-hour add p50_latency_ms per bucket; 2 tests
- Sprint 242: GET /inference/stats/by-hour adds p50_latency_ms per bucket; 1 test
- Quality: 430 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 243: CLAUDE.md docs update (Sprints 231-242, 430 tests)
- Sprint 244: GET /inference/history/by-caller adds p50_latency_ms per caller row; 1 test
- Sprint 245: GET /inference/history/by-node adds p50_latency_ms per node row; 1 test
- Sprint 246: GET /shard/history/by-caller adds p50_latency_ms per caller row; 1 test
- Sprint 247: GET /inference/history/by-model adds p50_latency_ms per model row; 1 test
- Sprint 248: GET /inference/stats/by-model adds p50_latency_ms per model row; 1 test
- Sprint 249: GET /shard/history/by-caller adds total_latency_ms per caller row; 1 test
- Sprint 250: inference/history/by-caller + by-node + by-model add total_latency_ms per row; 3 tests
- Sprint 251: inference/stats/by-caller + by-node add total_latency_ms per row; 2 tests
- Sprint 252: GET /inference/stats/by-model adds total_latency_ms per model row; 1 test
- Sprint 253: GET /shard/stats/by-caller adds total_latency_ms per caller row; 1 test
- Sprint 254: GET /shard/stats/by-layer adds total_latency_ms per layer range row; 1 test
- Quality: 444 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 255-261: p50/p99 latency sweep — by-status full suite (p50/p95/p99/min/max/total per bucket); diagnostics p50+p99; network_summary p50+p99; health p50+p99; metrics p50+p99
- Sprint 262: GET /health adds shard_p50_latency_ms + shard_p99_latency_ms; NodeCard.tsx Health updated; 2 tests
- Sprint 263: GET /metrics adds shard_p50_latency_ms + shard_p99_latency_ms; NodeCard.tsx Metrics updated; 1 test
- Sprint 264: Prometheus dscp_inference_p50_latency_ms conditional gauge; 1 test
- Sprint 265: Prometheus dscp_shard_p50_latency_ms conditional gauge; 1 test
- Sprint 266: GET /inference/stats/by-status adds p50/p99/min/max latency per bucket (row-based format, since= filter); 1 test
- Sprint 267: GET /shard/stats/by-layer adds p50_latency_ms per range row; 1 test
- Sprint 268: GET /inference/stats adds jobs_by_status breakdown (passed/failed/unchecked count); 1 test
- Sprint 269: PeerTracker.dump() adds p50_latency_ms + p99_latency_ms per node (from sorted latency window); 1 test
- Sprint 270: PeerTracker.dump() adds min_latency_ms + max_latency_ms per node; 1 test
- Sprint 271: GET /shard/stats/summary adds p50_latency_ms; 1 test
- Sprint 272: GET /inference/stats/summary adds min/max/total_latency_ms; 1 test
- Sprint 273: ruff I001 import order fix in test_tracker_scores tests; 0 ruff/mypy errors
- Sprint 274: PeerTracker.dump() adds total_latency_ms per node (sum over sample window); 1 test
- Sprint 275: GET /network/summary adds inference_min_latency_ms + inference_max_latency_ms; 2 tests
- Sprint 276: GET /network/summary adds shard_min_latency_ms + shard_max_latency_ms; 1 test
- Sprint 277: GET /diagnostics adds inference_min_latency_ms + inference_max_latency_ms; 2 tests
- Sprint 278: GET /diagnostics adds shard_min_latency_ms + shard_max_latency_ms; 1 test
- Sprint 279: GET /shard/stats/summary adds total_latency_ms; 1 test
- Quality: 477 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 280: CLAUDE.md docs update (Sprints 262-279, quality marker)
- Sprint 281: dscp infer-stats --by-status CLI output adds p50/p99/min/max per bucket row (full latency suite parity); 2 CLI unit tests
- Sprint 282: dscp tracker CLI output adds p50/p99/min/max/total/samples per node row (full latency suite parity); 4 CLI unit tests
- Sprint 283: dscp shard-stats --summary CLI shows p50_latency_ms + total_latency_ms rows; 1 CLI test
- Sprint 284: dscp infer-stats --summary CLI shows min/max/total latency rows; 1 CLI test
- Sprint 285: dscp history --by-status CLI shows p50/p95 per status row; 1 CLI test
- Sprint 286: GET /inference/history/by-status adds ?since=TS filter + since in response; 1 test
- Sprint 287: GET /inference/stats/by-status adds ?model= filter + model_filter in response; 1 test
- Quality: 489 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 288: dscp infer-stats --by-status adds --model SUBSTR + --since TS flags (parity with API); 1 CLI test
- Sprint 289: dscp infer-stats --by-caller/--by-node/--by-model output adds p50+p99 per row; 3 CLI tests
- Sprint 290: dscp shard-stats --by-caller/--by-hour + shard-history --by-caller/--by-hour output adds full latency suite (p50/p99/min/max); 4 CLI tests
- Sprint 291: dscp history --by-model/--by-caller/--by-node/--by-hour output adds full latency suite; 4 CLI tests
- Sprint 292: dscp infer-stats --by-hour output adds p50/p99/min/max per bucket; 1 CLI test
- Sprint 293: GET /inference/history/by-status adds ?model= filter + model_filter in response; dscp history --by-status passes --model/--since; 1 integration + 0 CLI tests
- Sprint 294: dscp shard-history --by-caller adds --min-count/--since flags + p_sh --min-count arg; --by-hour passes --caller; 2 CLI tests
- Quality: 489 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 295: CLAUDE.md docs update (Sprints 280-294)
- Sprint 296: dscp history --by-status output adds p99/min/max per bucket row (full latency suite parity); 1 CLI test
- Sprint 297: dscp history --sort flag wired to --by-model/--by-caller/--by-node API calls; 1 CLI test
- Sprint 298: dscp infer-stats --sort flag wired to --by-caller/--by-node/--by-model API calls; 1 CLI test
- Sprint 299: dscp shard-stats/shard-history --by-caller adds --sort count|latency flag; 2 CLI tests
- Sprint 300: wire ?since= into dscp infer-stats --by-caller/--by-node/--by-model + dscp history --by-model/--by-caller/--by-node; 6 CLI tests
- Sprint 301: close CLI/API parity gaps — --sort wired to dscp history + dscp shard-history main list (newest|oldest|latency_asc|latency_desc); --since added to dscp shard-stats parser + wired into --by-caller; 4 CLI tests
- Sprint 302: dscp peers adds --min-vram/--max-latency/--max-failures/--min-reliability/--sort filter flags (GET /peers params); 2 CLI tests
- Sprint 303: dscp infer-stats main call passes --model filter to GET /inference/stats; 1 CLI test
- Sprint 304: GET /shard/history/by-model + dscp shard-history --by-model; model_name added to shard_history records; count + avg/p95/p99/min/max latency; ?min_count=N, ?since=TS, ?sort=count|latency; 2 integration + 1 CLI tests
- Sprint 305: GET /shard/stats/by-model + dscp shard-stats --by-model; same params; 2 integration + 1 CLI tests
- Sprint 306: add p50_latency_ms to /shard/history/by-model + /shard/stats/by-model (full suite parity); CLI shows p50; 2 tests
- Sprint 307: add total_latency_ms to /shard/history/by-model + /shard/stats/by-model; 2 tests
- Quality: 515 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 322: GET /shard/history/by-caller adds ?model= filter + dscp shard-history --by-caller --model; 1 integration + 1 CLI test
- Sprint 323: GET /inference/history/by-caller adds ?model= filter + dscp history --by-caller --model; 1 integration + 1 CLI test
- Sprint 324: GET /inference/history/by-node adds ?model= filter + dscp history --by-node --model; 1 integration + 1 CLI test
- Sprint 325: GET /inference/stats/by-node adds ?caller= filter + dscp infer-stats --by-node --caller; 1 integration + 1 CLI test
- Sprint 326: GET /inference/history/by-node adds ?caller= filter + dscp history --by-node --caller; 1 integration + 1 CLI test
- Sprint 327: GET /inference/history/by-model adds ?caller= filter + dscp history --by-model --caller; 1 integration + 1 CLI test
- Sprint 328: GET /inference/stats/by-model adds ?caller= filter + dscp infer-stats --by-model --caller; 1 integration + 1 CLI test
- Sprint 329: GET /shard/stats/by-model + /shard/history/by-model add ?caller= filter + CLI wiring; 2 integration + 2 CLI tests
- Sprint 330: GET /shard/stats/by-layer adds ?model= + ?caller= filters + dscp shard-stats --by-layer --model/--caller; 2 integration + 1 CLI tests
- Quality: 560 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 308: CLAUDE.md docs update (Sprints 295-307)
- Sprint 309: GET /shard/history/by-model + /shard/stats/by-model add ?model= substring filter + model_filter in response; dscp shard-history --by-model/shard-stats --by-model get --model flag; 2 integration + 2 CLI tests
- Sprint 310: GET /shard/stats/by-hour + /shard/history/by-hour add ?model= substring filter + model_filter in response; 2 integration tests
- Sprint 311: dscp shard-stats --by-layer shows p50_latency_ms (API parity with Sprint 267); 1 CLI test
- Sprint 312: dscp tracker shows total_latency_ms per node (API parity with Sprint 274); 1 CLI test
- Quality: 523 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 313: CLAUDE.md docs update (Sprints 308-312)
- Sprint 314: dscp shard-stats/shard-history --by-hour passes --model filter to API; 2 CLI tests
- Sprint 315: GET /inference/stats/by-hour adds ?caller= filter + caller_filter in response; dscp infer-stats --by-hour --caller; 1 integration + 1 CLI test
- Sprint 316: GET /inference/history/by-hour adds ?caller= filter + caller_filter in response; dscp history --by-hour --caller/--model wired; 1 integration + 1 CLI test
- Sprint 317: GET /inference/history/by-status adds ?caller= filter + caller_filter in response; dscp history --by-status --caller; 1 integration + 1 CLI test
- Quality: 531 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 318: CLAUDE.md docs update (Sprints 309-317)
- Sprint 319: GET /inference/stats/by-caller adds ?caller= filter (pre-grouping substring); 1 integration + 1 CLI test
- Sprint 320: GET /shard/stats/by-model adds ?caller= filter; 1 integration + 1 CLI test
- Sprint 321: GET /shard/history/by-model adds ?caller= filter; 1 integration + 1 CLI test
- Sprint 322: GET /shard/history/by-caller adds ?model= filter + dscp shard-history --by-caller --model; 1 integration + 1 CLI test
- Sprint 323: GET /inference/history/by-caller adds ?model= filter + dscp history --by-caller --model; 1 integration + 1 CLI test
- Sprint 324: GET /inference/history/by-node adds ?model= filter + dscp history --by-node --model; 1 integration + 1 CLI test
- Sprint 325: GET /inference/stats/by-node adds ?caller= filter + dscp infer-stats --by-node --caller; 1 integration + 1 CLI test
- Sprint 326: GET /inference/history/by-node adds ?caller= filter + dscp history --by-node --caller; 1 integration + 1 CLI test
- Sprint 327: GET /inference/history/by-model adds ?caller= filter + dscp history --by-model --caller; 1 integration + 1 CLI test
- Sprint 328: GET /inference/stats/by-model adds ?caller= filter + dscp infer-stats --by-model --caller; 1 integration + 1 CLI test
- Sprint 329: GET /shard/stats/by-model + /shard/history/by-model both add ?caller= filter; 2 integration + 2 CLI tests
- Sprint 330: GET /shard/stats/by-layer adds ?model= + ?caller= filters + dscp shard-stats --by-layer --model/--caller; 2 integration + 1 CLI tests
- Quality: 560 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 331: CLAUDE.md docs update (Sprints 318-330)
- Sprint 332: GET /shard/stats/by-layer adds ?since= filter; 1 integration test
- Sprint 333: GET /inference/stats adds ?caller= + ?since= filters (model already existed); 2 integration tests; model_filter/caller_filter/since in response
- Sprint 334: GET /shard/history (main) adds ?model= filter; dscp shard-history wires --model to main call; 1 integration test
- Sprint 335: GET /inference/stats/summary adds ?model= + ?caller= + ?since= filters; 2 integration tests
- Sprint 336: GET /shard/stats/summary adds ?model= + ?caller= + ?since= filters; 2 integration tests
- Sprint 337: GET /shard/history/export + /inference/history/export add ?model= + ?caller= + ?since= filters; 2 integration tests
- Sprint 338: GET /shard/history/minimal + /inference/history/minimal add ?model= + ?caller= + ?since= filters; CLI --minimal blocks wire all three flags; 2 integration + 2 CLI tests
- Sprint 339: by-hour endpoints (shard/stats, shard/history, inference/stats, inference/history) all add ?since= absolute timestamp filter; CLI --by-hour blocks wire --since; 2 integration tests
- Sprint 340: by-caller endpoints (shard/stats, shard/history, inference/stats, inference/history) all add ?caller= filter (pre-grouping substring); CLI --by-caller blocks wire --caller; 2 integration tests
- Sprint 341: GET /inference/history/by-model adds ?model= filter (narrows grouped output by model name substring); CLI --by-model --model wired; 1 integration test
- Sprint 342: GET /shard/stats adds ?model= + ?caller= + ?since= filters (scopes ring-buffer recent_ stats; all-time stats global); CLI shard-stats main call wires all three; 1 integration test
- Quality: 578 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 343: CLI export blocks wire ?model= + ?caller= + ?since= to /inference/history/export + /shard/history/export (API had filters since Sprint 337, CLI was missing them); 2 CLI unit tests
- Sprint 344: SKILLS.md — uniform filter parity pattern (?model= ?caller= ?since=) + export endpoint filter wiring patterns
- Sprint 345: Prometheus adds dscp_shard_avg_latency_ms (always-on), dscp_readiness (0/1 gauge), dscp_active_callers (count); 3 tests
- Sprint 346: Prometheus dscp_inference_min/max_latency_ms + dscp_shard_min/max_latency_ms (conditional, inside if hist_latencies/shard_lats_sorted blocks); 2 tests
- Sprint 347: GET /diagnostics adds spot_check_pass_rate (pass/(pass+fail) from ring buffer, null when no spot-checks) + active_tasks_pct (active_tasks/max_concurrent_tasks*100, null when max=0); 2 tests
- Quality: 587 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 348: CLAUDE.md docs update (Sprints 343-347)
- Sprint 349: GET /shard/stats/summary adds top_model (most common model_name in ring buffer); 1 test
- Sprint 350: GET /health adds spot_check_pass_rate; NodeCard.tsx Health interface updated; 1 test
- Sprint 351: GET /metrics adds spot_check_pass_rate; NodeCard.tsx Metrics interface updated; 1 test
- Sprint 352: GET /network/summary adds spot_check_pass_rate (from inference ring buffer); 1 test
- Sprint 353: dscp diagnostics CLI shows spot_check_pass_rate + active_tasks_pct (generic key-value loop already covers it); 1 CLI test
- Sprint 354: GET /inference/stats/by-status adds count_pct per row (count/total*100, null when total=0); 1 test
- Sprint 355: GET /inference/history/by-status adds count_pct_passed/failed/unchecked; 1 test
- Sprint 356: GET /shard/stats/by-model + /shard/history/by-model add top_caller per model row (caller_node_id with most shards for that model); 2 tests
- Quality: 596 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 357: CLAUDE.md docs update (Sprints 349-356)
- Sprint 358: GET /inference/history/by-model + /inference/stats/by-model add top_caller per model row; 2 tests
- Sprint 359: GET /inference/history/by-node + /inference/stats/by-node add top_model per node row; 2 tests
- Sprint 360: GET /inference/history/by-caller + /inference/stats/by-caller add top_model per caller row; 2 tests
- Sprint 361: GET /shard/stats/by-caller + /shard/history/by-caller add top_model per caller row; 2 tests
- Quality: 604 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 362: CLAUDE.md docs update (Sprints 356-361)
- Sprint 363: GET /inference/stats/summary adds top_caller (caller_node_id with most jobs in ring buffer); 1 test
- Sprint 364: GET /diagnostics adds top_model (most common model_name in inference ring buffer); 1 test
- Sprint 365: GET /network/summary adds top_model + top_caller from inference ring buffer; 1 test
- Quality: 607 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 366: CLAUDE.md docs update (Sprints 362-365)
- Sprints 367-370: count_pct per bucket on all four by-hour endpoints (shard/history, inference/history, inference/stats, shard/stats); 4 tests
- Sprints 371-380: count_pct per row on all grouped by-model/by-caller/by-node endpoints (10 endpoints); 2 tests
- Quality: 613 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 381: CLAUDE.md docs update (Sprints 366-380)
- Sprint 382: GET /shard/stats/by-layer adds count_pct per range row; 1 test
- Sprint 383: GET /inference/stats adds jobs_by_caller breakdown (alongside jobs_by_model); 2 tests
- Sprints 384-386: top_caller/top_model per bucket on all four by-hour endpoints (shard/stats, shard/history, inference/history, inference/stats); 4 tests
- Quality: 620 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 387: CLAUDE.md docs update (Sprints 381-386)
- Sprints 388-389: GET /inference/history + GET /shard/history add total_in_buffer field (unfiltered ring buffer size); 2 tests
- Sprint 390: GET /peers/summary adds total_vram_free_gb + avg_vram_total_gb; 1 test
- Sprint 391: GET /network/summary adds total_vram_free_gb from remote peers; 1 test
- Quality: 624 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 392: CLAUDE.md docs update (Sprints 365-391)
- Sprint 393: GET /shard/stats/by-layer adds top_caller + top_model per layer range row; 1 test
- Sprint 394: GET /inference/history/by-status adds top_model_* per bucket (flat keys); 1 test
- Sprint 395: GET /inference/stats/by-status adds top_model per row (row-based format); 1 test
- Sprint 396: GET /diagnostics adds jobs_by_status breakdown (passed/failed/unchecked from inference ring buffer); 1 test
- Sprint 397: GET /network/summary adds jobs_by_status breakdown; 1 test
- Sprint 398: GET /inference/stats/summary adds jobs_by_status breakdown; 1 test
- Sprint 399: GET /diagnostics adds top_caller field; 1 test
- Sprint 400: GET /shard/stats adds top_model + top_caller from filtered ring buffer; 1 test
- Sprint 401: GET /inference/stats adds top_model + top_caller (derived from existing by_model/by_caller dicts); 1 test
- Sprint 402: GET /inference/history adds top_model + top_caller on filtered result (pre-cap); 1 test
- Sprint 403: GET /shard/history adds top_model + top_caller on filtered result (pre-cap); 1 test
- Sprint 404: mypy fix ns_vram_vals type annotation list[float] in network_summary; 0 new tests
- Quality: 635 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files
- Sprint 405: GET /inference/history/by-status adds top_caller_passed/failed/unchecked flat keys; 1 test
- Sprint 406: GET /inference/stats/by-status adds top_caller per row (row-based); 1 test
- Sprint 407: GET /inference/history/by-hour adds top_caller per bucket; 1 test
- Sprint 408: GET /inference/stats/by-hour adds top_caller per bucket; 1 test
- Sprint 409: GET /shard/stats/by-hour adds top_model per bucket; 1 test
- Sprint 410: GET /shard/history/by-hour adds top_model per bucket; 1 test
- Sprint 411: GET /inference/stats/by-node + /inference/history/by-node add top_caller per node row; 2 tests
- Sprint 412: GET /inference/stats/by-caller adds spot_check_count + spot_check_pass_rate; 1 test
- Sprint 413: GET /inference/history/by-caller adds spot_check_count + spot_check_pass_rate; 1 test
- Sprint 414: GET /inference/stats/by-node + /inference/history/by-node add spot_check_count + spot_check_pass_rate per node row; 2 tests
- Sprint 415: add total_in_buffer to all grouped analytics endpoints (inference+shard history/stats by-model, by-node, by-caller, by-status, by-hour, by-layer); 0 new tests (additive, non-breaking)
- Sprint 416: inference/stats/by-hour + inference/history/by-hour add spot_check_count + spot_check_pass_rate per bucket; 2 tests
- Sprint 417: add caller_count per bucket to all by-hour endpoints (inference+shard history+stats); 2 tests
- Sprint 418: add model_count per bucket to all by-hour endpoints (inference+shard history+stats); 2 tests
- Sprint 419: add caller_count + model_count to by-status endpoints (inference/stats/by-status row-based; inference/history/by-status flat keys); 2 tests
- Sprint 422: add caller_count + model_count to all grouped by-model/by-caller/by-node/by-layer endpoints
- Sprint 423: all grouped endpoints add total_count field
- Sprint 424: total_count on by-hour endpoints + total_latency_ms on stats/by-status rows
- Sprint 425: model_count+caller_count on /inference/stats; model_count+recent_total_latency_ms on /shard/stats
- Sprint 426: model_count+caller_count on summary endpoints (/inference/stats/summary, /shard/stats/summary)
- Sprint 427: model_count+caller_count+spot_check_count on GET /diagnostics
- Sprint 428: GET /network/summary adds caller_count + model_count (distinct counts from inference ring buffer; accumulators already built for top_model/top_caller); 1 test
- Sprint 429: remove GitHub Actions CI (.github/workflows/ci.yml deleted). Verification is now local via Docker:
  `docker compose run --rm test` (664 pass, 1 skip), `ruff check`, `mypy daemon/`.
  Note: `ruff format --check` fails with ruff >= 0.16 because the code was formatted with ruff 0.4.4
  (pinned in .pre-commit-config.yaml) while pyproject allows `ruff>=0.4.4` unpinned.
- Quality: 664 tests passing, 1 skipped; 0 ruff/mypy errors in 25 source files

**Ready to start:**
- Push 250+ local commits to origin/master (requires user approval)
- Real 2-node GPU integration test (set DSCP_GPU_TEST=1 with 2× RTX 3060)

**API surface (complete):**
- `GET /version` — machine-readable build info (version, python, platform, arch, git_commit, api_endpoints count, uptime_seconds, node_id)
- `GET /health` — node info + readiness + hardware + shard_count + inference_history_count + avg/p50/p99 inference latency + shard avg/p50/p99 latency + inference_timeout_s + tracker_node_count + min_peers + spot_check_pass_rate
- `GET /live` — liveness probe (always 200)
- `GET /ready` — readiness probe (200 when model loaded + peers met)
- `GET /metrics` — JSON metrics (GPU/CPU/RAM/credits/tasks/shard_count/inference_history_count/min_peers/inference_timeout_s/inference_p50_p99/shard_p50_p99/spot_check_pass_rate)
- `GET /metrics/prometheus` — 28+ gauges/counters; avg/shard_avg always-on; p50/p95/p99/min/max (inference + shard) conditionals; readiness + active_callers always-on; live config gauges (min_peers, max_concurrent_tasks, price_per_gpu_second, inference_timeout_s, rate_limit_enabled)
- `GET /peers` — DHT peer list with routing_score + tracker diagnostics; ?min_vram=N, ?max_latency=MS, ?max_failures=N, ?min_reliability=R filters; ?sort=routing_score|vram|latency (default routing_score desc)
- `GET /peers/summary` — compact swarm health: peer_count, avg_vram_free_gb, best/worst routing-score peer, degraded_count (?degraded_threshold=R default 0.8); registered before /{node_id}
- `GET /peers/{node_id}` — single peer info + routing_score (404 if unknown)
- `DELETE /peers/{node_id}` — evict peer from routing tracker
- `POST /peers/refresh` — force immediate DHT peer discovery; returns count + previous_count + peers_updated
- `GET /tracker/scores` — PeerTracker diagnostics; ?min_reliability=R, ?max_latency=MS, ?max_failures=N filters; ?sort=reliability|latency|failures (default reliability desc); best_node + worst_node + swarm_avg_latency_ms + swarm_avg_reliability; per-node: avg/p50/p99/min/max/total_latency_ms + sample_count
- `GET /models` — supported models + VRAM/layer info
- `GET /config` — sanitized node configuration; shows live _state values (min_peers, max_concurrent_tasks, inference_timeout_s, price_per_gpu_second)
- `GET /config/schema` — JSON array: patchable fields with type, minimum/enum, description, current live value (8 fields)
- `PATCH /config` — live-update max_requests_per_minute (ge=1), max_concurrent_tasks (ge=0), min_peers (ge=0), log_level, rate_limit_enabled, inference_timeout_s (gt=0), price_per_gpu_second (gt=0)
- `GET /credits` — ledger statement + by-caller breakdown
- `GET /rate-limit/status` — slot usage per caller or all active callers
- `GET /shard/stats` — total shards served + all-time avg + recent_avg/min/max/p50/p95/p99 latency + recent_window + caller_count + top_model + top_caller; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS scope ring-buffer recent_ stats (all-time stats global)
- `GET /shard/history` — ring buffer of last 50 shard executions + top_model + top_caller on filtered result (?limit=N, ?since=<ts>, ?caller=SUBSTR, ?model=SUBSTR, ?layer_start=N, ?layer_end=N, ?min_latency=MS, ?max_latency=MS, ?sort=newest|oldest|latency_asc|latency_desc)
- `GET /shard/history/by-caller` — count + top_model + avg/p50/p95/p99/min/max/total latency grouped by caller_node_id (?min_count=N, ?since=TS, ?model=SUBSTR, ?caller=SUBSTR filters; ?sort=count|latency; sorted by count desc)
- `GET /shard/history/by-hour` — time-series: count + count_pct + caller_count + model_count + top_caller + top_model + avg/p95/p99/min/max/total_latency_ms per hour bucket (?hours=N window; ?caller=SUBSTR, ?model=SUBSTR, ?since=TS filters; total_in_buffer in response)
- `GET /shard/history/by-model` — count + top_caller + avg/p50/p95/p99/min/max/total latency grouped by model_name (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; registered before /export)
- `GET /shard/history/minimal` — lightweight poll: shard_id/caller_node_id/latency_ms/timestamp only (?limit=N, ?model=SUBSTR, ?caller=SUBSTR, ?since=TS; registered before /export)
- `GET /shard/history/export` — full shard ring buffer as NDJSON (oldest first; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters)
- `GET /diagnostics` — consolidated snapshot (version, uptime, readiness, tasks, peers, shards, inference avg/p50/p95/p99/min/max + shard avg/p50/p95/p99/min/max, min_peers, rate_limit_enabled, rate_limit_max, active_callers, inference_timeout_s, spot_check_pass_rate, active_tasks_pct, top_model, top_caller, jobs_by_status)
- `GET /diagnostics/minimal` — low-overhead snapshot (readiness, active_tasks, peer_count, min_peers, network_ready, node_id, shard_count, inference_history_count — no DB/ring-buffer scans)
- `GET /network/summary` — swarm-centric snapshot: peers sorted by routing_score, best_peer, network_ready, swarm_avg latency/reliability, min/max_reliability_peer, total_inference_jobs, total_shards_served, inference/shard p50/p95/p99/min/max, spot_check_pass_rate, top_model, top_caller, model_count, caller_count, jobs_by_status, total_vram_free_gb
- `GET /inference/history` — ring buffer of last 100 completed jobs + top_model + top_caller on filtered result (?limit=N, ?model=SUBSTR, ?since=<ts>, ?status=passed|failed|unchecked, ?node_path=SUBSTR, ?caller=SUBSTR, ?min_latency=MS, ?max_latency=MS, ?sort=newest|oldest|latency_asc|latency_desc)
- `GET /inference/history/by-hour` — time-series: count + count_pct + caller_count + model_count + top_model + top_caller + avg/p95/p99/min/max/total_latency_ms + spot_check_count + spot_check_pass_rate per hour bucket; ?hours=N, ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters; total_in_buffer in response
- `GET /inference/history/by-model` — count + top_caller + avg/p50/p95/p99/min/max/total latency + spot_check_count + spot_check_pass_rate per model (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR)
- `GET /inference/history/by-node` — count + top_model + top_caller + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per pipeline node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; total_in_buffer in response)
- `GET /inference/history/by-caller` — count + top_model + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per caller_node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; total_in_buffer in response)
- `GET /inference/history/by-status` — count + count_pct_* + caller_count_* + model_count_* + avg/p50/p95/p99/min/max/total latency per spot-check status; top_model_*/top_caller_* flat keys (?since=TS, ?model=SUBSTR, ?caller=SUBSTR filters; total_in_buffer in response)
- `GET /inference/history/minimal` — lightweight poll: job_id/model/status/latency_ms/timestamp only (?limit=N, ?model=SUBSTR, ?caller=SUBSTR, ?since=TS; registered before /{job_id})
- `GET /inference/history/export` — full ring buffer as NDJSON (oldest first; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters)
- `GET /inference/history/{job_id}` — single job lookup from ring buffer (404 if expired)
- `GET /inference/stats` — aggregate analytics (count, avg/p50/p95/p99/min/max/total latency, spot_check_pass_rate, jobs_by_model, jobs_by_caller, jobs_by_status, top_model, top_caller); ?model=, ?caller=SUBSTR, ?since=TS scope to subset
- `GET /inference/stats/by-caller` — count + top_model + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per caller_node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /inference/stats/by-node` — count + top_model + top_caller + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per pipeline node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /inference/stats/by-hour` — time-series: count + count_pct + caller_count + model_count + top_model + top_caller + avg/p95/p99/min/max/total_latency_ms + spot_check_count + spot_check_pass_rate per bucket; ?hours=N, ?model=, ?caller=SUBSTR, ?since=TS filters; total_in_buffer in response
- `GET /inference/stats/by-model` — count + top_caller + avg/p95/p99/min/max/total latency + spot_check_count + spot_check_pass_rate per model (?min_count=N, ?since=TS, ?model=SUBSTR, ?caller=SUBSTR, ?sort=count|latency; invalid → 422; total_in_buffer in response)
- `GET /inference/stats/by-status` — count + count_pct + caller_count + model_count + avg/p50/p95/p99/min/max latency per spot-check status (?since=TS, ?model=SUBSTR, ?caller=SUBSTR filters; total_in_buffer in response)
- `GET /inference/stats/summary` — one-shot monitoring snapshot: count, avg/p50/p95/p99/min/max/total latency, spot-check pass rate, top_model, top_caller, active_callers, jobs_by_status; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters
- `GET /shard/stats/by-caller` — count + top_model + avg/p95/p99/min/max latency per caller_node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /shard/stats/by-hour` — time-series: count + count_pct + caller_count + model_count + top_caller + top_model + avg/p95/p99/min/max latency per bucket (?hours=N, ?caller=, ?model=SUBSTR, ?since=TS filters; total_in_buffer in response)
- `GET /shard/stats/by-model` — count + top_caller + avg/p50/p95/p99/min/max/total latency grouped by model_name (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /shard/stats/summary` — one-shot shard monitoring: count, avg/p95/p99/min/max latency, top_caller, top_model, total_shards_served; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters
- `GET /network/peers` — raw peer list (no tracker enrichment; ?min_vram=, ?sort=vram, ?limit=N)
- `POST /inference` — single-turn inference (returns job_id); rate-limited, concurrent-capped
- `POST /inference/stream` — SSE token streaming (per-token idle timeout)
- `POST /shard` — raw layer execution (pipeline dispatch); records to shard_history
- `POST /node/stop` — graceful SIGTERM
- `WS /ws/metrics` — live GPU metrics (2s frames)

**Dashboard layout (3-row grid):**
- Row 1: NodeCard (SWR 2s → /metrics, SWR 10s → /health) | GpuSparkline (WS → /ws/metrics, Recharts) | PeerList (SWR 5s → /peers)
- Row 2: InferenceHistory (SWR 5s → /inference/history?limit=10, spot-check badges) | TrackerPanel (SWR 10s → /tracker/scores, reliability progress bars) | DiagnosticsPanel (SWR 30s → /diagnostics, uptime/role/tasks/peers/latency avgs/min_peers)
- Row 3: InferenceStats (SWR 10s → /inference/stats; avg/p50/p95 bars; spot-check pass rate bar; by-model breakdown)

## Gotchas
- `uv sync` resolves PyTorch CUDA 12.4 automatically on Linux via `[tool.uv.sources]`.
- `get_settings()` is `lru_cache`'d — env vars must be set before first import.
- `/inference` wired in Sprint 2; `DSCP_LOAD_MODEL=0` skips GPU load in tests.
- Old `src/` directory is the pre-migration skeleton; safe to remove after verification.
- `tool.uv.dev-dependencies` is deprecated; move to `dependency-groups.dev` in future.
- `max_concurrent_tasks` is stored in `_state.max_concurrent_tasks` (not cfg) — PATCH /config updates it live; autouse fixture resets it to 0 between tests.
- `min_peers` is stored in `_state.min_peers` (not cfg) — PATCH /config updates it live; autouse fixture resets it to 0; _peer_refresh_loop reads _state.min_peers each cycle so patches take effect on next DHT tick.
- ConfigPatch uses `Field(ge=...)` bounds: max_requests_per_minute ge=1, max_concurrent_tasks ge=0, min_peers ge=0 — negative values return 422 automatically.
- `_state.inference_history` is `deque(maxlen=100)` initialized on the singleton after class definition — not a class attribute; autouse fixture calls `.clear()` between tests.
- `_state.shard_history` is `deque(maxlen=50)` initialized the same way; autouse fixture calls `.clear()` between tests.
- `_state.shard_count` and `shard_total_latency_ms` are int/float on the class — also reset by autouse fixture.
- Pydantic models for request bodies (e.g. ConfigPatch) must be at module level — inner-function models get classified as query params by FastAPI's `get_type_hints()`.
- `dscp history --job-id X` calls GET /inference/history/{job_id}; without --job-id calls GET /inference/history?limit=N.
- `dscp history --model SUBSTR` passes ?model= filter; `--since TS` passes ?since= timestamp; both can combine with --limit.
- `_state.remote_peers` is also reset to `[]` in the autouse fixture (added Sprint 81 after test ordering bug).
- In `/inference/stats`, the `by_model` loop uses `mname` not `model` — avoid shadowing the `model` query param (found Sprint 91).
- `GET /tracker/scores ?sort=` validated against enum: reliability|latency|failures; invalid → 422 (same pattern as `?status=` on /inference/history).
- `GET /inference/stats ?model=` returns `model_filter` field in response so callers can confirm what filter was applied.
- Pydantic models used as FastAPI body params must be module-level — inner-function models get misclassified as query params (hit in Sprint 31 with ConfigPatch).
- `_timeout_aiter()` uses `asyncio.timeout()` (Python 3.11+); raises `TimeoutError` (not `asyncio.TimeoutError` directly) — caught by `except Exception` in dispatch_stream fallback.
- `GET /tracker/scores ?max_latency=` keeps only nodes where `avg_latency_ms` is not None AND <= threshold — nodes with no latency data are excluded (mirrors `?max_latency=` on /peers).
- `GET /shard/history/by-caller` registered before `GET /shard/history` (literal before param); `GET /inference/history/by-model`, `by-status`, `by-hour`, `by-node` all registered before `/{job_id}`.
- `/shard/history/by-caller` and `/inference/history/by-model` use `sorted()` on latencies before p95 calc — list is sorted in-place variable, not the original accumulator.
- `GET /version` git_commit: subprocess fallback to `"unknown"` on any exception (git not available in container without `.git` dir).
- `GET /inference/history/by-node` counts a job once per node_id in node_path — a job with 2 nodes increments both node counts; avg_latency is the inference job latency, not per-node shard latency.
- `GET /inference/history/by-hour ?hours=N` computes cutoff relative to the most-recent job's completed_at (not wall clock) — tests can inject arbitrary timestamps and still get deterministic windowing.
- `GET /network/summary` swarm_avg_latency_ms/swarm_avg_reliability: None when no peers have tracker history (freshly discovered peers with no measurements are excluded).
- `inference_timeout_s` is stored in `_state.inference_timeout_s` (not cfg) — initialized from cfg at startup; PATCH /config updates live; /inference + /shard read _state; autouse fixture resets to 30.0.
- `price_per_gpu_second` is stored in `_state.price_per_gpu_second` (not cfg) — initialized from cfg at startup; PATCH /config updates live (gt=0); /inference, GET /config, GET /credits all read _state; autouse fixture resets to 0.001.
- `dscp config-set` coerces values: `true`/`false` → bool, integer strings → int, float strings → float, else string; `inference_timeout_s=60.5` sends float correctly.
- `GET /shard/stats caller_count`: distinct non-None caller_node_id values in ring buffer; resets when ring buffer clears.
- `GET /peers ?max_failures=N`: keeps peers where tracker failures == 0 is fine, and peers with no tracker data (failures key missing) also pass since `p.get("failures") or 0` returns 0.
- `GET /inference/history ?max_latency=N`: excludes jobs with no `latency_ms` key (None → not counted). `?min_latency=N` includes them as 0 via `(j.get("latency_ms") or 0.0)`.
- `GET /inference/history/by-model` min/max latency: from the sorted latency list — `lats[0]` and `lats[-1]`. None when no latency data for that model.
- `GET /network/summary` min/max_reliability_peer: None when no peers have tracker reliability data. min = worst (lowest reliability), max = best (highest).
- `dscp config-set` type coercion order: bool check first ("true"/"false"), then int, then float, then string — ensures `rate_limit_enabled=true` sends bool not string.
- `GET /tracker/scores` best_node/worst_node: computed from rel_rows (nodes with non-None reliability only). None when no tracker data. best = max reliability node_id, worst = min.
- `GET /inference/history/by-model` spot_check_pass_rate: tracks pass/fail from spot_check field ("pass"/"fail"), ignores unchecked. None when sc_total == 0.
- `GET /peers ?min_reliability=R`: uses `(p.get("reliability") or 0.0)` — peers without tracker reliability data get 0.0 and are filtered out when R > 0.
- `GET /inference/stats` min/max latency: `lats[0]` and `lats[-1]` from sorted latency list; None in empty response.
- `_state.price_per_gpu_second` autouse reset to 0.001 — same pattern as inference_timeout_s = 30.0.
- `GET /inference/history ?sort=`: 4 values: newest (reversed deque, default), oldest (deque order), latency_asc, latency_desc. Invalid → 422. Same pattern on /shard/history.
- `GET /inference/history/minimal` and `/shard/history/minimal` registered before their param counterpart (`/{job_id}` / `/export`); FastAPI requires literal routes first.
- `GET /inference/history/by-caller` uses `caller_node_id` field (not `node_path`); anonymous callers get "anonymous" key.
- `GET /diagnostics active_callers`: `len(_state.rate_limiter.all_callers())` when rate limiter active; 0 when None. `all_callers()` skips keys with empty trimmed window (stale callers not counted).
- `GET /diagnostics/minimal shard_count + inference_history_count`: O(1) — `_state.shard_count` (int) and `len(_state.inference_history)` (deque). No ring-buffer scan needed.
- `GET /peers/summary` registered before `GET /peers/{node_id}` — FastAPI route ordering: literal "summary" must come before path param `{node_id}`.
- `GET /inference/history/by-model ?since=`: falls back to `j.get("timestamp") or j.get("completed_at") or 0.0` — checks both field names for cross-sprint compat.
- `GET /inference/history/by-caller ?since=` and `/by-node ?since=`: same fallback pattern (timestamp → completed_at → 0.0). ?since= returns `since` field in response.
- `GET /shard/history/by-caller ?since=`: uses `completed_at` field (shard records use `completed_at`, not `timestamp`).
- Shard history records include `model_name` field (added Sprint 304 from `req.model_name`); older ring-buffer entries without it fall back to `"unknown"` in by-model grouping via `s.get("model_name") or "unknown"`.
- `dscp peers` now passes filter/sort params (?min_vram, ?max_latency, ?max_failures, ?min_reliability, ?sort); no-filter calls pass `params=None` (not empty dict) to avoid empty query string.
- `dscp infer-stats --model` now passed to main GET /inference/stats call as well as --by-status/--by-hour/--by-model.
- `GET /inference/stats/by-hour`: separate from `/inference/history/by-hour` — aggregates stats (avg/p95 only) per bucket rather than raw job records. Registered before /rate-limit/status.
- `dscp infer-stats --by-hour`: `p_infer_stats` named parser (was bare `sub.add_parser`); now accepts `--hours N` and `--model SUBSTR` flags.
- `GET /peers/summary degraded_count`: peers with `reliability < degraded_threshold` from tracker; peers with no tracker data (reliability=None) are NOT counted as degraded.
- `GET /tracker/scores` swarm_avg_*: computed from filtered rows only (after applying ?min_reliability, ?max_latency, ?max_failures) — filtered view, not global tracker state.
- `GET /health` tracker_node_count: `_state.dispatcher.tracker.dump()` length; requires explicit `_state.dispatcher = None` guard in tests (autouse does not reset dispatcher).
- `GET /inference/history/by-status` avg_latency_ms_* keys: one per bucket status (passed/failed/unchecked); None when bucket has 0 jobs with latency data.
- `POST /peers/refresh` previous_count: captured before refresh; dht=None path returns previous_count=0. Tests that set _state.dht must restore it in finally block.
- `GET /rate-limit/status` disabled path: returns window_seconds=60 hardcoded (60s is the global sliding window — same as the enabled path's RateLimiter.window).
- `GET /version` platform/arch: uses Python's `platform.system()` and `platform.machine()` — "Linux"/"x86_64" in container; "unknown" fallback not needed (these never throw).
- `GET /shard/history/by-model + /shard/stats/by-model ?model=`: substring filter applied before grouping; `model_filter` field echoed in response. Same pattern as `?model=` on `/inference/history/by-model`.
- `GET /shard/stats/by-hour + /shard/history/by-hour ?model=`: applied after `?caller=` filter; `model_filter` echoed in response. Both by-hour endpoints now support `?caller=` AND `?model=`.
- `dscp shard-stats --by-layer` output: shows avg/p50/p95/p99/min/max per row (p50 added Sprint 311 to match API Sprint 267).
- `dscp tracker` output: shows avg/p50/p99/min/max/total/samples per node (total added Sprint 312 to match `dump()` Sprint 274).
- `?model=` on `dscp shard-stats/shard-history --by-model`: uses `getattr(args, "model", None)` — a separate `--model` arg on p_shard_stats/p_sh parsers, independent of `--caller`.
- `GET /inference/stats/by-hour ?caller=`: filters jobs by `caller_node_id` substring (case-insensitive) before hour bucketing; `caller_filter` echoed in response. `dscp infer-stats --by-hour --caller SUBSTR` wired.
- `GET /inference/history/by-hour ?caller=`: same pattern; `dscp history --by-hour --caller/--model` both wired (both params already exist on p_hist).
- `GET /inference/history/by-status ?caller=`: applied after `?model=` and `?since=` filters; `caller_filter` echoed in response. `dscp history --by-status --caller` wired.
- `?caller=` filter sweep (Sprints 322-330): added to `/shard/history/by-caller` (?model=), `/inference/history/by-caller` (?model=), `/inference/history/by-node` (?model= + ?caller=), `/inference/stats/by-node` (?caller=), `/inference/history/by-model` (?caller=), `/inference/stats/by-model` (?caller=), `/shard/stats/by-model` (?caller=), `/shard/history/by-model` (?caller=), `/shard/stats/by-layer` (?model= + ?caller=).
- `GET /shard/stats/by-layer` now accepts ?model= and ?caller= — pre-filters shard_history before grouping by layer range; `model_filter` + `caller_filter` echoed in response. CLI: `--model` + `--caller` passed as `params` dict (None when empty).
- `GET /inference/history/by-model ?caller=` and `/inference/stats/by-model ?caller=`: filter by `caller_node_id` substring before grouping by model name; `caller_filter` echoed in response. CLI: `--caller` wired into `--by-model` block on p_hist/p_infer_stats parsers.
- Filter parity sweep (Sprints 332-342): all analytics/history/stats endpoints now support `?model=`, `?caller=`, `?since=` where applicable. Exceptions: single-record endpoints (`/{job_id}`), action endpoints (refresh/stop), peer/network endpoints (these filter by VRAM/latency/reliability, not model/caller/since).
- `GET /shard/stats ?model=/?caller=/?since=`: only scopes ring-buffer "recent_" fields; all-time stats (`total_shards_served`, `avg_latency_ms`, `total_latency_ms`) remain unfiltered global counters.
- by-hour endpoints `?since=` vs `?hours=`: `?since=TS` is an absolute cutoff; `?hours=N` is relative to the most-recent record's timestamp. Both can combine — since is applied first, then hours window from whatever remains.
- by-caller endpoints `?caller=SUBSTR`: filters the shard/job records before grouping — so only entries matching caller_node_id substring are bucketed; used to narrow the grouped output to a specific caller substring. Not the same as grouping by caller (which always happens).
- `GET /inference/history/by-model ?model=SUBSTR`: substring filters model names before grouping — effectively shows only matching model rows in the by-model output. Echoes `model_filter` in response.
- `/shard/history/minimal` and `/inference/history/minimal`: now accept `?model=`, `?caller=`, `?since=` (Sprint 338); both CLI `--minimal` blocks wire all three flags; filter applied before the `cap` limit.
- `GET /inference/stats` now accepts `?caller=` + `?since=` in addition to `?model=` (Sprint 333); all three echoed in response as `model_filter`/`caller_filter`/`since`.
- CLI export blocks (`--export`): wire `?model=`, `?caller=`, `?since=` filters via `exp_params` dict (Sprint 343); `params=None` when dict is empty to avoid empty query string.
- Prometheus conditional blocks: `if hist_latencies:` — already sorted list; `[0]` = min, `[-1]` = max (Sprint 346). Both always-on (avg, shard_avg, readiness, active_callers) and conditional (p50/p95/p99/min/max) gauges coexist.
- `GET /diagnostics spot_check_pass_rate`: counts `spot_check == "pass"` and `"fail"` from ring buffer; None when sc_total == 0. Ignores unchecked entries (no spot_check field). Same pattern used in /health, /metrics, /network/summary.
- `GET /inference/stats/by-status count_pct`: `round(cnt / total * 100, 1)` per row; None when total == 0 (no jobs). Same pattern on /inference/history/by-status as `count_pct_passed/failed/unchecked`.
- `count_pct` on by-hour endpoints: `total_count = sum(b["count"] for b in buckets.values())` computed before result loop; `round(b["count"] / total_count * 100, 1) if total_count else None` per bucket. Same on all 4 by-hour endpoints (Sprints 367-370).
- `count_pct` on grouped by-model/by-caller/by-node endpoints: `total_count = sum(e["count"] for e in <map>.values())` computed before rows loop; added to each row. 10 endpoints covered (Sprints 371-380). Note: `shard_stats_by_model` uses `rows_sm` variable not `rows`; both need `total_count` before the loop.
- `GET /shard/stats/by-model + /shard/history/by-model top_caller`: caller_node_id with max shard count for that model; "anonymous" when caller_node_id is None; None when no shards for model (impossible since loop only adds entries with shards).
- `GET /diagnostics active_tasks_pct`: `round(active_tasks / max_concurrent_tasks * 100, 1)` when max_concurrent_tasks > 0; None when max = 0 (unlimited mode).
- `total_in_buffer` on grouped endpoints (Sprints 415+): `len(_state.inference_history)` or `len(_state.shard_history)` — unfiltered ring-buffer size returned alongside filtered grouped rows so callers can see filtering impact.
- `spot_check_count + spot_check_pass_rate` on by-node/by-caller/by-hour (Sprints 412-416): tracks `sc_total/sc_passed` per entry in accumulator; pass_rate = `round(sc_passed/sc_total, 4) if sc_total else None`. Shard endpoints do NOT get these fields (shard records have no spot_check_passed field).
- `caller_count/model_count` on by-hour endpoints (Sprints 417-418): `len(callers_dict)` / `len(models_dict)` per bucket — distinct unique counts, not sum of raw entries.
- `caller_count/model_count` on by-status endpoints (Sprint 419): `/inference/stats/by-status` uses per-row fields (row-based format); `/inference/history/by-status` uses flat `caller_count_passed/failed/unchecked` keys (flat-key format matching existing by-status pattern).

## Compaction Rules
When compacting, always preserve: full list of modified files, failing test output,
current task objective, and all commands from the Commands section above.
