# DSCP — Decentralized Shareable Compute Protocol

Pool idle consumer GPUs (Nvidia + Apple Silicon) on a campus network so a group can run models
no single member's machine can hold. Read `docs/ARCHITECTURE.md` first — the project pivoted
in Aug 2026 from a Python-daemon-everywhere design to a native worker + Python orchestrator.

## Direction (current)
- **Worker** = Rust binary on student devices, vendoring llama.cpp/GGML. Not yet written.
- **Orchestrator** = the existing Python `daemon/` (scheduling, ledger, dashboard API). Keep.
- **Inference first.** llama.cpp gives no autograd, so distributed QLoRA is a later fork.
- Distribute at **layer boundaries**, never at the CUDA driver level (see rCUDA in `docs/PRIOR_ART.md`).

## Key docs
| File | Purpose |
|---|---|
| `docs/ARCHITECTURE.md` | North star: language choice, runtime, UI, complexity estimates |
| `docs/FEASIBILITY_REALITY_CHECK.md` | What is physically possible; memory + bandwidth math |
| `docs/PRIOR_ART.md` | What to adopt from Petals/exo/prima.cpp/DiLoCo/DeMo/rCUDA |
| `docs/NETWORKING.md` | QUIC vs TCP, AP isolation, connectivity |
| `docs/DISTRIBUTION_STRATEGY.md` | Packaging, signing, onboarding |
| `docs/API.md`, `docs/GOTCHAS.md` | Existing Python orchestrator reference |

## Commands (Python orchestrator)
- Tests: `docker compose run --rm -v "$(pwd)/daemon:/app/daemon:ro" -v "$(pwd)/tests:/app/tests:ro" test uv run pytest tests/ -q`
- Lint / types: same wrapper with `uv run ruff check daemon/ tests/` / `uv run mypy daemon/`
- Run: `docker compose up daemon-bootstrap` (8000), `dashboard` (3000)
- 2-node: `docker compose up -d daemon-bootstrap && ./scripts/bootstrap-maddr.sh && docker compose up daemon-peer`

## Gotchas
- **Always mount `daemon/` and `tests/` when testing.** The Dockerfile bakes source at build time,
  so an unmounted run silently tests the last-built image and reports a false green.
- CI was removed Aug 2026. Verification is local only.
- `ruff format --check` fails under ruff >= 0.16: code was formatted with 0.4.4 (pinned in
  `.pre-commit-config.yaml`) while `pyproject.toml` leaves `ruff>=0.4.4` unpinned.
- `get_settings()` is `lru_cache`'d; set env vars before first import. Tests override via
  `app.dependency_overrides[get_settings]`, not env vars (pydantic-settings JSON-parses list fields).
- `_state.inference_history` / `_state.shard_history` are set on the singleton after class
  definition. The autouse fixture clears them. `max_concurrent_tasks`, `min_peers`, `remote_peers`,
  `inference_timeout_s` live on `_state`, not cfg.
- Pydantic models used as FastAPI body params must be module level.
- `DSCP_LOAD_MODEL=0` skips GPU load in tests.

## Known-stale in `daemon/` (documented, not fixed)
`POST /shard` has zero callers — pipeline parallelism is specified, not wired. `allocate_layers()`
sorts on VRAM only, ignoring latency. `runner.py` base64-encodes tensors (33% waste) and calls
`layers[i](hidden)` without `position_embeddings`, which current transformers requires. The `gpu`
extra is never installed in the test image, so the whole ML path has zero automated coverage.

## Conventions
- `uv` for Python, never pip. No agent co-author in commits. No em dash. One sentence per line in
  long markdown. Don't hand-edit `.pulse/state.json` or `.wiki-*`.
