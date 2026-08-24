# DSCP — Decentralized Shareable Compute Protocol

Pool a university department's idle GPUs (lab workstations + student laptops) for distributed
LoRA fine-tuning. Nvidia first; Apple Silicon in v2. Start with `docs/REQUIREMENTS.md`, then
`docs/DECISIONS.md`.

## Direction (current)
Read `docs/DECISIONS.md` (19 locked decisions) before changing anything.
- **Goal:** distributed LoRA/QLoRA fine-tuning across a university's lab machines + student laptops.
- **Worker** = Rust supervisor + embedded Python/PyTorch runtime. Not yet written.
- **Orchestrator** = the existing Python `daemon/`. Keep.
- **Tier 1 first** (headless lab-machine service), Tier 2 tray client later.
- Topology = G data-parallel groups x P pipeline stages. Never one deep pipeline.
- Distribute at **layer boundaries**, never at the CUDA driver level (rCUDA rule).

## Key docs
| File | Purpose |
|---|---|
| `docs/REQUIREMENTS.md` | What we are building, for whom, on whose hardware |
| `docs/DECISIONS.md` | The 19 locked decisions and what each rejected |
| `docs/ARCHITECTURE.md` | Technical specification |
| `docs/RESEARCH_FINDINGS.md` | Engine survey, topology math, training bounds |
| `docs/MODEL_SUPPORT.md` | Which architectures we split and why not the rest |
| `docs/SPIKE1_RUNBOOK.md` | Network reality check: how to run it, what results mean |
| `docs/SPIKE1_RESULTS.md` | Measured Wi-Fi numbers; why D6 was revised |
| `docs/SPIKE2_RESULTS.md` | Boundary autograd proven exact; why D14 was revised |
| `docs/SPIKE3_RESULTS.md` | Rust supervisor + embedded runtime; filesystem constraints |
| `docs/SPIKE4_RESULTS.md` | Hybrid topology + DiLoCo convergence |
| `docs/SPIKE5_RESULTS.md` | Real-weight slicing; the measured stage boundary contract |
| `docs/SPIKE6_RESULTS.md` | Distributed LoRA; wire format, bytes per step, what the 2-node run adds |
| `docs/PIPELINE.md` | Microbatching and 1F1B: what it buys, measured memory, the two shutdown bugs |
| `docs/ORCHESTRATOR.md` | Worker heartbeats, phi-accrual health, job admission and planning |
| `docs/FEASIBILITY_REALITY_CHECK.md` | What is physically possible; memory + bandwidth math |
| `docs/PRIOR_ART.md` | What to adopt from Petals/exo/prima.cpp/DiLoCo/DeMo/rCUDA |
| `docs/NETWORKING.md` | QUIC vs TCP, AP isolation, connectivity |
| `docs/DISTRIBUTION_STRATEGY.md` | Packaging, signing, onboarding |
| `docs/API.md`, `docs/GOTCHAS.md` | Existing Python orchestrator reference |

## Commands (Python orchestrator)
- Tests: `docker compose run --rm -v "$(pwd)/daemon:/app/daemon:ro" -v "$(pwd)/tests:/app/tests:ro" test uv run pytest tests/ -q`
- Lint / types: same wrapper with `uv run ruff check daemon/ tests/ scripts/` / `uv run mypy daemon/`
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
`POST /shard` has zero callers - pipeline parallelism is specified, not wired. The `gpu` extra is
never installed in the test image, so the whole ML path has zero automated coverage;
`daemon/models/boundary.py` and `daemon/net/wire.py` are each split so the half that does not need
torch is still unit tested. `allocate_layers()` is the *inference* dispatcher's allocator and is
still called by `dispatcher.plan()`; `daemon/scheduler/topology.py` supersedes it for training but
does not replace it, so it is live code, not an orphan.

`runner.py`'s base64 is not a bug to fix in place: a JSON body cannot carry raw bytes. The tensor
path is `daemon/net/wire.py` over a socket (D7), which measures 33.3% smaller on a real
activation. `POST /shard` stays JSON because it is control, not data.

Fixed in Spike 5: `runner.py` called `layers[i](hidden)` without `position_embeddings`. The real
contract is `position_embeddings`, `position_ids`, `use_cache` and nothing else - a stage rebuilds
all of it from the activation's shape, so only the tensor crosses the wire.

## Conventions
- `uv` for Python, never pip. No agent co-author in commits. No em dash. One sentence per line in
  long markdown. Don't hand-edit `.pulse/state.json` or `.wiki-*`.
