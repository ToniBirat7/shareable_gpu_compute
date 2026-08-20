# AGENTS.md — AI Agent Instructions for DSCP

## Project Context
DSCP pools idle consumer GPUs (Nvidia + Apple Silicon) on a campus network.

**The project pivoted in Aug 2026.** Read `docs/ARCHITECTURE.md` before making changes.
The student-facing worker will be a Rust binary vendoring llama.cpp; the Python code is now
the orchestrator, not the thing every participant runs.

- `daemon/` — Python orchestrator (scheduling, ledger, API). Keep and extend.
- `dashboard/` — Next.js UI for the orchestrator
- `tests/` — pytest unit + integration
- Worker client — Rust, not yet written

## Environment Rules
- ALWAYS use `uv` for Python. Never suggest pip directly.
- Run scripts: `uv run daemon/main.py`
- Add dependencies: `uv add <package>`
- Install all: `uv sync --extra dev`
- Python version: 3.11+ (uv enforces this via pyproject.toml)

## Code Style Rules
- Python: Follow ruff defaults (line length 100). Use type hints everywhere.
- Use Pydantic models, not raw dicts, for all structured data.
- Never use bare `except:`. Always catch specific exceptions.
- All async functions must be properly awaited.
- No fire-and-forget without explicit task tracking via `asyncio.create_task`.

## Architecture Rules
- `daemon/` is the source of truth for all compute logic. Dashboard only reads/controls.
- Use FastAPI `Depends()` for shared state injection (settings, dht, ledger).
- All config lives in `daemon/config.py` (pydantic-settings). Never hardcode ports or paths.
- Inter-node communication goes through Hivemind DHT. No direct sockets between peers.
- Reference `SKILLS.md` for reusable code patterns before writing from scratch.

## Testing Rules
- Every new module needs a test in `tests/unit/test_<module>.py`.
- Integration tests in `tests/integration/` must simulate two nodes via subprocess.
- Run: `uv run pytest tests/unit/ -v`
- Integration: `uv run pytest tests/integration/ -v`

## GitHub Workflow
- Create a GitHub issue before starting a feature: `gh issue create`
- Branch naming: `feat/<issue-number>-short-description` or `fix/<issue-number>-short-description`
- Commits follow Conventional Commits: `feat:`, `fix:`, `chore:`, `docs:`, `test:`

## Key Concepts
- **Pipeline Parallelism**: Layers split across nodes; input flows sequentially A→B→…
- **Quantization**: 4-bit NF4 via bitsandbytes to fit 7B model in 6 GB VRAM
- **DHT**: Hivemind Distributed Hash Table — no central server for peer discovery
- **Task Redundancy**: Each task runs on 2+ nodes; first valid result wins
- **Checkpointing**: Long jobs save state periodically so another node can resume
