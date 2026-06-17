# Shareable GPU — Working Pipeline

> Outside the markers below is human-owned. The pulse skill only rewrites content
> between the sentinels, leaving your notes intact.

## Dev / build / deploy flow

_How you run, build, test, and ship this project._

<!-- pulse:auto:start -->
- **Dev (daemon):** `uv sync --extra gpu --extra dev` then `uv run daemon/main.py --role=bootstrap` (API port 8000, DHT port 31337)
- **Dev (Next.js dashboard):** `cd dashboard && npm install && npm run dev` (port 3000)
- **Dev (Vite frontend):** `cd src/frontend && npm install && npm run dev` (port 8080)
- **Lint:** `uv run ruff check daemon/ tests/` and `uv run ruff format --check daemon/ tests/`
- **Type-check:** `uv run mypy daemon/`
- **Unit tests (no GPU):** `DSCP_LOAD_MODEL=0 uv run pytest tests/unit/ -v --tb=short`
- **Integration tests:** `DSCP_LOAD_MODEL=0 uv run pytest tests/integration/ -v --tb=short`
- **Build test image:** `docker build --target=test -t dscp-test .`
- **Build runtime image:** `docker build --target=runtime -t dscp-daemon .` (requires NVIDIA Container Toolkit)
- **Full stack:** `docker compose up` (bootstrap on :8000/:31337, peer on :8001/:31338, dashboard on :3000)
- **CI (GitHub Actions):** pushes/PRs to main/master trigger build-test-image → ruff → mypy → pytest unit → pytest integration → build dashboard image
<!-- pulse:auto:end -->
