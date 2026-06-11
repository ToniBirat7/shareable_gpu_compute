---
name: dscp-test
description: >
  Run DSCP unit and integration tests. Use when asked to "run tests", "check tests",
  "run unit tests", "run integration tests", or "verify the test suite".
---

# dscp-test skill

## Unit tests (fast, no GPU/network required)

```bash
uv run pytest tests/unit/ -v
# Expected: 20 passed
```

Individual test modules:
```bash
uv run pytest tests/unit/test_config.py -v      # 7 tests — pydantic-settings
uv run pytest tests/unit/test_hardware.py -v    # 4 tests — GPU profiling
uv run pytest tests/unit/test_pipeline.py -v    # 5 tests — layer allocation
uv run pytest tests/unit/test_scheduler.py -v   # 4 tests — redundancy racing
```

## Integration tests (requires 2 nodes, GPU optional)

```bash
uv run pytest tests/integration/ -v --timeout=60
```

## Linting

```bash
uv run ruff check daemon/ tests/      # lint
uv run ruff format --check daemon/ tests/  # format check
```

## Type checking

```bash
uv run mypy daemon/ --ignore-missing-imports
```

## Coverage

```bash
uv run pytest tests/unit/ --cov=daemon --cov-report=term-missing
```

## Test status (Phase 1 Foundation — 2026-06-11)

| Module | Tests | Status |
|--------|-------|--------|
| config | 7 | ✓ passing |
| hardware | 4 | ✓ passing |
| pipeline | 5 | ✓ passing |
| scheduler | 4 | ✓ passing |
| integration | 0 | pending (Phase 1 Core) |
