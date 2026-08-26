## What this changes, and why

<!-- The problem, then the change. If it fixes a bug, say how the bug was found:
     a failing test, or a real run. Most of the bugs in this project were found
     by running it, not by testing it, and that is worth recording. -->

## Evidence

<!-- Measurements beat assertions. If this touches memory, planning, or the
     wire, show numbers from a real run rather than a description of what
     should happen. -->

## Checklist

- [ ] `./scripts/ops/test.sh` passes (or `.venv/bin/python -m pytest tests/ -q` without Docker)
- [ ] `ruff check daemon/ tests/ scripts/` and `mypy daemon/` are clean
- [ ] If it contradicts `docs/DECISIONS.md`, the decision is updated in the same change
- [ ] If it changes behaviour someone operates, `docs/reference/` is updated
