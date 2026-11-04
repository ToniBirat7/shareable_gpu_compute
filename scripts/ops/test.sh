#!/usr/bin/env bash
# Run the suite in the test container with every mount it needs.
#
# The image bakes the source at build time, so an unmounted run silently tests
# the last build and reports a false green. docs/ and scripts/ are mounted too
# because tests/unit/test_docs.py checks documentation integrity, and it fails
# rather than skips when they are absent, for the same reason.
#
#   ./scripts/ops/test.sh                                  # the whole suite
#   ./scripts/ops/test.sh uv run pytest tests/unit -q       # anything else
#   ./scripts/ops/test.sh --torch                          # with a CPU torch
#
# `--torch` swaps in an image carrying a CPU-only torch, which is what makes
# the trainer testable at all: it imports torch at module scope, so without one
# every test in tests/unit/test_trainer.py skips. The default image stays
# torch-free because the wheel is 175 MB against a 300 MB image and the fast
# loop is worth keeping fast. `scripts/ops/verify.sh` runs both.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

SERVICE=test
if [ "${1:-}" = "--torch" ]; then
  SERVICE=test-torch
  shift
fi

# Set the default as separate words. "${@:-a b c}" expands to one argument,
# which docker then looks for as a single executable name.
if [ $# -eq 0 ]; then
  set -- uv run pytest tests/ -q
fi

exec docker compose run --rm \
  -v "$(pwd)/daemon:/app/daemon:ro" \
  -v "$(pwd)/tests:/app/tests:ro" \
  -v "$(pwd)/worker:/app/worker:ro" \
  -v "$(pwd)/docs:/app/docs:ro" \
  -v "$(pwd)/scripts:/app/scripts:ro" \
  -v "$(pwd)/CLAUDE.md:/app/CLAUDE.md:ro" \
  -v "$(pwd)/README.md:/app/README.md:ro" \
  -v "$(pwd)/AGENTS.md:/app/AGENTS.md:ro" \
  -v "$(pwd)/Dockerfile:/app/Dockerfile:ro" \
  "$SERVICE" "$@"
