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
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Set the default as separate words. "${@:-a b c}" expands to one argument,
# which docker then looks for as a single executable name.
if [ $# -eq 0 ]; then
  set -- uv run pytest tests/ -q
fi

exec docker compose run --rm \
  -v "$(pwd)/daemon:/app/daemon:ro" \
  -v "$(pwd)/tests:/app/tests:ro" \
  -v "$(pwd)/docs:/app/docs:ro" \
  -v "$(pwd)/scripts:/app/scripts:ro" \
  -v "$(pwd)/CLAUDE.md:/app/CLAUDE.md:ro" \
  -v "$(pwd)/README.md:/app/README.md:ro" \
  -v "$(pwd)/AGENTS.md:/app/AGENTS.md:ro" \
  test "$@"
