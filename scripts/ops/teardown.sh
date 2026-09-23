#!/usr/bin/env bash
# Remove everything DSCP put on this machine, and nothing else.
#
#   ./teardown.sh              # show what would go, delete nothing
#   ./teardown.sh --yes        # actually do it
#
# Everything this project writes lives under one root, which is the whole point
# of the layout: a machine lent to the pool should be returnable to exactly the
# state it was in. The root is DSCP_HOME, defaulting to ~/.dscp, and the only
# thing outside it is the binary itself.
#
# Dry run by default, and it prints sizes before it prints the command, because
# the thing being deleted is usually several gigabytes of downloaded weights
# that took an hour to fetch.
set -euo pipefail

HOME_DIR="${DSCP_HOME:-$HOME/.dscp}"
BIN="${DSCP_BIN:-$HOME/.local/bin}/dscp-worker"
GO="${1:-}"

say() { printf '%s\n' "$*"; }

say "=== dscp teardown ==="
say "  root   : $HOME_DIR"
say "  binary : $BIN"
say ""

if [ ! -d "$HOME_DIR" ] && [ ! -f "$BIN" ]; then
  say "Nothing to remove; this machine is already clean."
  exit 0
fi

if [ -d "$HOME_DIR" ]; then
  say "What is under the root:"
  # Depth 1, so the interesting directories are named individually and a
  # multi-gigabyte model cache is not hidden inside one total.
  du -sh "$HOME_DIR"/* 2>/dev/null | sed 's/^/    /' || say "    (empty)"
  say ""
  say "  total: $(du -sh "$HOME_DIR" 2>/dev/null | cut -f1)"
  say ""
fi

# Anything still running would come back to a home that is not there, which is a
# confusing way to find out. Named rather than killed: stopping someone's job is
# their decision.
if pgrep -x dscp-worker >/dev/null 2>&1; then
  say "WARNING: dscp-worker is running. Stop it first:"
  say "    pkill -x dscp-worker"
  say ""
fi

if [ "$GO" != "--yes" ]; then
  say "Dry run. Nothing was deleted. To go ahead:"
  say "    $0 --yes"
  exit 0
fi

[ -d "$HOME_DIR" ] && rm -rf "$HOME_DIR" && say "  removed $HOME_DIR"
[ -f "$BIN" ] && rm -f "$BIN" && say "  removed $BIN"
say ""
say "Done. Nothing of this project remains on this machine."
