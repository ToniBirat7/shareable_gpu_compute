#!/usr/bin/env bash
# Put the static worker where Tauri bundles it from (bundle.externalBin), named
# with the target triple as Tauri requires. The installer then ships the worker
# and the app together, and the app finds it beside itself.
#
#   desktop/scripts/sidecar.sh            # build the static worker, then copy it
#   desktop/scripts/sidecar.sh --no-build # copy what was last built
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TARGET="$(rustc -vV | sed -n 's/^host: //p')"
if [ "${1:-}" != "--no-build" ]; then
  # Built from worker/ so its .cargo/config.toml applies (CLAUDE.md gotcha).
  (cd worker && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target "$TARGET")
fi
DIR="$(cd worker && cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
EXT=""; case "$TARGET" in *windows*) EXT=".exe";; esac
mkdir -p desktop/src-tauri/binaries
cp "$DIR/$TARGET/release/dscp-worker$EXT" "desktop/src-tauri/binaries/dscp-worker-$TARGET$EXT"
echo "sidecar: desktop/src-tauri/binaries/dscp-worker-$TARGET$EXT"
