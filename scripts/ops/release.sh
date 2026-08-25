#!/usr/bin/env bash
# Build the release artefacts students actually download.
#
#   ./scripts/ops/release.sh              # build into dist/
#   ./scripts/ops/release.sh v0.1.0       # build, then print the publish command
#
# Publishing is deliberately not automated. It is the one step here that is
# visible to other people, and it should be a decision someone makes rather than
# something a build script did.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

VERSION="${1:-}"
DIST="dist"
TARGET="x86_64-unknown-linux-gnu"
ASSET="dscp-worker-x86_64-unknown-linux"

# Statically linked, on purpose. A dynamically linked binary built here needs
# the glibc it was built against, and this machine has 2.44, which is newer than
# essentially every laptop it would be handed to. Static costs about 1 MB and
# removes the entire question.
#
# It also creates one: static glibc loads its NSS modules with dlopen at
# runtime, so name resolution segfaults. That is why the worker resolves through
# hickory rather than through getaddrinfo. Verified by watching it core-dump
# before the fix and work after it.
export RUSTFLAGS="-C target-feature=+crt-static"

echo "==> building $TARGET (static)"
(cd worker && cargo build --release --target "$TARGET")

# Ask cargo where it put things rather than guessing. This repo's
# .cargo/config.toml redirects target-dir to an external drive to keep the
# system disk free, so every guess here was wrong and the script reported "no
# binary produced" immediately after a build that had just succeeded.
TARGET_DIR=$(cd worker && cargo metadata --format-version 1 --no-deps   | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
BIN="$TARGET_DIR/$TARGET/release/dscp-worker"
[ -f "$BIN" ] || { echo "cargo built nothing at $BIN" >&2; exit 1; }

# A dynamic binary would mean RUSTFLAGS did not take, and it would run perfectly
# on this machine and fail on every other one. Worth failing the build over.
LINKAGE=$(ldd "$BIN" 2>&1 || true)
if ! printf '%s' "$LINKAGE" | grep -q "statically linked"; then
  echo "refusing to ship a dynamically linked binary:" >&2
  printf '%s\n' "$LINKAGE" >&2
  exit 1
fi

mkdir -p "$DIST"
cp "$BIN" "$DIST/$ASSET"
chmod +x "$DIST/$ASSET"
cp scripts/install.sh "$DIST/install.sh"

(cd "$DIST" && sha256sum "$ASSET" install.sh > SHA256SUMS)

echo "==> $DIST"
ls -lh "$DIST"
echo
echo "    size    $(du -h "$DIST/$ASSET" | cut -f1)"
echo "    linkage $(ldd "$DIST/$ASSET" 2>&1 | head -1 | tr -d '\t')"

# Proof it runs at all before anyone downloads it. `doctor` touches storage,
# the GPU and the runtime, which is most of what could be wrong with a build.
echo "==> smoke test"
DSCP_HOME="$(mktemp -d)" "$DIST/$ASSET" doctor | sed 's/^/    /' || true

if [ -n "$VERSION" ]; then
  cat <<NEXT

Ready. To publish, run this yourself:

  gh release create $VERSION $DIST/$ASSET $DIST/SHA256SUMS \\
     --repo ToniBirat7/shareable_gpu_compute \\
     --title "$VERSION" --notes "dscp-worker $VERSION"

Then a student installs with:

  curl -fsSL https://raw.githubusercontent.com/ToniBirat7/shareable_gpu_compute/master/scripts/install.sh | sh
NEXT
fi
