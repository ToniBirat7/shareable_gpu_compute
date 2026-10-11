#!/usr/bin/env bash
# Build the lab-server image (ZERO_SETUP 4.14) from the static worker.
#
#   ./scripts/ops/image.sh [tag]            tag defaults to dscp-lab:<version>
#
# The binary is the release's shape: static, so the image needs no libc match.
# `DSCP_WORKER_STATIC=<file>` uses a binary you already have, which is how a
# release's own (signature-checked) file goes in rather than a local build.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TARGET=$(sed -n 's/^target-dir *= *"\(.*\)"/\1/p' worker/.cargo/config.toml)
HOST=$(rustc -vV | sed -n 's/^host: //p')
if [ -z "${DSCP_WORKER_STATIC:-}" ]; then
  (cd worker && RUSTFLAGS="-C target-feature=+crt-static" cargo build -q --release --target "$HOST")
fi
BIN="${DSCP_WORKER_STATIC:-$TARGET/$HOST/release/dscp-worker}"
VERSION=$(sed -n 's/^version *= *"\(.*\)"/\1/p' worker/Cargo.toml | head -1)
TAG="${1:-dscp-lab:$VERSION}"

CTX=$(mktemp -d)
trap 'rm -rf "${CTX:?}"' EXIT
cp "$BIN" "$CTX/dscp-worker"
docker build -q -t "$TAG" -f packaging/container/Dockerfile "$CTX" >/dev/null
echo "built $TAG"
