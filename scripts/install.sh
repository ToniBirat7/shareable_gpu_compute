#!/bin/sh
# Install dscp-worker on a machine that is going to lend its GPU.
#
#   curl -fsSL https://raw.githubusercontent.com/ToniBirat7/shareable_gpu_compute/master/scripts/install.sh | sh
#
# What it does, in full: downloads one static binary, puts it in ~/.local/bin,
# and creates ~/.dscp. It does not touch anything else, does not need root, and
# does not start anything. Provisioning the Python runtime and joining an
# orchestrator are separate steps you run yourself, because both take minutes
# and both should be a decision rather than a side effect of an install.
#
# Overrides:
#   DSCP_VERSION=v0.1.0   a specific release instead of the latest
#   DSCP_BIN=~/bin        where to put the binary
#   DSCP_HOME=~/.dscp     where models, runtime and adapters live
#   DSCP_DIST=/mnt/share  install from a local directory instead of GitHub,
#                         for a lab with no internet or an imaged fleet
set -eu

REPO="ToniBirat7/shareable_gpu_compute"
BIN_DIR="${DSCP_BIN:-$HOME/.local/bin}"
DSCP_HOME="${DSCP_HOME:-$HOME/.dscp}"

say()  { printf '%s\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

# ── what this machine is ─────────────────────────────────────────────────────
os=$(uname -s)
arch=$(uname -m)

case "$os" in
  Linux) ;;
  Darwin)
    die "macOS is not supported yet. The worker is Nvidia-first by decision
       (D3); Apple Silicon is a v2 target. Nothing here would run on this
       machine, so this refuses rather than installing something inert." ;;
  *) die "unsupported OS: $os" ;;
esac

case "$arch" in
  x86_64|amd64) target="x86_64-unknown-linux" ;;
  *) die "unsupported architecture: $arch (only x86_64 is built today)" ;;
esac

asset="dscp-worker-$target"

# ── fetch ────────────────────────────────────────────────────────────────────
tmp=$(mktemp -d)
# Cleared on any exit, including a failed download, so a half-fetched binary is
# never left behind for someone to find and run.
trap 'rm -rf "$tmp"' EXIT INT TERM

if [ -n "${DSCP_DIST:-}" ]; then
  say "==> installing from $DSCP_DIST"
  [ -f "$DSCP_DIST/$asset" ] || die "no $asset in $DSCP_DIST"
  cp "$DSCP_DIST/$asset" "$tmp/$asset"
  [ -f "$DSCP_DIST/SHA256SUMS" ] && cp "$DSCP_DIST/SHA256SUMS" "$tmp/SHA256SUMS"
else
  command -v curl >/dev/null 2>&1 || die "curl is needed to download the release"
  version="${DSCP_VERSION:-}"
  if [ -z "$version" ]; then
    say "==> finding the latest release"
    version=$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
      | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -1)
    [ -n "$version" ] || die "could not work out the latest version; set DSCP_VERSION"
  fi
  base="https://github.com/$REPO/releases/download/$version"
  say "==> downloading $asset $version"
  curl -fsSL "$base/$asset" -o "$tmp/$asset" || die "download failed"
  curl -fsSL "$base/SHA256SUMS" -o "$tmp/SHA256SUMS" 2>/dev/null || true
fi

# ── verify ───────────────────────────────────────────────────────────────────
# A binary that is about to be given a GPU and a network connection is worth
# checking. Absence of the sums file is reported rather than passed over: "no
# checksum" and "checksum matched" are different states and should look it.
if [ -f "$tmp/SHA256SUMS" ] && command -v sha256sum >/dev/null 2>&1; then
  want=$(grep " $asset\$" "$tmp/SHA256SUMS" | awk '{print $1}' | head -1)
  got=$(sha256sum "$tmp/$asset" | awk '{print $1}')
  [ -n "$want" ] || die "SHA256SUMS has no entry for $asset"
  [ "$want" = "$got" ] || die "checksum mismatch: expected $want, got $got"
  say "    checksum ok"
else
  say "    no checksum available; the binary was NOT verified"
fi

# ── install ──────────────────────────────────────────────────────────────────
mkdir -p "$BIN_DIR" "$DSCP_HOME"
chmod +x "$tmp/$asset"
mv "$tmp/$asset" "$BIN_DIR/dscp-worker"

say ""
say "    binary   $BIN_DIR/dscp-worker"
say "    home     $DSCP_HOME"
"$BIN_DIR/dscp-worker" 2>&1 | head -0 || true

case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) say ""
     say "    $BIN_DIR is not on your PATH. Add it:"
     say "      echo 'export PATH=\"\$PATH:$BIN_DIR\"' >> ~/.profile" ;;
esac

cat <<'NEXT'

Next, in order:

  dscp-worker doctor      what this machine has, and whether it can run
  dscp-worker provision   fetch the Python runtime and PyTorch (several GB)
  DSCP_ORCHESTRATOR=http://your-orchestrator:8000 \
  DSCP_TIER=2 dscp-worker agent

Tier 2 is the default and is right for a laptop. Tier 1 is for departmental
machines that are always on, and a job is sized against those alone (D16), so
declaring it on a laptop makes the pool promise capacity that goes home at five.
NEXT
