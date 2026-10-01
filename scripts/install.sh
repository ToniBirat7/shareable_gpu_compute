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
#   DSCP_INSECURE=1       install without verifying the signature. Needed only
#                         for a release published before signing existed, or on
#                         a machine whose openssl predates 3.0.
set -eu

# The release-signing public key, embedded rather than downloaded.
#
# The binary is verified against this; SHA256SUMS on its own is not a security
# control, because it is served from the same release as the binary it
# describes. This script is fetched over TLS from raw.githubusercontent.com,
# which is a different trust root from the release assets - that is the whole
# gain, and it is worth being precise that it is not unconditional trust: it is
# the assertion that GitHub's raw host and the release assets are not
# compromised at the same moment.
#
# Written by `./scripts/ops/release.sh keygen`. Do not edit by hand.
# ---8<--- release-key ---8<---
PUBKEY='-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEALnR/tkdqgEeKFwRYSVmiKUY6RQZLcoFhgcgQ9X/JHsU=
-----END PUBLIC KEY-----'
# ---8<--- end release-key ---8<---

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
  # `cp || true`: a missing sums or signature file is a state this script
  # reports below, not a reason for `set -e` to kill it here with no message.
  cp "$DSCP_DIST/SHA256SUMS" "$tmp/SHA256SUMS" 2>/dev/null || true
  cp "$DSCP_DIST/SHA256SUMS.sig" "$tmp/SHA256SUMS.sig" 2>/dev/null || true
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
  curl -fsSL "$base/SHA256SUMS.sig" -o "$tmp/SHA256SUMS.sig" 2>/dev/null || true
fi

# ── verify ───────────────────────────────────────────────────────────────────
# A binary that is about to be given a GPU and a network connection is worth
# checking, and it is worth checking in the right order:
#
#   1. the signature authenticates SHA256SUMS against a key that did not come
#      from the release,
#   2. SHA256SUMS then authenticates the binary by digest.
#
# Doing only step 2 checks a file against a description of it written by
# whoever supplied the file. Doing step 1 first is what makes step 2 mean
# something.
#
# Anything that stops either step from running refuses the install. This used
# to print "the binary was NOT verified" and carry on, which is a warning
# nobody reads on a pipe into `sh`.
insecure="${DSCP_INSECURE:-}"
refuse() {
  [ -n "$insecure" ] || die "$1

       This is refused rather than warned about, because the alternative is a
       line of output nobody sees in a curl-into-sh install. To install anyway,
       having decided the risk is acceptable:

         DSCP_INSECURE=1 ... | sh"
  say "    !! $1"
  say "    !! installing anyway because DSCP_INSECURE is set"
}

[ -f "$tmp/SHA256SUMS" ] || refuse "this release has no SHA256SUMS"

if [ -f "$tmp/SHA256SUMS" ] && [ -n "$PUBKEY" ]; then
  if [ ! -f "$tmp/SHA256SUMS.sig" ]; then
    refuse "this release is not signed (no SHA256SUMS.sig). Releases published
       before signing existed, v0.1.0 among them, are in this state."
  elif ! command -v openssl >/dev/null 2>&1; then
    refuse "openssl is not installed, so the signature cannot be checked."
  elif [ "$(openssl version | awk '{print $2}' | cut -d. -f1)" -lt 3 ] 2>/dev/null; then
    # -rawin is how openssl verifies Ed25519, which has no separate pre-hash
    # step, and it arrived in 3.0. Checked by version rather than by reading
    # the error text, so that a genuine bad signature below is unambiguous
    # instead of being one string match away from "old openssl, carry on".
    refuse "this openssl cannot verify Ed25519 (needs 3.0 or newer):
       $(openssl version)"
  else
    printf '%s\n' "$PUBKEY" > "$tmp/release-key.pub"
    if openssl pkeyutl -verify -pubin -inkey "$tmp/release-key.pub" -rawin \
         -in "$tmp/SHA256SUMS" -sigfile "$tmp/SHA256SUMS.sig" >/dev/null 2>&1; then
      say "    signature ok"
    else
      # Deliberately not routed through `refuse`. Every other failure here is
      # something absent; this one is something present and wrong, and it is
      # the only case where DSCP_INSECURE=1 is precisely the wrong response.
      die "SIGNATURE VERIFICATION FAILED for SHA256SUMS.

       This is not a slow network or a truncated download. Either this release
       was signed by a different key than the one this installer carries, or
       the release assets have been altered. Nothing has been installed.

       Report it before retrying."
    fi
  fi
elif [ -z "$PUBKEY" ]; then
  refuse "this installer has no release key compiled in
       (run ./scripts/ops/release.sh keygen)"
fi

if [ -f "$tmp/SHA256SUMS" ] && command -v sha256sum >/dev/null 2>&1; then
  want=$(grep " $asset\$" "$tmp/SHA256SUMS" | awk '{print $1}' | head -1)
  got=$(sha256sum "$tmp/$asset" | awk '{print $1}')
  [ -n "$want" ] || die "SHA256SUMS has no entry for $asset"
  [ "$want" = "$got" ] || die "checksum mismatch: expected $want, got $got"
  say "    checksum ok"
else
  refuse "no checksum available; the binary was NOT verified"
fi

# ── install ──────────────────────────────────────────────────────────────────
mkdir -p "$BIN_DIR" "$DSCP_HOME"
chmod +x "$tmp/$asset"
mv "$tmp/$asset" "$BIN_DIR/dscp-worker"
# `dscp` is the name (D36: the binary is the coordinator too, not only a
# worker). The file keeps its old name, because every unit, script and running
# `upgrade` already names it; the new name points at it.
ln -sf dscp-worker "$BIN_DIR/dscp"

say ""
say "    binary   $BIN_DIR/dscp  (also as dscp-worker)"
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

To start a pool on this machine:

  dscp coordinator                      the orchestrator and its web page
  dscp service install --coordinator    keep it running across reboots
  dscp coordinator link                 sign your browser in as the pool's owner

To lend this machine's GPU to a pool somebody else started:

  dscp doctor      what this machine has, and whether it can run
  dscp provision   fetch the Python runtime and PyTorch (several GB)
  DSCP_ORCHESTRATOR=http://the-coordinator:47615 \
  DSCP_TIER=2 dscp agent

Tier 2 is the default and is right for a laptop. Tier 1 is for departmental
machines that are always on, and a job is sized against those alone (D16), so
declaring it on a laptop makes the pool promise capacity that goes home at five.
NEXT
