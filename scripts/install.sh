#!/bin/sh
# Install dscp-worker on a machine that is going to lend its GPU.
#
#   curl -fsSL https://github.com/ToniBirat7/dscp/releases/latest/download/install.sh | sh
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
#   DSCP_HOME=~/.dscp     where models, runtime and adapters live. Unset on a
#                         machine with no ~/.dscp yet, the folder is chosen:
#                         asked for at a terminal, and otherwise the internal
#                         disk with the most room (see "where things are kept")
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

REPO="ToniBirat7/dscp"
BIN_DIR="${DSCP_BIN:-$HOME/.local/bin}"
home_given="${DSCP_HOME:-}"
DSCP_HOME="${DSCP_HOME:-$HOME/.dscp}"

say()  { printf '%s\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

# ── what this machine is ─────────────────────────────────────────────────────
os=$(uname -s)
arch=$(uname -m)

# D40: Linux and macOS here, Windows through install.ps1; x86_64 and Arm.
# A Mac lends no GPU (no NVIDIA card) and still holds a pool, runs the app
# and chats, so it installs like any other machine.
case "$os" in
  Linux) system="unknown-linux" ;;
  Darwin) system="apple-darwin" ;;
  MINGW*|MSYS*|CYGWIN*)
    die "on Windows, install from PowerShell instead:
       irm https://github.com/$REPO/releases/latest/download/install.ps1 | iex" ;;
  *) die "unsupported OS: $os (Linux, macOS and Windows are built)" ;;
esac

case "$arch" in
  x86_64|amd64) arch="x86_64" ;;
  aarch64|arm64) arch="aarch64" ;;
  *) die "unsupported architecture: $arch (x86_64 and aarch64 are built)" ;;
esac
# A terminal under Rosetta says x86_64 on an Apple Silicon Mac; the native
# build is the one to install.
if [ "$os" = Darwin ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" = 1 ]; then
  arch="aarch64"
fi

asset="dscp-worker-$arch-$system"

# ── where things are kept ────────────────────────────────────────────────────
# Models, datasets and the runtime are tens of gigabytes, and the disk a home
# folder is on is often the smallest one in the machine. So a machine that has
# no ~/.dscp yet is given its root here, once (D37, D38): asked at a terminal,
# and with nobody to ask, the internal disk with the most room.
#
# The program always looks in ~/.dscp. A root somewhere else is that folder
# with ~/.dscp as a link to it, which is exactly what `dscp storage move`
# leaves behind, so nothing else has to know which was chosen.
#
# Never a USB disk: unplugging one stops a job and the program with it. And
# never a disk that cannot hold a link, because the runtime is made of them.
# Never the disk another system is installed on either: on a machine that also
# boots Windows that one is often the roomiest, and filling it is somebody
# else's operating system running out of space. Told by the folder and not by
# the filesystem, because a data disk shared with Windows is NTFS too.
link="$HOME/.dscp"
root=""

free_kb() { df -Pk "$1" 2>/dev/null | awk 'NR==2 {print $4}'; }
gb()      { awk -v kb="${1:-0}" 'BEGIN {printf "%.1f GB", kb / 1048576}'; }
# /proc/mounts writes a space in a mount point as \040.
unescape() { printf '%b' "$(printf '%s' "$1" | sed 's/\\\([0-7][0-7][0-7]\)/\\0\1/g')"; }
on_usb() {
  case "$(readlink -f "/sys/class/block/$(basename "$(readlink -f "$1")")" 2>/dev/null)" in
    */usb*) return 0 ;;
  esac
  return 1
}
holds_links() {
  probe="$1/.dscp-probe-$$"
  ln -s probe "$probe" 2>/dev/null || return 1
  rm -f "$probe"
}

# One line per place the root could go: free kilobytes, a tab, the folder.
# The home folder's own disk first, so it wins a tie.
roots() {
  tab=$(printf '\t')
  mounted | while IFS="$tab" read -r kb at; do
    # A /tmp of its own is a disk, often a roomy one, and emptied at boot.
    case "$at" in /tmp/dscp|/var/tmp/dscp) continue ;; esac
    [ -d "$(dirname "$at")/Windows/System32" ] || printf '%s\t%s\n' "$kb" "$at"
  done
}
mounted() {
  # DSCP_ROOTS is for tests/integration/test_install.sh, which cannot offer
  # this machine's real disks to an install it is only rehearsing.
  if [ -n "${DSCP_ROOTS:-}" ]; then printf '%s\n' "$DSCP_ROOTS"; return; fi
  printf '%s\t%s\n' "$(free_kb "$HOME")" "$link"
  seen=" $(df -P "$HOME" 2>/dev/null | awk 'NR==2 {print $1}') "
  [ -r /proc/mounts ] || return 0
  while read -r dev point _; do
    case "$dev" in /dev/*) ;; *) continue ;; esac
    case "$seen" in *" $dev "*) continue ;; esac
    seen="$seen$dev "
    point=$(unescape "$point")
    on_usb "$dev" && continue
    holds_links "$point" || continue
    printf '%s\t%s\n' "$(free_kb "$point")" "$point/dscp"
  done < /proc/mounts
}

choose_root() {
  list=$(roots)
  count=$(printf '%s\n' "$list" | wc -l)
  [ "$count" -gt 1 ] || return 0
  best=$(printf '%s\n' "$list" | awk -F'\t' '$1 + 0 > most {most = $1 + 0; n = NR} END {print n ? n : 1}')
  pick="$best"
  # A terminal to ask on, and somebody watching it: `curl | sh` has the pipe on
  # stdin, so the question goes to the terminal itself.
  if [ -t 1 ] && (: < /dev/tty) 2>/dev/null; then
    say "==> where should DSCP keep its models, datasets and runtime?"
    printf '%s\n' "$list" | awk -F'\t' -v best="$best" '{
      printf "      %d) %-44s %6.1f GB free%s\n", NR, $2, $1 / 1048576, (NR == best ? "   <- most room" : "")
    }'
    while :; do
      printf '    a number, or a full path [%s]: ' "$best"
      read -r answer < /dev/tty || answer=""
      case "$answer" in
        "") break ;;
        /*) root="$answer"; return 0 ;;
        *[!0-9]*) ;;
        *) if [ "$answer" -ge 1 ] && [ "$answer" -le "$count" ]; then pick="$answer"; break; fi ;;
      esac
      say "    that is neither one of the numbers nor a path starting with /"
    done
  fi
  root=$(printf '%s\n' "$list" | sed -n "${pick}p" | cut -f2-)
  [ "$root" != "$link" ] || root=""
}

if [ -z "$home_given" ] && [ ! -e "$link" ] && [ ! -L "$link" ]; then
  choose_root
fi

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
  # "latest" through the download redirect rather than the API, which allows
  # 60 requests an hour per address: a lab behind one NAT installs more.
  version="${DSCP_VERSION:-}"
  if [ -n "$version" ]; then
    base="https://github.com/$REPO/releases/download/$version"
  else
    base="https://github.com/$REPO/releases/latest/download"
  fi
  say "==> downloading $asset ${version:-(latest)}"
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

# Ed25519 per RFC 8032 section 6, its reference code nearly verbatim, for an
# openssl older than 3 (Ubuntu 20.04, Debian 11, RHEL 8), which cannot verify
# it. The same embedded key, so a machine with an old openssl is not left with
# DSCP_INSECURE=1 as its only way in. Exit 0 good, 1 bad, anything else could
# not check.
ed25519_verify() {  # <public key PEM> <message> <signature>
  # -I: with the check on stdin, Python puts the current folder first on its
  # path, and a hashlib.py planted in a shared folder the installer is run
  # from answered for the signature (release review, 2026-11-08).
  "$py" -I - "$@" <<'PY'
import base64, hashlib, sys
p = 2**255 - 19
q = 2**252 + 27742317777372353535851937790883648493
def inv(x): return pow(x, p - 2, p)
d = -121665 * inv(121666) % p
sqrt_m1 = pow(2, (p - 1) // 4, p)
def add(P, Q):
    A, B = (P[1] - P[0]) * (Q[1] - Q[0]) % p, (P[1] + P[0]) * (Q[1] + Q[0]) % p
    C, D = 2 * P[3] * Q[3] * d % p, 2 * P[2] * Q[2] % p
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F, G * H, F * G, E * H)
def mul(s, P):
    Q = (0, 1, 1, 0)
    while s > 0:
        if s & 1: Q = add(Q, P)
        P = add(P, P)
        s >>= 1
    return Q
def equal(P, Q):
    return (P[0] * Q[2] - Q[0] * P[2]) % p == 0 and (P[1] * Q[2] - Q[1] * P[2]) % p == 0
def recover_x(y, sign):
    if y >= p: return None
    x2 = (y * y - 1) * inv(d * y * y + 1)
    if x2 == 0: return None if sign else 0
    x = pow(x2, (p + 3) // 8, p)
    if (x * x - x2) % p != 0: x = x * sqrt_m1 % p
    if (x * x - x2) % p != 0: return None
    if (x & 1) != sign: x = p - x
    return x
def decompress(b):
    y = int.from_bytes(b, "little")
    sign, y = y >> 255, y & ((1 << 255) - 1)
    x = recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % p)
gy = 4 * inv(5) % p
G = (recover_x(gy, 0), gy, 1, recover_x(gy, 0) * gy % p)
pem = open(sys.argv[1]).read().split("-----")[2]
der = base64.b64decode("".join(pem.split()))
if len(der) != 44 or der[:12] != bytes.fromhex("302a300506032b6570032100"): sys.exit(3)
public, msg, sig = der[12:], open(sys.argv[2], "rb").read(), open(sys.argv[3], "rb").read()
A, R = decompress(public), decompress(sig[:32]) if len(sig) == 64 else None
if A is None or R is None: sys.exit(1)
s = int.from_bytes(sig[32:], "little")
if s >= q: sys.exit(1)
h = int.from_bytes(hashlib.sha512(sig[:32] + public + msg).digest(), "little") % q
sys.exit(0 if equal(mul(s, G), add(R, mul(h, A))) else 1)
PY
}

bad_signature() {
  # Deliberately not routed through `refuse`. Every other failure here is
  # something absent; this one is something present and wrong, and it is the
  # only case where DSCP_INSECURE=1 is precisely the wrong response.
  die "SIGNATURE VERIFICATION FAILED for SHA256SUMS.

       This is not a slow network or a truncated download. Either this release
       was signed by a different key than the one this installer carries, or
       the release assets have been altered. Nothing has been installed.

       Report it before retrying."
}

# -rawin is how openssl verifies Ed25519, which has no separate pre-hash step,
# and it arrived in 3.0. Checked by version rather than by reading the error
# text, so that a genuine bad signature is unambiguous instead of being one
# string match away from "old openssl, carry on".
#
# OpenSSL by name: macOS's openssl is LibreSSL, which says 3.x and cannot
# verify Ed25519, so a good signature would read as a bad one. Homebrew's
# OpenSSL 3 is used where a Mac has it.
ossl=""
for c in openssl /opt/homebrew/opt/openssl@3/bin/openssl /usr/local/opt/openssl@3/bin/openssl; do
  said=$("$c" version 2>/dev/null || true)
  case "$said" in
    "OpenSSL "[3-9]*) ossl="$c"; break ;;
  esac
done
new_openssl() { [ -n "$ossl" ]; }
# RHEL 8 keeps its Python at platform-python, with no python3 on the PATH.
py=$(command -v python3 2>/dev/null || true)
[ -n "$py" ] || [ ! -x /usr/libexec/platform-python ] || py=/usr/libexec/platform-python
# On a Mac without the developer tools, /usr/bin/python3 is a stub that opens
# a dialog to install them, not a Python.
if [ "$os" = Darwin ] && [ "$py" = /usr/bin/python3 ] && ! xcode-select -p >/dev/null 2>&1; then
  py=""
fi

if [ -f "$tmp/SHA256SUMS" ] && [ -n "$PUBKEY" ]; then
  printf '%s\n' "$PUBKEY" > "$tmp/release-key.pub"
  if [ ! -f "$tmp/SHA256SUMS.sig" ]; then
    refuse "this release is not signed (no SHA256SUMS.sig). Releases published
       before signing existed, v0.1.0 among them, are in this state."
  elif new_openssl; then
    if "$ossl" pkeyutl -verify -pubin -inkey "$tmp/release-key.pub" -rawin \
         -in "$tmp/SHA256SUMS" -sigfile "$tmp/SHA256SUMS.sig" >/dev/null 2>&1; then
      say "    signature ok"
    else
      bad_signature
    fi
  elif [ -n "$py" ]; then
    rc=0
    ed25519_verify "$tmp/release-key.pub" "$tmp/SHA256SUMS" "$tmp/SHA256SUMS.sig" || rc=$?
    case $rc in
      0) say "    signature ok (checked with python, this openssl is older than 3)" ;;
      1) bad_signature ;;
      *) refuse "the signature could not be checked: no openssl 3, and $py failed" ;;
    esac
  else
    if [ "$os" = Darwin ]; then
      refuse "the signature cannot be checked: that needs Python (xcode-select --install
       adds it) or OpenSSL 3 (brew install openssl@3), and this Mac has neither."
    fi
    refuse "the signature cannot be checked: that needs openssl 3.0 or newer, or
       python3, and this machine has neither.
       $(openssl version 2>/dev/null || echo 'openssl: not installed')"
  fi
elif [ -z "$PUBKEY" ]; then
  refuse "this installer has no release key compiled in
       (run ./scripts/ops/release.sh keygen)"
fi

# macOS has shasum and no sha256sum.
digest() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | awk '{print $1}'
}
if [ -f "$tmp/SHA256SUMS" ] && { command -v sha256sum || command -v shasum; } >/dev/null 2>&1; then
  want=$(grep " $asset\$" "$tmp/SHA256SUMS" | awk '{print $1}' | head -1)
  got=$(digest "$tmp/$asset")
  [ -n "$want" ] || die "SHA256SUMS has no entry for $asset"
  [ "$want" = "$got" ] || die "checksum mismatch: expected $want, got $got"
  say "    checksum ok"
else
  refuse "no checksum available; the binary was NOT verified"
fi

# ── install ──────────────────────────────────────────────────────────────────
if [ -n "$root" ]; then
  # Made for this user alone, and never one somebody else made or anyone may
  # write to: on a lab's shared disk, its owner would own this user's binary,
  # runtime and private datasets (release review, 2026-11-08).
  if [ -e "$root" ]; then
    [ -O "$root" ] && [ -z "$(find "$root" -prune -perm -0002 -print)" ] || die "$root already exists and is not yours alone (another user owns it, or anyone may write to it).
       Choose another place, or remove it first."
  else
    mkdir -p "$(dirname "$root")" && mkdir -m 700 "$root" || die "cannot create $root"
  fi
  ln -s "$root" "$link" || die "cannot link $link to $root"
fi
chmod +x "$tmp/$asset"
# Run before anything is put in place: a signed binary for the wrong target,
# or one this machine's loader refuses, must not replace the one that works.
ran=$("$tmp/$asset" version 2>&1) || die "the downloaded binary does not run on this machine:
       $ran
       Nothing has been installed."
mkdir -p "$BIN_DIR" "$DSCP_HOME"
# Staged beside the binary and renamed over it: /tmp is often another
# filesystem, so a plain mv is a copy, and an agent running from this binary
# (`upgrade` says to re-run the installer) could start a half-written one.
staged="$BIN_DIR/.dscp-worker.new"
trap 'rm -rf "$tmp"; rm -f "$staged"' EXIT INT TERM
cp "$tmp/$asset" "$staged" || die "cannot write $staged"
mv -f "$staged" "$BIN_DIR/dscp-worker" || die "cannot replace $BIN_DIR/dscp-worker"
# `dscp` is the name (D36: the binary is the coordinator too, not only a
# worker). The file keeps its old name, because every unit, script and running
# `upgrade` already names it; the new name points at it.
ln -sf dscp-worker "$BIN_DIR/dscp"

say ""
say "    binary   $BIN_DIR/dscp  (also as dscp-worker), $ran"
if [ -n "$root" ]; then
  say "    home     $root  ($(gb "$(free_kb "$root")") free; $link points at it)"
  say "             to keep it somewhere else: dscp storage move <folder>"
else
  say "    home     $DSCP_HOME"
fi

# A Mac's shell is zsh, which reads ~/.zprofile and not ~/.profile.
profile="~/.profile"
[ "$os" = Darwin ] && profile="~/.zprofile"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) say ""
     say "    $BIN_DIR is not on your PATH. Add it:"
     say "      echo 'export PATH=\"\$PATH:$BIN_DIR\"' >> $profile"
     say "    and in this shell, before the commands below:"
     say "      export PATH=\"\$PATH:$BIN_DIR\"" ;;
esac

if [ "$os" = Darwin ]; then
  cat <<'MAC'

This Mac has no NVIDIA card, so it lends no GPU to a pool. It can:

  dscp service install --coordinator   hold a pool here, started at every login
  dscp coordinator link                sign your browser in as the pool's owner
  dscp coordinator invite              a link for each machine with an NVIDIA card

and chat with, and submit jobs to, any pool from its web page.
MAC
  exit 0
fi

cat <<'NEXT'

Next, in order:

To start a pool on this machine:

  dscp coordinator                      the orchestrator and its web page
  dscp service install --coordinator    keep it running across reboots
  dscp coordinator link                 sign your browser in as the pool's owner

To lend this machine's GPU to a pool somebody else started:

  dscp doctor            what this machine has, and whether it can run
  dscp provision         fetch the Python runtime and PyTorch (several GB)
  dscp join <link>       the link, or the code, from whoever runs the pool
  dscp service install   lend the GPU whenever you are logged in (or: dscp agent)

The pool's owner makes the link with: dscp coordinator invite
NEXT
