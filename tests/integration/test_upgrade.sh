#!/usr/bin/env bash
# What `dscp-worker upgrade` does with a release it should not apply (#28).
#
#   ./tests/integration/test_upgrade.sh
#
# The installer's test covers the same ground for the shell script; this covers
# the binary, which is the half that matters after day one - a machine is
# installed once and upgraded for the rest of its life, and by then there is no
# curl-into-sh in the loop and no human reading the output.
#
# Served over HTTP from a scratch directory via DSCP_RELEASE_BASE rather than
# from GitHub. The repository is private, so an unauthenticated request for its
# releases gets a 404 and no assertion here could ever run against the real
# thing; a mirror is also the case a closed campus network actually needs.
#
# The releases are signed with the repository's real key when it is available,
# because that is what proves the binary's compiled-in key matches. Without the
# key this exercises only the refusal paths, which is still most of the value,
# and it says which mode it ran in.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ASSET="dscp-worker-x86_64-unknown-linux"
KEY="${DSCP_SIGNING_KEY:-$HOME/.dscp-signing/release.key}"
BIN="dist/$ASSET"
PASS=0
FAIL=0

ok()  { PASS=$((PASS + 1)); printf '  ok    %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '%s\n' "$2"; }

if [ ! -x "$BIN" ]; then
  echo "  skipped: no $BIN - run ./scripts/ops/release.sh first"
  exit 0
fi
for tool in openssl python3; do
  command -v "$tool" >/dev/null 2>&1 || { echo "  skipped: no $tool"; exit 0; }
done

WORK=$(mktemp -d)
SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; rm -rf "$WORK"; }
trap cleanup EXIT

# ── a mirror, served over real HTTP ──────────────────────────────────────────
mkdir -p "$WORK/mirror"
cp "$BIN" "$WORK/mirror/$ASSET"
# Something distinguishable, so "did it actually replace the binary" is a
# question with an answer rather than a comparison of two identical files.
printf '\n# upgraded build marker\n' >> "$WORK/mirror/$ASSET"
chmod +x "$WORK/mirror/$ASSET"
( cd "$WORK/mirror" && sha256sum "$ASSET" > SHA256SUMS )

SIGNED=no
if [ -f "$KEY" ]; then
  openssl pkeyutl -sign -inkey "$KEY" -rawin \
    -in "$WORK/mirror/SHA256SUMS" -out "$WORK/mirror/SHA256SUMS.sig" && SIGNED=yes
fi

PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
( cd "$WORK/mirror" && exec python3 -m http.server "$PORT" --bind 127.0.0.1 >/dev/null 2>&1 ) &
SERVER_PID=$!
for _ in $(seq 1 50); do
  curl -fsS "http://127.0.0.1:$PORT/SHA256SUMS" -o /dev/null 2>/dev/null && break
  sleep 0.1
done

# run <label> <ok|die> [expect-replaced]
run() {
  local label="$1" expect="$2" replaced="${3:-}"
  local out rc got
  rm -rf "$WORK/install"
  mkdir -p "$WORK/install"
  cp "$BIN" "$WORK/install/dscp-worker"
  # Its own home: an upgrade keeps the signed list it was installed by there.
  out=$(cd "$WORK/install" && DSCP_HOME="$WORK/home" DSCP_RELEASE_BASE="http://127.0.0.1:$PORT" \
        ./dscp-worker upgrade 2>&1)
  rc=$?
  got=ok
  [ $rc -ne 0 ] && got=die
  if [ "$got" != "$expect" ]; then
    bad "$label (expected $expect, got $got)" "$out"
    return
  fi
  # Nothing half-applied, whichever way it went: the issue is explicit that a
  # rejected download must not be left on disk next to the real binary.
  local litter
  litter=$(ls -a "$WORK/install" | grep -E '^\.(staging|old)-' || true)
  if [ -n "$litter" ]; then
    bad "$label left $litter behind"
    return
  fi
  if [ -n "$replaced" ]; then
    if grep -q "upgraded build marker" "$WORK/install/dscp-worker"; then
      [ "$replaced" = yes ] || { bad "$label replaced the binary and should not have"; return; }
    else
      [ "$replaced" = no ] || { bad "$label did not replace the binary"; return; }
    fi
    [ -x "$WORK/install/dscp-worker" ] || { bad "$label left it non-executable"; return; }
  fi
  ok "$label"
}

if [ "$SIGNED" = yes ]; then
  run "a signed release is applied" ok yes
else
  echo "  note: no key at $KEY, so the accept path is not covered here"
fi

mv "$WORK/mirror/SHA256SUMS.sig" "$WORK/good.sig" 2>/dev/null
run "an unsigned release is refused" die no
mv "$WORK/good.sig" "$WORK/mirror/SHA256SUMS.sig" 2>/dev/null

# A signature that verifies against some key, just not this binary's.
openssl genpkey -algorithm ed25519 -out "$WORK/other.key" 2>/dev/null
cp "$WORK/mirror/SHA256SUMS.sig" "$WORK/good.sig" 2>/dev/null
openssl pkeyutl -sign -inkey "$WORK/other.key" -rawin \
  -in "$WORK/mirror/SHA256SUMS" -out "$WORK/mirror/SHA256SUMS.sig"
run "a release signed by an untrusted key is refused" die no
cp "$WORK/good.sig" "$WORK/mirror/SHA256SUMS.sig" 2>/dev/null

# The asset altered under a signature that still covers the original digest.
cp "$WORK/mirror/$ASSET" "$WORK/good.bin"
printf 'malware\n' > "$WORK/mirror/$ASSET"
run "an altered asset under a good signature is refused" die no
cp "$WORK/good.bin" "$WORK/mirror/$ASSET"

# SHA256SUMS that does not mention the asset at all.
cp "$WORK/mirror/SHA256SUMS" "$WORK/good.sums"
printf 'aa11  something-else\n' > "$WORK/mirror/SHA256SUMS"
[ -f "$KEY" ] && openssl pkeyutl -sign -inkey "$KEY" -rawin \
  -in "$WORK/mirror/SHA256SUMS" -out "$WORK/mirror/SHA256SUMS.sig"
run "SHA256SUMS with no entry for this asset is refused" die no
cp "$WORK/good.sums" "$WORK/mirror/SHA256SUMS"

printf '\n  %d passed, %d failed (signing key %s)\n' "$PASS" "$FAIL" "$SIGNED"
[ "$FAIL" -eq 0 ]
