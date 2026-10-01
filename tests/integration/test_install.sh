#!/usr/bin/env bash
# What `install.sh` does with a release it should not install (#28).
#
#   ./tests/integration/test_install.sh
#
# Written as the attack rather than as the feature. The interesting case is the
# third one: an attacker who can replace the binary on a release page can
# replace `SHA256SUMS` in the same breath, so a checksum served from there
# authenticates nothing. Only the signature, against a key that arrived by
# another route, notices.
#
# No cargo build and no access to the real signing key: a throwaway keypair is
# generated and embedded into a *copy* of the installer through the same
# `embed_key.py` that `release.sh keygen` uses, and the "binary" is a text file.
# None of the branches under test care what the asset actually is, and a release
# build here would put four minutes between a change and knowing it was wrong.
#
# The one thing that does need the real key - that the installer's embedded copy
# matches `scripts/release-key.pub` - is the first check below.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ASSET="dscp-worker-x86_64-unknown-linux"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
PASS=0
FAIL=0

ok()   { PASS=$((PASS + 1)); printf '  ok    %s\n' "$1"; }
bad()  { FAIL=$((FAIL + 1)); printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '%s\n' "$2"; }

# ── the committed key and the committed installer are the same key ───────────
# These are written together by keygen and can only drift by hand, but the
# symptom of that drift is every install failing against every release, so it is
# worth one line here.
if [ "$(python3 scripts/ops/embed_key.py --show scripts/install.sh)" \
     = "$(cat scripts/release-key.pub)" ]; then
  ok "install.sh carries the same key as scripts/release-key.pub"
else
  bad "install.sh and scripts/release-key.pub disagree; re-run release.sh keygen"
fi

# ── a throwaway release, signed by a throwaway key ───────────────────────────
openssl genpkey -algorithm ed25519 -out "$WORK/sign.key" 2>/dev/null
openssl pkey -in "$WORK/sign.key" -pubout -out "$WORK/sign.pub" 2>/dev/null
cp scripts/install.sh "$WORK/install.sh"
python3 scripts/ops/embed_key.py "$WORK/sign.pub" "$WORK/install.sh"

mkdir -p "$WORK/good"
printf 'not really a binary\n' > "$WORK/good/$ASSET"
cp "$WORK/install.sh" "$WORK/good/install.sh"
( cd "$WORK/good" && sha256sum "$ASSET" install.sh > SHA256SUMS )
openssl pkeyutl -sign -inkey "$WORK/sign.key" -rawin \
  -in "$WORK/good/SHA256SUMS" -out "$WORK/good/SHA256SUMS.sig"

# run <label> <ok|die> <dist> [env assignments...]
run() {
  local label="$1" expect="$2" dist="$3"
  shift 3
  local out rc got
  out=$(env "$@" DSCP_DIST="$dist" DSCP_BIN="$WORK/bin" DSCP_HOME="$WORK/home" \
        sh "$WORK/install.sh" 2>&1)
  rc=$?
  got=ok
  [ $rc -ne 0 ] && got=die
  if [ "$got" = "$expect" ]; then
    ok "$label"
  else
    bad "$label (expected $expect, got $got)" "$out"
  fi
  rm -rf "$WORK/bin" "$WORK/home"
}

copy_of() { rm -rf "$WORK/$1"; cp -r "$WORK/good" "$WORK/$1"; }

run "a signed release installs" ok "$WORK/good"

# `dscp` is the name (D36); the file keeps the one every unit already uses.
env DSCP_DIST="$WORK/good" DSCP_BIN="$WORK/bin" DSCP_HOME="$WORK/home" sh "$WORK/install.sh" >/dev/null 2>&1
if [ "$(readlink "$WORK/bin/dscp")" = dscp-worker ] && [ -f "$WORK/bin/dscp-worker" ]; then
  ok "it is installed as dscp, with dscp-worker still there"
else
  bad "no dscp alias beside dscp-worker" "$(ls -la "$WORK/bin" 2>&1)"
fi
rm -rf "$WORK/bin" "$WORK/home"

# The attack a bare checksum cannot see: both files replaced together.
copy_of evil
printf 'malware\n' > "$WORK/evil/$ASSET"
( cd "$WORK/evil" && sha256sum "$ASSET" install.sh > SHA256SUMS )
run "a swapped binary AND a swapped SHA256SUMS is refused" die "$WORK/evil"
# The one case where DSCP_INSECURE must not help: this is not something absent,
# it is something present and wrong.
run "  ...and DSCP_INSECURE does not override that" die "$WORK/evil" DSCP_INSECURE=1

# Only the asset altered, leaving a signature that still verifies. The digest
# is what catches this, which is why both checks exist rather than one.
copy_of corrupt
printf 'malware\n' > "$WORK/corrupt/$ASSET"
run "a swapped binary under a good signature is refused" die "$WORK/corrupt"

# Somebody else's key. The signature is well-formed and verifies against a key -
# just not this installer's.
copy_of foreign
openssl genpkey -algorithm ed25519 -out "$WORK/other.key" 2>/dev/null
openssl pkeyutl -sign -inkey "$WORK/other.key" -rawin \
  -in "$WORK/foreign/SHA256SUMS" -out "$WORK/foreign/SHA256SUMS.sig"
run "a release signed by an untrusted key is refused" die "$WORK/foreign"

# v0.1.0 is in exactly this state, which is why the override exists at all.
copy_of unsigned
rm "$WORK/unsigned/SHA256SUMS.sig"
run "an unsigned release is refused" die "$WORK/unsigned"
run "  ...but DSCP_INSECURE=1 installs it deliberately" ok "$WORK/unsigned" DSCP_INSECURE=1

copy_of bare
rm "$WORK/bare/SHA256SUMS" "$WORK/bare/SHA256SUMS.sig"
run "a release with no SHA256SUMS at all is refused" die "$WORK/bare"

printf '\n  %d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
