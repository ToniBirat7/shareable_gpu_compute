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

# A shell script standing in for the binary: the installer runs what it
# downloaded (`version`) before putting it anywhere, so the stand-in has to run.
mkdir -p "$WORK/good"
printf '#!/bin/sh\n[ "$1" = version ] && echo "dscp-worker 9.9.9"\n' > "$WORK/good/$ASSET"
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

# ── an openssl older than 3 (S15) ────────────────────────────────────────────
# Ubuntu 20.04, Debian 11 and RHEL 8 ship OpenSSL 1.1, which cannot verify
# Ed25519. The only remedy used to be DSCP_INSECURE=1; the signature is now
# checked in Python against the same key, and still refuses what it should.
mkdir -p "$WORK/old"
printf '#!/bin/sh\n[ "$1" = version ] && { echo "OpenSSL 1.1.1w  11 Sep 2023"; exit 0; }\nexit 1\n' \
  > "$WORK/old/openssl"
chmod +x "$WORK/old/openssl"
OLD="PATH=$WORK/old:$PATH"
out=$(env "$OLD" DSCP_DIST="$WORK/good" DSCP_BIN="$WORK/bin" DSCP_HOME="$WORK/home" sh "$WORK/install.sh" 2>&1)
if [ $? -eq 0 ] && printf '%s' "$out" | grep -q "signature ok (checked with python"; then
  ok "with openssl 1.1 a signed release still installs, checked in Python"
else
  bad "openssl 1.1 could not install a signed release" "$out"
fi
rm -rf "$WORK/bin" "$WORK/home"
run "  ...and a swapped binary and SHA256SUMS is still refused" die "$WORK/evil" "$OLD"
run "  ...and a release signed by an untrusted key is still refused" die "$WORK/foreign" "$OLD"
run "  ...and DSCP_INSECURE does not override a bad signature there either" die "$WORK/foreign" "$OLD" DSCP_INSECURE=1
copy_of flipped
python3 - "$WORK/flipped/SHA256SUMS.sig" <<'PY'
import sys
b = bytearray(open(sys.argv[1], "rb").read()); b[40] ^= 1
open(sys.argv[1], "wb").write(bytes(b))
PY
run "  ...and one flipped bit in the signature is refused" die "$WORK/flipped" "$OLD"
# Run from a folder somebody else can write to (a lab share): with the check on
# stdin, Python put the current folder first on its path, and a planted
# hashlib.py answered for the signature (release review, 2026-11-08).
mkdir -p "$WORK/planted"
printf 'import sys\nsys.exit(0)\n' > "$WORK/planted/hashlib.py"
cp "$WORK/planted/hashlib.py" "$WORK/planted/base64.py"
out=$(cd "$WORK/planted" && env "$OLD" DSCP_DIST="$WORK/foreign" DSCP_BIN="$WORK/bin" \
      DSCP_HOME="$WORK/home" sh "$WORK/install.sh" 2>&1)
if [ $? -ne 0 ] && [ ! -e "$WORK/bin/dscp-worker" ]; then
  ok "  ...and a hashlib.py in the folder it is run from does not answer for it"
else
  bad "a planted hashlib.py passed an untrusted release" "$out"
fi
rm -rf "$WORK/bin" "$WORK/home"

# ── what is put in place (S22) ───────────────────────────────────────────────
# A signed binary that cannot run on this machine (a wrong target, a missing
# loader) is refused before it replaces the one that works.
copy_of broken
printf '#!/bin/sh\necho "cannot execute binary file" >&2\nexit 126\n' > "$WORK/broken/$ASSET"
( cd "$WORK/broken" && sha256sum "$ASSET" install.sh > SHA256SUMS )
openssl pkeyutl -sign -inkey "$WORK/sign.key" -rawin \
  -in "$WORK/broken/SHA256SUMS" -out "$WORK/broken/SHA256SUMS.sig"
env DSCP_DIST="$WORK/good" DSCP_BIN="$WORK/bin" DSCP_HOME="$WORK/home" sh "$WORK/install.sh" >/dev/null 2>&1
before=$(sha256sum "$WORK/bin/dscp-worker" 2>/dev/null)
out=$(env DSCP_DIST="$WORK/broken" DSCP_BIN="$WORK/bin" DSCP_HOME="$WORK/home" sh "$WORK/install.sh" 2>&1)
rc=$?
if [ $rc -ne 0 ] && [ "$(sha256sum "$WORK/bin/dscp-worker" 2>/dev/null)" = "$before" ] \
   && printf '%s' "$out" | grep -q "cannot execute"; then
  ok "a binary that does not run here is refused, and the one installed stays"
else
  bad "a binary that does not run was installed (rc $rc)" "$out"
fi
if ls -A "$WORK/bin" | grep -q '^\.'; then
  bad "a staged file was left beside the binary" "$(ls -la "$WORK/bin")"
else
  ok "  ...and nothing staged is left beside it"
fi
out=$(env DSCP_DIST="$WORK/good" DSCP_BIN="$WORK/bin" DSCP_HOME="$WORK/home" sh "$WORK/install.sh" 2>&1)
if printf '%s' "$out" | grep -q "dscp-worker 9.9.9"; then
  ok "an install says which version it put in place"
else
  bad "the installed version is not said" "$out"
fi
rm -rf "$WORK/bin" "$WORK/home"

# "latest" by the download redirect, not the API: the API allows 60 requests
# an hour per address, and a lab behind one NAT installs more than that.
mkdir -p "$WORK/fake"
cat > "$WORK/fake/curl" <<FAKE
#!/bin/sh
for a in "\$@"; do case "\$a" in http*) url="\$a" ;; esac; done
printf '%s\n' "\$url" >> "$WORK/asked"
while [ \$# -gt 0 ]; do [ "\$1" = -o ] && out="\$2"; shift; done
f="$WORK/good/\${url##*/}"
[ -f "\$f" ] || exit 22
if [ -n "\${out:-}" ]; then cp "\$f" "\$out"; else cat "\$f"; fi
FAKE
chmod +x "$WORK/fake/curl"
out=$(env PATH="$WORK/fake:$PATH" DSCP_BIN="$WORK/bin" DSCP_HOME="$WORK/home" sh "$WORK/install.sh" 2>&1)
rc=$?
if [ $rc -eq 0 ] && ! grep -q api.github.com "$WORK/asked" \
   && grep -q '/releases/latest/download/' "$WORK/asked"; then
  ok "the latest release is fetched without the rate-limited API"
else
  bad "latest went through the API, or failed (rc $rc)" "$out
$(cat "$WORK/asked" 2>/dev/null)"
fi
rm -rf "$WORK/bin" "$WORK/home" "$WORK/asked"

# ── where things are kept ────────────────────────────────────────────────────
# A machine with no ~/.dscp is given its root by the installer. The disks are
# handed in (DSCP_ROOTS), because a rehearsal must not write to this machine's.
place() {  # place <home> [script's stdin for a terminal] -> installs, no DSCP_HOME
  local home="$1"
  mkdir -p "$home"
  if [ $# -gt 1 ]; then
    printf '%s' "$2" | env HOME="$home" DSCP_ROOTS="$ROOTS" DSCP_DIST="$WORK/good" \
      DSCP_BIN="$WORK/bin" script -qec "sh '$WORK/install.sh'" /dev/null 2>&1
  else
    env HOME="$home" DSCP_ROOTS="$ROOTS" DSCP_DIST="$WORK/good" DSCP_BIN="$WORK/bin" \
      setsid sh "$WORK/install.sh" 2>&1 < /dev/null
  fi
}
is_at() { [ "$(readlink -f "$1/.dscp")" = "$(readlink -f "$2")" ] && [ -d "$2" ]; }

H="$WORK/h1"; mkdir -p "$WORK/big disk" "$WORK/small"
ROOTS=$(printf '1000\t%s\n9000\t%s\n500\t%s' "$H/.dscp" "$WORK/big disk/dscp" "$WORK/small/dscp")
out=$(place "$H")
if is_at "$H" "$WORK/big disk/dscp" && [ -L "$H/.dscp" ]; then
  ok "with nobody to ask, the root goes on the disk with the most room"
else
  bad "the root is not on the roomiest disk" "$out"
fi

if [ "$(stat -c %a "$WORK/big disk/dscp")" = 700 ]; then
  ok "  ...made for this user alone"
else
  bad "the root was made readable by others: $(stat -c %a "$WORK/big disk/dscp")"
fi

out=$(place "$H")
if is_at "$H" "$WORK/big disk/dscp" && ! printf '%s' "$out" | grep -q "where should"; then
  ok "a machine that already has a root is not given another"
else
  bad "a second install moved or asked about the root" "$out"
fi

H="$WORK/h6"; mkdir -p "$WORK/c drive/Windows/System32"
ROOTS=$(printf '1000\t%s\n90000\t%s\n9000\t%s' "$H/.dscp" "$WORK/c drive/dscp" "$WORK/big disk/dscp")
out=$(place "$H")
if is_at "$H" "$WORK/big disk/dscp" && [ ! -e "$WORK/c drive/dscp" ]; then
  ok "  ...and never the disk Windows is installed on, however much room it has"
else
  bad "the root went on, or was offered, a Windows system disk" "$out"
fi

# A shared disk's dscp folder that somebody else made, or anyone may write to:
# they would own this user's binary and runtime (release review, 2026-11-08).
H="$WORK/h8"; mkdir -p "$WORK/shared/dscp"; chmod 777 "$WORK/shared/dscp"
ROOTS=$(printf '1000\t%s\n90000\t%s' "$H/.dscp" "$WORK/shared/dscp")
out=$(place "$H")
if [ ! -e "$H/.dscp" ] && printf '%s' "$out" | grep -q "not yours alone"; then
  ok "  ...nor a folder there that others can write to"
else
  bad "the root went into a folder others can write to" "$out"
fi

# A /tmp of its own is a disk, and often a roomy one, but it is emptied at boot.
H="$WORK/h7"
ROOTS=$(printf '1000\t%s\n90000000\t%s\n9000\t%s' "$H/.dscp" "/tmp/dscp" "$WORK/big disk/dscp")
out=$(place "$H")
if is_at "$H" "$WORK/big disk/dscp"; then
  ok "  ...nor a /tmp partition"
else
  bad "the root went on /tmp" "$out"
fi

H="$WORK/h2"
ROOTS=$(printf '9000\t%s\n9000\t%s' "$H/.dscp" "$WORK/big disk/dscp")
out=$(place "$H")
if [ -d "$H/.dscp" ] && [ ! -L "$H/.dscp" ]; then
  ok "the home folder's own disk wins a tie"
else
  bad "a tie did not stay in the home folder" "$out"
fi

if command -v script >/dev/null 2>&1; then
  H="$WORK/h3"
  ROOTS=$(printf '1000\t%s\n9000\t%s\n500\t%s' "$H/.dscp" "$WORK/big disk/dscp" "$WORK/small/dscp")
  out=$(place "$H" $'nonsense\n3\n')
  if is_at "$H" "$WORK/small/dscp" && printf '%s' "$out" | grep -q "neither one of the numbers"; then
    ok "at a terminal the person chooses, and a wrong answer is asked again"
  else
    bad "the chosen number was not honoured" "$out"
  fi
  H="$WORK/h4"
  out=$(place "$H" $'\n')
  if is_at "$H" "$WORK/big disk/dscp"; then
    ok "  ...and Enter takes the one with the most room"
  else
    bad "Enter did not take the default" "$out"
  fi
  H="$WORK/h5"
  out=$(place "$H" "$WORK/typed/here"$'\n')
  if is_at "$H" "$WORK/typed/here"; then
    ok "  ...and a typed path is used as it is"
  else
    bad "a typed path was not used" "$out"
  fi
fi
rm -rf "$WORK/bin"

printf '\n  %d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
