#!/usr/bin/env bash
# Is there a secret anywhere in this repository's history? Run it before the
# repository is made public (Sprint S, ZERO_SETUP 4.14), and again after any
# history is rewritten.
#
#   ./scripts/ops/history_check.sh
#
# Two checks over every commit of every branch git holds here:
#  - gitleaks, pinned by digest, told in scripts/ops/gitleaks.{toml,ignore}
#    what was read and found not to be a secret;
#  - the release signing key's private half, looked for in every object, in
#    each form it could have been pasted as. Only on the machine that holds
#    that key, which is the one that signs releases.
# Neither prints what it finds: gitleaks redacts, and the key search names
# the objects, not their contents.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

VERSION=8.30.1
SHA256=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb
TARBALL="gitleaks_${VERSION}_linux_x64.tar.gz"
BIN="$(d="${DSCP_DATA:-/run/media/tonibirat/New Volume}"; [ -d "$d" ] && echo "$d/dscp/cache" || echo "${XDG_CACHE_HOME:-$HOME/.cache}")/dscp-gitleaks/$VERSION/gitleaks"
KEY="${DSCP_SIGNING_KEY:-$HOME/.dscp-signing/release.key}"
FAIL=0

if [ ! -x "$BIN" ]; then
  mkdir -p "$(dirname "$BIN")"
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  curl -fsSL -m 300 -o "$tmp/$TARBALL" \
    "https://github.com/gitleaks/gitleaks/releases/download/v$VERSION/$TARBALL"
  echo "$SHA256  $tmp/$TARBALL" | sha256sum -c --quiet -
  tar -xzf "$tmp/$TARBALL" -C "$tmp" gitleaks
  mv "$tmp/gitleaks" "$BIN"
fi

echo "── gitleaks $VERSION over $(git rev-list --all --count) commits ──"
"$BIN" git --no-banner --redact -v --log-opts="--all" \
  -c scripts/ops/gitleaks.toml -i scripts/ops/gitleaks.ignore . || FAIL=1

echo "── the release key's private half ──"
if [ ! -f "$KEY" ]; then
  echo "  skipped: no key at $KEY (only the machine that signs releases has one)"
else
  python3 - "$KEY" <<'PY' || FAIL=1
import base64
import re
import subprocess
import sys

PEM = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----")

pem = open(sys.argv[1]).read()
body = "".join(line for line in pem.splitlines() if line and not line.startswith("-----"))
der = base64.b64decode(body)
seed = der[-32:]
forms = {
    "the PEM": body.encode(),
    "the DER": der,
    "the seed": seed,
    "the seed in hex": seed.hex().encode(),
    "the seed in upper-case hex": seed.hex().upper().encode(),
    "the seed in base64": base64.b64encode(seed).rstrip(b"="),
}
listed = subprocess.run(
    ["git", "cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype)"],
    capture_output=True, text=True, check=True,
).stdout.split()
blobs = [listed[i] for i in range(0, len(listed), 2) if listed[i + 1] == "blob"]
found = []
cat = subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
for blob in blobs:
    cat.stdin.write(blob.encode() + b"\n")
    cat.stdin.flush()
    size = int(cat.stdout.readline().split()[2])
    data = cat.stdout.read(size)
    cat.stdout.read(1)
    found += [f"{blob}: {name}" for name, form in forms.items() if form in data]
    # The whole header, so this script naming the marker is not itself a finding.
    if PEM.search(data):
        found.append(f"{blob}: a PEM private key, not necessarily this one")
cat.stdin.close()
cat.wait()
if found:
    print("  FOUND in", len(found), "place(s):\n  " + "\n  ".join(found))
    sys.exit(1)
print(f"  in none of {len(blobs)} objects, in any of {len(forms)} forms; no PEM private key either")
PY
fi

[ "$FAIL" = 0 ] && echo "history: nothing secret found" || echo "history: FOUND something; see above"
exit "$FAIL"
