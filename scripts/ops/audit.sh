#!/usr/bin/env bash
# Known vulnerabilities in what this project depends on (ZERO_SETUP 4.15).
#
#   ./scripts/ops/audit.sh
#
# Four trees: Python (`uv.lock`), the worker's crates, the desktop app's
# crates and its npm packages. Any advisory in one of them fails this, unless
# it is listed with its reason in `worker/.cargo/audit.toml`.
#
# The dashboard's npm tree is reported and does not fail it. Every release of
# Next.js 14 carries advisories that only a move to a new major clears, and
# they are about a Next server (middleware, image optimisation, server
# actions): what a pool serves is the static export, from the coordinator's
# own port, with no Next server in it. `SECURITY.md` says the same.
#
# The advisory databases are fetched, so with no network this says so and
# passes: verification is local, and a train must not make it fail.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if ! curl -sfI --max-time 8 https://pypi.org/simple/ >/dev/null 2>&1; then
  echo "no network: the advisory databases cannot be fetched, nothing audited"
  exit 0
fi

failed=0
check() {
  local name="$1"; shift
  printf '\n-- %s\n' "$name"
  "$@" || { failed=1; echo "   FAILED: $name"; }
}

python_tree() {
  local req; req=$(mktemp)
  uv export --frozen --no-hashes --no-emit-project > "$req" 2>/dev/null &&
    uvx pip-audit -r "$req" --no-deps --disable-pip --progress-spinner off 2>&1 | grep -v '^WARNING'
  local got=${PIPESTATUS[0]}
  rm -f "$req"
  return "$got"
}
crates() { (cd "$1" && cargo audit --quiet); }
# One licence in every manifest, the one LICENSE holds.
licences() {
  local f bad=0
  for f in pyproject.toml worker/Cargo.toml desktop/src-tauri/Cargo.toml \
           desktop/src-tauri/tauri.conf.json desktop/package.json dashboard/package.json; do
    grep -Eq '"?license"? *[=:] *(\{ *text *= *)?"Apache-2\.0"' "$f" || { echo "   $f names no Apache-2.0 licence"; bad=1; }
  done
  return "$bad"
}

check "python (uv.lock)" python_tree
if cargo audit --version >/dev/null 2>&1; then
  check "worker crates"  crates worker
  check "desktop crates" crates desktop/src-tauri
else
  echo "cargo-audit is not installed (cargo install cargo-audit --locked): crates not audited"
  failed=1
fi
check "desktop npm" npm --prefix desktop audit --omit=dev
check "licences" licences

printf '\n-- dashboard npm (reported, see the top of this file)\n'
npm --prefix dashboard audit --omit=dev 2>&1 | tail -n 6

exit "$failed"
